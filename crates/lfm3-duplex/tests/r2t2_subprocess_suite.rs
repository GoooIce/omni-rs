//! Weight-free deterministic integration tests for [`SubprocessR2t2AsrAdapter`] and the
//! `lfm3-duplex asr-sidecar-worker` child process wire protocol, OS `fd 1` isolation, crash
//! fail-open, and zero-zombie `Drop` reaping.

use std::time::{Duration, Instant};

use lfm3_duplex::{
    R2t2SidecarBackend, R2t2SidecarConfig, SubprocessR2t2AsrAdapter, TranscriptSource, TurnEpoch,
    TurnTranscriberPort,
};

fn lfm3_duplex_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lfm3-duplex")
}

#[cfg(unix)]
fn pid_exists(pid: u32) -> bool {
    unsafe extern "C" {
        fn kill(pid: std::ffi::c_int, sig: std::ffi::c_int) -> std::ffi::c_int;
    }
    // SAFETY: `kill(pid, 0)` performs an existence/permission probe without delivering a signal.
    let rc = unsafe { kill(pid as std::ffi::c_int, 0) };
    if rc == 0 {
        return true;
    }
    let err = std::io::Error::last_os_error();
    // EPERM (1) means the process exists (owned by another user); ESRCH (3) means reaped/gone.
    err.raw_os_error() == Some(1)
}

#[tokio::test]
async fn subprocess_mock_worker_handshake_streaming_eou_reset_fd1_purity_and_clean_reap() {
    let mut cfg = R2t2SidecarConfig::new("unused/mock").with_backend(R2t2SidecarBackend::Metal);
    cfg.warmup = true;
    cfg.warmup_pcm_16k = Some(vec![0.1_f32; 1600]);

    let adapter = SubprocessR2t2AsrAdapter::spawn_with_command(
        lfm3_duplex_bin(),
        &[
            "asr-sidecar-worker",
            "--mock-sidecar",
            "--mock-pollute-stdout",
        ],
        cfg,
    )
    .expect("spawn mock sidecar with OS fd 1 pollution");

    let child_pid = adapter.child_pid();
    assert!(child_pid > 0);
    assert!(adapter.is_healthy());
    assert_eq!(adapter.stats().isolation_label, "subprocess");
    assert_eq!(adapter.stats().child_pid, Some(child_pid));
    assert_eq!(adapter.stats().backend_label, "mock");
    assert_eq!(adapter.stats().warmup_tokens, 10);
    assert!(adapter.stats().warmup_ms > 0.0);

    #[cfg(unix)]
    assert!(
        pid_exists(child_pid),
        "child pid {child_pid} must be alive before Drop"
    );

    let mut rx = adapter.subscribe();

    // Turn 1: two 160 ms chunks + Finish -> 2 partials + 1 final with eou_ms & captured PCM.
    adapter.push_user_pcm(1, TurnEpoch(0), &[0.25_f32; 2560], false);
    adapter.push_user_pcm(1, TurnEpoch(0), &[-0.25_f32; 2560], true);

    let p1 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("partial 1 timeout")
        .expect("partial 1 event");
    assert_eq!(p1.turn_id, 1);
    assert_eq!(p1.turn_epoch, TurnEpoch(0));
    assert_eq!(
        p1.source,
        TranscriptSource::ParallelSidecarAsr { is_final: false }
    );
    assert_eq!(p1.transcript.text, "mock-partial-t1-c1");
    assert_eq!(p1.transcript.audio_ms, 160);
    assert!(p1.transcript.eou_ms.is_none());

    let p2 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("partial 2 timeout")
        .expect("partial 2 event");
    assert_eq!(p2.transcript.text, "mock-partial-t1-c2");
    assert_eq!(p2.transcript.audio_ms, 320);

    let f1 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("final 1 timeout")
        .expect("final 1 event");
    assert_eq!(f1.turn_id, 1);
    assert_eq!(f1.turn_epoch, TurnEpoch(0));
    assert_eq!(
        f1.source,
        TranscriptSource::ParallelSidecarAsr { is_final: true }
    );
    assert_eq!(f1.transcript.text, "mock-final-t1-c2-s5120");
    assert_eq!(f1.transcript.audio_ms, 320);
    assert!(
        f1.transcript.eou_ms.is_some_and(|ms| ms > 0.0),
        "eou_ms must be populated on final transcript: {:?}",
        f1.transcript.eou_ms
    );
    assert_eq!(
        f1.transcript
            .captured_pcm_16k
            .as_ref()
            .map(std::vec::Vec::len),
        Some(5120),
        "parent-buffered captured_pcm_16k must preserve utterance PCM"
    );

    // Turn 2: start streaming, then cancel_epoch(1) (barge-in / reset) -> stale Finish suppressed.
    adapter.push_user_pcm(2, TurnEpoch(1), &[0.1_f32; 2560], false);
    let _p_t2 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("turn 2 partial timeout")
        .expect("turn 2 partial event");
    adapter.cancel_epoch(TurnEpoch(1));
    adapter.push_user_pcm(2, TurnEpoch(1), &[], true);

    // Turn 3 on newer epoch 2 must arrive cleanly without any stale Turn 2 final.
    adapter.push_user_pcm(3, TurnEpoch(2), &[0.3_f32; 1600], true);
    let p_t3 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("turn 3 partial timeout")
        .expect("turn 3 partial event");
    assert_eq!(p_t3.turn_id, 3);
    assert_eq!(p_t3.turn_epoch, TurnEpoch(2));
    assert_eq!(p_t3.transcript.text, "mock-partial-t3-c1");

    let f_t3 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("turn 3 final timeout")
        .expect("turn 3 final event");
    assert_eq!(f_t3.turn_id, 3);
    assert_eq!(f_t3.turn_epoch, TurnEpoch(2));
    assert_eq!(f_t3.transcript.text, "mock-final-t3-c1-s1600");

    // Drop must gracefully stop and reap the child with zero zombies.
    drop(adapter);

    #[cfg(unix)]
    {
        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_exists(child_pid) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !pid_exists(child_pid),
            "child pid {child_pid} must be completely reaped after Drop (zero zombies)"
        );
    }
}

#[tokio::test]
async fn subprocess_unexpected_crash_marks_degraded_and_fails_open_immediately() {
    let cfg = R2t2SidecarConfig::new("unused/mock").with_backend(R2t2SidecarBackend::Cpu);
    let adapter = SubprocessR2t2AsrAdapter::spawn_with_command(
        lfm3_duplex_bin(),
        &[
            "asr-sidecar-worker",
            "--mock-sidecar",
            "--mock-crash-after-pushes",
            "1",
        ],
        cfg,
    )
    .expect("spawn crash-testing mock sidecar");

    let child_pid = adapter.child_pid();
    assert!(adapter.is_healthy());
    let mut rx = adapter.subscribe();

    // First push triggers child abrupt exit(42).
    let t0 = Instant::now();
    adapter.push_user_pcm(1, TurnEpoch(0), &[0.2_f32; 1600], true);

    // Subscriber must receive None (closed channel) promptly without hanging for 250 ms+.
    let closed = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .expect("subscriber must unblock immediately on child crash");
    assert!(
        closed.is_none(),
        "crashed sidecar must close subscriber channel (never emit fake empty final)"
    );
    assert!(
        !adapter.is_healthy(),
        "adapter must transition to degraded/unhealthy after unexpected child exit"
    );
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "fail-open detection must be prompt"
    );

    // Subsequent pushes, cancels, and new subscriptions must be non-blocking no-ops / closed.
    let push_t0 = Instant::now();
    for i in 0..8 {
        adapter.push_user_pcm(2 + i, TurnEpoch(1), &[0.1_f32; 2560], false);
    }
    adapter.cancel_epoch(TurnEpoch(1));
    assert!(
        push_t0.elapsed() < Duration::from_millis(50),
        "degraded sidecar pushes must never block the 160 ms listen loop"
    );

    let mut rx2 = adapter.subscribe();
    assert!(
        rx2.recv().await.is_none(),
        "new subscribers on a degraded sidecar must immediately observe closed channel"
    );

    drop(adapter);

    #[cfg(unix)]
    {
        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_exists(child_pid) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !pid_exists(child_pid),
            "crashed child pid {child_pid} must be reaped cleanly on Drop"
        );
    }
}
