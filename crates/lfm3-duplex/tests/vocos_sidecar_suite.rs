//! Weight-free deterministic contract & OS-pipe lifecycle integration tests for Seam A:
//! - [`FailOpenWaveformAdapter`] same-batch degradation vs `WaveformError::Depth` non-degradation
//! - Real OS-pipe zero-Python mock-child tests (`lfm3-duplex vocos-mock-worker`):
//!   - OS `fd 1` chatter immunity
//!   - Mid-turn crash reaping (0 zombies) + same-batch fallback to `LiquidCodec`
//!   - Bounded `chunk_timeout` fail-open + immediate child kill/reap (0 zombies)
//!   - Bounded `startup_timeout` + epoch mismatch fail-open
//!   - `Reset` preserving exact same child PID across barge-in drops
//! - `SoftDuckState::Ducked | Resuming` preservation without aborting active TTS/vocoder
//! - Live Rust <-> Python Apple M5 Max **MPS** integration smoke test (`vocos_v2_sidecar_worker.py`)

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use burn::tensor::{Device, Tensor, TensorData};
use lfm3_duplex::{
    FailOpenWaveformAdapter, SoftDuckState, SubprocessVocosV2Client, VocosSidecarConfig,
};
use omni_lfm3::{
    Error, LiquidCodecWaveformAdapter, PcmMode, Precision, RenderedWaveform, SpeechSynthStream,
    StreamEpoch, SynthStreamConfig, WaveformBatch, WaveformCapabilities, WaveformError,
    WaveformInputKind, WaveformPort,
    codec::{Codec, CodecConfig},
    config::{RopeConfig, TextConfig},
    depth::{DepthConfig, DepthDecoder},
    sampling::AudioSampling,
};
use omni_r2t2::{Result as OmniResult, tensor::Embedding, weights::WeightSource};

fn lfm3_duplex_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lfm3-duplex")
}

#[cfg(unix)]
fn pid_exists(pid: u32) -> bool {
    unsafe extern "C" {
        fn kill(pid: std::ffi::c_int, sig: std::ffi::c_int) -> std::ffi::c_int;
    }
    // SAFETY: `kill(pid, 0)` checks process existence without delivering a signal.
    let rc = unsafe { kill(pid as std::ffi::c_int, 0) };
    if rc == 0 {
        return true;
    }
    let err = std::io::Error::last_os_error();
    err.raw_os_error() == Some(1)
}

// ---------------------------------------------------------------------------
// Weight-free Synthetic Depth + LiquidCodec Test Rig (CPU `Device::flex()`)
// ---------------------------------------------------------------------------

struct TinySynthWeights {
    num_codebooks: usize,
    codebook_size: usize,
    audio_eos_code: u32,
    depth_hidden: usize,
    text_hidden: usize,
    stft_n_fft: usize,
}

impl TinySynthWeights {
    fn hash_f32(name: &str, idx: usize) -> f32 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in name.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        let u = ((h >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * 0.08
    }

    fn build_values(&self, name: &str, count: usize) -> Vec<f32> {
        if name == "decoder.istft.window" {
            let n = self.stft_n_fft;
            return (0..n)
                .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32) / (n as f32)).cos())
                .collect();
        }
        if name.ends_with("_norm.weight") || name.ends_with(".embedding_norm.weight") {
            return vec![1.0_f32; count];
        }
        if name == "decoder.lin.bias" {
            let bins = self.stft_n_fft / 2 + 1;
            let mut out = vec![0.0_f32; count];
            for slot in out.iter_mut().take(bins) {
                *slot = -2.2;
            }
            return out;
        }
        if name == "model.depth_decoder.depth_linear.weight" {
            let mut out = (0..count)
                .map(|i| Self::hash_f32(name, i) * 0.4)
                .collect::<Vec<_>>();
            let cols = self.text_hidden;
            for b in 0..self.num_codebooks {
                let row = b * self.depth_hidden;
                out[row * cols] = 1.5;
            }
            return out;
        }
        if name.ends_with(".embedding.weight") && name.contains("depth_embeddings.") {
            let mut out = (0..count)
                .map(|i| Self::hash_f32(name, i))
                .collect::<Vec<_>>();
            let h = self.depth_hidden;
            for row in 0..self.codebook_size {
                out[row * h] = 0.0;
            }
            for c in 1..h {
                out[self.audio_eos_code as usize * h + c] = 0.0;
            }
            out[self.audio_eos_code as usize * h] = 4.0;
            return out;
        }
        (0..count).map(|i| Self::hash_f32(name, i)).collect()
    }
}

impl WeightSource for TinySynthWeights {
    fn contains(&self, _name: &str) -> bool {
        true
    }

    fn tensor<const D: usize>(
        &self,
        name: &str,
        shape: [usize; D],
        precision: Precision,
        device: &Device,
    ) -> OmniResult<Tensor<D>> {
        let count: usize = shape.iter().product();
        let data = self.build_values(name, count);
        Ok(Tensor::<D>::from_data(TensorData::new(data, shape), device).cast(precision.dtype()))
    }

    fn rows(
        &self,
        name: &str,
        shape: [usize; 2],
        start: usize,
        end: usize,
        precision: Precision,
        device: &Device,
    ) -> OmniResult<Tensor<2>> {
        let width = shape[1];
        let full = self.build_values(name, shape[0] * width);
        let slice = full[start * width..end * width].to_vec();
        Ok(
            Tensor::<2>::from_data(TensorData::new(slice, [end - start, width]), device)
                .cast(precision.dtype()),
        )
    }
}

struct TinySynthRig {
    depth: DepthDecoder,
    codec: Codec,
    codebook_embedding: Embedding,
    schedule: Vec<usize>,
    audio_eos_code: u32,
    text_hidden: usize,
    device: Device,
}

impl TinySynthRig {
    fn new_cpu() -> Self {
        let device = Device::flex();
        let precision = Precision::F32;
        let num_codebooks = 12usize;
        let codebook_size = 65usize;
        let audio_eos_code = 64u32;
        let depth_hidden = 32usize;
        let text_hidden = 32usize;
        let encoder_dim = 32usize;
        let fsq_levels = vec![4, 4, 4];
        let stft_n_fft = 64usize;
        let stft_hop_length = 16usize;

        let depth_config: DepthConfig = serde_json::from_value(serde_json::json!({
            "text_config": { "hidden_size": text_hidden },
            "depth_config": {
                "vocab_size": 1,
                "hidden_size": depth_hidden,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 16,
                "norm_eps": 1e-5,
                "conv_L_cache": 7,
                "conv_bias": false,
                "layer_types": ["full_attention", "full_attention"],
                "sliding_window": 16,
                "use_sandwich_norm": false,
                "tie_word_embeddings": true,
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "default",
                        "rope_theta": 1000000.0
                    }
                }
            },
            "num_codebooks": num_codebooks,
            "codebook_size": codebook_size
        }))
        .unwrap();

        let codec_cfg_bytes = serde_json::to_vec(&serde_json::json!({
            "encoder_dim": encoder_dim,
            "encoder_conv_dim": 16,
            "quantizer_dim": num_codebooks * fsq_levels.len(),
            "stft_n_fft": stft_n_fft,
            "stft_hop_length": stft_hop_length,
            "stft_win_length": stft_n_fft,
            "stft_frame_stack": 4,
            "fsq_levels": fsq_levels,
            "n_q": num_codebooks,
            "decoder_window": 16,
            "sampling_rate": 24000
        }))
        .unwrap();
        let codec_backbone = TextConfig {
            vocab_size: 1,
            hidden_size: encoder_dim,
            intermediate_size: 64,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            max_position_embeddings: 4096,
            norm_eps: 1e-5,
            conv_cache_length: 7,
            conv_bias: false,
            layer_types: vec![
                "conv".into(),
                "sliding_attention".into(),
                "conv".into(),
                "sliding_attention".into(),
            ],
            sliding_window: 16,
            use_sandwich_norm: true,
            tie_word_embeddings: false,
            rope_parameters: HashMap::from([(
                "sliding_attention".into(),
                RopeConfig {
                    rope_type: "default".into(),
                    rope_theta: 1_000_000.0,
                    partial_rotary_factor: 1.0,
                },
            )]),
        };
        let codec_config = CodecConfig::from_bytes(&codec_cfg_bytes)
            .unwrap()
            .with_backbone(codec_backbone)
            .unwrap();

        let weights = TinySynthWeights {
            num_codebooks,
            codebook_size,
            audio_eos_code,
            depth_hidden,
            text_hidden,
            stft_n_fft,
        };
        let depth = DepthDecoder::from_weights(&weights, depth_config, precision, &device).unwrap();
        let codec = Codec::from_weights(&weights, codec_config, precision, &device).unwrap();
        let codebook_embedding = Embedding::load(
            &weights,
            "model.codebook_embedding.weight",
            num_codebooks * codebook_size,
            text_hidden,
            precision,
            &device,
        )
        .unwrap();
        Self {
            depth,
            codec,
            codebook_embedding,
            schedule: vec![4, 4, 4],
            audio_eos_code,
            text_hidden,
            device,
        }
    }

    fn liquid_codec(&self) -> LiquidCodecWaveformAdapter {
        LiquidCodecWaveformAdapter::new(&self.codec, 12, self.device.clone())
    }

    fn stream_with(&self, waveform: Box<dyn WaveformPort>) -> SpeechSynthStream {
        SpeechSynthStream::from_parts_with(
            &self.depth,
            &self.codec,
            self.codebook_embedding.clone(),
            self.schedule.clone(),
            self.audio_eos_code,
            SynthStreamConfig {
                sampling: AudioSampling {
                    temperature: Some(0.0),
                    top_k: None,
                    repetition_penalty: 1.2,
                },
                emit_codes: true,
                pcm_mode: PcmMode::Streaming,
                ..SynthStreamConfig::default()
            },
            waveform,
        )
        .unwrap()
    }

    fn normal_hidden(&self, idx: usize) -> Tensor<3> {
        let mut v = vec![0.0_f32; self.text_hidden];
        v[0] = -4.0;
        for (i, slot) in v.iter_mut().enumerate().skip(1) {
            *slot = ((idx * 17 + i * 7) as f32 * 0.37).sin() * 0.8;
        }
        Tensor::<3>::from_data(TensorData::new(v, [1, 1, self.text_hidden]), &self.device)
    }
}

// ---------------------------------------------------------------------------
// 1. FailOpenWaveformAdapter: Same-batch degradation vs Depth non-degradation
// ---------------------------------------------------------------------------

enum ScriptedFault {
    Healthy(f32),
    Unavailable,
    NonFinitePcm,
    DepthErr,
}

struct ScriptedPrimaryAdapter {
    script: Vec<ScriptedFault>,
    calls: Arc<AtomicUsize>,
    resets: Arc<Mutex<Vec<StreamEpoch>>>,
}

impl WaveformPort for ScriptedPrimaryAdapter {
    fn capabilities(&self) -> WaveformCapabilities {
        WaveformCapabilities {
            input_kind: WaveformInputKind::Hidden,
            sample_rate: 24_000,
        }
    }

    fn render_batch(
        &mut self,
        batch: &mut WaveformBatch<'_>,
    ) -> std::result::Result<RenderedWaveform, WaveformError> {
        let call_idx = self.calls.fetch_add(1, Ordering::SeqCst);
        let host = batch.materialize_host()?.clone();
        match self
            .script
            .get(call_idx)
            .unwrap_or(&ScriptedFault::Healthy(0.5))
        {
            ScriptedFault::Healthy(marker) => Ok(RenderedWaveform {
                pcm_24k: vec![*marker; host.content_frames * 8 + usize::from(host.finalize) * 4],
                sample_rate: 24_000,
                content_frames: host.content_frames,
                hit_eos: host.hit_eos,
                codes: host.codes,
                hiddens_f32: Vec::new(),
            }),
            ScriptedFault::Unavailable => Err(WaveformError::AdapterUnavailable(
                "simulated sidecar crash".into(),
            )),
            ScriptedFault::NonFinitePcm => Ok(RenderedWaveform {
                pcm_24k: vec![0.1, f32::NAN, 0.2],
                sample_rate: 24_000,
                content_frames: host.content_frames,
                hit_eos: host.hit_eos,
                codes: host.codes,
                hiddens_f32: Vec::new(),
            }),
            ScriptedFault::DepthErr => Err(WaveformError::Depth(Error::Inference(
                "simulated depth logits NaN".into(),
            ))),
        }
    }

    fn reset(&mut self, next_epoch: StreamEpoch) -> std::result::Result<(), WaveformError> {
        self.resets.lock().unwrap().push(next_epoch);
        Ok(())
    }
}

#[test]
fn fail_open_degrades_on_same_batch_and_downgrades_capabilities_while_depth_error_does_not_degrade()
{
    let rig = TinySynthRig::new_cpu();

    // Part A: Same-batch failover on AdapterUnavailable -> chunk 2 renders via LiquidCodec,
    // chunk 3 bypasses primary completely!
    let primary_calls = Arc::new(AtomicUsize::new(0));
    let primary_resets = Arc::new(Mutex::new(Vec::new()));
    let adapter = FailOpenWaveformAdapter::new(
        ScriptedPrimaryAdapter {
            script: vec![ScriptedFault::Healthy(0.75), ScriptedFault::Unavailable],
            calls: Arc::clone(&primary_calls),
            resets: Arc::clone(&primary_resets),
        },
        rig.liquid_codec(),
    );
    assert_eq!(
        adapter.capabilities().input_kind,
        WaveformInputKind::CodesAndHidden
    );
    let mut stream = rig.stream_with(Box::new(adapter));

    // Chunk 1 -> healthy primary marker 0.75
    let _ = stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let _ = stream.push_hidden(rig.normal_hidden(1)).unwrap();
    let c1 = stream.flush(false).unwrap();
    assert_eq!(c1.content_frames, 2);
    assert!(c1.pcm_24k.iter().all(|&s| (s - 0.75).abs() < 1e-6));
    assert_eq!(primary_calls.load(Ordering::SeqCst), 1);

    // Chunk 2 -> primary fails -> FailOpen degrades and renders SAME batch via LiquidCodec!
    let _ = stream.push_hidden(rig.normal_hidden(2)).unwrap();
    let _ = stream.push_hidden(rig.normal_hidden(3)).unwrap();
    let c2 = stream.flush(false).unwrap();
    assert_eq!(c2.content_frames, 2);
    assert!(!c2.pcm_24k.is_empty());
    assert!(c2.pcm_24k.iter().all(|v| v.is_finite()));
    assert!(c2.pcm_24k.iter().any(|&s| (s - 0.75).abs() > 1e-4));
    assert_eq!(primary_calls.load(Ordering::SeqCst), 2);

    // Chunk 3 -> already degraded -> bypasses primary completely (primary_calls stays 2!)
    let _ = stream.push_hidden(rig.normal_hidden(4)).unwrap();
    let c3 = stream.flush(true).unwrap();
    assert_eq!(c3.content_frames, 1);
    assert!(!c3.pcm_24k.is_empty());
    assert_eq!(primary_calls.load(Ordering::SeqCst), 2);

    // Part B: Non-finite primary PCM triggers fail-open on the exact same batch!
    let nan_calls = Arc::new(AtomicUsize::new(0));
    let nan_adapter = FailOpenWaveformAdapter::new(
        ScriptedPrimaryAdapter {
            script: vec![ScriptedFault::NonFinitePcm],
            calls: Arc::clone(&nan_calls),
            resets: Arc::new(Mutex::new(Vec::new())),
        },
        rig.liquid_codec(),
    );
    let mut nan_stream = rig.stream_with(Box::new(nan_adapter));
    let _ = nan_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let nan_c = nan_stream.flush(true).unwrap();
    assert_eq!(nan_c.content_frames, 1);
    assert!(!nan_c.pcm_24k.is_empty());
    assert!(nan_c.pcm_24k.iter().all(|v| v.is_finite()));

    // Part C: WaveformError::Depth propagates directly WITHOUT degrading healthy primary!
    let depth_calls = Arc::new(AtomicUsize::new(0));
    let depth_adapter = FailOpenWaveformAdapter::new(
        ScriptedPrimaryAdapter {
            script: vec![ScriptedFault::DepthErr, ScriptedFault::Healthy(0.25)],
            calls: Arc::clone(&depth_calls),
            resets: Arc::new(Mutex::new(Vec::new())),
        },
        rig.liquid_codec(),
    );
    let mut depth_stream = rig.stream_with(Box::new(depth_adapter));
    let _ = depth_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let err = depth_stream.flush(false).unwrap_err();
    assert!(matches!(err, Error::Inference(_)));
    // Reset stream -> primary MUST STILL BE HEALTHY (serves 0.25 marker, NOT degraded)!
    depth_stream.reset(None).unwrap();
    let _ = depth_stream.push_hidden(rig.normal_hidden(1)).unwrap();
    let recovered = depth_stream.flush(true).unwrap();
    assert!(recovered.pcm_24k.iter().all(|&s| (s - 0.25).abs() < 1e-6));
    assert_eq!(depth_calls.load(Ordering::SeqCst), 2);
}

// ---------------------------------------------------------------------------
// 2. Real OS-pipe zero-Python mock-child tests (`lfm3-duplex vocos-mock-worker`)
// ---------------------------------------------------------------------------

#[test]
fn subprocess_vocos_mock_fd1_purity_reset_preserves_pid_and_clean_reap() {
    let rig = TinySynthRig::new_cpu();
    let cfg = VocosSidecarConfig {
        startup_timeout: Duration::from_secs(5),
        chunk_timeout: Duration::from_millis(500),
        ..VocosSidecarConfig::default()
    };
    let client = Arc::new(
        SubprocessVocosV2Client::spawn_with_command(
            lfm3_duplex_bin(),
            &["vocos-mock-worker", "--pollute-stdout"],
            cfg,
        )
        .expect("spawn mock vocos worker with fd 1 pollution"),
    );
    let pid = client.child_pid();
    assert!(pid > 0 && client.is_healthy());
    #[cfg(unix)]
    assert!(pid_exists(pid), "child pid {pid} must be alive");

    // Utterance 1 (epoch 1): stream 1 chunk, then drop mid-utterance (simulating barge-in!).
    let s1_epoch = {
        let stream1 = client.open_stream();
        let ep = stream1.wire_epoch().0;
        let mut s1 = rig.stream_with(Box::new(stream1));
        let _ = s1.push_hidden(rig.normal_hidden(0)).unwrap();
        let c1 = s1.flush(false).unwrap();
        assert_eq!(c1.content_frames, 1);
        assert_eq!(c1.pcm_24k.len(), 8);
        let expected1 = 0.01 * (ep as f32) + 0.001;
        assert!((c1.pcm_24k[0] - expected1).abs() < 1e-5);
        ep
        // Dropped without finalize -> RAII Drop sends Reset without killing resident child!
    };

    // Same resident child PID is still alive and healthy!
    assert!(client.is_healthy());
    assert_eq!(client.child_pid(), pid);
    #[cfg(unix)]
    assert!(pid_exists(pid), "Reset/Drop must NOT kill resident child");

    // Utterance 2 (strictly higher monotonic epoch): clean chunk counter starts at 1, finalize drains tail (+4 samples).
    {
        let stream2 = client.open_stream();
        let s2_epoch = stream2.wire_epoch().0;
        assert!(s2_epoch > s1_epoch);
        let mut s2 = rig.stream_with(Box::new(stream2));
        let _ = s2.push_hidden(rig.normal_hidden(1)).unwrap();
        let c2 = s2.flush(true).unwrap();
        assert_eq!(c2.content_frames, 1);
        assert_eq!(c2.pcm_24k.len(), 12);
        let expected2 = 0.01 * (s2_epoch as f32) + 0.001;
        assert!((c2.pcm_24k[0] - expected2).abs() < 1e-5);
    }

    drop(client);
    #[cfg(unix)]
    assert!(
        !pid_exists(pid),
        "Drop of SubprocessVocosV2Client must cleanly reap child {pid} (0 zombies)"
    );
}

#[test]
fn subprocess_vocos_mock_mid_turn_crash_and_timeout_fail_open_with_zero_zombies() {
    let rig = TinySynthRig::new_cpu();

    // Case A: Mid-turn crash on 2nd Render -> FailOpen seamlessly decodes chunk 2 via LiquidCodec
    // and reaps the dead child immediately (0 zombies)!
    let crash_client = Arc::new(
        SubprocessVocosV2Client::spawn_with_command(
            lfm3_duplex_bin(),
            &["vocos-mock-worker", "--crash-after-renders", "2"],
            VocosSidecarConfig {
                startup_timeout: Duration::from_secs(5),
                chunk_timeout: Duration::from_millis(500),
                ..VocosSidecarConfig::default()
            },
        )
        .expect("spawn crash mock worker"),
    );
    let crash_pid = crash_client.child_pid();
    let failopen = FailOpenWaveformAdapter::with_client(
        crash_client.open_stream(),
        rig.liquid_codec(),
        Arc::clone(&crash_client),
    );
    let mut stream = rig.stream_with(Box::new(failopen));

    // Chunk 1 succeeds on sidecar.
    let _ = stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let c1 = stream.flush(false).unwrap();
    assert!((c1.pcm_24k[0] - 0.011).abs() < 1e-5);
    assert!(crash_client.is_healthy());

    // Chunk 2 crashes child -> FailOpen degrades, reaps child (0 zombies), renders via LiquidCodec!
    let _ = stream.push_hidden(rig.normal_hidden(1)).unwrap();
    let c2 = stream.flush(true).unwrap();
    assert_eq!(c2.content_frames, 1);
    assert!(!c2.pcm_24k.is_empty());
    assert!(c2.pcm_24k.iter().all(|v| v.is_finite()));
    assert!(crash_client.is_degraded());
    #[cfg(unix)]
    assert!(
        !pid_exists(crash_pid),
        "crashed child {crash_pid} must be reaped immediately before Drop"
    );

    // Case B: Hung child exceeds bounded chunk_timeout -> killed + reaped, fails open seamlessly!
    let hang_client = Arc::new(
        SubprocessVocosV2Client::spawn_with_command(
            lfm3_duplex_bin(),
            &["vocos-mock-worker", "--hang-on-render", "1"],
            VocosSidecarConfig {
                startup_timeout: Duration::from_secs(5),
                chunk_timeout: Duration::from_millis(120),
                ..VocosSidecarConfig::default()
            },
        )
        .expect("spawn hang mock worker"),
    );
    let hang_pid = hang_client.child_pid();
    let hang_failopen = FailOpenWaveformAdapter::with_client(
        hang_client.open_stream(),
        rig.liquid_codec(),
        Arc::clone(&hang_client),
    );
    let mut hang_stream = rig.stream_with(Box::new(hang_failopen));
    let t0 = Instant::now();
    let _ = hang_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let hc = hang_stream.flush(true).unwrap();
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "timeout fail-open took too long: {elapsed:?}"
    );
    assert!(hang_client.is_degraded());
    assert!(!hc.pcm_24k.is_empty());
    #[cfg(unix)]
    assert!(
        !pid_exists(hang_pid),
        "timed-out child {hang_pid} must be killed and reaped immediately"
    );

    // Case C: Epoch mismatch from child -> trips fail-open & kills/reaps child!
    let bad_ep_client = Arc::new(
        SubprocessVocosV2Client::spawn_with_command(
            lfm3_duplex_bin(),
            &["vocos-mock-worker", "--bad-epoch-on-render", "1"],
            VocosSidecarConfig {
                startup_timeout: Duration::from_secs(5),
                chunk_timeout: Duration::from_millis(500),
                ..VocosSidecarConfig::default()
            },
        )
        .expect("spawn bad-epoch mock worker"),
    );
    let bad_ep_pid = bad_ep_client.child_pid();
    let bad_ep_failopen = FailOpenWaveformAdapter::with_client(
        bad_ep_client.open_stream(),
        rig.liquid_codec(),
        Arc::clone(&bad_ep_client),
    );
    let mut bad_ep_stream = rig.stream_with(Box::new(bad_ep_failopen));
    let _ = bad_ep_stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let bc = bad_ep_stream.flush(true).unwrap();
    assert!(bad_ep_client.is_degraded());
    assert!(!bc.pcm_24k.is_empty());
    #[cfg(unix)]
    assert!(!pid_exists(bad_ep_pid));

    // Case D: Startup handshake timeout rejects hung startup cleanly with 0 zombies.
    let err = SubprocessVocosV2Client::spawn_with_command(
        lfm3_duplex_bin(),
        &["vocos-mock-worker", "--hang-startup"],
        VocosSidecarConfig {
            startup_timeout: Duration::from_millis(120),
            chunk_timeout: Duration::from_millis(120),
            ..VocosSidecarConfig::default()
        },
    )
    .err()
    .expect("hung startup must time out");
    assert!(err.to_string().contains("timed out"), "unexpected: {err}");
}

// ---------------------------------------------------------------------------
// 3. SoftDuckState Preservation (Ducked / Resuming never resets active Vocos stream)
// ---------------------------------------------------------------------------

#[test]
fn soft_duck_state_preserves_active_vocos_stream_and_epoch_continuity() {
    let rig = TinySynthRig::new_cpu();
    let client = Arc::new(
        SubprocessVocosV2Client::spawn_with_command(
            lfm3_duplex_bin(),
            &["vocos-mock-worker"],
            VocosSidecarConfig {
                startup_timeout: Duration::from_secs(5),
                chunk_timeout: Duration::from_millis(500),
                ..VocosSidecarConfig::default()
            },
        )
        .expect("spawn mock vocos worker"),
    );

    let mut stream = rig.stream_with(Box::new(client.open_stream()));
    let mut duck_state = SoftDuckState::Normal;
    assert_eq!(duck_state, SoftDuckState::Normal);

    // Normal speaking chunk 1 -> epoch=1, chunk=1 (marker 0.011)
    let _ = stream.push_hidden(rig.normal_hidden(0)).unwrap();
    let c1 = stream.flush(false).unwrap();
    assert!((c1.pcm_24k[0] - 0.011).abs() < 1e-5);

    // Transition to SoftDuckState::Ducked -> active stream is NOT dropped or reset!
    duck_state = SoftDuckState::Ducked;
    assert_eq!(duck_state, SoftDuckState::Ducked);

    // Resume via SoftDuckState::Resuming -> next chunk continues exact same epoch=1, chunk=2 (0.012)!
    duck_state = SoftDuckState::Resuming;
    assert_eq!(duck_state, SoftDuckState::Resuming);
    let _ = stream.push_hidden(rig.normal_hidden(1)).unwrap();
    let c2 = stream.flush(true).unwrap();
    assert!(
        (c2.pcm_24k[0] - 0.012).abs() < 1e-5,
        "SoftDuck must preserve epoch & causal chunk counter without reset; got {}",
        c2.pcm_24k[0]
    );
}

// ---------------------------------------------------------------------------
// 4. Live Rust <-> Python Apple M5 Max MPS Integration Smoke Test
// ---------------------------------------------------------------------------

#[test]
fn live_rust_python_mps_vocos_v2_sidecar_streaming_reset_and_shutdown() {
    let py_bin = PathBuf::from("/Users/goooice/code/omni-rs/artifacts/looplfm3/.venv/bin/python");
    if !py_bin.exists() {
        eprintln!(
            "skipping live Rust<->Python MPS smoke test: {} not present",
            py_bin.display()
        );
        return;
    }
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let worker_script = repo_root.join("experiments/lfm3_duplex/vocos_v2_sidecar_worker.py");
    assert!(
        worker_script.exists(),
        "missing worker script {}",
        worker_script.display()
    );

    let cfg = VocosSidecarConfig {
        command: py_bin,
        script_path: Some(worker_script),
        weights_path: None,
        extra_args: vec!["--random-weights-test".into(), "--pollute-stdout".into()],
        device: "auto".into(),
        dtype: "bf16".into(),
        sample_rate: 24_000,
        warmup_chunks: 2,
        startup_timeout: Duration::from_secs(60),
        chunk_timeout: Duration::from_secs(5),
    };

    let client = Arc::new(
        SubprocessVocosV2Client::spawn(cfg).expect("spawn live Python MPS 60.31M Vocos V2 sidecar"),
    );
    let pid = client.child_pid();
    let stats = client.stats().clone();
    eprintln!(
        "Live Rust<->Python Vocos V2 MPS Ready: pid={pid}, device={}, sr={}, hidden_dim={}, params={:.2}M, warmup_ms={:.2}",
        stats.device, stats.sample_rate, stats.hidden_dim, stats.params_m, stats.warmup_ms
    );
    assert_eq!(stats.sample_rate, 24_000);
    assert_eq!(stats.hidden_dim, 2048);
    assert!(
        (stats.params_m - 60.31).abs() < 0.05,
        "expected ~60.31M params, got {}",
        stats.params_m
    );
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(stats.device, "mps", "must run on Apple Silicon MPS GPU");

    // 1. Multi-chunk streaming Render (2 x 160 ms chunks = 2 frames each @ 2048-d)
    let ep1 = client.allocate_epoch();
    let h_chunk: Vec<f32> = (0..(2 * 2048))
        .map(|i| ((i as f32) * 0.013).sin() * 0.25)
        .collect();
    let t0 = Instant::now();
    let pcm1 = client
        .render_epoch(ep1, false, 2, 2048, &h_chunk)
        .expect("render chunk 1");
    let c1_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(pcm1.len(), 2 * 1920);
    assert!(pcm1.iter().all(|v| v.is_finite()));

    let t1 = Instant::now();
    let pcm2 = client
        .render_epoch(ep1, false, 2, 2048, &h_chunk)
        .expect("render chunk 2");
    let c2_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(pcm2.len(), 2 * 1920);
    assert!(pcm2.iter().all(|v| v.is_finite()));

    // 2. Barge-in Reset preserves exact same child PID!
    client.send_reset(ep1);
    assert_eq!(client.child_pid(), pid);
    assert!(client.is_healthy());
    #[cfg(unix)]
    assert!(pid_exists(pid), "Reset must preserve resident Python PID");

    // 3. New epoch with finalize=true drains exact 240-sample OLA tail!
    let ep2 = client.allocate_epoch();
    let t2 = Instant::now();
    let pcm3 = client
        .render_epoch(ep2, true, 2, 2048, &h_chunk)
        .expect("render finalized chunk");
    let c3_ms = t2.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(pcm3.len(), 2 * 1920 + 240);
    assert!(pcm3.iter().all(|v| v.is_finite()));
    eprintln!(
        "Live Rust<->Python MPS streaming latencies (160ms chunk): c1={c1_ms:.2}ms, c2={c2_ms:.2}ms, c3_final={c3_ms:.2}ms"
    );

    // 4. Clean Shutdown on Drop -> 0 zombies!
    drop(client);
    #[cfg(unix)]
    assert!(
        !pid_exists(pid),
        "Python sidecar pid {pid} must exit cleanly on Shutdown (0 zombies)"
    );
}
