//! Native engine lifecycle. The notifier is the only connection to a window.
//!
//! An adapter owns model-specific work; the harness owns command admission,
//! cancellation, loading, panic recovery and the terminal update. A terminal
//! update is published only after resources are released and admission reopens.
use crate::desktop_runtime::{Lease, Runtime};
use std::{
    cell::RefCell,
    fmt,
    path::Path,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifecycle {
    Loading,
    Missing,
    LoadCancelled,
    Cancelled,
    Error,
    Fatal,
    Unloaded,
}

impl Lifecycle {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Missing => "missing",
            Self::LoadCancelled => "load_cancelled",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
            Self::Fatal => "fatal",
            Self::Unloaded => "unloaded",
        }
    }
}

#[derive(Debug)]
pub enum Failure {
    Cancelled,
    Error(String),
}
impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("已停止"),
            Self::Error(message) => f.write_str(message),
        }
    }
}
impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::Error(message)
    }
}
impl From<&str> for Failure {
    fn from(message: &str) -> Self {
        Self::Error(message.into())
    }
}
impl From<omni_r2t2::Error> for Failure {
    fn from(error: omni_r2t2::Error) -> Self {
        match error {
            omni_r2t2::Error::Interrupted => Self::Cancelled,
            error => Self::Error(error.to_string()),
        }
    }
}

pub trait Event: Send + 'static {
    fn lifecycle(kind: Lifecycle, message: String, progress: f64) -> Self;
    fn trace(&self) -> String;
}

pub trait Adapter: 'static {
    type Command: Send + 'static;
    type Update: Event;
    type Error: fmt::Display;
    const NAME: &'static str;

    fn new() -> Self;
    /// Invalidate model state and its caches. Completed output may be retained
    /// for saving; it is independent of the GPU model that produced it.
    fn unload(&mut self);
    fn load_path(command: &Self::Command) -> Option<&Path>;
    fn check_files(path: &Path) -> Result<(), String>;
    /// Backend one-time setup; every adapter today shares the same device
    /// initialization, so it defaults to that. A runtime engine switch
    /// (omni-rs #55) adds a second adapter behind the same Command/Update
    /// protocol at the panel level — the seam is the protocol, not the
    /// concrete Engine<A> type; keep this trait monomorphic until a second
    /// engine actually ships (one adapter means a hypothetical seam).
    fn initialize() {
        crate::gpu::initialize();
    }
    fn load(
        &mut self,
        path: &Path,
        context: &Context<Self::Update>,
    ) -> Result<Self::Update, Self::Error>;
    fn run(
        &mut self,
        command: Self::Command,
        context: &Context<Self::Update>,
    ) -> Result<Self::Update, Self::Error>;
    fn is_cancelled(_error: &Self::Error) -> bool {
        false
    }
    fn after_command(&self) {}
    fn uses_model(_command: &Self::Command) -> bool {
        true
    }
    fn estimated_bytes() -> Option<u64> {
        None
    }
    fn display_label() -> Option<&'static str> {
        None
    }
}

pub struct Publisher<U> {
    sender: SyncSender<U>,
    notify: Arc<dyn Fn() + Send + Sync>,
    stop: Arc<AtomicBool>,
    name: &'static str,
}

impl<U> Clone for Publisher<U> {
    fn clone(&self) -> Self {
        Self {
            sender: self.sender.clone(),
            notify: self.notify.clone(),
            stop: self.stop.clone(),
            name: self.name,
        }
    }
}

impl<U: Event> Publisher<U> {
    /// Consume optional capture meters when an adapter only needs PCM.
    pub fn discarding(stop: Arc<AtomicBool>) -> Self {
        let (sender, receiver) = mpsc::sync_channel::<U>(128);
        std::thread::spawn(move || while receiver.recv().is_ok() {});
        Self {
            sender,
            notify: Arc::new(|| {}),
            stop,
            name: "capture",
        }
    }
    fn trace(&self, update: &U) {
        static TRACE: OnceLock<bool> = OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("R2T2_TRACE_EVENTS").is_some()) {
            eprintln!("[{}] {}", self.name, update.trace());
        }
    }

    pub fn publish(&self, update: U) {
        self.trace(&update);
        if self.sender.send(update).is_ok() {
            (self.notify)();
        } else {
            self.stop.store(true, Ordering::Release);
        }
    }

    /// Capture meters may be dropped under backpressure, unlike model events.
    pub fn try_publish(&self, update: U) {
        self.trace(&update);
        match self.sender.try_send(update) {
            Ok(()) => (self.notify)(),
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.stop.store(true, Ordering::Release);
            }
            Err(mpsc::TrySendError::Full(_)) => {}
        }
    }
}

pub struct Context<U> {
    lease: RefCell<Option<Lease>>,
    runtime: Runtime,
    slot_id: u64,
    pub updates: Publisher<U>,
    pub stop: Arc<AtomicBool>,
}

impl<U: Event> Context<U> {
    /// Release model admission before CPU-only playback finishes.
    pub fn release_inference(&self) {
        self.lease.borrow_mut().take();
    }
    pub fn loading(&self, progress: f64, message: impl Into<String>) {
        self.updates.publish(U::lifecycle(
            Lifecycle::Loading,
            message.into(),
            progress.clamp(0.0, 1.0),
        ));
    }
    /// Evict idle resident engines so a lazily loaded component (such as
    /// standalone `Qwen-Image/text_encoder`) fits within the host-RAM budget.
    pub fn evict_for_bytes(&self, bytes: u64) {
        if bytes > 0 {
            self.runtime.evict_for_load(self.slot_id, bytes);
        }
    }
    /// Record an explicit resident footprint for a lazily loaded component.
    pub fn mark_resident_bytes(&self, bytes: u64) {
        self.runtime.mark_loaded(self.slot_id, bytes);
    }
    /// Clear resident accounting before swapping an internal lazy component.
    pub fn mark_unloaded(&self) {
        self.runtime.mark_unloaded(self.slot_id);
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum SubmitError {
    Busy,
    Unavailable,
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Busy => "推理任务尚未结束",
            Self::Unavailable => "推理线程不可用",
        })
    }
}

enum Work<C> {
    Command {
        command: C,
        lease: Option<Lease>,
    },
    Unload {
        reason: String,
        ack: Option<SyncSender<()>>,
    },
}

pub struct Engine<A: Adapter> {
    commands: SyncSender<Work<A::Command>>,
    runtime: Runtime,
    slot_id: u64,
    pub updates: Receiver<A::Update>,
    stop: Arc<AtomicBool>,
    busy: Arc<AtomicBool>,
}

impl<A: Adapter> Drop for Engine<A> {
    fn drop(&mut self) {
        self.cancel();
        self.runtime.unregister_engine(self.slot_id);
    }
}

impl<A: Adapter> Engine<A> {
    #[cfg(test)]
    pub fn spawn(notify: impl Fn() + Send + Sync + 'static) -> Self {
        Self::spawn_shared(notify, Runtime::default())
    }
    pub fn spawn_shared(notify: impl Fn() + Send + Sync + 'static, runtime: Runtime) -> Self {
        let (commands, receiver) = mpsc::sync_channel::<Work<A::Command>>(1);
        let (sender, updates) = mpsc::sync_channel(128);
        let stop = Arc::new(AtomicBool::new(false));
        let busy = Arc::new(AtomicBool::new(false));
        let (default_bytes, default_label, is_transient) =
            crate::desktop_runtime::default_engine_metadata(A::NAME);
        let estimated_bytes = A::estimated_bytes().unwrap_or(default_bytes);
        let display_label = A::display_label().unwrap_or(default_label);

        let unload_commands = commands.clone();
        let unload_busy = busy.clone();
        let slot_id = runtime.register_engine(
            A::NAME,
            display_label,
            Arc::new(move |reason: &str, sync: bool| {
                if unload_busy
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    return false;
                }
                let (ack_tx, ack_rx) = if sync {
                    let (tx, rx) = mpsc::sync_channel(1);
                    (Some(tx), Some(rx))
                } else {
                    (None, None)
                };
                if unload_commands
                    .try_send(Work::Unload {
                        reason: reason.to_owned(),
                        ack: ack_tx,
                    })
                    .is_err()
                {
                    unload_busy.store(false, Ordering::Release);
                    return false;
                }
                if let Some(rx) = ack_rx {
                    let _ = rx.recv();
                }
                true
            }),
        );

        let publisher = Publisher {
            sender,
            notify: Arc::new(notify),
            stop: stop.clone(),
            name: A::NAME,
        };
        let worker_stop = stop.clone();
        let working = busy.clone();
        let worker_runtime = runtime.clone();
        std::thread::spawn(move || {
            let mut adapter = None::<A>;
            while let Ok(work) = receiver.recv() {
                match work {
                    Work::Unload { reason, ack } => {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            if let Some(worker) = &mut adapter {
                                worker.unload();
                            }
                        }));
                        worker_runtime.mark_unloaded(slot_id);
                        working.store(false, Ordering::Release);
                        publisher.publish(A::Update::lifecycle(Lifecycle::Unloaded, reason, 0.0));
                        if let Some(ack) = ack {
                            let _ = ack.send(());
                        }
                    }
                    Work::Command { command, lease } => {
                        let context = Context {
                            lease: RefCell::new(lease),
                            runtime: worker_runtime.clone(),
                            slot_id,
                            updates: publisher.clone(),
                            stop: worker_stop.clone(),
                        };
                        let loading = A::load_path(&command).is_some();
                        let uses_model = A::uses_model(&command);
                        if !loading && worker_runtime.is_model_resident(slot_id) {
                            worker_runtime.set_model_active(slot_id, true);
                        }
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            if let Some(path) = A::load_path(&command) {
                                // Invalidate before checking the replacement directory.
                                if let Some(worker) = &mut adapter {
                                    worker.unload();
                                }
                                worker_runtime.mark_unloaded(slot_id);
                                context.loading(0.0, "正在检查模型文件…");
                                A::check_files(path).map_err(|e| (Lifecycle::Missing, e))?;
                                if context.stop.load(Ordering::Acquire) {
                                    return Err((Lifecycle::LoadCancelled, "已取消加载".into()));
                                }
                                if estimated_bytes > 0 {
                                    worker_runtime.evict_for_load(slot_id, estimated_bytes);
                                    if context.stop.load(Ordering::Acquire) {
                                        return Err((
                                            Lifecycle::LoadCancelled,
                                            "已取消加载".into(),
                                        ));
                                    }
                                }
                                context.loading(0.0, "正在初始化加速器…");
                                A::initialize();
                            } else if uses_model && is_transient && estimated_bytes > 0 {
                                worker_runtime.evict_for_load(slot_id, estimated_bytes);
                            }
                            let worker = adapter.get_or_insert_with(A::new);
                            let update = if let Some(path) = A::load_path(&command) {
                                worker.load(path, &context)
                            } else {
                                worker.run(command, &context)
                            }
                            .map_err(|error| {
                                let kind = if A::is_cancelled(&error) {
                                    if loading {
                                        Lifecycle::LoadCancelled
                                    } else {
                                        Lifecycle::Cancelled
                                    }
                                } else {
                                    Lifecycle::Error
                                };
                                (kind, error.to_string())
                            })?;
                            // Loaders that cannot stop partway must still honor a
                            // cancellation made during their work before sending ready.
                            if loading && context.stop.load(Ordering::Acquire) {
                                return Err((Lifecycle::LoadCancelled, "已取消加载".into()));
                            }
                            worker.after_command();
                            Ok(update)
                        }));
                        let terminal = match result {
                            Ok(Ok(update)) => {
                                if loading {
                                    worker_runtime.mark_loaded(slot_id, estimated_bytes);
                                } else {
                                    worker_runtime.set_model_active(slot_id, false);
                                }
                                update
                            }
                            Ok(Err((kind, message))) => {
                                if loading {
                                    if let Some(worker) = &mut adapter {
                                        worker.unload();
                                    }
                                    worker_runtime.mark_unloaded(slot_id);
                                } else {
                                    worker_runtime.set_model_active(slot_id, false);
                                }
                                A::Update::lifecycle(kind, message, 0.0)
                            }
                            Err(error) => {
                                // All adapters follow the same recovery policy: keep
                                // the command loop alive but discard potentially
                                // corrupted model state. The next load starts fresh.
                                if let Some(worker) = &mut adapter {
                                    worker.unload();
                                }
                                worker_runtime.mark_unloaded(slot_id);
                                let message = error
                                    .downcast_ref::<String>()
                                    .map(String::as_str)
                                    .or_else(|| error.downcast_ref::<&str>().copied())
                                    .unwrap_or("未知推理错误");
                                A::Update::lifecycle(
                                    Lifecycle::Fatal,
                                    format!("推理失败：{message} · 请重新载入模型"),
                                    0.0,
                                )
                            }
                        };
                        context.release_inference();
                        working.store(false, Ordering::Release);
                        context.updates.publish(terminal);
                    }
                }
            }
        });
        Self {
            runtime,
            slot_id,
            commands,
            updates,
            stop,
            busy,
        }
    }

    /// Admit one job, resetting cancellation exactly once at submission.
    /// Resetting in the worker would lose an immediate user cancellation.
    pub fn submit(&self, command: A::Command) -> Result<(), SubmitError> {
        self.busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| SubmitError::Busy)?;
        let lease = if A::uses_model(&command) {
            match self.runtime.acquire(A::NAME, self.stop.clone()) {
                Some(lease) => Some(lease),
                None => {
                    self.busy.store(false, Ordering::Release);
                    return Err(SubmitError::Busy);
                }
            }
        } else {
            self.stop.store(false, Ordering::Release);
            None
        };
        if self
            .commands
            .try_send(Work::Command { command, lease })
            .is_err()
        {
            self.busy.store(false, Ordering::Release);
            return Err(SubmitError::Unavailable);
        }
        Ok(())
    }

    pub fn cancel(&self) {
        self.stop.store(true, Ordering::Release);
    }

    /// Request an explicit unload on an idle engine, releasing resident weights
    /// and emitting `Lifecycle::Unloaded`. Returns `Busy` if a task is running.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn unload(&self) -> Result<(), SubmitError> {
        self.unload_with_reason(crate::desktop_runtime::MANUAL_UNLOAD_REASON)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn unload_with_reason(&self, reason: impl Into<String>) -> Result<(), SubmitError> {
        self.busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| SubmitError::Busy)?;
        if self
            .commands
            .try_send(Work::Unload {
                reason: reason.into(),
                ack: None,
            })
            .is_err()
        {
            self.busy.store(false, Ordering::Release);
            return Err(SubmitError::Unavailable);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{path::PathBuf, sync::atomic::AtomicUsize, time::Duration};

    enum Command {
        Load(PathBuf),
        Inspect,
        Drain {
            entered: SyncSender<Arc<AtomicBool>>,
            release: Receiver<()>,
        },
        Panic,
        Block {
            entered: SyncSender<Arc<AtomicBool>>,
            release: Receiver<()>,
        },
    }
    #[derive(Debug)]
    struct Update {
        kind: String,
        message: String,
        progress: f64,
    }
    impl Update {
        fn new(kind: &str) -> Self {
            Self {
                kind: kind.into(),
                message: String::new(),
                progress: 1.0,
            }
        }
    }
    impl Event for Update {
        fn lifecycle(kind: Lifecycle, message: String, progress: f64) -> Self {
            Self {
                kind: kind.as_str().into(),
                message,
                progress,
            }
        }
        fn trace(&self) -> String {
            self.kind.clone()
        }
    }
    struct Fake {
        loaded: bool,
    }
    impl Adapter for Fake {
        type Command = Command;
        type Update = Update;
        type Error = String;
        const NAME: &'static str = "headless";
        fn new() -> Self {
            Self { loaded: false }
        }
        fn unload(&mut self) {
            self.loaded = false;
        }
        fn load_path(command: &Command) -> Option<&Path> {
            if let Command::Load(path) = command {
                Some(path)
            } else {
                None
            }
        }
        fn check_files(path: &Path) -> Result<(), String> {
            if path == Path::new("missing") {
                Err("missing weights".into())
            } else {
                Ok(())
            }
        }
        fn initialize() {}
        fn load(&mut self, path: &Path, context: &Context<Update>) -> Result<Update, String> {
            if path == Path::new("broken") {
                return Err("invalid weights".into());
            }
            if path == Path::new("panic") {
                panic!("load panic");
            }
            context.loading(0.5, "half loaded");
            self.loaded = true;
            Ok(Update::new("ready"))
        }
        fn run(&mut self, command: Command, context: &Context<Update>) -> Result<Update, String> {
            match command {
                Command::Load(_) => unreachable!(),
                Command::Panic => panic!("inference panic"),
                Command::Block { entered, release } => {
                    entered.send(context.stop.clone()).unwrap();
                    release.recv().unwrap();
                    Ok(Update::new(if context.stop.load(Ordering::Acquire) {
                        "cancelled"
                    } else {
                        "done"
                    }))
                }
                Command::Drain { entered, release } => {
                    context.release_inference();
                    entered.send(context.stop.clone()).unwrap();
                    let _ = release.recv();
                    Ok(Update::new("played"))
                }
                Command::Inspect if self.loaded => Ok(Update::new("done")),
                Command::Inspect => Err("model not loaded".into()),
            }
        }
    }
    fn terminal(engine: &Engine<Fake>) -> Update {
        loop {
            let update = engine.updates.recv_timeout(Duration::from_secs(3)).unwrap();
            if update.kind != "loading" {
                return update;
            }
            assert!((0.0..=1.0).contains(&update.progress));
        }
    }
    fn load(engine: &Engine<Fake>, path: &str) -> Update {
        engine.submit(Command::Load(path.into())).unwrap();
        terminal(engine)
    }

    #[test]
    fn load_events_notifier_and_failed_reload_share_the_command_interface() {
        let signals = Arc::new(AtomicUsize::new(0));
        let count = signals.clone();
        let engine = Engine::<Fake>::spawn(move || {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(load(&engine, "valid").kind, "ready");
        engine.submit(Command::Inspect).unwrap();
        assert_eq!(terminal(&engine).kind, "done");
        assert_eq!(load(&engine, "missing").kind, "missing");
        engine.submit(Command::Inspect).unwrap();
        assert_eq!(terminal(&engine).message, "model not loaded");
        assert_eq!(load(&engine, "broken").kind, "error");
        assert_eq!(load(&engine, "valid").kind, "ready");
        assert!(signals.load(Ordering::Relaxed) >= 10);
    }

    #[test]
    fn panic_discards_state_and_a_new_load_recovers() {
        let engine = Engine::<Fake>::spawn(|| {});
        assert_eq!(load(&engine, "valid").kind, "ready");
        engine.submit(Command::Panic).unwrap();
        let fatal = terminal(&engine);
        assert_eq!(fatal.kind, "fatal");
        assert!(fatal.message.contains("inference panic"));
        engine.submit(Command::Inspect).unwrap();
        assert_eq!(terminal(&engine).message, "model not loaded");
        assert_eq!(load(&engine, "panic").kind, "fatal");
        assert_eq!(load(&engine, "valid").kind, "ready");
    }

    #[test]
    fn busy_rejection_preserves_cancellation_and_next_job_resets_it() {
        let engine = Engine::<Fake>::spawn(|| {});
        assert_eq!(load(&engine, "valid").kind, "ready");
        let (entered, started) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::sync_channel(1);
        engine
            .submit(Command::Block {
                entered,
                release: wait,
            })
            .unwrap();
        let stop = started.recv_timeout(Duration::from_secs(3)).unwrap();
        engine.cancel();
        assert_eq!(engine.submit(Command::Inspect), Err(SubmitError::Busy));
        assert!(stop.load(Ordering::Acquire));
        release.send(()).unwrap();
        assert_eq!(terminal(&engine).kind, "cancelled");
        engine.submit(Command::Inspect).unwrap();
        assert_eq!(terminal(&engine).kind, "done");
        assert!(!stop.load(Ordering::Acquire));
    }

    #[test]
    fn dropping_an_engine_cancels_an_inflight_job() {
        let engine = Engine::<Fake>::spawn(|| {});
        let (entered, started) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::sync_channel(1);
        engine
            .submit(Command::Block {
                entered,
                release: wait,
            })
            .unwrap();
        let stop = started.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(engine);
        assert!(stop.load(Ordering::Acquire));
        release.send(()).unwrap();
    }

    #[test]
    fn cancelling_during_load_cannot_publish_ready_or_keep_the_model() {
        let (entered, started) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::sync_channel(1);
        let wait = std::sync::Mutex::new(wait);
        let signals = AtomicUsize::new(0);
        let engine = Engine::<Fake>::spawn(move || {
            // Pause during the adapter's progress callback, after it has
            // started loading but before it returns its ready update.
            if signals.fetch_add(1, Ordering::Relaxed) == 2 {
                entered.send(()).unwrap();
                wait.lock().unwrap().recv().unwrap();
            }
        });
        engine.submit(Command::Load("valid".into())).unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        engine.cancel();
        release.send(()).unwrap();
        assert_eq!(terminal(&engine).kind, "load_cancelled");
        engine.submit(Command::Inspect).unwrap();
        assert_eq!(terminal(&engine).message, "model not loaded");
        assert_eq!(load(&engine, "valid").kind, "ready");
    }
    #[test]
    fn shared_runtime_rejects_cross_model_work_and_routes_stop_to_the_owner() {
        let runtime = Runtime::default();
        let first = Engine::<Fake>::spawn_shared(|| {}, runtime.clone());
        let second = Engine::<Fake>::spawn_shared(|| {}, runtime.clone());
        assert_eq!(load(&first, "valid").kind, "ready");
        assert_eq!(load(&second, "valid").kind, "ready");
        let (entered, started) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::sync_channel(1);
        first
            .submit(Command::Block {
                entered,
                release: wait,
            })
            .unwrap();
        let stop = started.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(second.submit(Command::Inspect), Err(SubmitError::Busy));
        runtime.stop();
        assert!(stop.load(Ordering::Acquire));
        assert_eq!(second.submit(Command::Inspect), Err(SubmitError::Busy));
        release.send(()).unwrap();
        assert_eq!(terminal(&first).kind, "cancelled");
        second.submit(Command::Inspect).unwrap();
        assert_eq!(terminal(&second).kind, "done");
    }
    #[test]
    fn playback_and_its_late_terminal_do_not_own_the_next_inference() {
        let runtime = Runtime::default();
        let speech = Engine::<Fake>::spawn_shared(|| {}, runtime.clone());
        let other = Engine::<Fake>::spawn_shared(|| {}, runtime.clone());
        let (entered, started) = mpsc::sync_channel(1);
        let (release_audio, wait) = mpsc::sync_channel(1);
        speech
            .submit(Command::Drain {
                entered,
                release: wait,
            })
            .unwrap();
        let playback_stop = started.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(!runtime.busy());
        let (entered, started) = mpsc::sync_channel(1);
        let (release_compute, wait) = mpsc::sync_channel(1);
        other
            .submit(Command::Block {
                entered,
                release: wait,
            })
            .unwrap();
        let compute_stop = started.recv_timeout(Duration::from_secs(3)).unwrap();
        release_audio.send(()).unwrap();
        assert_eq!(terminal(&speech).kind, "played");
        assert!(runtime.busy());
        runtime.stop();
        assert!(!playback_stop.load(Ordering::Acquire));
        assert!(compute_stop.load(Ordering::Acquire));
        release_compute.send(()).unwrap();
        assert_eq!(terminal(&other).kind, "cancelled");
        assert!(!runtime.busy());
    }

    struct SizedFake<const TAG: u8, const BYTES: u64> {
        loaded: bool,
    }
    impl<const TAG: u8, const BYTES: u64> Adapter for SizedFake<TAG, BYTES> {
        type Command = Command;
        type Update = Update;
        type Error = String;
        const NAME: &'static str = match TAG {
            0 => "fake-asr",
            1 => "fake-tts",
            2 => "fake-image",
            3 => "fake-translation",
            _ => "fake-omni",
        };
        fn estimated_bytes() -> Option<u64> {
            Some(BYTES)
        }
        fn new() -> Self {
            Self { loaded: false }
        }
        fn unload(&mut self) {
            self.loaded = false;
        }
        fn load_path(command: &Command) -> Option<&Path> {
            if let Command::Load(path) = command {
                Some(path)
            } else {
                None
            }
        }
        fn check_files(path: &Path) -> Result<(), String> {
            if path == Path::new("missing") {
                Err("missing weights".into())
            } else {
                Ok(())
            }
        }
        fn initialize() {}
        fn load(&mut self, path: &Path, context: &Context<Update>) -> Result<Update, String> {
            if path == Path::new("broken") {
                return Err("invalid weights".into());
            }
            context.loading(0.5, "loading");
            self.loaded = true;
            Ok(Update::new("ready"))
        }
        fn run(&mut self, command: Command, context: &Context<Update>) -> Result<Update, String> {
            match command {
                Command::Load(_) => unreachable!(),
                Command::Panic => panic!("inference panic"),
                Command::Block { entered, release } => {
                    entered.send(context.stop.clone()).unwrap();
                    release.recv().unwrap();
                    Ok(Update::new("done"))
                }
                Command::Drain { entered, release } => {
                    context.release_inference();
                    entered.send(context.stop.clone()).unwrap();
                    let _ = release.recv();
                    Ok(Update::new("played"))
                }
                Command::Inspect if self.loaded => Ok(Update::new("done")),
                Command::Inspect => Err("model not loaded".into()),
            }
        }
    }

    fn terminal_any<A: Adapter<Update = Update>>(engine: &Engine<A>) -> Update {
        loop {
            let update = engine.updates.recv_timeout(Duration::from_secs(3)).unwrap();
            if update.kind != "loading" {
                return update;
            }
        }
    }

    fn load_any<A: Adapter<Command = Command, Update = Update>>(
        engine: &Engine<A>,
        path: &str,
    ) -> Update {
        engine.submit(Command::Load(path.into())).unwrap();
        terminal_any(engine)
    }

    #[test]
    fn explicit_unload_drops_idle_model_and_rejects_busy_engine() {
        let engine = Engine::<Fake>::spawn(|| {});
        assert_eq!(load(&engine, "valid").kind, "ready");
        engine.unload().unwrap();
        assert_eq!(terminal(&engine).kind, "unloaded");
        engine.submit(Command::Inspect).unwrap();
        assert_eq!(terminal(&engine).message, "model not loaded");

        assert_eq!(load(&engine, "valid").kind, "ready");
        let (entered, started) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::sync_channel(1);
        engine
            .submit(Command::Block {
                entered,
                release: wait,
            })
            .unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(engine.unload(), Err(SubmitError::Busy));
        release.send(()).unwrap();
        assert_eq!(terminal(&engine).kind, "done");
    }

    #[test]
    fn residency_budget_evicts_lru_idle_engines_and_preserves_active_ones() {
        const GIB: u64 = 1024 * 1024 * 1024;
        type FakeAsr = SizedFake<0, 5_000_000_000>;
        type FakeTts = SizedFake<1, 7_200_000_000>;
        type FakeImage = SizedFake<2, 37_000_000_000>;

        // 16 GiB: single-model mutual exclusion; failed check_files must not evict resident ASR.
        {
            let runtime = Runtime::from_host_memory_bytes(16 * GIB);
            let asr = Engine::<FakeAsr>::spawn_shared(|| {}, runtime.clone());
            let tts = Engine::<FakeTts>::spawn_shared(|| {}, runtime.clone());
            assert_eq!(load_any(&asr, "valid").kind, "ready");
            assert_eq!(load_any(&tts, "missing").kind, "missing");
            // ASR stayed loaded because TTS failed pre-load file checks.
            asr.submit(Command::Inspect).unwrap();
            assert_eq!(terminal_any(&asr).kind, "done");

            // Loading valid TTS evicts idle ASR first and emits "unloaded".
            assert_eq!(load_any(&tts, "valid").kind, "ready");
            assert_eq!(terminal_any(&asr).kind, "unloaded");
            asr.submit(Command::Inspect).unwrap();
            assert_eq!(terminal_any(&asr).message, "model not loaded");
            tts.submit(Command::Inspect).unwrap();
            assert_eq!(terminal_any(&tts).kind, "done");
        }

        // 36 GiB: ASR + TTS stay resident together; 37 GB Image clears both; manual unload skips busy Drain.
        {
            let runtime = Runtime::from_host_memory_bytes(36 * GIB);
            let asr = Engine::<FakeAsr>::spawn_shared(|| {}, runtime.clone());
            let tts = Engine::<FakeTts>::spawn_shared(|| {}, runtime.clone());
            let image = Engine::<FakeImage>::spawn_shared(|| {}, runtime.clone());

            assert_eq!(load_any(&asr, "valid").kind, "ready");
            assert_eq!(load_any(&tts, "valid").kind, "ready");
            assert_eq!(runtime.residency_snapshot().models.len(), 2);

            // Start playback drain on TTS (releases inference lease, worker still busy).
            let (entered, started) = mpsc::sync_channel(1);
            let (release_drain, wait) = mpsc::sync_channel(1);
            tts.submit(Command::Drain {
                entered,
                release: wait,
            })
            .unwrap();
            started.recv_timeout(Duration::from_secs(3)).unwrap();
            assert!(!runtime.busy());

            // Manual unload must drop idle ASR while leaving busy draining TTS untouched.
            assert_eq!(runtime.unload_idle_sync(), 1);
            assert_eq!(terminal_any(&asr).kind, "unloaded");
            assert_eq!(runtime.residency_snapshot().models.len(), 1);
            release_drain.send(()).unwrap();
            assert_eq!(terminal_any(&tts).kind, "played");

            // Reload ASR, then load 37 GB Image -> evicts BOTH TTS and ASR.
            assert_eq!(load_any(&asr, "valid").kind, "ready");
            assert_eq!(runtime.residency_snapshot().models.len(), 2);
            assert_eq!(load_any(&image, "valid").kind, "ready");
            assert_eq!(terminal_any(&tts).kind, "unloaded");
            assert_eq!(terminal_any(&asr).kind, "unloaded");
            assert_eq!(runtime.residency_snapshot().models.len(), 1);
            assert_eq!(runtime.residency_snapshot().models[0].name, "fake-image");
        }

        // 64 GiB: ASR + TTS + Omni + Translation all stay resident; Image evicts all 4 in LRU order.
        {
            type FakeTranslation = SizedFake<3, 15_000_000_000>;
            type FakeOmni = SizedFake<4, 4_500_000_000>;
            let runtime = Runtime::from_host_memory_bytes(64 * GIB);
            let asr = Engine::<FakeAsr>::spawn_shared(|| {}, runtime.clone());
            let tts = Engine::<FakeTts>::spawn_shared(|| {}, runtime.clone());
            let omni = Engine::<FakeOmni>::spawn_shared(|| {}, runtime.clone());
            let trans = Engine::<FakeTranslation>::spawn_shared(|| {}, runtime.clone());
            let image = Engine::<FakeImage>::spawn_shared(|| {}, runtime.clone());

            assert_eq!(load_any(&asr, "valid").kind, "ready");
            assert_eq!(load_any(&tts, "valid").kind, "ready");
            assert_eq!(load_any(&omni, "valid").kind, "ready");
            assert_eq!(load_any(&trans, "valid").kind, "ready");
            assert_eq!(runtime.residency_snapshot().models.len(), 4);

            // Running Inspect on ASR updates recency without dropping anything.
            asr.submit(Command::Inspect).unwrap();
            assert_eq!(terminal_any(&asr).kind, "done");
            assert_eq!(runtime.residency_snapshot().models[0].name, "fake-asr");

            // Loading 37 GB Image clears all 4 idle engines and leaves only Image resident.
            assert_eq!(load_any(&image, "valid").kind, "ready");
            assert_eq!(terminal_any(&tts).kind, "unloaded");
            assert_eq!(terminal_any(&omni).kind, "unloaded");
            assert_eq!(terminal_any(&trans).kind, "unloaded");
            assert_eq!(terminal_any(&asr).kind, "unloaded");
            assert_eq!(runtime.residency_snapshot().models.len(), 1);
            assert_eq!(runtime.residency_snapshot().models[0].name, "fake-image");
        }
    }

    #[test]
    fn transient_local_rewriter_residency_evicts_tts_on_36gb_and_coexists_on_64gb() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const TTS_BYTES: u64 = 7_200_000_000;
        const REWRITER_BYTES: u64 = 17_000_000_000;

        enum RewriterCmd {
            TransientRewrite,
        }
        struct RewriterFake {
            loaded: bool,
        }
        impl Adapter for RewriterFake {
            type Command = RewriterCmd;
            type Update = Update;
            type Error = String;
            const NAME: &'static str = "qwen-image";
            fn new() -> Self {
                Self { loaded: false }
            }
            fn unload(&mut self) {
                self.loaded = false;
            }
            fn load_path(_command: &RewriterCmd) -> Option<&Path> {
                None
            }
            fn check_files(_path: &Path) -> Result<(), String> {
                Ok(())
            }
            fn initialize() {}
            fn load(&mut self, _path: &Path, _context: &Context<Update>) -> Result<Update, String> {
                self.loaded = true;
                Ok(Update::new("ready"))
            }
            fn run(
                &mut self,
                command: RewriterCmd,
                context: &Context<Update>,
            ) -> Result<Update, String> {
                match command {
                    RewriterCmd::TransientRewrite => {
                        if !self.loaded {
                            context.evict_for_bytes(REWRITER_BYTES);
                            self.loaded = true;
                            context.mark_resident_bytes(REWRITER_BYTES);
                        }
                        Ok(Update::new("rewritten"))
                    }
                }
            }
        }

        type FakeTts = SizedFake<1, TTS_BYTES>;

        // 36 GiB (~21.3 GB budget): 7.2 GB TTS + 17 GB text_encoder exceeds budget -> LRU eviction.
        {
            let runtime = Runtime::from_host_memory_bytes(36 * GIB);
            let tts = Engine::<FakeTts>::spawn_shared(|| {}, runtime.clone());
            let image = Engine::<RewriterFake>::spawn_shared(|| {}, runtime.clone());

            assert_eq!(load_any(&tts, "valid").kind, "ready");
            assert_eq!(runtime.residency_snapshot().models.len(), 1);

            image.submit(RewriterCmd::TransientRewrite).unwrap();
            assert_eq!(terminal_any(&image).kind, "rewritten");
            assert_eq!(terminal_any(&tts).kind, "unloaded");

            let snap = runtime.residency_snapshot();
            assert_eq!(snap.models.len(), 1);
            assert_eq!(snap.models[0].name, "qwen-image");
            assert_eq!(snap.resident_bytes, REWRITER_BYTES);

            // Reloading TTS then evicts the idle 17 GB text_encoder cleanly.
            assert_eq!(load_any(&tts, "valid").kind, "ready");
            assert_eq!(terminal_any(&image).kind, "unloaded");
            assert_eq!(runtime.residency_snapshot().models.len(), 1);
            assert_eq!(runtime.residency_snapshot().models[0].name, "fake-tts");
        }

        // 64 GiB (~37.8 GB budget): 7.2 GB TTS + 17 GB text_encoder = 24.2 GB -> both stay resident.
        {
            let runtime = Runtime::from_host_memory_bytes(64 * GIB);
            let tts = Engine::<FakeTts>::spawn_shared(|| {}, runtime.clone());
            let image = Engine::<RewriterFake>::spawn_shared(|| {}, runtime.clone());

            assert_eq!(load_any(&tts, "valid").kind, "ready");
            image.submit(RewriterCmd::TransientRewrite).unwrap();
            assert_eq!(terminal_any(&image).kind, "rewritten");

            let snap = runtime.residency_snapshot();
            assert_eq!(snap.models.len(), 2);
            assert_eq!(snap.resident_bytes, TTS_BYTES + REWRITER_BYTES);
        }
    }
}
