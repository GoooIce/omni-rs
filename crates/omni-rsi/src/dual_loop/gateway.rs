//! Pure-Rust `Rollout capture gateway` and POSIX `LocalReconciler` reusing `axum` + `tokio`
//! (ADR-0016).
//!
//! Deep module properties:
//! - `axum::Router` state holds ONLY lock-free `ProxyPauseState` (`AtomicUsize` packing
//!   `(Serving | Draining | Paused, inflight)` + RAII `InflightPermit`) and `mpsc::Sender<InferEnvelope>`,
//!   never `Arc<Mutex<OmniModel>>`.
//! - `RolloutGateway::serve_group` borrows `&mut dyn LoopModelPort` (`!Sync`) exclusively on the
//!   owner thread, pumps `mpsc` inference requests concurrently with episode workers, flips to
//!   `Draining` (`429 Too Many Requests` + `Retry-After` + `X-Agl-Paused: true`), waits until
//!   `inflight == 0` and all POSIX process groups (`child.rs`) are reaped, and only then releases
//!   `&mut model`.
//! - Collapses `RolloutStore` (monotonic `Queuing -> Running -> Succeeded | Failed`), `ids_startswith`
//!   multi-turn prefix continuity & mismatch diagnostics, Score-Centered group advantages
//!   `A_i = R_i - mean(R)`, and `TurnPolicy` / `CollapsedZeroShot` code & control-flow projections
//!   behind one deep interface testable socket-free via `tower::ServiceExt::oneshot`.

use crate::{
    child,
    dual_loop::{
        admission::{PreTokenizedTrace, QuarantinedRolloutRecord, TraceProjectionMode},
        planner::{LoopModality, now_unix_secs},
    },
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path as AxumPath, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use omni_lfm3::{RolloutSampling, SampledRollout, generate::EndReason, model::OmniModel};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    net::SocketAddr,
    path::PathBuf,
    pin::Pin,
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Notify, mpsc, oneshot};

const STATE_MASK: usize = 0b11;
const STATE_SERVING: usize = 0;
const STATE_DRAINING: usize = 1;
const STATE_PAUSED: usize = 2;
const INFLIGHT_UNIT: usize = 1 << 2;

/// Lock-free inflight barrier packing `(Serving | Draining | Paused)` and `inflight` count in one
/// `AtomicUsize`, with an RAII `InflightPermit` that decrements on drop even on cancellation/panic.
pub struct ProxyPauseState {
    packed: AtomicUsize,
    retry_after_secs: AtomicUsize,
    reason: Mutex<Option<String>>,
    drained_notify: Notify,
}

pub struct PauseRejection {
    pub retry_after_secs: usize,
    pub reason: Option<String>,
}

pub struct InflightPermit<'a> {
    state: &'a ProxyPauseState,
}

impl Drop for InflightPermit<'_> {
    fn drop(&mut self) {
        let prev = self.state.packed.fetch_sub(INFLIGHT_UNIT, Ordering::AcqRel);
        let remaining = (prev - INFLIGHT_UNIT) >> 2;
        if remaining == 0 {
            self.state.drained_notify.notify_waiters();
        }
    }
}

impl Default for ProxyPauseState {
    fn default() -> Self {
        Self::new(5)
    }
}

impl ProxyPauseState {
    pub fn new(retry_after_secs: usize) -> Self {
        Self {
            packed: AtomicUsize::new(STATE_SERVING),
            retry_after_secs: AtomicUsize::new(retry_after_secs.max(1)),
            reason: Mutex::new(None),
            drained_notify: Notify::new(),
        }
    }

    pub fn inflight(&self) -> usize {
        self.packed.load(Ordering::Acquire) >> 2
    }

    pub fn is_serving(&self) -> bool {
        (self.packed.load(Ordering::Acquire) & STATE_MASK) == STATE_SERVING
    }

    pub fn try_acquire(&self) -> Result<InflightPermit<'_>, PauseRejection> {
        let mut cur = self.packed.load(Ordering::Acquire);
        loop {
            if (cur & STATE_MASK) != STATE_SERVING {
                return Err(PauseRejection {
                    retry_after_secs: self.retry_after_secs.load(Ordering::Relaxed),
                    reason: self.reason.lock().unwrap().clone(),
                });
            }
            let next = cur
                .checked_add(INFLIGHT_UNIT)
                .expect("inflight request counter overflow");
            match self
                .packed
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(InflightPermit { state: self }),
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn set_mode(&self, mode: usize, retry_after_secs: Option<usize>, reason: Option<String>) {
        if let Some(r) = retry_after_secs {
            self.retry_after_secs.store(r.max(1), Ordering::Relaxed);
        }
        *self.reason.lock().unwrap() = reason;
        let mut cur = self.packed.load(Ordering::Acquire);
        loop {
            let next = (cur & !STATE_MASK) | (mode & STATE_MASK);
            match self
                .packed
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        if self.inflight() == 0 {
            self.drained_notify.notify_waiters();
        }
    }

    pub fn begin_draining(&self, reason: impl Into<String>) {
        self.set_mode(STATE_DRAINING, None, Some(reason.into()));
    }

    pub fn resume(&self) {
        self.set_mode(STATE_SERVING, None, None);
    }

    pub async fn wait_until_drained(&self) {
        loop {
            let notified = self.drained_notify.notified();
            if self.inflight() == 0 {
                return;
            }
            notified.await;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GatewayMode {
    Train,
    Val,
}

/// Monotonic irreversible rollout lifecycle matching `agentlightning/schemas.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum RolloutState {
    Queuing,
    Running,
    Succeeded,
    Failed,
}

impl RolloutState {
    pub fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (
                Self::Queuing,
                Self::Running | Self::Succeeded | Self::Failed
            ) | (Self::Running, Self::Succeeded | Self::Failed)
        ) || self == next
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceMergeMismatchKind {
    TemplateMismatch,
    RetokenMismatch,
    OthersMismatch,
}

/// One intercepted LLM turn inside a rollout attempt.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CapturedTriplet {
    pub turn_index: usize,
    pub messages: Vec<Value>,
    pub assistant_text: String,
    pub prompt_token_ids: Vec<u32>,
    pub response_token_ids: Vec<u32>,
    pub sampled_log_probs: Vec<f32>,
    pub top_k_support: Vec<Vec<omni_lfm3::TokenLogprob>>,
    pub latency_ms: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RolloutRecord {
    pub rollout_id: String,
    pub task_id: String,
    pub cluster_id: String,
    pub family_id: String,
    pub modality: LoopModality,
    pub harness_id: String,
    pub mode: GatewayMode,
    pub state: RolloutState,
    pub input: Value,
    /// Optional privileged teacher prefix tokens paired with this task for `TurnPolicy` / `CollapsedZeroShot`.
    #[serde(default)]
    pub teacher_prefix_token_ids: Vec<u32>,
    pub final_reward: Option<f64>,
    pub verifier_passed: bool,
    pub counterfactual_passed: bool,
    pub error: Option<String>,
    pub triplets: Vec<CapturedTriplet>,
}

#[derive(Clone, Debug)]
pub struct GatewayChatRequest {
    pub rollout_id: String,
    pub attempt_id: String,
    pub call_seq: usize,
    pub mode: GatewayMode,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub sampling: RolloutSampling,
}

#[derive(Clone, Debug)]
pub struct GatewayChatOutput {
    pub assistant_text: String,
    pub finish_reason: &'static str,
    pub sampled: SampledRollout,
}

/// Single-threaded GPU / model port (`!Sync`, non-`'static` safe!).
/// Production adapter wraps `&mut OmniModel`; `check quick` tests use `FakeLoopModel`.
pub trait LoopModelPort {
    fn model_name(&self) -> &str;
    fn infer_chat(
        &mut self,
        req: &GatewayChatRequest,
        stop: &AtomicBool,
    ) -> Result<GatewayChatOutput, String>;
}

pub struct OmniLoopModelAdapter<'a> {
    pub model: &'a mut OmniModel,
    pub name: String,
}

impl<'a> OmniLoopModelAdapter<'a> {
    pub fn new(model: &'a mut OmniModel, name: impl Into<String>) -> Self {
        Self {
            model,
            name: name.into(),
        }
    }
}

impl LoopModelPort for OmniLoopModelAdapter<'_> {
    fn model_name(&self) -> &str {
        &self.name
    }

    fn infer_chat(
        &mut self,
        req: &GatewayChatRequest,
        stop: &AtomicBool,
    ) -> Result<GatewayChatOutput, String> {
        let sampled = self
            .model
            .sample_rollout(
                &req.messages,
                req.tools.as_deref(),
                &[],
                &req.sampling,
                stop,
            )
            .map_err(|e| format!("OmniModel sample_rollout: {e}"))?;
        let assistant_text = self
            .model
            .tokenizer
            .decode(&sampled.output_token_ids, true)
            .map_err(|e| format!("decode rollout output: {e}"))?;
        let finish_reason = match sampled.reason {
            EndReason::Stop(_) => "stop",
            EndReason::Limit => "length",
            EndReason::Cancelled => "cancelled",
        };
        Ok(GatewayChatOutput {
            assistant_text,
            finish_reason,
            sampled,
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GatewayConfig {
    pub model_name: String,
    pub train_sampling: RolloutSampling,
    pub val_sampling: RolloutSampling,
    pub retry_after_secs: usize,
    pub allow_zero_shot_collapse: bool,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            model_name: "looplfm3-2b".into(),
            train_sampling: RolloutSampling {
                max_tokens: 256,
                temperature: 0.7,
                top_p: 0.95,
                top_k: 0,
                support_top_k: 32,
                seed: 42,
            },
            val_sampling: RolloutSampling {
                max_tokens: 256,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                support_top_k: 0,
                seed: 0,
            },
            retry_after_secs: 5,
            allow_zero_shot_collapse: true,
        }
    }
}

struct InferEnvelope {
    req: GatewayChatRequest,
    reply: oneshot::Sender<Result<GatewayChatOutput, String>>,
}

#[derive(Default)]
struct RolloutStore {
    rollouts: BTreeMap<String, RolloutRecord>,
    events: Vec<Value>,
}

struct GatewayShared {
    cfg: GatewayConfig,
    pause: ProxyPauseState,
    store: Mutex<RolloutStore>,
    infer_tx: mpsc::Sender<InferEnvelope>,
}

#[derive(Clone, Debug)]
pub struct RolloutTaskSpec {
    pub rollout_id: String,
    pub task_id: String,
    pub cluster_id: String,
    pub family_id: String,
    pub modality: LoopModality,
    pub harness_id: String,
    pub mode: GatewayMode,
    pub input: Value,
    pub teacher_prefix_token_ids: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct AggregatedRolloutBatch {
    pub round: usize,
    pub rollouts: Vec<RolloutRecord>,
    pub projected_traces: Vec<PreTokenizedTrace>,
    pub quarantined: Vec<QuarantinedRolloutRecord>,
    pub prefix_merges_clean: usize,
    pub mismatches: BTreeMap<String, usize>,
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// In-process handle allowing `EpisodeRunner` implementations to read captured triplets and record
/// immutable verifier verdicts onto `RolloutStore` without round-tripping through HTTP serialization.
#[derive(Clone)]
pub struct GatewayControl {
    shared: Arc<GatewayShared>,
}

impl GatewayControl {
    pub fn captured_triplets(&self, rollout_id: &str) -> Vec<CapturedTriplet> {
        self.shared
            .store
            .lock()
            .unwrap()
            .rollouts
            .get(rollout_id)
            .map(|r| r.triplets.clone())
            .unwrap_or_default()
    }

    pub fn finalize_rollout(
        &self,
        rollout_id: &str,
        state: RolloutState,
        final_reward: f64,
        verifier_passed: bool,
        counterfactual_passed: bool,
        error: Option<String>,
    ) -> Result<(), String> {
        let mut store = self.shared.store.lock().unwrap();
        let rec = store
            .rollouts
            .get_mut(rollout_id)
            .ok_or_else(|| format!("rollout `{rollout_id}` not found"))?;
        if !rec.state.can_transition_to(state) {
            return Err(format!(
                "illegal rollout state transition {:?} -> {:?}",
                rec.state, state
            ));
        }
        rec.state = state;
        rec.final_reward = Some(final_reward);
        rec.verifier_passed = verifier_passed;
        rec.counterfactual_passed = counterfactual_passed;
        rec.error = error;
        Ok(())
    }
}

/// Episode execution port (2 real adapters: `LocalReconciler` spawning POSIX process groups
/// against `127.0.0.1:0`, and `OneshotRunner` exercising `axum::Router` directly in memory).
pub trait EpisodeRunner: Send + Sync {
    fn run_episodes<'a>(
        &'a self,
        router: Router,
        control: GatewayControl,
        bound_base_url: Option<String>,
        tasks: &'a [RolloutTaskSpec],
        stop: &'a AtomicBool,
    ) -> BoxFuture<'a, Result<(), String>>;
}

/// Aggregated gateway handle exposing `router()` for `tower::ServiceExt::oneshot` tests and
/// `serve_group(...)` for borrow-checked model pumping + drain + Score-Centering projection.
pub struct RolloutGateway {
    shared: Arc<GatewayShared>,
    infer_rx: mpsc::Receiver<InferEnvelope>,
}

impl RolloutGateway {
    pub fn new(cfg: GatewayConfig) -> Self {
        let (infer_tx, infer_rx) = mpsc::channel(128);
        let pause = ProxyPauseState::new(cfg.retry_after_secs);
        let shared = Arc::new(GatewayShared {
            cfg,
            pause,
            store: Mutex::new(RolloutStore::default()),
            infer_tx,
        });
        Self { shared, infer_rx }
    }

    pub fn pause_state(&self) -> &ProxyPauseState {
        &self.shared.pause
    }

    pub fn router(&self) -> Router {
        Router::new()
            .route("/health", get(handle_health))
            .route("/proxy/pause", post(handle_pause))
            .route("/proxy/resume", post(handle_resume))
            .route(
                "/rollouts",
                post(handle_create_rollout).get(handle_list_rollouts),
            )
            .route(
                "/rollouts/{id}",
                get(handle_get_rollout).patch(handle_patch_rollout),
            )
            .route("/events", get(handle_list_events))
            .route("/v1/chat/completions", post(handle_chat_default))
            .route(
                "/rollouts/{rid}/attempts/{aid}/v1/chat/completions",
                post(handle_chat_scoped),
            )
            .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
            .with_state(self.shared.clone())
    }

    pub fn enqueue_tasks(&self, tasks: &[RolloutTaskSpec]) {
        let mut store = self.shared.store.lock().unwrap();
        for t in tasks {
            store.rollouts.insert(
                t.rollout_id.clone(),
                RolloutRecord {
                    rollout_id: t.rollout_id.clone(),
                    task_id: t.task_id.clone(),
                    cluster_id: t.cluster_id.clone(),
                    family_id: t.family_id.clone(),
                    modality: t.modality,
                    harness_id: t.harness_id.clone(),
                    mode: t.mode,
                    state: RolloutState::Queuing,
                    input: t.input.clone(),
                    teacher_prefix_token_ids: t.teacher_prefix_token_ids.clone(),
                    final_reward: None,
                    verifier_passed: false,
                    counterfactual_passed: false,
                    error: None,
                    triplets: Vec::new(),
                },
            );
        }
    }

    /// Borrow `model` (`!Sync`) exclusively on the caller thread, optionally bind an ephemeral
    /// `127.0.0.1:0` loopback socket when `bind_tcp` is true, run all episodes, enforce the
    /// `ProxyPauseState` zero-inflight drain barrier, and project trajectories into Score-Centered
    /// `TurnPolicy` / `CollapsedZeroShot` traces and `QuarantinedRolloutRecord`s.
    pub async fn serve_group(
        &mut self,
        round: usize,
        model: &mut dyn LoopModelPort,
        runner: &dyn EpisodeRunner,
        tasks: &[RolloutTaskSpec],
        bind_tcp: bool,
        stop: &AtomicBool,
    ) -> Result<AggregatedRolloutBatch, String> {
        self.enqueue_tasks(tasks);
        self.shared.pause.resume();
        let app = self.router();

        let (base_url, server_shutdown_tx, server_handle) = if bind_tcp {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .map_err(|e| format!("bind loopback capture gateway: {e}"))?;
            let addr: SocketAddr = listener
                .local_addr()
                .map_err(|e| format!("gateway local_addr: {e}"))?;
            let (tx, rx) = oneshot::channel::<()>();
            let srv_app = app.clone();
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, srv_app)
                    .with_graceful_shutdown(async {
                        let _ = rx.await;
                    })
                    .await;
            });
            (Some(format!("http://{addr}")), Some(tx), Some(handle))
        } else {
            (None, None, None)
        };

        let ctrl = GatewayControl {
            shared: self.shared.clone(),
        };
        let mut episode_fut = runner.run_episodes(app, ctrl, base_url, tasks, stop);
        let mut runner_res: Option<Result<(), String>> = None;

        // 1. Pump `&mut model` on this owner stack frame while `episode_fut` runs concurrently.
        while runner_res.is_none() {
            tokio::select! {
                biased;
                maybe_job = self.infer_rx.recv() => {
                    if let Some(env) = maybe_job {
                        let out = model.infer_chat(&env.req, stop);
                        let _ = env.reply.send(out);
                    }
                }
                res = &mut episode_fut => {
                    runner_res = Some(res);
                }
            }
        }

        // 2. Flip barrier to Draining (new HTTP requests immediately get 429 X-Agl-Paused)
        //    and finish any already-admitted inflight requests before releasing `&mut model`!
        self.shared
            .pause
            .begin_draining("episode_group_finished_draining_before_model_switch");
        while self.shared.pause.inflight() > 0 {
            tokio::select! {
                maybe_job = self.infer_rx.recv() => {
                    if let Some(env) = maybe_job {
                        let out = model.infer_chat(&env.req, stop);
                        let _ = env.reply.send(out);
                    } else {
                        break;
                    }
                }
                () = self.shared.pause.wait_until_drained() => {
                    break;
                }
            }
        }
        while let Ok(env) = self.infer_rx.try_recv() {
            let out = model.infer_chat(&env.req, stop);
            let _ = env.reply.send(out);
        }
        self.shared
            .pause
            .set_mode(STATE_PAUSED, None, Some("drained".into()));

        if let Some(tx) = server_shutdown_tx {
            let _ = tx.send(());
        }
        if let Some(h) = server_handle {
            let _ = h.await;
        }

        runner_res.expect("runner finished")?;
        Ok(self.aggregate_batch(round))
    }

    fn aggregate_batch(&self, round: usize) -> AggregatedRolloutBatch {
        let store = self.shared.store.lock().unwrap();
        let rollouts: Vec<RolloutRecord> = store.rollouts.values().cloned().collect();

        // 1. Group rollouts by `task_id` to compute Score/Reward Centering: `A_i = R_i - mean(R_group)`.
        let mut by_task: BTreeMap<&str, Vec<&RolloutRecord>> = BTreeMap::new();
        for r in &rollouts {
            by_task.entry(r.task_id.as_str()).or_default().push(r);
        }

        let mut advantages: BTreeMap<String, f64> = BTreeMap::new();
        for group in by_task.values() {
            let g = group.len().max(1) as f64;
            let mean_r: f64 = group
                .iter()
                .map(|r| r.final_reward.unwrap_or(0.0))
                .sum::<f64>()
                / g;
            for r in group {
                let rew = r.final_reward.unwrap_or(0.0);
                let adv = if group.len() > 1 { rew - mean_r } else { rew };
                advantages.insert(r.rollout_id.clone(), adv);
            }
        }

        let mut prefix_merges_clean = 0usize;
        let mut mismatches: BTreeMap<String, usize> = BTreeMap::new();
        let mut projected_traces = Vec::new();
        let mut quarantined = Vec::new();

        for r in &rollouts {
            // Check multi-turn prefix continuity (`ids_startswith`).
            for w in r.triplets.windows(2) {
                let prev = &w[0];
                let curr = &w[1];
                let mut prev_full = prev.prompt_token_ids.clone();
                prev_full.extend_from_slice(&prev.response_token_ids);
                if ids_startswith(&curr.prompt_token_ids, &prev_full) {
                    prefix_merges_clean += 1;
                } else {
                    let kind = classify_prefix_mismatch(prev, curr);
                    let key = match kind {
                        TraceMergeMismatchKind::TemplateMismatch => "template_mismatch",
                        TraceMergeMismatchKind::RetokenMismatch => "retoken_mismatch",
                        TraceMergeMismatchKind::OthersMismatch => "others_mismatch",
                    };
                    *mismatches.entry(key.to_string()).or_insert(0) += 1;
                }
            }

            let adv = advantages.get(&r.rollout_id).copied().unwrap_or(0.0);
            if r.mode != GatewayMode::Train || r.triplets.is_empty() {
                continue;
            }

            if r.verifier_passed && r.counterfactual_passed && adv > 0.0 {
                let prefix = if r.teacher_prefix_token_ids.is_empty() {
                    vec![1u32]
                } else {
                    r.teacher_prefix_token_ids.clone()
                };

                // Mode A (`TurnPolicy`): project every code/tool/control-flow turn k with shared suffix `a_k`.
                for trip in &r.triplets {
                    if trip.response_token_ids.is_empty() || trip.prompt_token_ids.is_empty() {
                        continue;
                    }
                    let mut teacher_hist = prefix.clone();
                    teacher_hist.extend_from_slice(&trip.prompt_token_ids);
                    if let Ok(mut tr) = PreTokenizedTrace::project_turn_policy(
                        format!("{}_turn{}", r.rollout_id, trip.turn_index),
                        r.task_id.clone(),
                        r.cluster_id.clone(),
                        r.family_id.clone(),
                        r.modality,
                        r.harness_id.clone(),
                        trip.turn_index,
                        trip.prompt_token_ids.clone(),
                        teacher_hist,
                        trip.response_token_ids.clone(),
                        trip.sampled_log_probs.clone(),
                        trip.top_k_support.clone(),
                        adv,
                    ) {
                        if r.triplets.len() == 1 {
                            tr.projection = TraceProjectionMode::DirectSingleTurn;
                        }
                        tr.teacher_score = r.final_reward.unwrap_or(1.0);
                        projected_traces.push(tr);
                    }
                }

                // Mode B (`CollapsedZeroShot`): collapse >= 2-turn repair trajectory into `(p_1, a_K*)`.
                if self.shared.cfg.allow_zero_shot_collapse && r.triplets.len() >= 2 {
                    let first = &r.triplets[0];
                    let last = r.triplets.last().unwrap();
                    let teacher_init = if first.prompt_token_ids.first().is_some()
                        && prefix.first() == first.prompt_token_ids.first()
                        && prefix.len() > 4
                    {
                        // `prefix` is already a full ChatML-rendered Teacher prompt starting with BOS.
                        prefix
                    } else {
                        let mut merged = prefix;
                        merged.extend_from_slice(&first.prompt_token_ids);
                        merged
                    };
                    if let Ok(mut collapsed) = PreTokenizedTrace::project_collapsed_zero_shot(
                        format!("{}_collapsed", r.rollout_id),
                        r.task_id.clone(),
                        r.cluster_id.clone(),
                        r.family_id.clone(),
                        r.modality,
                        r.harness_id.clone(),
                        r.triplets.len(),
                        first.prompt_token_ids.clone(),
                        teacher_init,
                        last.response_token_ids.clone(),
                        adv,
                    ) {
                        collapsed.teacher_score = r.final_reward.unwrap_or(1.0);
                        projected_traces.push(collapsed);
                    }
                }
            } else if !r.verifier_passed {
                let last = r.triplets.last().unwrap();
                quarantined.push(QuarantinedRolloutRecord {
                    round,
                    rollout_id: r.rollout_id.clone(),
                    item_id: r.task_id.clone(),
                    family_id: r.family_id.clone(),
                    prompt_token_ids: last.prompt_token_ids.clone(),
                    response_token_ids: last.response_token_ids.clone(),
                    sampled_log_probs: last.sampled_log_probs.clone(),
                    top_k_support: last.top_k_support.clone(),
                    reward: r.final_reward.unwrap_or(0.0),
                    group_advantage: adv,
                    verifier_passed: false,
                    quarantine_reason: r
                        .error
                        .clone()
                        .unwrap_or_else(|| "rollout_failed_verifier".into()),
                });
            }
        }

        AggregatedRolloutBatch {
            round,
            rollouts,
            projected_traces,
            quarantined,
            prefix_merges_clean,
            mismatches,
        }
    }
}

pub fn ids_startswith(full_ids: &[u32], prefix_ids: &[u32]) -> bool {
    full_ids.len() >= prefix_ids.len() && &full_ids[..prefix_ids.len()] == prefix_ids
}

fn classify_prefix_mismatch(
    prev: &CapturedTriplet,
    curr: &CapturedTriplet,
) -> TraceMergeMismatchKind {
    if curr.messages.len() < prev.messages.len() {
        return TraceMergeMismatchKind::OthersMismatch;
    }
    let prev_prefix_matches_json = prev
        .messages
        .iter()
        .zip(curr.messages.iter())
        .all(|(a, b)| a == b);
    if prev_prefix_matches_json {
        if curr
            .messages
            .get(prev.messages.len())
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .is_some_and(|s| s == prev.assistant_text)
        {
            TraceMergeMismatchKind::RetokenMismatch
        } else {
            TraceMergeMismatchKind::TemplateMismatch
        }
    } else {
        TraceMergeMismatchKind::OthersMismatch
    }
}

fn deterministic_rollout_seed(
    base_seed: u64,
    rollout_id: &str,
    attempt_id: &str,
    seq: usize,
) -> u64 {
    let mut h = Sha256::new();
    h.update(base_seed.to_le_bytes());
    h.update(rollout_id.as_bytes());
    h.update(b":");
    h.update(attempt_id.as_bytes());
    h.update(b":");
    h.update((seq as u64).to_le_bytes());
    let digest = h.finalize();
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// Axum HTTP handlers (purely over `Arc<GatewayShared>`, zero `&mut OmniModel`)
// ---------------------------------------------------------------------------

async fn handle_health(State(shared): State<Arc<GatewayShared>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "serving": shared.pause.is_serving(),
        "inflight": shared.pause.inflight(),
        "model": shared.cfg.model_name,
    }))
}

#[derive(Default, Deserialize)]
struct PausePayload {
    retry_after_seconds: Option<usize>,
    reason: Option<String>,
}

async fn handle_pause(
    State(shared): State<Arc<GatewayShared>>,
    body: Option<Json<PausePayload>>,
) -> Json<Value> {
    let p = body.map(|b| b.0).unwrap_or_default();
    shared
        .pause
        .set_mode(STATE_PAUSED, p.retry_after_seconds, p.reason);
    Json(json!({"paused": true, "inflight": shared.pause.inflight()}))
}

async fn handle_resume(State(shared): State<Arc<GatewayShared>>) -> Json<Value> {
    shared.pause.resume();
    Json(json!({"paused": false, "inflight": shared.pause.inflight()}))
}

#[derive(Deserialize)]
struct CreateRolloutBody {
    rollout_id: String,
    task_id: String,
    #[serde(default)]
    cluster_id: String,
    family_id: String,
    #[serde(default = "default_modality")]
    modality: LoopModality,
    #[serde(default)]
    harness_id: String,
    #[serde(default = "default_train_mode")]
    mode: GatewayMode,
    #[serde(default)]
    input: Value,
    #[serde(default)]
    teacher_prefix_token_ids: Vec<u32>,
}

fn default_modality() -> LoopModality {
    LoopModality::VisualScript
}

fn default_train_mode() -> GatewayMode {
    GatewayMode::Train
}

async fn handle_create_rollout(
    State(shared): State<Arc<GatewayShared>>,
    Json(body): Json<CreateRolloutBody>,
) -> Response {
    let mut store = shared.store.lock().unwrap();
    let rec = RolloutRecord {
        rollout_id: body.rollout_id.clone(),
        task_id: body.task_id.clone(),
        cluster_id: if body.cluster_id.is_empty() {
            body.task_id
        } else {
            body.cluster_id
        },
        family_id: body.family_id,
        modality: body.modality,
        harness_id: body.harness_id,
        mode: body.mode,
        state: RolloutState::Queuing,
        input: body.input,
        teacher_prefix_token_ids: body.teacher_prefix_token_ids,
        final_reward: None,
        verifier_passed: false,
        counterfactual_passed: false,
        error: None,
        triplets: Vec::new(),
    };
    store.rollouts.insert(body.rollout_id, rec.clone());
    (StatusCode::CREATED, Json(json!(rec))).into_response()
}

#[derive(Default, Deserialize)]
struct ListRolloutsQuery {
    state: Option<RolloutState>,
}

async fn handle_list_rollouts(
    State(shared): State<Arc<GatewayShared>>,
    Query(q): Query<ListRolloutsQuery>,
) -> Json<Value> {
    let store = shared.store.lock().unwrap();
    let list: Vec<&RolloutRecord> = store
        .rollouts
        .values()
        .filter(|r| q.state.is_none_or(|s| r.state == s))
        .collect();
    Json(json!({ "rollouts": list }))
}

async fn handle_get_rollout(
    State(shared): State<Arc<GatewayShared>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let store = shared.store.lock().unwrap();
    match store.rollouts.get(&id) {
        Some(r) => (StatusCode::OK, Json(json!(r))).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("rollout `{id}` not found")})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct PatchRolloutBody {
    state: Option<RolloutState>,
    final_reward: Option<f64>,
    verifier_passed: Option<bool>,
    counterfactual_passed: Option<bool>,
    error: Option<String>,
}

async fn handle_patch_rollout(
    State(shared): State<Arc<GatewayShared>>,
    AxumPath(id): AxumPath<String>,
    Json(patch_body): Json<PatchRolloutBody>,
) -> Response {
    let mut store = shared.store.lock().unwrap();
    let Some(rec) = store.rollouts.get_mut(&id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("rollout `{id}` not found")})),
        )
            .into_response();
    };
    if let Some(next_state) = patch_body.state {
        if !rec.state.can_transition_to(next_state) {
            return (
                StatusCode::CONFLICT,
                Json(json!({
                    "error": format!("illegal monotonic state transition {:?} -> {:?}", rec.state, next_state)
                })),
            )
                .into_response();
        }
        rec.state = next_state;
    }
    if let Some(rew) = patch_body.final_reward {
        rec.final_reward = Some(rew);
    }
    if let Some(vp) = patch_body.verifier_passed {
        rec.verifier_passed = vp;
    }
    if let Some(cf) = patch_body.counterfactual_passed {
        rec.counterfactual_passed = cf;
    }
    if let Some(err) = patch_body.error {
        rec.error = Some(err);
    }
    (StatusCode::OK, Json(json!(rec.clone()))).into_response()
}

async fn handle_list_events(State(shared): State<Arc<GatewayShared>>) -> Json<Value> {
    let store = shared.store.lock().unwrap();
    Json(json!({ "events": store.events }))
}

async fn handle_chat_default(
    State(shared): State<Arc<GatewayShared>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let rid = headers
        .get("x-agl-rollout-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("default")
        .to_string();
    let aid = headers
        .get("x-agl-attempt-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("attempt-0")
        .to_string();
    forward_chat(shared, rid, aid, body).await
}

async fn handle_chat_scoped(
    State(shared): State<Arc<GatewayShared>>,
    AxumPath((rid, aid)): AxumPath<(String, String)>,
    Json(body): Json<Value>,
) -> Response {
    forward_chat(shared, rid, aid, body).await
}

async fn forward_chat(
    shared: Arc<GatewayShared>,
    rollout_id: String,
    attempt_id: String,
    body: Value,
) -> Response {
    let _permit = match shared.pause.try_acquire() {
        Ok(p) => p,
        Err(rej) => {
            let mut resp = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": "gateway paused",
                    "reason": rej.reason,
                })),
            )
                .into_response();
            let h = resp.headers_mut();
            if let Ok(v) = HeaderValue::from_str(&rej.retry_after_secs.to_string()) {
                h.insert("Retry-After", v);
            }
            h.insert("X-Agl-Paused", HeaderValue::from_static("true"));
            return resp;
        }
    };

    if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "streaming responses are not supported in rollout capture gateway"})),
        )
            .into_response();
    }
    let Some(messages) = body.get("messages").and_then(Value::as_array).cloned() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "chat completion request missing messages array"})),
        )
            .into_response();
    };
    let tools = body.get("tools").and_then(Value::as_array).cloned();

    let (mode, call_seq) = {
        let mut store = shared.store.lock().unwrap();
        let entry = store
            .rollouts
            .entry(rollout_id.clone())
            .or_insert_with(|| RolloutRecord {
                rollout_id: rollout_id.clone(),
                task_id: rollout_id.clone(),
                cluster_id: rollout_id.clone(),
                family_id: "adhoc".into(),
                modality: LoopModality::VisualScript,
                harness_id: "adhoc".into(),
                mode: GatewayMode::Train,
                state: RolloutState::Running,
                input: json!({}),
                teacher_prefix_token_ids: Vec::new(),
                final_reward: None,
                verifier_passed: false,
                counterfactual_passed: false,
                error: None,
                triplets: Vec::new(),
            });
        if entry.state == RolloutState::Queuing {
            entry.state = RolloutState::Running;
        }
        (entry.mode, entry.triplets.len())
    };

    let mut sampling = match mode {
        GatewayMode::Train => shared.cfg.train_sampling.clone(),
        GatewayMode::Val => shared.cfg.val_sampling.clone(),
    };
    if let Some(max_tok) = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_u64)
    {
        sampling.max_tokens = (max_tok as usize).clamp(1, 4096);
    }
    sampling.seed = deterministic_rollout_seed(sampling.seed, &rollout_id, &attempt_id, call_seq);

    let req = GatewayChatRequest {
        rollout_id: rollout_id.clone(),
        attempt_id: attempt_id.clone(),
        call_seq,
        mode,
        messages: messages.clone(),
        tools,
        sampling,
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    let t0 = Instant::now();
    if shared
        .infer_tx
        .send(InferEnvelope {
            req,
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "model inference loop closed"})),
        )
            .into_response();
    }

    let out = match reply_rx.await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response();
        }
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "model worker dropped response"})),
            )
                .into_response();
        }
    };
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    {
        let mut store = shared.store.lock().unwrap();
        if let Some(rec) = store.rollouts.get_mut(&rollout_id) {
            let turn_index = rec.triplets.len();
            rec.triplets.push(CapturedTriplet {
                turn_index,
                messages,
                assistant_text: out.assistant_text.clone(),
                prompt_token_ids: out.sampled.prompt_token_ids.clone(),
                response_token_ids: out.sampled.output_token_ids.clone(),
                sampled_log_probs: out.sampled.sampled_log_probs.clone(),
                top_k_support: out.sampled.top_k_support.clone(),
                latency_ms,
            });
        }
        store.events.push(json!({
            "rollout_id": &rollout_id,
            "attempt_id": &attempt_id,
            "call_seq": call_seq,
            "latency_ms": latency_ms,
            "prompt_tokens": out.sampled.prompt_token_ids.len(),
            "completion_tokens": out.sampled.output_token_ids.len(),
        }));
    }

    let completion_json = json!({
        "id": format!("chatcmpl-{rollout_id}-{call_seq}"),
        "object": "chat.completion",
        "created": now_unix_secs(),
        "model": shared.cfg.model_name,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": out.assistant_text,
            },
            "finish_reason": out.finish_reason,
            "token_ids": out.sampled.output_token_ids,
        }],
        "prompt_token_ids": out.sampled.prompt_token_ids,
        "usage": {
            "prompt_tokens": out.sampled.prompt_token_ids.len(),
            "completion_tokens": out.sampled.output_token_ids.len(),
            "total_tokens": out.sampled.prompt_token_ids.len() + out.sampled.output_token_ids.len(),
        }
    });
    (StatusCode::OK, Json(completion_json)).into_response()
}

// ---------------------------------------------------------------------------
// LocalReconciler: POSIX process-group supervisor reusing `child.rs` + env_map + 60s rate limit
// ---------------------------------------------------------------------------

pub type RolloutEvaluator =
    Arc<dyn Fn(&RolloutTaskSpec, &[CapturedTriplet]) -> (f64, bool, bool) + Send + Sync>;

pub struct LocalReconciler {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env_map: BTreeMap<String, String>,
    pub pool_size: usize,
    pub max_spawns_per_minute: usize,
    pub grace: Duration,
    pub timeout: Duration,
    pub evaluator: RolloutEvaluator,
}

pub fn resolve_input_path(input: &Value, spec_path: &str) -> Result<String, String> {
    if spec_path == "input" {
        return match input {
            Value::String(s) => Ok(s.clone()),
            other => serde_json::to_string(other).map_err(|e| e.to_string()),
        };
    }
    let Some(rest) = spec_path.strip_prefix("input.") else {
        return Ok(spec_path.to_string());
    };
    let mut cur = input;
    for part in rest.split('.') {
        cur = match cur {
            Value::Object(map) => map
                .get(part)
                .ok_or_else(|| format!("env_map path not found: {spec_path}"))?,
            Value::Array(arr) => {
                let idx: usize = part
                    .parse()
                    .map_err(|_| format!("env_map invalid index in {spec_path}"))?;
                arr.get(idx)
                    .ok_or_else(|| format!("env_map index out of bounds: {spec_path}"))?
            }
            _ => return Err(format!("env_map path not found: {spec_path}")),
        };
    }
    match cur {
        Value::String(s) => Ok(s.clone()),
        other => serde_json::to_string(other).map_err(|e| e.to_string()),
    }
}

impl EpisodeRunner for LocalReconciler {
    fn run_episodes<'a>(
        &'a self,
        _router: Router,
        control: GatewayControl,
        bound_base_url: Option<String>,
        tasks: &'a [RolloutTaskSpec],
        stop: &'a AtomicBool,
    ) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            let base_url = bound_base_url.ok_or_else(|| {
                "LocalReconciler requires bind_tcp=true loopback base_url".to_string()
            })?;
            let sem = Arc::new(tokio::sync::Semaphore::new(self.pool_size.max(1)));
            let spawn_window: Arc<Mutex<VecDeque<Instant>>> = Arc::new(Mutex::new(VecDeque::new()));
            let max_rpm = self.max_spawns_per_minute.max(1);

            let mut handles = Vec::with_capacity(tasks.len());
            for task in tasks.iter().cloned() {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let permit = sem
                    .clone()
                    .acquire_owned()
                    .await
                    .map_err(|e| e.to_string())?;

                // Sliding 60-second rate limiter matching `agentlightning/controller`
                loop {
                    let wait_dur = {
                        let mut win = spawn_window.lock().unwrap();
                        let now = Instant::now();
                        while win
                            .front()
                            .is_some_and(|t| now.duration_since(*t) >= Duration::from_secs(60))
                        {
                            win.pop_front();
                        }
                        if win.len() < max_rpm {
                            win.push_back(now);
                            None
                        } else {
                            let oldest = *win.front().unwrap();
                            Some(Duration::from_secs(60).saturating_sub(now.duration_since(oldest)))
                        }
                    };
                    if let Some(d) = wait_dur {
                        tokio::time::sleep(d.min(Duration::from_millis(250))).await;
                    } else {
                        break;
                    }
                }

                let program = self.program.clone();
                let args = self.args.clone();
                let env_map = self.env_map.clone();
                let grace = self.grace;
                let timeout = self.timeout;
                let evaluator = self.evaluator.clone();
                let ctrl = control.clone();
                let endpoint = format!(
                    "{}/rollouts/{}/attempts/attempt-0/v1",
                    base_url.trim_end_matches('/'),
                    task.rollout_id
                );
                let stop_flag = AtomicBool::new(stop.load(Ordering::Acquire));

                handles.push(tokio::spawn(async move {
                    let _permit = permit;
                    let work_tmp =
                        tempfile::tempdir().map_err(|e| format!("reconciler tempdir: {e}"))?;
                    let work_path = work_tmp.path().to_path_buf();

                    let mut envs = Vec::new();
                    for (k, v) in &env_map {
                        envs.push((k.clone(), resolve_input_path(&task.input, v)?));
                    }
                    envs.push(("OPENAI_BASE_URL".into(), endpoint));
                    envs.push(("OPENAI_API_KEY".into(), "agl-local".into()));
                    envs.push(("AGL_ROLLOUT_ID".into(), task.rollout_id.clone()));

                    let run_res = tokio::task::spawn_blocking(move || {
                        let mut cmd = Command::new(&program);
                        cmd.args(&args).current_dir(&work_path);
                        for (k, v) in envs {
                            cmd.env(k, v);
                        }
                        child::run_with_timeout(cmd, &stop_flag, grace, timeout)
                    })
                    .await
                    .map_err(|e| format!("reconciler join: {e}"))?;

                    let triplets = ctrl.captured_triplets(&task.rollout_id);
                    match run_res {
                        Ok(status) if status.success() => {
                            let (reward, vp, cf) = (evaluator)(&task, &triplets);
                            ctrl.finalize_rollout(
                                &task.rollout_id,
                                RolloutState::Succeeded,
                                reward,
                                vp,
                                cf,
                                None,
                            )?;
                        }
                        Ok(status) => {
                            ctrl.finalize_rollout(
                                &task.rollout_id,
                                RolloutState::Failed,
                                0.0,
                                false,
                                false,
                                Some(format!("subprocess exited with {status}")),
                            )?;
                        }
                        Err(err) => {
                            ctrl.finalize_rollout(
                                &task.rollout_id,
                                RolloutState::Failed,
                                0.0,
                                false,
                                false,
                                Some(err),
                            )?;
                        }
                    }
                    Ok::<(), String>(())
                }));
            }

            for h in handles {
                h.await.map_err(|e| e.to_string())??;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use omni_lfm3::TokenLogprob;
    use tower::ServiceExt;

    struct FakeLoopModel {
        calls: usize,
    }

    impl LoopModelPort for FakeLoopModel {
        fn model_name(&self) -> &str {
            "fake-looplfm3"
        }

        fn infer_chat(
            &mut self,
            req: &GatewayChatRequest,
            _stop: &AtomicBool,
        ) -> Result<GatewayChatOutput, String> {
            self.calls += 1;
            // Construct strictly cumulative prompt_token_ids across multi-turn conversations!
            let mut prompt_ids = Vec::new();
            for m in &req.messages {
                let role = m.get("role").and_then(Value::as_str).unwrap_or("");
                let content = m.get("content").and_then(Value::as_str).unwrap_or("");
                match (role, content) {
                    ("user", "write forma box") => prompt_ids.extend_from_slice(&[10, 11]),
                    ("assistant", "draft_bad_script") => prompt_ids.extend_from_slice(&[20, 21]),
                    ("user", "sandbox_err: missing z0=0.0") => {
                        prompt_ids.extend_from_slice(&[30, 31])
                    }
                    _ => prompt_ids.push(99),
                }
            }
            let (text, out_ids) = if req.call_seq == 0 && req.rollout_id.contains("good") {
                ("draft_bad_script".to_string(), vec![20u32, 21])
            } else if req.rollout_id.contains("good") {
                (
                    "```forma\nleft_red = box(0.85, 0.85, 2.40, at=(-1.30, 0.0, 0.0), z0=0.0)\n```"
                        .to_string(),
                    vec![40u32, 41, 42],
                )
            } else {
                ("broken_output".to_string(), vec![50u32])
            };
            let logps = vec![-0.15_f32; out_ids.len()];
            let support = out_ids
                .iter()
                .map(|&tid| {
                    vec![
                        TokenLogprob {
                            token_id: tid,
                            logprob: -0.15,
                        },
                        TokenLogprob {
                            token_id: tid + 1,
                            logprob: -2.10,
                        },
                    ]
                })
                .collect();
            Ok(GatewayChatOutput {
                assistant_text: text,
                finish_reason: "stop",
                sampled: SampledRollout {
                    prompt_token_ids: prompt_ids,
                    output_token_ids: out_ids,
                    sampled_log_probs: logps,
                    top_k_support: support,
                    vision_tokens: 0,
                    audio_input_tokens: 0,
                    reason: EndReason::Stop(2),
                },
            })
        }
    }

    struct OneshotMultiTurnRunner;

    impl EpisodeRunner for OneshotMultiTurnRunner {
        fn run_episodes<'a>(
            &'a self,
            router: Router,
            control: GatewayControl,
            _bound_base_url: Option<String>,
            tasks: &'a [RolloutTaskSpec],
            _stop: &'a AtomicBool,
        ) -> BoxFuture<'a, Result<(), String>> {
            Box::pin(async move {
                for t in tasks {
                    // Turn 1: initial draft
                    let r1 = router
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri(format!(
                                    "/rollouts/{}/attempts/a0/v1/chat/completions",
                                    t.rollout_id
                                ))
                                .header("content-type", "application/json")
                                .body(Body::from(
                                    json!({
                                        "messages": [{"role": "user", "content": "write forma box"}]
                                    })
                                    .to_string(),
                                ))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(r1.status(), StatusCode::OK);
                    let b1: Value = serde_json::from_slice(
                        &axum::body::to_bytes(r1.into_body(), 65536).await.unwrap(),
                    )
                    .unwrap();
                    let a1 = b1["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap()
                        .to_string();

                    // Turn 2: conditional repair after sandbox diagnostic!
                    let r2 = router
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri(format!(
                                    "/rollouts/{}/attempts/a0/v1/chat/completions",
                                    t.rollout_id
                                ))
                                .header("content-type", "application/json")
                                .body(Body::from(
                                    json!({
                                        "messages": [
                                            {"role": "user", "content": "write forma box"},
                                            {"role": "assistant", "content": a1},
                                            {"role": "user", "content": "sandbox_err: missing z0=0.0"}
                                        ]
                                    })
                                    .to_string(),
                                ))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(r2.status(), StatusCode::OK);

                    let good = t.rollout_id.contains("good");
                    control.finalize_rollout(
                        &t.rollout_id,
                        RolloutState::Succeeded,
                        if good { 1.0 } else { 0.0 },
                        good,
                        good,
                        None,
                    )?;
                }
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn gateway_oneshot_drain_429_prefix_merge_score_centering_and_code_projections() {
        let mut gw = RolloutGateway::new(GatewayConfig::default());
        let app = gw.router();

        // 1. Streaming request is rejected with 400 Bad Request.
        let stream_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"stream": true, "messages": [{"role":"user","content":"hi"}]})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(stream_resp.status(), StatusCode::BAD_REQUEST);

        // 2. Pausing gateway immediately rejects new chat calls with 429 + X-Agl-Paused + Retry-After.
        let _ = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/proxy/pause")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"retry_after_seconds": 7, "reason": "swapping_rekey"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let paused_chat = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"messages": [{"role":"user","content":"hi"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(paused_chat.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(paused_chat.headers().get("x-agl-paused").unwrap(), "true");
        assert_eq!(paused_chat.headers().get("retry-after").unwrap(), "7");

        // 3. Run 2 rollouts on the SAME task_id (`vs_fit_01`): 1 passes (R=1.0), 1 fails (R=0.0).
        //    Score-Centered advantage: A_good = +0.5, A_bad = -0.5!
        let tasks = vec![
            RolloutTaskSpec {
                rollout_id: "r_good".into(),
                task_id: "vs_fit_01".into(),
                cluster_id: "c_01".into(),
                family_id: "visual_script_authoring".into(),
                modality: LoopModality::VisualScript,
                harness_id: "forma_script_repair_checklist".into(),
                mode: GatewayMode::Train,
                input: json!({"goal": "box"}),
                teacher_prefix_token_ids: vec![77, 78],
            },
            RolloutTaskSpec {
                rollout_id: "r_bad".into(),
                task_id: "vs_fit_01".into(),
                cluster_id: "c_01".into(),
                family_id: "visual_script_authoring".into(),
                modality: LoopModality::VisualScript,
                harness_id: "forma_script_repair_checklist".into(),
                mode: GatewayMode::Train,
                input: json!({"goal": "box"}),
                teacher_prefix_token_ids: vec![77, 78],
            },
        ];
        let mut fake_model = FakeLoopModel { calls: 0 };
        let stop = AtomicBool::new(false);
        let batch = gw
            .serve_group(
                1,
                &mut fake_model,
                &OneshotMultiTurnRunner,
                &tasks,
                false,
                &stop,
            )
            .await
            .unwrap();

        assert_eq!(fake_model.calls, 4);
        assert_eq!(gw.pause_state().inflight(), 0);
        // r_good had exact cumulative prefix `[10, 11, 20, 21]` -> `[10, 11, 20, 21, 30, 31]`!
        assert!(batch.prefix_merges_clean >= 1);
        // r_good (2 turns) emits 2 TurnPolicy traces + 1 CollapsedZeroShot trace = 3 traces, each with A = +0.5!
        assert_eq!(batch.projected_traces.len(), 3);
        assert!(
            batch
                .projected_traces
                .iter()
                .any(|t| t.projection == TraceProjectionMode::TurnPolicy)
        );
        assert!(
            batch
                .projected_traces
                .iter()
                .any(|t| t.projection == TraceProjectionMode::CollapsedZeroShot
                    && t.student_prompt_token_ids == vec![10, 11]
                    && t.response_token_ids == vec![40, 41, 42])
        );
        for tr in &batch.projected_traces {
            assert!((tr.group_advantage - 0.5).abs() < 1e-9);
        }
        // r_bad is routed to quarantined with A = -0.5 and top-K support intact!
        assert_eq!(batch.quarantined.len(), 1);
        assert!((batch.quarantined[0].group_advantage - (-0.5)).abs() < 1e-9);
        assert_eq!(batch.quarantined[0].top_k_support.len(), 1);

        // 4. Monotonic state machine rejects terminal -> Running backward transition with 409 Conflict!
        let backward = gw
            .router()
            .oneshot(
                Request::builder()
                    .method("PATCH")
                    .uri("/rollouts/r_good")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"state": "RUNNING"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(backward.status(), StatusCode::CONFLICT);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn local_reconciler_reaps_timed_out_posix_process_group_and_drains_loopback() {
        let mut gw = RolloutGateway::new(GatewayConfig::default());
        let mut fake_model = FakeLoopModel { calls: 0 };
        let stop = AtomicBool::new(false);

        let mut env_map = BTreeMap::new();
        env_map.insert("TASK_GOAL".into(), "input.goal".into());

        // Spawn a shell process that spawns a background sleep grandchild and exceeds the 250ms timeout!
        let reconciler = LocalReconciler {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".into(), "sleep 10 & wait".into()],
            env_map,
            pool_size: 2,
            max_spawns_per_minute: 60,
            grace: Duration::from_millis(100),
            timeout: Duration::from_millis(250),
            evaluator: Arc::new(|_, _| (1.0, true, true)),
        };
        let tasks = vec![RolloutTaskSpec {
            rollout_id: "r_timeout".into(),
            task_id: "t_timeout".into(),
            cluster_id: "c_timeout".into(),
            family_id: "visual_script_authoring".into(),
            modality: LoopModality::VisualScript,
            harness_id: "test".into(),
            mode: GatewayMode::Train,
            input: json!({"goal": "timeout_check"}),
            teacher_prefix_token_ids: vec![],
        }];

        let batch = gw
            .serve_group(1, &mut fake_model, &reconciler, &tasks, true, &stop)
            .await
            .unwrap();
        assert_eq!(batch.rollouts.len(), 1);
        assert_eq!(batch.rollouts[0].state, RolloutState::Failed);
        assert!(
            batch.rollouts[0]
                .error
                .as_deref()
                .unwrap_or("")
                .contains("timed out")
        );
        assert_eq!(gw.pause_state().inflight(), 0);
    }
}
