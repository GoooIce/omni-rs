//! `DuplexSession` 160 ms time-sliced scheduler and deterministic Chinese duplex simulator.
//!
//! Coordinates monotonic 160 ms chunks:
//! 1. Ingests 2,560 samples of 16 kHz mono PCM through `DuplexAudioFrontend`.
//! 2. Drains arriving `Partial` / `Final` `ExternalPayload`s from `DelegationHub`.
//! 3. Invokes `FrontModelStepper` to produce a validated `OutputSlot`.
//! 4. Enforces ADR-0017 silence-skip (`AudioOutput::Silent` emits exact 3,840 zero samples
//!    at 24 kHz with zero `SpeechSynthesizer` / `DepthDecoder` calls).
//! 5. Dispatches emitted `BackgroundAction`s without blocking playback.
//! 6. Updates `ProgressiveCompaction`, scheduling KV rebuilds only on silent chunks.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    compaction::{CompactionConfig, CompactionPlan, ProgressiveCompaction},
    delegation::{DelegationHub, ScriptedChunkReply, StubDelegationProvider, StubToolExecutor},
    error::{DuplexError, Result},
    protocol::{
        AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_IN_TOKENS_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK,
        AUDIO_OUT_SAMPLES_PER_CHUNK, BackgroundAction, CHUNK_MS, DuplexChunk, DuplexContract,
        InputSlot, OutputSlot, PayloadStatus, SpeechFrame,
    },
    runtime::{DuplexAudioFrontend, synthesize_audio_output},
};

/// Speech synthesis seam corresponding to `DepthDecoder` + `LiquidCodec` frame decoding.
pub trait SpeechSynthesizer {
    /// Decodes 2 frames (160 ms at 12.5 Hz) into exact 3,840 samples of 24 kHz mono PCM.
    fn synthesize_frames(
        &mut self,
        frames: &[SpeechFrame; AUDIO_OUT_FRAMES_PER_CHUNK],
    ) -> Result<Vec<f32>>;
}

/// Deterministic offline `SpeechSynthesizer` used for weight-free simulation and tests.
#[derive(Clone, Debug, Default)]
pub struct MockSpeechSynthesizer {
    pub synthesis_calls: u64,
    pub frames_synthesized: u64,
}

impl MockSpeechSynthesizer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl SpeechSynthesizer for MockSpeechSynthesizer {
    fn synthesize_frames(
        &mut self,
        frames: &[SpeechFrame; AUDIO_OUT_FRAMES_PER_CHUNK],
    ) -> Result<Vec<f32>> {
        self.synthesis_calls += 1;
        self.frames_synthesized += AUDIO_OUT_FRAMES_PER_CHUNK as u64;
        let phase_seed = frames[0].codes[0].wrapping_add(frames[1].codes[0]) as f32;
        let mut pcm = Vec::with_capacity(AUDIO_OUT_SAMPLES_PER_CHUNK);
        for idx in 0..AUDIO_OUT_SAMPLES_PER_CHUNK {
            let t = idx as f32 / AUDIO_OUT_SAMPLES_PER_CHUNK as f32;
            let sample = 0.2 * ((t * 16.0 + phase_seed * 0.01) * std::f32::consts::TAU).sin();
            pcm.push(sample);
        }
        Ok(pcm)
    }
}

/// Context passed into `FrontModelStepper::step` for one 160 ms chunk.
pub struct FrontModelStepInput<'a> {
    pub chunk_index: u64,
    pub timestamp_ms: u64,
    pub input: &'a InputSlot,
    pub user_audio_pcm: &'a [f32],
    pub mel_frames_extracted: usize,
    pub user_rms_energy: f32,
    pub compacted_segment_count: usize,
}

/// Single-pass `T=1` `FrontModel` execution seam invoked once per 160 ms `DuplexChunk`.
pub trait FrontModelStepper {
    fn step(&mut self, input: FrontModelStepInput<'_>) -> Result<OutputSlot>;
}

/// Caller-supplied incoming slice for one 160 ms tick.
#[derive(Clone, Debug)]
pub struct IncomingChunkInput {
    pub audio_pcm: Vec<f32>,
    pub user_text: Option<String>,
    pub context_text: Option<String>,
    /// Optional explicit `audio_in` token IDs; if `None`, derived from `DuplexAudioFrontend`.
    pub audio_in_tokens: Option<[u32; AUDIO_IN_TOKENS_PER_CHUNK]>,
}

impl IncomingChunkInput {
    /// Builds a silent 160 ms 16 kHz input slice with optional text/context annotations.
    pub fn silent() -> Self {
        Self {
            audio_pcm: vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
            user_text: None,
            context_text: None,
            audio_in_tokens: None,
        }
    }

    /// Builds a deterministic voiced 160 ms 16 kHz sine-wave slice with given amplitude.
    pub fn voiced_tone(amplitude: f32, freq_hz: f32) -> Self {
        let mut audio_pcm = Vec::with_capacity(AUDIO_IN_SAMPLES_PER_CHUNK);
        for idx in 0..AUDIO_IN_SAMPLES_PER_CHUNK {
            let t = idx as f32 / 16_000.0;
            audio_pcm.push(amplitude * (std::f32::consts::TAU * freq_hz * t).sin());
        }
        Self {
            audio_pcm,
            user_text: None,
            context_text: None,
            audio_in_tokens: None,
        }
    }

    pub fn with_user_text(mut self, text: impl Into<String>) -> Self {
        self.user_text = Some(text.into());
        self
    }

    pub fn with_context_text(mut self, text: impl Into<String>) -> Self {
        self.context_text = Some(text.into());
        self
    }
}

/// Per-chunk telemetry and audio output returned by `DuplexSession::step_chunk`.
#[derive(Clone, Debug)]
pub struct ChunkReport {
    pub chunk: DuplexChunk,
    pub audio_out_pcm: Vec<f32>,
    pub mel_frames_extracted: usize,
    pub depth_decoder_skipped: bool,
    pub dispatched_actions: usize,
    pub drained_payloads: usize,
    pub compaction_plan: Option<CompactionPlan>,
    pub compaction_pending: bool,
}

/// Aggregate counters maintained across a `DuplexSession`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTelemetry {
    pub chunks_processed: u64,
    pub spoken_chunks: u64,
    pub silent_chunks: u64,
    pub depth_decoder_calls: u64,
    pub depth_decoder_skips: u64,
    pub actions_dispatched: u64,
    pub external_payloads_drained: u64,
    pub compactions_executed: u64,
    pub compactions_deferred_for_speech: u64,
}

/// Monotonic 160 ms full-duplex session scheduler.
pub struct DuplexSession<S, Y> {
    contract: DuplexContract,
    stepper: S,
    synthesizer: Y,
    frontend: DuplexAudioFrontend,
    delegation: DelegationHub,
    compaction: ProgressiveCompaction,
    next_chunk_index: u64,
    telemetry: SessionTelemetry,
}

impl<S: FrontModelStepper, Y: SpeechSynthesizer> DuplexSession<S, Y> {
    /// Creates a new `DuplexSession` with validated contract and compaction configuration.
    pub fn new(
        contract: DuplexContract,
        stepper: S,
        synthesizer: Y,
        delegation: DelegationHub,
        compaction_config: CompactionConfig,
    ) -> Result<Self> {
        contract.validate()?;
        let compaction = ProgressiveCompaction::new(compaction_config)?;
        Ok(Self {
            contract,
            stepper,
            synthesizer,
            frontend: DuplexAudioFrontend::new(),
            delegation,
            compaction,
            next_chunk_index: 0,
            telemetry: SessionTelemetry::default(),
        })
    }

    pub fn contract(&self) -> &DuplexContract {
        &self.contract
    }

    pub fn telemetry(&self) -> SessionTelemetry {
        self.telemetry
    }

    pub fn compaction(&self) -> &ProgressiveCompaction {
        &self.compaction
    }

    pub fn delegation(&self) -> &DelegationHub {
        &self.delegation
    }

    pub fn delegation_mut(&mut self) -> &mut DelegationHub {
        &mut self.delegation
    }

    pub fn synthesizer(&self) -> &Y {
        &self.synthesizer
    }

    pub fn stepper(&self) -> &S {
        &self.stepper
    }

    /// Advances the duplex session by exactly one 160 ms `DuplexChunk`.
    pub fn step_chunk(&mut self, incoming: IncomingChunkInput) -> Result<ChunkReport> {
        let chunk_index = self.next_chunk_index;
        let timestamp_ms = chunk_index
            .checked_mul(u64::from(CHUNK_MS))
            .ok_or_else(|| DuplexError::Protocol("session chunk timestamp overflow".into()))?;

        let features = self.frontend.push_chunk(&incoming.audio_pcm)?;
        let external_payloads = self.delegation.drain_ready(chunk_index)?;
        let drained_payloads = external_payloads.len();

        let input = InputSlot {
            audio_in_tokens: incoming
                .audio_in_tokens
                .unwrap_or(features.derived_audio_in_tokens),
            user_text: incoming.user_text,
            context_text: incoming.context_text,
            external_payloads,
        };
        input.validate()?;

        let output = self.stepper.step(FrontModelStepInput {
            chunk_index,
            timestamp_ms,
            input: &input,
            user_audio_pcm: &incoming.audio_pcm,
            mel_frames_extracted: features.mel_frames,
            user_rms_energy: features.rms_energy,
            compacted_segment_count: self.compaction.compacted_segments().len(),
        })?;
        output.validate(self.contract.codebook_size)?;

        let (audio_out_pcm, depth_decoder_skipped) =
            synthesize_audio_output(&output.audio, &mut self.synthesizer)?;

        let dispatched_actions = output.background_actions.len();
        for action in &output.background_actions {
            self.delegation.dispatch(action, chunk_index)?;
        }

        let chunk = DuplexChunk::new(chunk_index, input, output);
        chunk.validate(&self.contract)?;

        let was_pending = self.compaction.has_pending_rebuild();
        let compaction_plan = self.compaction.record_chunk(chunk.clone())?;
        let compaction_pending = self.compaction.has_pending_rebuild();

        self.next_chunk_index += 1;
        self.telemetry.chunks_processed += 1;
        self.telemetry.actions_dispatched += dispatched_actions as u64;
        self.telemetry.external_payloads_drained += drained_payloads as u64;
        if depth_decoder_skipped {
            self.telemetry.silent_chunks += 1;
            self.telemetry.depth_decoder_skips += 1;
        } else {
            self.telemetry.spoken_chunks += 1;
            self.telemetry.depth_decoder_calls += 1;
        }
        if compaction_plan.is_some() {
            self.telemetry.compactions_executed += 1;
        } else if compaction_pending && !was_pending {
            self.telemetry.compactions_deferred_for_speech += 1;
        }

        Ok(ChunkReport {
            chunk,
            audio_out_pcm,
            mel_frames_extracted: features.mel_frames,
            depth_decoder_skipped,
            dispatched_actions,
            drained_payloads,
            compaction_plan,
            compaction_pending,
        })
    }
}

/// Built-in deterministic Chinese duplex scenarios for offline verification and CLI demos.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DemoScenario {
    Backchannel,
    BargeIn,
    SideTalk,
    AsyncDelegation,
    Compaction,
}

impl DemoScenario {
    pub const ALL: [Self; 5] = [
        Self::Backchannel,
        Self::BargeIn,
        Self::SideTalk,
        Self::AsyncDelegation,
        Self::Compaction,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Backchannel => "backchannel",
            Self::BargeIn => "barge-in",
            Self::SideTalk => "side-talk",
            Self::AsyncDelegation => "async-delegation",
            Self::Compaction => "compaction",
        }
    }
}

/// Compact per-chunk timeline entry inside `ScenarioSummary`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkTraceEntry {
    pub chunk_index: u64,
    pub timestamp_ms: u64,
    pub user_text: Option<String>,
    pub context_text: Option<String>,
    pub drained_payload_statuses: Vec<PayloadStatus>,
    pub mode: String,
    pub spoken_text: String,
    pub depth_decoder_skipped: bool,
    pub dispatched_actions: usize,
    pub compaction_triggered: bool,
    pub compaction_pending: bool,
}

/// Structured result of running one built-in deterministic Chinese duplex demo scenario.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioSummary {
    pub scenario: DemoScenario,
    pub description: String,
    pub telemetry: SessionTelemetry,
    pub compacted_segments: usize,
    pub stripped_audio_in_tokens: usize,
    pub stripped_audio_out_frames: usize,
    pub timeline: Vec<ChunkTraceEntry>,
}

/// Runs one built-in deterministic Chinese duplex scenario through `DuplexSession`.
pub fn run_demo_scenario(scenario: DemoScenario) -> Result<ScenarioSummary> {
    match scenario {
        DemoScenario::Backchannel => run_backchannel_scenario(),
        DemoScenario::BargeIn => run_barge_in_scenario(),
        DemoScenario::SideTalk => run_side_talk_scenario(),
        DemoScenario::AsyncDelegation => run_async_delegation_scenario(),
        DemoScenario::Compaction => run_compaction_scenario(),
    }
}

struct RuleBasedChineseStepper {
    barge_in_rms_threshold: f32,
    currently_speaking: bool,
    queued_utterance: Vec<&'static str>,
    speech_seed: u32,
}

impl RuleBasedChineseStepper {
    fn new(queued_utterance: Vec<&'static str>) -> Self {
        Self {
            barge_in_rms_threshold: 0.12,
            currently_speaking: !queued_utterance.is_empty(),
            queued_utterance,
            speech_seed: 1,
        }
    }

    fn next_frames(&mut self, codebook_size: u32) -> [SpeechFrame; AUDIO_OUT_FRAMES_PER_CHUNK] {
        let a = SpeechFrame::synthetic(self.speech_seed, codebook_size);
        let b = SpeechFrame::synthetic(self.speech_seed.wrapping_add(1), codebook_size);
        self.speech_seed = self.speech_seed.wrapping_add(2);
        [a, b]
    }
}

impl FrontModelStepper for RuleBasedChineseStepper {
    fn step(&mut self, input: FrontModelStepInput<'_>) -> Result<OutputSlot> {
        let codebook_size = crate::protocol::DEFAULT_CODEBOOK_SIZE;

        // Side-talk context marker -> always stay silent and skip DepthDecoder.
        if input
            .input
            .context_text
            .as_deref()
            .is_some_and(|ctx| ctx.contains("side_talk"))
        {
            return Ok(OutputSlot::silent());
        }

        // Barge-in check: if the model is mid-sentence and user audio energy spikes, yield immediately.
        if self.currently_speaking && input.user_rms_energy >= self.barge_in_rms_threshold {
            self.currently_speaking = false;
            self.queued_utterance.clear();
            return Ok(OutputSlot::silent());
        }

        // Async external payload arrival -> weave partial or final update smoothly into speech.
        if let Some(payload) = input.input.external_payloads.first() {
            let spoken = match payload.status {
                PayloadStatus::Partial => format!("进展：{}", payload.content),
                PayloadStatus::Final => format!("结果来了：{}", payload.content),
            };
            let frames = self.next_frames(codebook_size);
            return Ok(OutputSlot::spoken(frames, spoken));
        }

        // User requests heavy reasoning -> speak a brief holding phrase while delegating asynchronously.
        if let Some(user_text) = &input.input.user_text {
            if user_text.contains("帮我深度分析") {
                let frames = self.next_frames(codebook_size);
                let mut slot = OutputSlot::spoken(frames, "好，我让后台算一下，咱们边聊边等。");
                slot.background_actions
                    .push(BackgroundAction::BackendDelegation {
                        task_id: "deleg-001".into(),
                        instruction: user_text.clone(),
                        context_summary: Some("用户正在实时语音对话中询问方案对比。".into()),
                        model_hint: Some("strong-reasoner".into()),
                        stream_partial: true,
                    });
                slot.background_actions.push(BackgroundAction::ToolCall {
                    task_id: "tool-001".into(),
                    tool_name: "lookup_metrics".into(),
                    arguments: json!({"topic": "latency_budget"}),
                });
                return Ok(slot);
            }
            if user_text.contains("停顿点") {
                let frames = self.next_frames(codebook_size);
                return Ok(OutputSlot::spoken(frames, "嗯"));
            }
        }

        // Continue any queued front-model utterance slice by slice.
        if !self.queued_utterance.is_empty() {
            let text = self.queued_utterance.remove(0);
            self.currently_speaking = !self.queued_utterance.is_empty();
            let frames = self.next_frames(codebook_size);
            return Ok(OutputSlot::spoken(frames, text));
        }

        Ok(OutputSlot::silent())
    }
}

fn collect_trace(report: &ChunkReport) -> ChunkTraceEntry {
    ChunkTraceEntry {
        chunk_index: report.chunk.chunk_index,
        timestamp_ms: report.chunk.timestamp_ms,
        user_text: report.chunk.input.user_text.clone(),
        context_text: report.chunk.input.context_text.clone(),
        drained_payload_statuses: report
            .chunk
            .input
            .external_payloads
            .iter()
            .map(|p| p.status)
            .collect(),
        mode: if report.depth_decoder_skipped {
            "silent".into()
        } else {
            "spoken".into()
        },
        spoken_text: report.chunk.output.spoken_text.clone(),
        depth_decoder_skipped: report.depth_decoder_skipped,
        dispatched_actions: report.dispatched_actions,
        compaction_triggered: report.compaction_plan.is_some(),
        compaction_pending: report.compaction_pending,
    }
}

fn run_backchannel_scenario() -> Result<ScenarioSummary> {
    let mut session = DuplexSession::new(
        DuplexContract::canonical(),
        RuleBasedChineseStepper::new(Vec::new()),
        MockSpeechSynthesizer::new(),
        DelegationHub::new(),
        CompactionConfig::default(),
    )?;

    let inputs = vec![
        IncomingChunkInput::voiced_tone(0.18, 220.0).with_user_text("我今天去把测试跑了一遍"),
        IncomingChunkInput::voiced_tone(0.18, 240.0),
        IncomingChunkInput::voiced_tone(0.08, 200.0).with_user_text("停顿点"),
        IncomingChunkInput::voiced_tone(0.19, 230.0).with_user_text("然后发现延迟比预期更稳"),
        IncomingChunkInput::silent(),
    ];

    let mut timeline = Vec::with_capacity(inputs.len());
    for input in inputs {
        timeline.push(collect_trace(&session.step_chunk(input)?));
    }
    Ok(ScenarioSummary {
        scenario: DemoScenario::Backchannel,
        description: "用户连续口述中文，前台静默倾听跳过 DepthDecoder，仅在停顿点附和「嗯」".into(),
        telemetry: session.telemetry(),
        compacted_segments: session.compaction().compacted_segments().len(),
        stripped_audio_in_tokens: session.compaction().total_stripped_audio_in_tokens(),
        stripped_audio_out_frames: session.compaction().total_stripped_audio_out_frames(),
        timeline,
    })
}

fn run_barge_in_scenario() -> Result<ScenarioSummary> {
    let mut session = DuplexSession::new(
        DuplexContract::canonical(),
        RuleBasedChineseStepper::new(vec![
            "好的，我先给你展开",
            "第一部分的技术细节",
            "还有第二部分的对比",
            "以及最后的结论",
        ]),
        MockSpeechSynthesizer::new(),
        DelegationHub::new(),
        CompactionConfig::default(),
    )?;

    let inputs = vec![
        IncomingChunkInput::silent(),
        IncomingChunkInput::silent(),
        IncomingChunkInput::voiced_tone(0.28, 300.0).with_user_text("等一下，直接说重点"),
        IncomingChunkInput::voiced_tone(0.20, 260.0),
        IncomingChunkInput::silent(),
    ];

    let mut timeline = Vec::with_capacity(inputs.len());
    for input in inputs {
        timeline.push(collect_trace(&session.step_chunk(input)?));
    }
    Ok(ScenarioSummary {
        scenario: DemoScenario::BargeIn,
        description: "前台播报中途用户插话，当前 160 ms 切片立即退让为静音并停止后续播报".into(),
        telemetry: session.telemetry(),
        compacted_segments: session.compaction().compacted_segments().len(),
        stripped_audio_in_tokens: session.compaction().total_stripped_audio_in_tokens(),
        stripped_audio_out_frames: session.compaction().total_stripped_audio_out_frames(),
        timeline,
    })
}

fn run_side_talk_scenario() -> Result<ScenarioSummary> {
    let mut session = DuplexSession::new(
        DuplexContract::canonical(),
        RuleBasedChineseStepper::new(Vec::new()),
        MockSpeechSynthesizer::new(),
        DelegationHub::new(),
        CompactionConfig::default(),
    )?;

    let inputs = vec![
        IncomingChunkInput::voiced_tone(0.14, 180.0)
            .with_context_text("acoustic_hint:side_talk")
            .with_user_text("（旁人）你帮我拿一下快递"),
        IncomingChunkInput::voiced_tone(0.15, 190.0)
            .with_context_text("acoustic_hint:side_talk")
            .with_user_text("（旁人）放门口就行"),
        IncomingChunkInput::voiced_tone(0.12, 175.0).with_context_text("acoustic_hint:side_talk"),
        IncomingChunkInput::silent(),
    ];

    let mut timeline = Vec::with_capacity(inputs.len());
    for input in inputs {
        timeline.push(collect_trace(&session.step_chunk(input)?));
    }
    Ok(ScenarioSummary {
        scenario: DemoScenario::SideTalk,
        description: "识别到非指向助手的旁白语音，全程保持静音且零次调用 DepthDecoder".into(),
        telemetry: session.telemetry(),
        compacted_segments: session.compaction().compacted_segments().len(),
        stripped_audio_in_tokens: session.compaction().total_stripped_audio_in_tokens(),
        stripped_audio_out_frames: session.compaction().total_stripped_audio_out_frames(),
        timeline,
    })
}

fn run_async_delegation_scenario() -> Result<ScenarioSummary> {
    let tool_stub = StubToolExecutor::new(1).register_script(
        "lookup_metrics",
        vec![ScriptedChunkReply {
            delay_chunks: 1,
            status: PayloadStatus::Final,
            content: "端侧 Metal FP16 稳态 117 tok/s".into(),
            structured: Some(json!({"tok_per_s": 117.0})),
        }],
    );
    let delegation_stub = StubDelegationProvider::new().register_task(
        "deleg-001",
        vec![
            ScriptedChunkReply {
                delay_chunks: 2,
                status: PayloadStatus::Partial,
                content: "已完成 160 ms 预算核算".into(),
                structured: None,
            },
            ScriptedChunkReply {
                delay_chunks: 4,
                status: PayloadStatus::Final,
                content: "单遍 T=1 主干加静音跳算可守住实时预算".into(),
                structured: None,
            },
        ],
    );
    let hub = DelegationHub::new()
        .with_tool_executor(Box::new(tool_stub))
        .with_delegation_provider(Box::new(delegation_stub));

    let mut session = DuplexSession::new(
        DuplexContract::canonical(),
        RuleBasedChineseStepper::new(Vec::new()),
        MockSpeechSynthesizer::new(),
        hub,
        CompactionConfig::default(),
    )?;

    let inputs = vec![
        IncomingChunkInput::voiced_tone(0.16, 210.0)
            .with_user_text("帮我深度分析端侧 160 ms 全双工方案"),
        IncomingChunkInput::silent(),
        IncomingChunkInput::silent(),
        IncomingChunkInput::silent(),
        IncomingChunkInput::silent(),
        IncomingChunkInput::silent(),
    ];

    let mut timeline = Vec::with_capacity(inputs.len());
    for input in inputs {
        timeline.push(collect_trace(&session.step_chunk(input)?));
    }
    Ok(ScenarioSummary {
        scenario: DemoScenario::AsyncDelegation,
        description: "前台不中断通话，后台工具与强后端按 partial/final 分段回注后续输入槽".into(),
        telemetry: session.telemetry(),
        compacted_segments: session.compaction().compacted_segments().len(),
        stripped_audio_in_tokens: session.compaction().total_stripped_audio_in_tokens(),
        stripped_audio_out_frames: session.compaction().total_stripped_audio_out_frames(),
        timeline,
    })
}

fn run_compaction_scenario() -> Result<ScenarioSummary> {
    let mut session = DuplexSession::new(
        DuplexContract::canonical(),
        RuleBasedChineseStepper::new(vec![
            "第一段说明",
            "第二段说明",
            "第三段说明",
            "第四段说明",
            "第五段说明",
        ]),
        MockSpeechSynthesizer::new(),
        DelegationHub::new(),
        CompactionConfig {
            active_window_chunks: 3,
            max_active_tokens: 1_000,
            min_fold_batch_chunks: 1,
        },
    )?;

    // Chunks 0..=4 are spoken (exceeding active_window_chunks=3 at chunks 3 and 4 -> deferred).
    // Chunk 5 is silent -> compaction executes and emits CompactionPlan with rebuild_kv_required.
    let mut timeline = Vec::with_capacity(6);
    for idx in 0..6 {
        let input = if idx == 0 {
            IncomingChunkInput::silent().with_user_text("请连续讲五段话，然后停下来")
        } else {
            IncomingChunkInput::silent()
        };
        timeline.push(collect_trace(&session.step_chunk(input)?));
    }

    Ok(ScenarioSummary {
        scenario: DemoScenario::Compaction,
        description:
            "超过活跃窗口时若正在说话则延迟压缩，等到首个静音切片才折叠声学历史并触发 KV 重建"
                .into(),
        telemetry: session.telemetry(),
        compacted_segments: session.compaction().compacted_segments().len(),
        stripped_audio_in_tokens: session.compaction().total_stripped_audio_in_tokens(),
        stripped_audio_out_frames: session.compaction().total_stripped_audio_out_frames(),
        timeline,
    })
}
