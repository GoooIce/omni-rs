//! Immutable, file-backed Execution Harness deep module for `lfm3-duplex` (#143).
//!
//! Consolidates all 6 scattered runtime policy asset groups behind a single immutable,
//! zero-drift, serializable, content-fingerprinted configuration surface completely decoupled
//! from frozen `Front model` weights:
//! 1. Front dialogue & ASR system prompts (`DialoguePolicy`);
//! 2. Foreground `Model escalation` system prompt, post-barge-in continuation directive,
//!    4-state context directives, 58-cue classification lexicon, and acoustic/lexical thresholds
//!    (`ModelEscalationPolicy`);
//! 3. `Tool router` 4-way routing criteria, instructions, compact trigger/post-arbitrate
//!    descriptions, and prompt truncation budgets (`ToolRouterPolicy`);
//! 4. `ClauseAudio` TTS system prompt, Chinese prohibited boundary suffixes, and clause
//!    splitting / pause / trimming parameters (`ClauseAudioPolicy`);
//! 5. `Backend delegation` and `Session summary` system prompts (`BackendPolicy`);
//! 6. `Side-chain backchannel` phrases/gain/trim parameters (`BackchannelPolicy`),
//!    tool/thinking filler pools & trim parameters (`FillerPolicy`), and custom spoken
//!    pronunciation replacements (`PronunciationTable`).
//!
//! Design invariants:
//! - `ExecutionHarness::default()` is bit-for-bit behaviorally identical to the built-in Rust
//!   constants, ensuring zero drift when no external harness file is mounted.
//! - Partial JSON overlays (`#[serde(default)]`) allow overriding any subset of fields while
//!   supporting external plain-text / `.md` / `.txt` / `.json` assets via `*_file` fields
//!   resolved strictly inside the JSON file's base directory (rejecting path traversal and
//!   symlink escapes).
//! - Deterministic validation rejects invalid thresholds, empty phrase/cue pools, out-of-range
//!   parameters, ambiguous inline+file declarations, and missing external files with structured
//!   [`ExecutionHarnessError`] errors.
//! - Zero external Cargo dependencies: computes a deterministic FIPS 180-4 SHA-256 content
//!   fingerprint (`fingerprint()`) over the canonical resolved [`ExecutionHarnessSnapshot`].

use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
    sync::{Arc, OnceLock},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    background_tasks::{
        BACKEND_DELEGATION_SYSTEM_PROMPT, CANCEL_BACKGROUND_TASK_TOOL_NAME,
        DELEGATE_BACKGROUND_TOOL_NAME, MAX_BACKEND_HISTORY_TURNS, SESSION_SUMMARY_SYSTEM_PROMPT,
    },
    clause_audio::{
        ClauseAudioConfig, ClauseSplitPolicy, DEFAULT_CLAUSE_MAX_CHARS, DEFAULT_COMMA_PAUSE_MS,
        DEFAULT_ESCALATION_CLAUSE_MAX_CHARS, DEFAULT_ESCALATION_FIRST_CLAUSE_MAX_CHARS,
        DEFAULT_FILLER_CROSSFADE_MS, DEFAULT_FIRST_CLAUSE_MAX_CHARS, DEFAULT_MIN_CLAUSE_CHARS,
        DEFAULT_MIN_FIRST_CLAUSE_CHARS, DEFAULT_SENTENCE_PAUSE_MS, MAX_CLAUSE_MAX_CHARS,
        MAX_INTER_CLAUSE_PAUSE_MS, MIN_CLAUSE_MAX_CHARS, MIN_FIRST_CLAUSE_MAX_CHARS,
        P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT,
    },
    error::DuplexError,
    model_escalation::{
        ConversationContext, MAX_ESCALATION_HISTORY_TURNS, MODEL_ESCALATION_SYSTEM_PROMPT,
        POST_BARGE_IN_CONTINUATION_DIRECTIVE,
    },
    p1a_prompt::{
        BACKCHANNEL_GAIN_DB, BACKCHANNEL_MAX_DURATION_MS, BACKCHANNEL_PHRASES,
        P1A_QA_SYSTEM_PROMPT, P1A_QA_TOOLS_SYSTEM_PROMPT,
    },
    spoken_surface::{
        PronunciationTable, THINKING_FILLER_PHRASES, TOOL_FILLER_PHRASES,
        normalize_for_spoken_tts_with_table,
    },
    tool_router::{
        MAX_CRITERION_CHARS, MAX_HISTORY_SNIPPET_CHARS, MAX_HISTORY_SNIPPETS,
        MAX_USER_UTTERANCE_CHARS,
    },
    tool_runtime::GetCurrentTimeTool,
};

/// Current Execution Harness JSON schema version.
pub const EXECUTION_HARNESS_SCHEMA_VERSION: u32 = 1;

/// Default Chinese ASR system prompt used for isolated single-turn ASR prefill.
pub(crate) const DEFAULT_ASR_SYSTEM_PROMPT: &str = "Perform ASR in Chinese.";

/// Default 4-state conversation context directives appended to foreground `Model escalation`.
pub(crate) const DEFAULT_CONTEXT_DIRECTIVE_URGENT: &str = "当前语境：用户正在急促追问或刚打断你。请省略铺垫，第一句直接给结论，控制在两到三句短句内，自然承接不要重念废话。";
pub(crate) const DEFAULT_CONTEXT_DIRECTIVE_ANALYTICAL: &str = "当前语境：用户在咨询较复杂或偏技术推理的问题。请保持清晰平稳、分步直说，先给核心结论再顺着讲清关键原因。";
pub(crate) const DEFAULT_CONTEXT_DIRECTIVE_CASUAL: &str =
    "当前语境：轻松日常聊天。请用自然松弛、像熟人聊天一样的口语顺着接话，简短有亲和力。";
pub(crate) const DEFAULT_CONTEXT_DIRECTIVE_LOW_ENERGY: &str = "当前语境：用户声音偏轻、语速偏慢。请放缓节奏、语气柔和温和、不生硬说教，用简短温暖的口语回应。";

/// Default 58-word 4-state conversation context lexicon (13 urgent + 25 Chinese analytical + 20 English analytical).
pub(crate) const DEFAULT_URGENT_FOLLOWUP_CUES: [&str; 13] = [
    "等等",
    "不对",
    "不是",
    "先说",
    "直接说",
    "快点",
    "简单说",
    "然后呢",
    "还有吗",
    "具体呢",
    "什么意思",
    "换一个",
    "重说",
];

pub(crate) const DEFAULT_ANALYTICAL_ZH_CUES: [&str; 25] = [
    "代码",
    "函数",
    "算法",
    "架构",
    "原理",
    "区别",
    "对比",
    "分析",
    "排查",
    "报错",
    "异常",
    "怎么实现",
    "步骤",
    "方案",
    "优化",
    "性能",
    "并发",
    "异步",
    "内存",
    "线程",
    "网络",
    "协议",
    "解释",
    "介绍",
    "推理",
];

pub(crate) const DEFAULT_ANALYTICAL_EN_CUES: [&str; 20] = [
    "rust", "python", "sql", "api", "docker", "git", "metal", "gpu", "cpu", "http", "tcp", "json",
    "linux", "async", "tokio", "bug", "error", "kernel", "cache", "wasm",
];

/// Default `Tool router` criteria and instructions.
pub(crate) const DEFAULT_FRONT_DIRECT_CRITERION: &str = "Greetings, small talk, simple memory recall (my name), mic check, or short acknowledgements (ok/continue).";
pub(crate) const DEFAULT_ESCALATE_FOREGROUND_CRITERION: &str = "Knowledge QA, tech/code/math reasoning, multi-constraint explanations, jokes/stories, emotional comfort, or unbacked live info/device control (e.g. weather, open app).";
pub(crate) const DEFAULT_ESCALATE_FOREGROUND_CRITERION_WITH_ACP: &str = "Knowledge QA, tech/code/math reasoning, explanations, jokes/stories, comfort, questions asking how or where to enable/use assistant or computer features, or unbacked live info (e.g. weather, news).";
pub(crate) const DEFAULT_NONE_CRITERION: &str = "Direct answer without tools (chat, greeting, math, jokes, general QA, assistant info/context length).";
pub(crate) const DEFAULT_UNIFIED_INSTRUCTIONS_WITH_ESCALATION: &str = "Pick one route: front_direct for simple greeting/recall/ack, escalate_foreground for QA/reasoning/jokes/comfort/unbacked live info or app control, a matching tool, or delegate_background for heavy async research.";
pub(crate) const DEFAULT_UNIFIED_INSTRUCTIONS_WITH_ESCALATION_AND_ACP: &str = "Pick one route: front_direct for simple greeting/recall/ack, escalate_foreground for QA/reasoning/jokes/comfort/how-or-where questions/unbacked live info, delegate_acp only for imperative commands to operate macOS apps or screen GUI now, another matching tool, or delegate_background for heavy async research.";
pub(crate) const DEFAULT_UNIFIED_INSTRUCTIONS_WITHOUT_ESCALATION: &str = "Pick one route: front_direct for normal chat/QA/jokes/math, a matching tool, or delegate_background for heavy async research.";
pub(crate) const DEFAULT_LEGACY_INSTRUCTIONS: &str = "Pick the best tool for the user's request, or none for normal chat/QA/jokes/math/capability questions.";
pub(crate) const DEFAULT_GET_CURRENT_TIME_CRITERION: &str =
    "Query current time, date, weekday, holidays, or days until a festival.";
pub(crate) const DEFAULT_DELEGATE_BACKGROUND_UNIFIED_CRITERION: &str =
    "User explicitly asks to run in background, or heavy multi-step research/long comparison.";
pub(crate) const DEFAULT_DELEGATE_BACKGROUND_LEGACY_CRITERION: &str =
    "Run deep research, detailed comparison, or complex async task in background.";
pub(crate) const DEFAULT_CANCEL_BACKGROUND_TASK_CRITERION: &str =
    "Cancel a running background task.";
pub(crate) const DEFAULT_REQUEST_TOOL_TRIGGER_DESCRIPTION: &str = "当用户询问当前时间、日期、星期、节假日、还有几天过年，或要求放后台深度调研对比分析、取消后台任务、调用外部工具时调用；日常闲聊、问候、算术、笑话或问助手能力/上下文长度时不要调用。";
pub(crate) const DEFAULT_POST_ARBITRATE_GET_TIME_DESC: &str = "查询当前时间、日期、星期或节假日。";
pub(crate) const DEFAULT_POST_ARBITRATE_DELEGATE_BG_DESC: &str =
    "将耗时研究、对比分析放到后台异步执行。";
pub(crate) const DEFAULT_POST_ARBITRATE_CANCEL_BG_DESC: &str = "取消运行中的后台任务。";

/// Default Chinese prohibited split boundary suffixes.
pub(crate) const DEFAULT_PROHIBITED_ZH_TWO_CHAR_SUFFIXES: [&str; 5] =
    ["如果", "因为", "但是", "所以", "星期"];
pub(crate) const DEFAULT_PROHIBITED_ZH_SINGLE_CHAR_SUFFIXES: [char; 10] =
    ['的', '地', '得', '在', '把', '被', '和', '与', '或', '星'];

/// Structured error returned when loading, resolving, or validating an [`ExecutionHarness`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ExecutionHarnessError {
    /// Failed to read the harness JSON file or an external referenced asset file.
    #[error("execution harness I/O error at {path}: {message}")]
    Io { path: PathBuf, message: String },

    /// Failed to parse the harness JSON payload or an external JSON asset.
    #[error("execution harness JSON parse error: {message}")]
    JsonParse { message: String },

    /// External `*_file` reference attempted path traversal, absolute path, or symlink escape.
    #[error("execution harness path traversal rejected for field `{field}` ({path:?}): {reason}")]
    PathTraversal {
        field: String,
        path: String,
        reason: String,
    },

    /// Deterministic policy validation error (illegal threshold, empty pool, out-of-range value, etc.).
    #[error("execution harness validation failed at `{field}`: {reason}")]
    Validation { field: String, reason: String },
}

impl From<ExecutionHarnessError> for DuplexError {
    fn from(err: ExecutionHarnessError) -> Self {
        DuplexError::Protocol(err.to_string())
    }
}

/// Group 1: Front dialogue, tool-enabled dialogue, and isolated ASR system prompts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialoguePolicy {
    pub qa_system_prompt: String,
    pub qa_tools_system_prompt: String,
    pub asr_system_prompt: String,
}

impl Default for DialoguePolicy {
    fn default() -> Self {
        Self {
            qa_system_prompt: P1A_QA_SYSTEM_PROMPT.to_string(),
            qa_tools_system_prompt: P1A_QA_TOOLS_SYSTEM_PROMPT.to_string(),
            asr_system_prompt: DEFAULT_ASR_SYSTEM_PROMPT.to_string(),
        }
    }
}

/// 4-state conversation context directives appended to foreground `Model escalation`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextDirectives {
    pub urgent_follow_up: String,
    pub analytical: String,
    pub casual: String,
    pub low_energy: String,
}

impl Default for ContextDirectives {
    fn default() -> Self {
        Self {
            urgent_follow_up: DEFAULT_CONTEXT_DIRECTIVE_URGENT.to_string(),
            analytical: DEFAULT_CONTEXT_DIRECTIVE_ANALYTICAL.to_string(),
            casual: DEFAULT_CONTEXT_DIRECTIVE_CASUAL.to_string(),
            low_energy: DEFAULT_CONTEXT_DIRECTIVE_LOW_ENERGY.to_string(),
        }
    }
}

impl ContextDirectives {
    pub fn for_context(&self, context: ConversationContext) -> &str {
        match context {
            ConversationContext::UrgentFollowUp => &self.urgent_follow_up,
            ConversationContext::Analytical => &self.analytical,
            ConversationContext::Casual => &self.casual,
            ConversationContext::LowEnergy => &self.low_energy,
        }
    }
}

/// Lexical cues (default 58 cues) and acoustic/rate thresholds for 4-state conversation context classification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextClassifierPolicy {
    pub urgent_followup_cues: Vec<String>,
    pub analytical_zh_cues: Vec<String>,
    pub analytical_en_cues: Vec<String>,
    pub min_audio_sec_for_cps: f32,
    pub analytical_min_visible_chars: usize,
    pub urgent_cue_max_visible_chars: usize,
    pub urgent_burst_min_visible_chars: usize,
    pub urgent_burst_max_visible_chars: usize,
    pub urgent_burst_min_audio_ms: u64,
    pub urgent_burst_min_cps: f32,
    pub urgent_burst_min_rms_db: f32,
    pub low_energy_slow_max_rms_db: f32,
    pub low_energy_slow_min_audio_ms: u64,
    pub low_energy_slow_max_cps: f32,
    pub low_energy_very_soft_max_rms_db: f32,
}

impl Default for ContextClassifierPolicy {
    fn default() -> Self {
        Self {
            urgent_followup_cues: DEFAULT_URGENT_FOLLOWUP_CUES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            analytical_zh_cues: DEFAULT_ANALYTICAL_ZH_CUES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            analytical_en_cues: DEFAULT_ANALYTICAL_EN_CUES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            min_audio_sec_for_cps: 0.25,
            analytical_min_visible_chars: 22,
            urgent_cue_max_visible_chars: 16,
            urgent_burst_min_visible_chars: 5,
            urgent_burst_max_visible_chars: 14,
            urgent_burst_min_audio_ms: 300,
            urgent_burst_min_cps: 6.5,
            urgent_burst_min_rms_db: -22.0,
            low_energy_slow_max_rms_db: -34.0,
            low_energy_slow_min_audio_ms: 800,
            low_energy_slow_max_cps: 2.8,
            low_energy_very_soft_max_rms_db: -38.0,
        }
    }
}

/// Group 2: Foreground `Model escalation` prompts, continuation directive, 4-state directives,
/// and 58-cue + acoustic threshold context classifier policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelEscalationPolicy {
    pub system_prompt: String,
    pub post_barge_in_directive: String,
    pub max_history_turns: usize,
    pub context_directives: ContextDirectives,
    pub context_classifier: ContextClassifierPolicy,
}

impl Default for ModelEscalationPolicy {
    fn default() -> Self {
        Self {
            system_prompt: MODEL_ESCALATION_SYSTEM_PROMPT.to_string(),
            post_barge_in_directive: POST_BARGE_IN_CONTINUATION_DIRECTIVE.to_string(),
            max_history_turns: MAX_ESCALATION_HISTORY_TURNS,
            context_directives: ContextDirectives::default(),
            context_classifier: ContextClassifierPolicy::default(),
        }
    }
}

/// Group 3: `Tool router` 4-way routing criteria, instructions, compact tool descriptions,
/// and prompt budget bounds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRouterPolicy {
    pub front_direct_criterion: String,
    pub escalate_foreground_criterion: String,
    pub none_criterion: String,
    pub unified_instructions_with_escalation: String,
    pub unified_instructions_without_escalation: String,
    pub legacy_instructions: String,
    pub get_current_time_criterion: String,
    pub delegate_background_unified_criterion: String,
    pub delegate_background_legacy_criterion: String,
    pub cancel_background_task_criterion: String,
    pub custom_tool_criteria: BTreeMap<String, String>,
    pub request_tool_trigger_description: String,
    pub post_arbitrate_tool_descriptions: BTreeMap<String, String>,
    pub max_criterion_chars: usize,
    pub max_user_utterance_chars: usize,
    pub max_history_snippets: usize,
    pub max_history_snippet_chars: usize,
}

impl Default for ToolRouterPolicy {
    fn default() -> Self {
        let mut post_arbitrate_tool_descriptions = BTreeMap::new();
        post_arbitrate_tool_descriptions.insert(
            GetCurrentTimeTool::NAME.to_string(),
            DEFAULT_POST_ARBITRATE_GET_TIME_DESC.to_string(),
        );
        post_arbitrate_tool_descriptions.insert(
            DELEGATE_BACKGROUND_TOOL_NAME.to_string(),
            DEFAULT_POST_ARBITRATE_DELEGATE_BG_DESC.to_string(),
        );
        post_arbitrate_tool_descriptions.insert(
            CANCEL_BACKGROUND_TASK_TOOL_NAME.to_string(),
            DEFAULT_POST_ARBITRATE_CANCEL_BG_DESC.to_string(),
        );
        Self {
            front_direct_criterion: DEFAULT_FRONT_DIRECT_CRITERION.to_string(),
            escalate_foreground_criterion: DEFAULT_ESCALATE_FOREGROUND_CRITERION.to_string(),
            none_criterion: DEFAULT_NONE_CRITERION.to_string(),
            unified_instructions_with_escalation: DEFAULT_UNIFIED_INSTRUCTIONS_WITH_ESCALATION
                .to_string(),
            unified_instructions_without_escalation:
                DEFAULT_UNIFIED_INSTRUCTIONS_WITHOUT_ESCALATION.to_string(),
            legacy_instructions: DEFAULT_LEGACY_INSTRUCTIONS.to_string(),
            get_current_time_criterion: DEFAULT_GET_CURRENT_TIME_CRITERION.to_string(),
            delegate_background_unified_criterion: DEFAULT_DELEGATE_BACKGROUND_UNIFIED_CRITERION
                .to_string(),
            delegate_background_legacy_criterion: DEFAULT_DELEGATE_BACKGROUND_LEGACY_CRITERION
                .to_string(),
            cancel_background_task_criterion: DEFAULT_CANCEL_BACKGROUND_TASK_CRITERION.to_string(),
            custom_tool_criteria: BTreeMap::new(),
            request_tool_trigger_description: DEFAULT_REQUEST_TOOL_TRIGGER_DESCRIPTION.to_string(),
            post_arbitrate_tool_descriptions,
            max_criterion_chars: MAX_CRITERION_CHARS,
            max_user_utterance_chars: MAX_USER_UTTERANCE_CHARS,
            max_history_snippets: MAX_HISTORY_SNIPPETS,
            max_history_snippet_chars: MAX_HISTORY_SNIPPET_CHARS,
        }
    }
}

/// Group 4: `ClauseAudio` TTS system prompt, Chinese prohibited boundary suffixes,
/// clause length budgets, and silence-trim / inter-clause pause parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClauseAudioPolicy {
    pub tts_system_prompt: String,
    pub prohibited_zh_two_char_suffixes: Vec<String>,
    pub prohibited_zh_single_char_suffixes: Vec<char>,
    pub first_clause_max_chars: usize,
    pub clause_max_chars: usize,
    pub escalation_first_clause_max_chars: usize,
    pub escalation_clause_max_chars: usize,
    pub min_first_clause_chars: usize,
    pub min_clause_chars: usize,
    pub max_turn_text_tokens: usize,
    pub max_frames_per_clause: usize,
    pub silence_thresh_db: f32,
    pub edge_pad_ms: f32,
    pub fade_ms: f32,
    pub comma_pause_ms: usize,
    pub sentence_pause_ms: usize,
    pub max_pause_ms: usize,
    pub filler_crossfade_ms: f32,
}

impl Default for ClauseAudioPolicy {
    fn default() -> Self {
        let cfg = ClauseAudioConfig::default();
        Self {
            tts_system_prompt: P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT.to_string(),
            prohibited_zh_two_char_suffixes: DEFAULT_PROHIBITED_ZH_TWO_CHAR_SUFFIXES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            prohibited_zh_single_char_suffixes: DEFAULT_PROHIBITED_ZH_SINGLE_CHAR_SUFFIXES.to_vec(),
            first_clause_max_chars: DEFAULT_FIRST_CLAUSE_MAX_CHARS,
            clause_max_chars: DEFAULT_CLAUSE_MAX_CHARS,
            escalation_first_clause_max_chars: DEFAULT_ESCALATION_FIRST_CLAUSE_MAX_CHARS,
            escalation_clause_max_chars: DEFAULT_ESCALATION_CLAUSE_MAX_CHARS,
            min_first_clause_chars: DEFAULT_MIN_FIRST_CLAUSE_CHARS,
            min_clause_chars: DEFAULT_MIN_CLAUSE_CHARS,
            max_turn_text_tokens: cfg.max_turn_text_tokens,
            max_frames_per_clause: cfg.max_frames_per_clause,
            silence_thresh_db: cfg.silence_thresh_db,
            edge_pad_ms: cfg.edge_pad_ms,
            fade_ms: cfg.fade_ms,
            comma_pause_ms: DEFAULT_COMMA_PAUSE_MS,
            sentence_pause_ms: DEFAULT_SENTENCE_PAUSE_MS,
            max_pause_ms: MAX_INTER_CLAUSE_PAUSE_MS,
            filler_crossfade_ms: DEFAULT_FILLER_CROSSFADE_MS,
        }
    }
}

impl ClauseAudioPolicy {
    /// Converts this policy into a runtime [`ClauseAudioConfig`].
    pub fn to_clause_audio_config(&self) -> ClauseAudioConfig {
        ClauseAudioConfig {
            first_clause_max_chars: self.first_clause_max_chars,
            clause_max_chars: self.clause_max_chars,
            min_clause_chars: self.min_clause_chars,
            max_turn_text_tokens: self.max_turn_text_tokens,
            max_frames_per_clause: self.max_frames_per_clause,
            silence_thresh_db: self.silence_thresh_db,
            edge_pad_ms: self.edge_pad_ms,
            fade_ms: self.fade_ms,
            comma_pause_ms: self.comma_pause_ms,
            sentence_pause_ms: self.sentence_pause_ms,
            max_pause_ms: self.max_pause_ms,
        }
    }

    /// Converts this policy into the local-2B [`ClauseSplitPolicy`].
    pub fn to_local_split_policy(&self) -> ClauseSplitPolicy {
        ClauseSplitPolicy {
            first_clause_max_chars: self.first_clause_max_chars.max(MIN_FIRST_CLAUSE_MAX_CHARS),
            clause_max_chars: self.clause_max_chars.max(MIN_CLAUSE_MAX_CHARS),
            min_first_clause_chars: self.min_first_clause_chars,
            min_clause_chars: self.min_clause_chars,
            allow_newline_strong_break: false,
        }
    }

    /// Converts this policy into the foreground `Model escalation` [`ClauseSplitPolicy`].
    pub fn to_escalation_split_policy(&self) -> ClauseSplitPolicy {
        ClauseSplitPolicy {
            first_clause_max_chars: self
                .escalation_first_clause_max_chars
                .max(MIN_FIRST_CLAUSE_MAX_CHARS),
            clause_max_chars: self.escalation_clause_max_chars.max(MIN_CLAUSE_MAX_CHARS),
            min_first_clause_chars: self.min_first_clause_chars,
            min_clause_chars: self.min_clause_chars,
            allow_newline_strong_break: true,
        }
    }

    /// Returns `true` when `trimmed` ends with a configured Chinese prohibited boundary suffix.
    pub fn ends_with_prohibited_zh_boundary(&self, trimmed: &str) -> bool {
        if self
            .prohibited_zh_two_char_suffixes
            .iter()
            .any(|suffix| !suffix.is_empty() && trimmed.ends_with(suffix.as_str()))
        {
            return true;
        }
        trimmed
            .chars()
            .last()
            .is_some_and(|ch| self.prohibited_zh_single_char_suffixes.contains(&ch))
    }
}

/// Group 5: `Backend delegation` and `Session summary` system prompts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendPolicy {
    pub delegation_system_prompt: String,
    pub session_summary_system_prompt: String,
    pub max_history_turns: usize,
}

impl Default for BackendPolicy {
    fn default() -> Self {
        Self {
            delegation_system_prompt: BACKEND_DELEGATION_SYSTEM_PROMPT.to_string(),
            session_summary_system_prompt: SESSION_SUMMARY_SYSTEM_PROMPT.to_string(),
            max_history_turns: MAX_BACKEND_HISTORY_TURNS,
        }
    }
}

/// Group 6a: Side-chain backchannel phrases, gain attenuation, and silence/duration trimming rules.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BackchannelPolicy {
    pub phrases: Vec<String>,
    pub gain_db: f32,
    pub max_duration_ms: usize,
    pub silence_thresh_db: f32,
    pub edge_pad_ms: f32,
    pub fade_in_ms: f32,
    pub fade_out_ms: f32,
}

impl Default for BackchannelPolicy {
    fn default() -> Self {
        Self {
            phrases: BACKCHANNEL_PHRASES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            gain_db: BACKCHANNEL_GAIN_DB,
            max_duration_ms: BACKCHANNEL_MAX_DURATION_MS,
            silence_thresh_db: -42.0,
            edge_pad_ms: 15.0,
            fade_in_ms: 15.0,
            fade_out_ms: 20.0,
        }
    }
}

impl BackchannelPolicy {
    /// Linear amplitude multiplier corresponding to `gain_db` (`10^(gain_db / 20)`).
    #[inline]
    pub fn gain_linear(&self) -> f32 {
        10.0_f32.powf(self.gain_db / 20.0)
    }
}

/// Group 6b: Pre-warmed tool & thinking filler phrase pools and acoustic tail-trimming rules.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FillerPolicy {
    pub tool_phrases: Vec<String>,
    pub thinking_phrases: Vec<String>,
    pub trim_leading_thresh_db: f32,
    pub trim_leading_pad_ms: f32,
    pub trim_trailing_thresh_db: f32,
    pub trim_trailing_pad_ms: f32,
    pub fade_in_ms: f32,
    pub fade_out_ms: f32,
}

impl Default for FillerPolicy {
    fn default() -> Self {
        Self {
            tool_phrases: TOOL_FILLER_PHRASES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            thinking_phrases: THINKING_FILLER_PHRASES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            trim_leading_thresh_db: -42.0,
            trim_leading_pad_ms: 15.0,
            trim_trailing_thresh_db: -38.0,
            trim_trailing_pad_ms: 10.0,
            fade_in_ms: 15.0,
            fade_out_ms: 35.0,
        }
    }
}

/// Fully resolved, serializable snapshot of all 6 Execution Harness policy groups and custom
/// pronunciation entries (with all external `*_file` references already resolved into content).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecutionHarnessSnapshot {
    pub schema_version: u32,
    pub name: String,
    pub description: String,
    pub dialogue: DialoguePolicy,
    pub model_escalation: ModelEscalationPolicy,
    pub tool_router: ToolRouterPolicy,
    pub clause_audio: ClauseAudioPolicy,
    pub backend: BackendPolicy,
    pub backchannel: BackchannelPolicy,
    pub fillers: FillerPolicy,
    pub pronunciation: BTreeMap<String, String>,
}

impl Default for ExecutionHarnessSnapshot {
    fn default() -> Self {
        Self {
            schema_version: EXECUTION_HARNESS_SCHEMA_VERSION,
            name: "builtin-default".to_string(),
            description: "Built-in zero-drift Execution Harness baseline".to_string(),
            dialogue: DialoguePolicy::default(),
            model_escalation: ModelEscalationPolicy::default(),
            tool_router: ToolRouterPolicy::default(),
            clause_audio: ClauseAudioPolicy::default(),
            backend: BackendPolicy::default(),
            backchannel: BackchannelPolicy::default(),
            fillers: FillerPolicy::default(),
            pronunciation: BTreeMap::new(),
        }
    }
}

/// Immutable, validated Execution Harness deep module.
///
/// Construct via [`ExecutionHarness::default`], [`ExecutionHarness::shared_default`],
/// [`ExecutionHarness::load_from_file`], [`ExecutionHarness::from_json_str`],
/// [`ExecutionHarness::from_json_str_with_base_dir`], or [`ExecutionHarness::from_snapshot`].
#[derive(Clone, Debug)]
pub struct ExecutionHarness {
    snapshot: ExecutionHarnessSnapshot,
    canonical_json: String,
    fingerprint: String,
    pronunciation_table: PronunciationTable,
    analytical_en_cues_lower: Vec<String>,
}

impl PartialEq for ExecutionHarness {
    fn eq(&self, other: &Self) -> bool {
        self.snapshot == other.snapshot && self.fingerprint == other.fingerprint
    }
}

impl Default for ExecutionHarness {
    fn default() -> Self {
        Self::from_snapshot(ExecutionHarnessSnapshot::default())
            .expect("built-in default ExecutionHarnessSnapshot must always be valid")
    }
}

impl ExecutionHarness {
    /// Returns a process-wide immutable `Arc<ExecutionHarness>` representing the zero-drift
    /// built-in baseline with zero per-call allocation.
    pub fn shared_default() -> Arc<Self> {
        static DEFAULT_HARNESS: OnceLock<Arc<ExecutionHarness>> = OnceLock::new();
        Arc::clone(DEFAULT_HARNESS.get_or_init(|| Arc::new(Self::default())))
    }

    /// Loads an Execution Harness from a local JSON file, resolving any `*_file` fields relative
    /// to the JSON file's parent directory with strict path-traversal and symlink-escape protection.
    pub fn load_from_file(
        path: impl AsRef<Path>,
    ) -> std::result::Result<Self, ExecutionHarnessError> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path).map_err(|e| ExecutionHarnessError::Io {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
        let base_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        Self::from_json_str_with_base_dir(&raw, Some(base_dir))
    }

    /// Parses a partial JSON overlay without an external base directory. Any `*_file` reference
    /// will be rejected with a structured validation error.
    pub fn from_json_str(raw: &str) -> std::result::Result<Self, ExecutionHarnessError> {
        Self::from_json_str_with_base_dir(raw, None)
    }

    /// Parses a partial JSON overlay, resolving any `*_file` fields relative to `base_dir`.
    pub fn from_json_str_with_base_dir(
        raw: &str,
        base_dir: Option<&Path>,
    ) -> std::result::Result<Self, ExecutionHarnessError> {
        let overlay: RawExecutionHarnessOverlay =
            serde_json::from_str(raw).map_err(|e| ExecutionHarnessError::JsonParse {
                message: e.to_string(),
            })?;
        let snapshot = overlay.resolve(base_dir)?;
        Self::from_snapshot(snapshot)
    }

    /// Validates a fully materialized [`ExecutionHarnessSnapshot`], canonicalizes numeric
    /// fields, compiles the [`PronunciationTable`], and computes its deterministic SHA-256
    /// content fingerprint.
    pub fn from_snapshot(
        mut snapshot: ExecutionHarnessSnapshot,
    ) -> std::result::Result<Self, ExecutionHarnessError> {
        canonicalize_snapshot(&mut snapshot);
        validate_snapshot(&snapshot)?;

        let canonical_json =
            serde_json::to_string(&snapshot).map_err(|e| ExecutionHarnessError::JsonParse {
                message: format!("serialize canonical execution harness snapshot: {e}"),
            })?;
        let fingerprint = sha256_hex(canonical_json.as_bytes());
        let pronunciation_table = if snapshot.pronunciation.is_empty() {
            PronunciationTable::new()
        } else {
            PronunciationTable::from_pairs(
                snapshot
                    .pronunciation
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone())),
            )
        };
        let analytical_en_cues_lower = snapshot
            .model_escalation
            .context_classifier
            .analytical_en_cues
            .iter()
            .map(|c| c.to_ascii_lowercase())
            .collect();

        Ok(Self {
            snapshot,
            canonical_json,
            fingerprint,
            pronunciation_table,
            analytical_en_cues_lower,
        })
    }

    /// Returns the immutable, fully resolved serializable snapshot.
    pub fn snapshot(&self) -> &ExecutionHarnessSnapshot {
        &self.snapshot
    }

    /// Returns the deterministic canonical JSON encoding used to derive [`Self::fingerprint`].
    pub fn canonical_json(&self) -> &str {
        &self.canonical_json
    }

    /// Returns the deterministic lowercase 64-hex-character SHA-256 content fingerprint.
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Returns a compact 12-hex-character prefix of [`Self::fingerprint`] for log lines.
    pub fn short_fingerprint(&self) -> &str {
        &self.fingerprint[..12.min(self.fingerprint.len())]
    }

    pub fn schema_version(&self) -> u32 {
        self.snapshot.schema_version
    }

    pub fn name(&self) -> &str {
        &self.snapshot.name
    }

    pub fn description(&self) -> &str {
        &self.snapshot.description
    }

    pub fn dialogue(&self) -> &DialoguePolicy {
        &self.snapshot.dialogue
    }

    pub fn model_escalation(&self) -> &ModelEscalationPolicy {
        &self.snapshot.model_escalation
    }

    pub fn tool_router(&self) -> &ToolRouterPolicy {
        &self.snapshot.tool_router
    }

    pub fn clause_audio(&self) -> &ClauseAudioPolicy {
        &self.snapshot.clause_audio
    }

    pub fn backend(&self) -> &BackendPolicy {
        &self.snapshot.backend
    }

    pub fn backchannel(&self) -> &BackchannelPolicy {
        &self.snapshot.backchannel
    }

    pub fn fillers(&self) -> &FillerPolicy {
        &self.snapshot.fillers
    }

    pub fn pronunciation_table(&self) -> &PronunciationTable {
        &self.pronunciation_table
    }

    pub(crate) fn analytical_en_cues_lower(&self) -> &[String] {
        &self.analytical_en_cues_lower
    }

    /// Convenience helper applying [`Self::pronunciation_table`] (zero-overhead when empty)
    /// followed by built-in spoken symbol normalization.
    pub fn normalize_for_spoken_tts(&self, text: &str) -> String {
        let table = if self.pronunciation_table.is_empty() {
            None
        } else {
            Some(&self.pronunciation_table)
        };
        normalize_for_spoken_tts_with_table(text, table)
    }

    /// Convenience helper checking Chinese prohibited clause-ending boundaries against this harness.
    pub fn ends_with_prohibited_zh_boundary(&self, trimmed: &str) -> bool {
        self.snapshot
            .clause_audio
            .ends_with_prohibited_zh_boundary(trimmed)
    }

    /// Convenience helper building the runtime [`ClauseAudioConfig`] from this harness.
    pub fn clause_audio_config(&self) -> ClauseAudioConfig {
        self.snapshot.clause_audio.to_clause_audio_config()
    }

    /// Convenience helper building the foreground escalation [`ClauseSplitPolicy`] from this harness.
    pub fn escalation_clause_split_policy(&self) -> ClauseSplitPolicy {
        self.snapshot.clause_audio.to_escalation_split_policy()
    }
}

// ---------------------------------------------------------------------------
// Raw partial JSON overlay & safe external `*_file` resolution
// ---------------------------------------------------------------------------

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawExecutionHarnessOverlay {
    schema_version: Option<u32>,
    name: Option<String>,
    description: Option<String>,
    dialogue: Option<RawDialogueOverlay>,
    model_escalation: Option<RawModelEscalationOverlay>,
    tool_router: Option<RawToolRouterOverlay>,
    clause_audio: Option<RawClauseAudioOverlay>,
    backend: Option<RawBackendOverlay>,
    backchannel: Option<RawBackchannelOverlay>,
    fillers: Option<RawFillerOverlay>,
    pronunciation: Option<RawPronunciationOverlay>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawDialogueOverlay {
    qa_system_prompt: Option<String>,
    qa_system_prompt_file: Option<String>,
    qa_tools_system_prompt: Option<String>,
    qa_tools_system_prompt_file: Option<String>,
    asr_system_prompt: Option<String>,
    asr_system_prompt_file: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawContextDirectivesOverlay {
    urgent_follow_up: Option<String>,
    urgent_follow_up_file: Option<String>,
    analytical: Option<String>,
    analytical_file: Option<String>,
    casual: Option<String>,
    casual_file: Option<String>,
    low_energy: Option<String>,
    low_energy_file: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawContextClassifierOverlay {
    urgent_followup_cues: Option<Vec<String>>,
    analytical_zh_cues: Option<Vec<String>>,
    analytical_en_cues: Option<Vec<String>>,
    min_audio_sec_for_cps: Option<f32>,
    analytical_min_visible_chars: Option<usize>,
    urgent_cue_max_visible_chars: Option<usize>,
    urgent_burst_min_visible_chars: Option<usize>,
    urgent_burst_max_visible_chars: Option<usize>,
    urgent_burst_min_audio_ms: Option<u64>,
    urgent_burst_min_cps: Option<f32>,
    urgent_burst_min_rms_db: Option<f32>,
    low_energy_slow_max_rms_db: Option<f32>,
    low_energy_slow_min_audio_ms: Option<u64>,
    low_energy_slow_max_cps: Option<f32>,
    low_energy_very_soft_max_rms_db: Option<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawModelEscalationOverlay {
    system_prompt: Option<String>,
    system_prompt_file: Option<String>,
    post_barge_in_directive: Option<String>,
    post_barge_in_directive_file: Option<String>,
    max_history_turns: Option<usize>,
    context_directives: Option<RawContextDirectivesOverlay>,
    context_classifier: Option<RawContextClassifierOverlay>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawToolRouterOverlay {
    front_direct_criterion: Option<String>,
    escalate_foreground_criterion: Option<String>,
    none_criterion: Option<String>,
    unified_instructions_with_escalation: Option<String>,
    unified_instructions_with_escalation_file: Option<String>,
    unified_instructions_without_escalation: Option<String>,
    unified_instructions_without_escalation_file: Option<String>,
    legacy_instructions: Option<String>,
    legacy_instructions_file: Option<String>,
    get_current_time_criterion: Option<String>,
    delegate_background_unified_criterion: Option<String>,
    delegate_background_legacy_criterion: Option<String>,
    cancel_background_task_criterion: Option<String>,
    custom_tool_criteria: Option<BTreeMap<String, String>>,
    request_tool_trigger_description: Option<String>,
    request_tool_trigger_description_file: Option<String>,
    post_arbitrate_tool_descriptions: Option<BTreeMap<String, String>>,
    max_criterion_chars: Option<usize>,
    max_user_utterance_chars: Option<usize>,
    max_history_snippets: Option<usize>,
    max_history_snippet_chars: Option<usize>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawClauseAudioOverlay {
    tts_system_prompt: Option<String>,
    tts_system_prompt_file: Option<String>,
    prohibited_zh_two_char_suffixes: Option<Vec<String>>,
    prohibited_zh_single_char_suffixes: Option<Vec<char>>,
    first_clause_max_chars: Option<usize>,
    clause_max_chars: Option<usize>,
    escalation_first_clause_max_chars: Option<usize>,
    escalation_clause_max_chars: Option<usize>,
    min_first_clause_chars: Option<usize>,
    min_clause_chars: Option<usize>,
    max_turn_text_tokens: Option<usize>,
    max_frames_per_clause: Option<usize>,
    silence_thresh_db: Option<f32>,
    edge_pad_ms: Option<f32>,
    fade_ms: Option<f32>,
    comma_pause_ms: Option<usize>,
    sentence_pause_ms: Option<usize>,
    max_pause_ms: Option<usize>,
    filler_crossfade_ms: Option<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawBackendOverlay {
    delegation_system_prompt: Option<String>,
    delegation_system_prompt_file: Option<String>,
    session_summary_system_prompt: Option<String>,
    session_summary_system_prompt_file: Option<String>,
    max_history_turns: Option<usize>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawBackchannelOverlay {
    phrases: Option<Vec<String>>,
    gain_db: Option<f32>,
    max_duration_ms: Option<usize>,
    silence_thresh_db: Option<f32>,
    edge_pad_ms: Option<f32>,
    fade_in_ms: Option<f32>,
    fade_out_ms: Option<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawFillerOverlay {
    tool_phrases: Option<Vec<String>>,
    thinking_phrases: Option<Vec<String>>,
    trim_leading_thresh_db: Option<f32>,
    trim_leading_pad_ms: Option<f32>,
    trim_trailing_thresh_db: Option<f32>,
    trim_trailing_pad_ms: Option<f32>,
    fade_in_ms: Option<f32>,
    fade_out_ms: Option<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawPronunciationOverlay {
    entries: Option<BTreeMap<String, String>>,
    entries_file: Option<String>,
}

impl RawExecutionHarnessOverlay {
    fn resolve(
        self,
        base_dir: Option<&Path>,
    ) -> std::result::Result<ExecutionHarnessSnapshot, ExecutionHarnessError> {
        let mut snap = ExecutionHarnessSnapshot::default();
        if let Some(v) = self.schema_version {
            snap.schema_version = v;
        }
        if let Some(v) = self.name {
            snap.name = v;
        }
        if let Some(v) = self.description {
            snap.description = v;
        }

        if let Some(d) = self.dialogue {
            apply_text_or_file(
                &mut snap.dialogue.qa_system_prompt,
                d.qa_system_prompt,
                d.qa_system_prompt_file,
                "dialogue.qa_system_prompt",
                base_dir,
            )?;
            apply_text_or_file(
                &mut snap.dialogue.qa_tools_system_prompt,
                d.qa_tools_system_prompt,
                d.qa_tools_system_prompt_file,
                "dialogue.qa_tools_system_prompt",
                base_dir,
            )?;
            apply_text_or_file(
                &mut snap.dialogue.asr_system_prompt,
                d.asr_system_prompt,
                d.asr_system_prompt_file,
                "dialogue.asr_system_prompt",
                base_dir,
            )?;
        }

        if let Some(me) = self.model_escalation {
            apply_text_or_file(
                &mut snap.model_escalation.system_prompt,
                me.system_prompt,
                me.system_prompt_file,
                "model_escalation.system_prompt",
                base_dir,
            )?;
            apply_text_or_file(
                &mut snap.model_escalation.post_barge_in_directive,
                me.post_barge_in_directive,
                me.post_barge_in_directive_file,
                "model_escalation.post_barge_in_directive",
                base_dir,
            )?;
            if let Some(v) = me.max_history_turns {
                snap.model_escalation.max_history_turns = v;
            }
            if let Some(cd) = me.context_directives {
                apply_text_or_file(
                    &mut snap.model_escalation.context_directives.urgent_follow_up,
                    cd.urgent_follow_up,
                    cd.urgent_follow_up_file,
                    "model_escalation.context_directives.urgent_follow_up",
                    base_dir,
                )?;
                apply_text_or_file(
                    &mut snap.model_escalation.context_directives.analytical,
                    cd.analytical,
                    cd.analytical_file,
                    "model_escalation.context_directives.analytical",
                    base_dir,
                )?;
                apply_text_or_file(
                    &mut snap.model_escalation.context_directives.casual,
                    cd.casual,
                    cd.casual_file,
                    "model_escalation.context_directives.casual",
                    base_dir,
                )?;
                apply_text_or_file(
                    &mut snap.model_escalation.context_directives.low_energy,
                    cd.low_energy,
                    cd.low_energy_file,
                    "model_escalation.context_directives.low_energy",
                    base_dir,
                )?;
            }
            if let Some(cc) = me.context_classifier {
                let target = &mut snap.model_escalation.context_classifier;
                if let Some(v) = cc.urgent_followup_cues {
                    target.urgent_followup_cues = v;
                }
                if let Some(v) = cc.analytical_zh_cues {
                    target.analytical_zh_cues = v;
                }
                if let Some(v) = cc.analytical_en_cues {
                    target.analytical_en_cues = v;
                }
                if let Some(v) = cc.min_audio_sec_for_cps {
                    target.min_audio_sec_for_cps = v;
                }
                if let Some(v) = cc.analytical_min_visible_chars {
                    target.analytical_min_visible_chars = v;
                }
                if let Some(v) = cc.urgent_cue_max_visible_chars {
                    target.urgent_cue_max_visible_chars = v;
                }
                if let Some(v) = cc.urgent_burst_min_visible_chars {
                    target.urgent_burst_min_visible_chars = v;
                }
                if let Some(v) = cc.urgent_burst_max_visible_chars {
                    target.urgent_burst_max_visible_chars = v;
                }
                if let Some(v) = cc.urgent_burst_min_audio_ms {
                    target.urgent_burst_min_audio_ms = v;
                }
                if let Some(v) = cc.urgent_burst_min_cps {
                    target.urgent_burst_min_cps = v;
                }
                if let Some(v) = cc.urgent_burst_min_rms_db {
                    target.urgent_burst_min_rms_db = v;
                }
                if let Some(v) = cc.low_energy_slow_max_rms_db {
                    target.low_energy_slow_max_rms_db = v;
                }
                if let Some(v) = cc.low_energy_slow_min_audio_ms {
                    target.low_energy_slow_min_audio_ms = v;
                }
                if let Some(v) = cc.low_energy_slow_max_cps {
                    target.low_energy_slow_max_cps = v;
                }
                if let Some(v) = cc.low_energy_very_soft_max_rms_db {
                    target.low_energy_very_soft_max_rms_db = v;
                }
            }
        }

        if let Some(tr) = self.tool_router {
            if let Some(v) = tr.front_direct_criterion {
                snap.tool_router.front_direct_criterion = v;
            }
            if let Some(v) = tr.escalate_foreground_criterion {
                snap.tool_router.escalate_foreground_criterion = v;
            }
            if let Some(v) = tr.none_criterion {
                snap.tool_router.none_criterion = v;
            }
            apply_text_or_file(
                &mut snap.tool_router.unified_instructions_with_escalation,
                tr.unified_instructions_with_escalation,
                tr.unified_instructions_with_escalation_file,
                "tool_router.unified_instructions_with_escalation",
                base_dir,
            )?;
            apply_text_or_file(
                &mut snap.tool_router.unified_instructions_without_escalation,
                tr.unified_instructions_without_escalation,
                tr.unified_instructions_without_escalation_file,
                "tool_router.unified_instructions_without_escalation",
                base_dir,
            )?;
            apply_text_or_file(
                &mut snap.tool_router.legacy_instructions,
                tr.legacy_instructions,
                tr.legacy_instructions_file,
                "tool_router.legacy_instructions",
                base_dir,
            )?;
            if let Some(v) = tr.get_current_time_criterion {
                snap.tool_router.get_current_time_criterion = v;
            }
            if let Some(v) = tr.delegate_background_unified_criterion {
                snap.tool_router.delegate_background_unified_criterion = v;
            }
            if let Some(v) = tr.delegate_background_legacy_criterion {
                snap.tool_router.delegate_background_legacy_criterion = v;
            }
            if let Some(v) = tr.cancel_background_task_criterion {
                snap.tool_router.cancel_background_task_criterion = v;
            }
            if let Some(v) = tr.custom_tool_criteria {
                snap.tool_router.custom_tool_criteria = v;
            }
            apply_text_or_file(
                &mut snap.tool_router.request_tool_trigger_description,
                tr.request_tool_trigger_description,
                tr.request_tool_trigger_description_file,
                "tool_router.request_tool_trigger_description",
                base_dir,
            )?;
            if let Some(overrides) = tr.post_arbitrate_tool_descriptions {
                for (k, v) in overrides {
                    snap.tool_router
                        .post_arbitrate_tool_descriptions
                        .insert(k, v);
                }
            }
            if let Some(v) = tr.max_criterion_chars {
                snap.tool_router.max_criterion_chars = v;
            }
            if let Some(v) = tr.max_user_utterance_chars {
                snap.tool_router.max_user_utterance_chars = v;
            }
            if let Some(v) = tr.max_history_snippets {
                snap.tool_router.max_history_snippets = v;
            }
            if let Some(v) = tr.max_history_snippet_chars {
                snap.tool_router.max_history_snippet_chars = v;
            }
        }

        if let Some(ca) = self.clause_audio {
            apply_text_or_file(
                &mut snap.clause_audio.tts_system_prompt,
                ca.tts_system_prompt,
                ca.tts_system_prompt_file,
                "clause_audio.tts_system_prompt",
                base_dir,
            )?;
            if let Some(v) = ca.prohibited_zh_two_char_suffixes {
                snap.clause_audio.prohibited_zh_two_char_suffixes = v;
            }
            if let Some(v) = ca.prohibited_zh_single_char_suffixes {
                snap.clause_audio.prohibited_zh_single_char_suffixes = v;
            }
            if let Some(v) = ca.first_clause_max_chars {
                snap.clause_audio.first_clause_max_chars = v;
            }
            if let Some(v) = ca.clause_max_chars {
                snap.clause_audio.clause_max_chars = v;
            }
            if let Some(v) = ca.escalation_first_clause_max_chars {
                snap.clause_audio.escalation_first_clause_max_chars = v;
            }
            if let Some(v) = ca.escalation_clause_max_chars {
                snap.clause_audio.escalation_clause_max_chars = v;
            }
            if let Some(v) = ca.min_first_clause_chars {
                snap.clause_audio.min_first_clause_chars = v;
            }
            if let Some(v) = ca.min_clause_chars {
                snap.clause_audio.min_clause_chars = v;
            }
            if let Some(v) = ca.max_turn_text_tokens {
                snap.clause_audio.max_turn_text_tokens = v;
            }
            if let Some(v) = ca.max_frames_per_clause {
                snap.clause_audio.max_frames_per_clause = v;
            }
            if let Some(v) = ca.silence_thresh_db {
                snap.clause_audio.silence_thresh_db = v;
            }
            if let Some(v) = ca.edge_pad_ms {
                snap.clause_audio.edge_pad_ms = v;
            }
            if let Some(v) = ca.fade_ms {
                snap.clause_audio.fade_ms = v;
            }
            if let Some(v) = ca.comma_pause_ms {
                snap.clause_audio.comma_pause_ms = v;
            }
            if let Some(v) = ca.sentence_pause_ms {
                snap.clause_audio.sentence_pause_ms = v;
            }
            if let Some(v) = ca.max_pause_ms {
                snap.clause_audio.max_pause_ms = v;
            }
            if let Some(v) = ca.filler_crossfade_ms {
                snap.clause_audio.filler_crossfade_ms = v;
            }
        }

        if let Some(be) = self.backend {
            apply_text_or_file(
                &mut snap.backend.delegation_system_prompt,
                be.delegation_system_prompt,
                be.delegation_system_prompt_file,
                "backend.delegation_system_prompt",
                base_dir,
            )?;
            apply_text_or_file(
                &mut snap.backend.session_summary_system_prompt,
                be.session_summary_system_prompt,
                be.session_summary_system_prompt_file,
                "backend.session_summary_system_prompt",
                base_dir,
            )?;
            if let Some(v) = be.max_history_turns {
                snap.backend.max_history_turns = v;
            }
        }

        if let Some(bc) = self.backchannel {
            if let Some(v) = bc.phrases {
                snap.backchannel.phrases = v;
            }
            if let Some(v) = bc.gain_db {
                snap.backchannel.gain_db = v;
            }
            if let Some(v) = bc.max_duration_ms {
                snap.backchannel.max_duration_ms = v;
            }
            if let Some(v) = bc.silence_thresh_db {
                snap.backchannel.silence_thresh_db = v;
            }
            if let Some(v) = bc.edge_pad_ms {
                snap.backchannel.edge_pad_ms = v;
            }
            if let Some(v) = bc.fade_in_ms {
                snap.backchannel.fade_in_ms = v;
            }
            if let Some(v) = bc.fade_out_ms {
                snap.backchannel.fade_out_ms = v;
            }
        }

        if let Some(fl) = self.fillers {
            if let Some(v) = fl.tool_phrases {
                snap.fillers.tool_phrases = v;
            }
            if let Some(v) = fl.thinking_phrases {
                snap.fillers.thinking_phrases = v;
            }
            if let Some(v) = fl.trim_leading_thresh_db {
                snap.fillers.trim_leading_thresh_db = v;
            }
            if let Some(v) = fl.trim_leading_pad_ms {
                snap.fillers.trim_leading_pad_ms = v;
            }
            if let Some(v) = fl.trim_trailing_thresh_db {
                snap.fillers.trim_trailing_thresh_db = v;
            }
            if let Some(v) = fl.trim_trailing_pad_ms {
                snap.fillers.trim_trailing_pad_ms = v;
            }
            if let Some(v) = fl.fade_in_ms {
                snap.fillers.fade_in_ms = v;
            }
            if let Some(v) = fl.fade_out_ms {
                snap.fillers.fade_out_ms = v;
            }
        }

        if let Some(pr) = self.pronunciation {
            if let Some(file_rel) = pr.entries_file {
                let resolved_path =
                    resolve_confined_file("pronunciation.entries_file", &file_rel, base_dir)?;
                let raw =
                    fs::read_to_string(&resolved_path).map_err(|e| ExecutionHarnessError::Io {
                        path: resolved_path.clone(),
                        message: e.to_string(),
                    })?;
                let loaded = parse_pronunciation_file(&resolved_path, &raw)?;
                for (k, v) in loaded {
                    snap.pronunciation.insert(k, v);
                }
            }
            if let Some(inline) = pr.entries {
                for (k, v) in inline {
                    snap.pronunciation.insert(k, v);
                }
            }
        }

        Ok(snap)
    }
}

fn apply_text_or_file(
    target: &mut String,
    inline: Option<String>,
    file_rel: Option<String>,
    field: &str,
    base_dir: Option<&Path>,
) -> std::result::Result<(), ExecutionHarnessError> {
    match (inline, file_rel) {
        (Some(_), Some(_)) => Err(ExecutionHarnessError::Validation {
            field: field.to_string(),
            reason: format!("cannot specify both `{field}` and `{field}_file`"),
        }),
        (Some(val), None) => {
            *target = val;
            Ok(())
        }
        (None, Some(rel)) => {
            let file_field = format!("{field}_file");
            let resolved_path = resolve_confined_file(&file_field, &rel, base_dir)?;
            let contents =
                fs::read_to_string(&resolved_path).map_err(|e| ExecutionHarnessError::Io {
                    path: resolved_path,
                    message: e.to_string(),
                })?;
            *target = contents.trim().to_string();
            Ok(())
        }
        (None, None) => Ok(()),
    }
}

/// Resolves a relative file reference strictly confined to `base_dir`, rejecting absolute paths,
/// parent directory traversal (`..`), missing base directories, missing files, and symlink escapes.
fn resolve_confined_file(
    field: &str,
    rel_path: &str,
    base_dir: Option<&Path>,
) -> std::result::Result<PathBuf, ExecutionHarnessError> {
    let trimmed = rel_path.trim();
    if trimmed.is_empty() {
        return Err(ExecutionHarnessError::Validation {
            field: field.to_string(),
            reason: "external file path must not be empty".to_string(),
        });
    }
    let Some(base) = base_dir else {
        return Err(ExecutionHarnessError::Validation {
            field: field.to_string(),
            reason: format!(
                "external file reference {trimmed:?} requires a base directory (use load_from_file or from_json_str_with_base_dir)"
            ),
        });
    };

    let rel = Path::new(trimmed);
    if rel.is_absolute() {
        return Err(ExecutionHarnessError::PathTraversal {
            field: field.to_string(),
            path: trimmed.to_string(),
            reason: "absolute paths are forbidden".to_string(),
        });
    }
    for comp in rel.components() {
        match comp {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ExecutionHarnessError::PathTraversal {
                    field: field.to_string(),
                    path: trimmed.to_string(),
                    reason: "path traversal outside base directory is forbidden".to_string(),
                });
            }
            Component::CurDir | Component::Normal(_) => {}
        }
    }

    let canonical_base = fs::canonicalize(base).map_err(|e| ExecutionHarnessError::Io {
        path: base.to_path_buf(),
        message: format!("canonicalize base dir: {e}"),
    })?;
    let joined = base.join(rel);
    let canonical_file = fs::canonicalize(&joined).map_err(|e| ExecutionHarnessError::Io {
        path: joined,
        message: e.to_string(),
    })?;
    if !canonical_file.starts_with(&canonical_base) {
        return Err(ExecutionHarnessError::PathTraversal {
            field: field.to_string(),
            path: trimmed.to_string(),
            reason: "resolved path escapes base directory (symlink escape)".to_string(),
        });
    }
    Ok(canonical_file)
}

fn parse_pronunciation_file(
    path: &Path,
    raw: &str,
) -> std::result::Result<BTreeMap<String, String>, ExecutionHarnessError> {
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        || raw.trim_start().starts_with('{');

    if is_json {
        let map: BTreeMap<String, String> =
            serde_json::from_str(raw).map_err(|e| ExecutionHarnessError::JsonParse {
                message: format!("pronunciation JSON {}: {e}", path.display()),
            })?;
        return Ok(map);
    }

    let mut out = BTreeMap::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            return Err(ExecutionHarnessError::Validation {
                field: "pronunciation.entries_file".to_string(),
                reason: format!(
                    "{}:{} expected `key=value` entry, got {:?}",
                    path.display(),
                    idx + 1,
                    trimmed
                ),
            });
        };
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() || val.is_empty() {
            return Err(ExecutionHarnessError::Validation {
                field: "pronunciation.entries_file".to_string(),
                reason: format!(
                    "{}:{} empty key or spoken replacement in {:?}",
                    path.display(),
                    idx + 1,
                    trimmed
                ),
            });
        }
        out.insert(key.to_string(), val.to_string());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Canonicalization & deterministic validation
// ---------------------------------------------------------------------------

#[inline]
fn canon_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn canonicalize_snapshot(snap: &mut ExecutionHarnessSnapshot) {
    let cc = &mut snap.model_escalation.context_classifier;
    cc.min_audio_sec_for_cps = canon_f32(cc.min_audio_sec_for_cps);
    cc.urgent_burst_min_cps = canon_f32(cc.urgent_burst_min_cps);
    cc.urgent_burst_min_rms_db = canon_f32(cc.urgent_burst_min_rms_db);
    cc.low_energy_slow_max_rms_db = canon_f32(cc.low_energy_slow_max_rms_db);
    cc.low_energy_slow_max_cps = canon_f32(cc.low_energy_slow_max_cps);
    cc.low_energy_very_soft_max_rms_db = canon_f32(cc.low_energy_very_soft_max_rms_db);

    let ca = &mut snap.clause_audio;
    ca.silence_thresh_db = canon_f32(ca.silence_thresh_db);
    ca.edge_pad_ms = canon_f32(ca.edge_pad_ms);
    ca.fade_ms = canon_f32(ca.fade_ms);
    ca.filler_crossfade_ms = canon_f32(ca.filler_crossfade_ms);

    let bc = &mut snap.backchannel;
    bc.gain_db = canon_f32(bc.gain_db);
    bc.silence_thresh_db = canon_f32(bc.silence_thresh_db);
    bc.edge_pad_ms = canon_f32(bc.edge_pad_ms);
    bc.fade_in_ms = canon_f32(bc.fade_in_ms);
    bc.fade_out_ms = canon_f32(bc.fade_out_ms);

    let fl = &mut snap.fillers;
    fl.trim_leading_thresh_db = canon_f32(fl.trim_leading_thresh_db);
    fl.trim_leading_pad_ms = canon_f32(fl.trim_leading_pad_ms);
    fl.trim_trailing_thresh_db = canon_f32(fl.trim_trailing_thresh_db);
    fl.trim_trailing_pad_ms = canon_f32(fl.trim_trailing_pad_ms);
    fl.fade_in_ms = canon_f32(fl.fade_in_ms);
    fl.fade_out_ms = canon_f32(fl.fade_out_ms);
}

fn require_non_empty(field: &str, value: &str) -> std::result::Result<(), ExecutionHarnessError> {
    if value.trim().is_empty() {
        return Err(ExecutionHarnessError::Validation {
            field: field.to_string(),
            reason: "must not be empty or whitespace-only".to_string(),
        });
    }
    Ok(())
}

fn require_non_empty_list(
    field: &str,
    items: &[String],
) -> std::result::Result<(), ExecutionHarnessError> {
    if items.is_empty() {
        return Err(ExecutionHarnessError::Validation {
            field: field.to_string(),
            reason: "phrase/cue pool must not be empty".to_string(),
        });
    }
    for (idx, item) in items.iter().enumerate() {
        if item.trim().is_empty() {
            return Err(ExecutionHarnessError::Validation {
                field: format!("{field}[{idx}]"),
                reason: "entry must not be empty or whitespace-only".to_string(),
            });
        }
    }
    Ok(())
}

fn require_f32_range(
    field: &str,
    value: f32,
    min: f32,
    max: f32,
) -> std::result::Result<(), ExecutionHarnessError> {
    if !value.is_finite() || value < min || value > max {
        return Err(ExecutionHarnessError::Validation {
            field: field.to_string(),
            reason: format!("invalid value {value}: expected finite value in [{min}, {max}]"),
        });
    }
    Ok(())
}

fn require_usize_range(
    field: &str,
    value: usize,
    min: usize,
    max: usize,
) -> std::result::Result<(), ExecutionHarnessError> {
    if value < min || value > max {
        return Err(ExecutionHarnessError::Validation {
            field: field.to_string(),
            reason: format!("invalid value {value}: expected value in [{min}, {max}]"),
        });
    }
    Ok(())
}

fn require_u64_range(
    field: &str,
    value: u64,
    min: u64,
    max: u64,
) -> std::result::Result<(), ExecutionHarnessError> {
    if value < min || value > max {
        return Err(ExecutionHarnessError::Validation {
            field: field.to_string(),
            reason: format!("invalid value {value}: expected value in [{min}, {max}]"),
        });
    }
    Ok(())
}

fn validate_snapshot(
    snap: &ExecutionHarnessSnapshot,
) -> std::result::Result<(), ExecutionHarnessError> {
    if snap.schema_version != EXECUTION_HARNESS_SCHEMA_VERSION {
        return Err(ExecutionHarnessError::Validation {
            field: "schema_version".to_string(),
            reason: format!(
                "unsupported schema_version {}: expected {EXECUTION_HARNESS_SCHEMA_VERSION}",
                snap.schema_version
            ),
        });
    }

    // Group 1: Dialogue prompts.
    require_non_empty("dialogue.qa_system_prompt", &snap.dialogue.qa_system_prompt)?;
    require_non_empty(
        "dialogue.qa_tools_system_prompt",
        &snap.dialogue.qa_tools_system_prompt,
    )?;
    require_non_empty(
        "dialogue.asr_system_prompt",
        &snap.dialogue.asr_system_prompt,
    )?;

    // Group 2: Model escalation prompts, directives, lexicon, acoustic thresholds.
    let me = &snap.model_escalation;
    require_non_empty("model_escalation.system_prompt", &me.system_prompt)?;
    require_non_empty(
        "model_escalation.post_barge_in_directive",
        &me.post_barge_in_directive,
    )?;
    require_usize_range(
        "model_escalation.max_history_turns",
        me.max_history_turns,
        1,
        32,
    )?;
    require_non_empty(
        "model_escalation.context_directives.urgent_follow_up",
        &me.context_directives.urgent_follow_up,
    )?;
    require_non_empty(
        "model_escalation.context_directives.analytical",
        &me.context_directives.analytical,
    )?;
    require_non_empty(
        "model_escalation.context_directives.casual",
        &me.context_directives.casual,
    )?;
    require_non_empty(
        "model_escalation.context_directives.low_energy",
        &me.context_directives.low_energy,
    )?;

    let cc = &me.context_classifier;
    require_non_empty_list(
        "model_escalation.context_classifier.urgent_followup_cues",
        &cc.urgent_followup_cues,
    )?;
    require_non_empty_list(
        "model_escalation.context_classifier.analytical_zh_cues",
        &cc.analytical_zh_cues,
    )?;
    require_non_empty_list(
        "model_escalation.context_classifier.analytical_en_cues",
        &cc.analytical_en_cues,
    )?;
    require_f32_range(
        "model_escalation.context_classifier.min_audio_sec_for_cps",
        cc.min_audio_sec_for_cps,
        0.01,
        10.0,
    )?;
    require_usize_range(
        "model_escalation.context_classifier.analytical_min_visible_chars",
        cc.analytical_min_visible_chars,
        1,
        512,
    )?;
    require_usize_range(
        "model_escalation.context_classifier.urgent_cue_max_visible_chars",
        cc.urgent_cue_max_visible_chars,
        1,
        512,
    )?;
    require_usize_range(
        "model_escalation.context_classifier.urgent_burst_min_visible_chars",
        cc.urgent_burst_min_visible_chars,
        1,
        512,
    )?;
    require_usize_range(
        "model_escalation.context_classifier.urgent_burst_max_visible_chars",
        cc.urgent_burst_max_visible_chars,
        1,
        512,
    )?;
    if cc.urgent_burst_min_visible_chars > cc.urgent_burst_max_visible_chars {
        return Err(ExecutionHarnessError::Validation {
            field: "model_escalation.context_classifier.urgent_burst_min_visible_chars".to_string(),
            reason: format!(
                "min ({}) must be <= urgent_burst_max_visible_chars ({})",
                cc.urgent_burst_min_visible_chars, cc.urgent_burst_max_visible_chars
            ),
        });
    }
    require_u64_range(
        "model_escalation.context_classifier.urgent_burst_min_audio_ms",
        cc.urgent_burst_min_audio_ms,
        1,
        60_000,
    )?;
    require_f32_range(
        "model_escalation.context_classifier.urgent_burst_min_cps",
        cc.urgent_burst_min_cps,
        0.1,
        50.0,
    )?;
    require_f32_range(
        "model_escalation.context_classifier.urgent_burst_min_rms_db",
        cc.urgent_burst_min_rms_db,
        -120.0,
        0.0,
    )?;
    require_f32_range(
        "model_escalation.context_classifier.low_energy_slow_max_rms_db",
        cc.low_energy_slow_max_rms_db,
        -120.0,
        0.0,
    )?;
    require_u64_range(
        "model_escalation.context_classifier.low_energy_slow_min_audio_ms",
        cc.low_energy_slow_min_audio_ms,
        1,
        60_000,
    )?;
    require_f32_range(
        "model_escalation.context_classifier.low_energy_slow_max_cps",
        cc.low_energy_slow_max_cps,
        0.1,
        50.0,
    )?;
    require_f32_range(
        "model_escalation.context_classifier.low_energy_very_soft_max_rms_db",
        cc.low_energy_very_soft_max_rms_db,
        -120.0,
        0.0,
    )?;
    if cc.low_energy_very_soft_max_rms_db > cc.low_energy_slow_max_rms_db {
        return Err(ExecutionHarnessError::Validation {
            field: "model_escalation.context_classifier.low_energy_very_soft_max_rms_db"
                .to_string(),
            reason: format!(
                "very_soft_max_rms_db ({}) must be <= low_energy_slow_max_rms_db ({})",
                cc.low_energy_very_soft_max_rms_db, cc.low_energy_slow_max_rms_db
            ),
        });
    }
    if cc.low_energy_slow_max_rms_db >= cc.urgent_burst_min_rms_db {
        return Err(ExecutionHarnessError::Validation {
            field: "model_escalation.context_classifier.low_energy_slow_max_rms_db".to_string(),
            reason: format!(
                "low_energy_slow_max_rms_db ({}) must be strictly < urgent_burst_min_rms_db ({})",
                cc.low_energy_slow_max_rms_db, cc.urgent_burst_min_rms_db
            ),
        });
    }
    if cc.low_energy_slow_max_cps >= cc.urgent_burst_min_cps {
        return Err(ExecutionHarnessError::Validation {
            field: "model_escalation.context_classifier.low_energy_slow_max_cps".to_string(),
            reason: format!(
                "low_energy_slow_max_cps ({}) must be strictly < urgent_burst_min_cps ({})",
                cc.low_energy_slow_max_cps, cc.urgent_burst_min_cps
            ),
        });
    }

    // Group 3: Tool router criteria & instructions.
    let tr = &snap.tool_router;
    require_non_empty(
        "tool_router.front_direct_criterion",
        &tr.front_direct_criterion,
    )?;
    require_non_empty(
        "tool_router.escalate_foreground_criterion",
        &tr.escalate_foreground_criterion,
    )?;
    require_non_empty("tool_router.none_criterion", &tr.none_criterion)?;
    require_non_empty(
        "tool_router.unified_instructions_with_escalation",
        &tr.unified_instructions_with_escalation,
    )?;
    require_non_empty(
        "tool_router.unified_instructions_without_escalation",
        &tr.unified_instructions_without_escalation,
    )?;
    require_non_empty("tool_router.legacy_instructions", &tr.legacy_instructions)?;
    require_non_empty(
        "tool_router.get_current_time_criterion",
        &tr.get_current_time_criterion,
    )?;
    require_non_empty(
        "tool_router.delegate_background_unified_criterion",
        &tr.delegate_background_unified_criterion,
    )?;
    require_non_empty(
        "tool_router.delegate_background_legacy_criterion",
        &tr.delegate_background_legacy_criterion,
    )?;
    require_non_empty(
        "tool_router.cancel_background_task_criterion",
        &tr.cancel_background_task_criterion,
    )?;
    require_non_empty(
        "tool_router.request_tool_trigger_description",
        &tr.request_tool_trigger_description,
    )?;
    for (k, v) in &tr.custom_tool_criteria {
        if k.trim().is_empty() || v.trim().is_empty() {
            return Err(ExecutionHarnessError::Validation {
                field: "tool_router.custom_tool_criteria".to_string(),
                reason: format!("empty key or criterion value for entry ({k:?}, {v:?})"),
            });
        }
    }
    for (k, v) in &tr.post_arbitrate_tool_descriptions {
        if k.trim().is_empty() || v.trim().is_empty() {
            return Err(ExecutionHarnessError::Validation {
                field: "tool_router.post_arbitrate_tool_descriptions".to_string(),
                reason: format!("empty key or description for entry ({k:?}, {v:?})"),
            });
        }
    }
    require_usize_range(
        "tool_router.max_criterion_chars",
        tr.max_criterion_chars,
        8,
        512,
    )?;
    require_usize_range(
        "tool_router.max_user_utterance_chars",
        tr.max_user_utterance_chars,
        16,
        2048,
    )?;
    require_usize_range(
        "tool_router.max_history_snippets",
        tr.max_history_snippets,
        0,
        16,
    )?;
    require_usize_range(
        "tool_router.max_history_snippet_chars",
        tr.max_history_snippet_chars,
        8,
        512,
    )?;

    // Group 4: ClauseAudio TTS prompt, prohibited zh suffixes, and split/pause rules.
    let ca = &snap.clause_audio;
    require_non_empty("clause_audio.tts_system_prompt", &ca.tts_system_prompt)?;
    for (idx, suffix) in ca.prohibited_zh_two_char_suffixes.iter().enumerate() {
        if suffix.trim().is_empty() {
            return Err(ExecutionHarnessError::Validation {
                field: format!("clause_audio.prohibited_zh_two_char_suffixes[{idx}]"),
                reason: "suffix must not be empty or whitespace-only".to_string(),
            });
        }
    }
    for (idx, ch) in ca.prohibited_zh_single_char_suffixes.iter().enumerate() {
        if ch.is_whitespace() {
            return Err(ExecutionHarnessError::Validation {
                field: format!("clause_audio.prohibited_zh_single_char_suffixes[{idx}]"),
                reason: "suffix character must not be whitespace".to_string(),
            });
        }
    }
    require_usize_range(
        "clause_audio.first_clause_max_chars",
        ca.first_clause_max_chars,
        MIN_FIRST_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS,
    )?;
    require_usize_range(
        "clause_audio.clause_max_chars",
        ca.clause_max_chars,
        MIN_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS,
    )?;
    if ca.first_clause_max_chars > ca.clause_max_chars {
        return Err(ExecutionHarnessError::Validation {
            field: "clause_audio.first_clause_max_chars".to_string(),
            reason: format!(
                "first_clause_max_chars ({}) must be <= clause_max_chars ({})",
                ca.first_clause_max_chars, ca.clause_max_chars
            ),
        });
    }
    require_usize_range(
        "clause_audio.escalation_first_clause_max_chars",
        ca.escalation_first_clause_max_chars,
        MIN_FIRST_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS,
    )?;
    require_usize_range(
        "clause_audio.escalation_clause_max_chars",
        ca.escalation_clause_max_chars,
        MIN_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS,
    )?;
    if ca.escalation_first_clause_max_chars > ca.escalation_clause_max_chars {
        return Err(ExecutionHarnessError::Validation {
            field: "clause_audio.escalation_first_clause_max_chars".to_string(),
            reason: format!(
                "escalation_first_clause_max_chars ({}) must be <= escalation_clause_max_chars ({})",
                ca.escalation_first_clause_max_chars, ca.escalation_clause_max_chars
            ),
        });
    }
    require_usize_range(
        "clause_audio.min_first_clause_chars",
        ca.min_first_clause_chars,
        1,
        ca.first_clause_max_chars
            .min(ca.escalation_first_clause_max_chars),
    )?;
    require_usize_range(
        "clause_audio.min_clause_chars",
        ca.min_clause_chars,
        1,
        ca.clause_max_chars.min(ca.escalation_clause_max_chars),
    )?;
    require_usize_range(
        "clause_audio.max_turn_text_tokens",
        ca.max_turn_text_tokens,
        1,
        4096,
    )?;
    require_usize_range(
        "clause_audio.max_frames_per_clause",
        ca.max_frames_per_clause,
        1,
        2000,
    )?;
    require_f32_range(
        "clause_audio.silence_thresh_db",
        ca.silence_thresh_db,
        -100.0,
        -5.0,
    )?;
    require_f32_range("clause_audio.edge_pad_ms", ca.edge_pad_ms, 0.0, 500.0)?;
    require_f32_range("clause_audio.fade_ms", ca.fade_ms, 0.0, 200.0)?;
    require_usize_range(
        "clause_audio.max_pause_ms",
        ca.max_pause_ms,
        1,
        MAX_INTER_CLAUSE_PAUSE_MS,
    )?;
    if ca.comma_pause_ms > ca.max_pause_ms {
        return Err(ExecutionHarnessError::Validation {
            field: "clause_audio.comma_pause_ms".to_string(),
            reason: format!(
                "comma_pause_ms ({}) exceeds max_pause_ms ({})",
                ca.comma_pause_ms, ca.max_pause_ms
            ),
        });
    }
    if ca.sentence_pause_ms > ca.max_pause_ms {
        return Err(ExecutionHarnessError::Validation {
            field: "clause_audio.sentence_pause_ms".to_string(),
            reason: format!(
                "sentence_pause_ms ({}) exceeds max_pause_ms ({})",
                ca.sentence_pause_ms, ca.max_pause_ms
            ),
        });
    }
    require_f32_range(
        "clause_audio.filler_crossfade_ms",
        ca.filler_crossfade_ms,
        0.0,
        500.0,
    )?;

    // Group 5: Backend delegation & session summary prompts.
    require_non_empty(
        "backend.delegation_system_prompt",
        &snap.backend.delegation_system_prompt,
    )?;
    require_non_empty(
        "backend.session_summary_system_prompt",
        &snap.backend.session_summary_system_prompt,
    )?;
    require_usize_range(
        "backend.max_history_turns",
        snap.backend.max_history_turns,
        1,
        32,
    )?;

    // Group 6a: Side-chain backchannel phrases & acoustic trimming.
    let bc = &snap.backchannel;
    require_non_empty_list("backchannel.phrases", &bc.phrases)?;
    require_f32_range("backchannel.gain_db", bc.gain_db, -40.0, 6.0)?;
    require_usize_range("backchannel.max_duration_ms", bc.max_duration_ms, 40, 2000)?;
    require_f32_range(
        "backchannel.silence_thresh_db",
        bc.silence_thresh_db,
        -100.0,
        -5.0,
    )?;
    require_f32_range("backchannel.edge_pad_ms", bc.edge_pad_ms, 0.0, 200.0)?;
    require_f32_range("backchannel.fade_in_ms", bc.fade_in_ms, 0.0, 200.0)?;
    require_f32_range("backchannel.fade_out_ms", bc.fade_out_ms, 0.0, 200.0)?;

    // Group 6b: Tool & thinking fillers + tail trim rules.
    let fl = &snap.fillers;
    require_non_empty_list("fillers.tool_phrases", &fl.tool_phrases)?;
    require_non_empty_list("fillers.thinking_phrases", &fl.thinking_phrases)?;
    require_f32_range(
        "fillers.trim_leading_thresh_db",
        fl.trim_leading_thresh_db,
        -100.0,
        -5.0,
    )?;
    require_f32_range(
        "fillers.trim_leading_pad_ms",
        fl.trim_leading_pad_ms,
        0.0,
        500.0,
    )?;
    require_f32_range(
        "fillers.trim_trailing_thresh_db",
        fl.trim_trailing_thresh_db,
        -100.0,
        -5.0,
    )?;
    require_f32_range(
        "fillers.trim_trailing_pad_ms",
        fl.trim_trailing_pad_ms,
        0.0,
        500.0,
    )?;
    require_f32_range("fillers.fade_in_ms", fl.fade_in_ms, 0.0, 500.0)?;
    require_f32_range("fillers.fade_out_ms", fl.fade_out_ms, 0.0, 500.0)?;

    // Group 6c: Pronunciation replacement entries (empty map is valid and zero-overhead).
    for (k, v) in &snap.pronunciation {
        if k.trim().is_empty() || v.trim().is_empty() {
            return Err(ExecutionHarnessError::Validation {
                field: "pronunciation.entries".to_string(),
                reason: format!("empty key or replacement value in ({k:?}, {v:?})"),
            });
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-dependency FIPS 180-4 SHA-256 content fingerprinting
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

pub(crate) fn sha256_hex(input: &[u8]) -> String {
    let mut h = SHA256_H0;
    let bit_len = (input.len() as u64).wrapping_mul(8);

    // Pad with 0x80, zero bytes, and 64-bit big-endian bit length to a multiple of 64 bytes.
    let pad_len = (64 - ((input.len() + 9) % 64)) % 64;
    let mut padded = Vec::with_capacity(input.len() + 1 + pad_len + 8);
    padded.extend_from_slice(input);
    padded.push(0x80);
    padded.resize(padded.len() + pad_len, 0u8);
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let (chunks, _) = padded.as_chunks::<64>();
    for chunk in chunks {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        borrow::Cow,
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use serde_json::{Value, json};

    use crate::{
        background_tasks::{
            BackendDelegationConfig, SessionSummaryCoordinator, build_backend_chat_messages,
            build_backend_chat_messages_with_harness, build_session_summary_messages,
            build_session_summary_messages_with_harness,
        },
        clause_audio::{
            ClauseAudioConfig, ClauseSplitPolicy, ends_with_prohibited_zh_boundary,
            ends_with_prohibited_zh_boundary_with_harness, find_clause_split_byte,
            find_clause_split_byte_with_harness, inter_clause_pause_samples,
            inter_clause_pause_samples_with_harness, should_cut_clause,
            should_cut_clause_for_harness, should_cut_clause_with_harness,
        },
        live_history::LiveHistoryEntry,
        live_session::{LiveP1aChunkOutput, P1aLiveState},
        model_escalation::{
            ConversationContext, MagpieSseEscalationProvider, ModelEscalationConfig,
            UserUtteranceSignals, build_escalation_chat_messages_with_context,
            build_escalation_chat_messages_with_harness, build_escalation_system_prompt,
            build_escalation_system_prompt_with_harness, classify_conversation_context,
            classify_conversation_context_with_harness,
        },
        p1a_event_log::EventLogger,
        p1a_prompt::{
            backchannel_gain_linear, normalize_external_clause_for_tts,
            normalize_local_clause_for_tts, postprocess_backchannel_pcm,
            postprocess_backchannel_pcm_with_harness,
        },
        protocol::AUDIO_OUT_SAMPLE_RATE,
        spoken_surface::{
            FillerAudioCache, FillerKind, SpokenClauseSplitter, ThinkingFillerBucket,
            normalize_for_spoken_tts, normalize_for_spoken_tts_with_harness,
            sanitize_spoken_escalation_text, sanitize_spoken_escalation_text_with_harness,
            trim_filler_tail_pcm, trim_filler_tail_pcm_with_harness,
        },
        tool_router::{
            DEFAULT_DECISION_MODEL, SystemOneToolRouter, ToolCatalogEntry, ToolRouteRequest,
            ToolRouterConfig, build_system_one_request_body,
            build_system_one_request_body_with_harness, compact_post_arbitrate_tool_defs,
            compact_post_arbitrate_tool_defs_with_harness, format_recent_history_snippets,
            format_recent_history_snippets_with_harness, request_tool_chat_template_def,
            request_tool_chat_template_def_with_harness,
        },
        tool_runtime::ToolRegistry,
    };

    fn unique_temp_dir(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "lfm3_duplex_harness_{label}_{}_{}_{}",
            std::process::id(),
            ts,
            n
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn default_harness_is_zero_drift_equivalent_across_all_six_policy_groups() {
        let harness = ExecutionHarness::default();
        assert_eq!(harness.schema_version(), EXECUTION_HARNESS_SCHEMA_VERSION);
        assert_eq!(harness.fingerprint().len(), 64);
        assert_eq!(
            harness.fingerprint(),
            ExecutionHarness::shared_default().fingerprint()
        );
        assert_eq!(
            harness.fingerprint(),
            ExecutionHarness::from_json_str("{}")
                .expect("empty JSON overlay")
                .fingerprint()
        );

        // Group 1: Dialogue & ASR prompts.
        assert_eq!(harness.dialogue().qa_system_prompt, P1A_QA_SYSTEM_PROMPT);
        assert_eq!(
            harness.dialogue().qa_tools_system_prompt,
            P1A_QA_TOOLS_SYSTEM_PROMPT
        );
        assert_eq!(
            harness.dialogue().asr_system_prompt,
            "Perform ASR in Chinese."
        );

        // Group 2: Model escalation prompts, 4-state directives, 58-word lexicon, acoustic thresholds.
        let me = harness.model_escalation();
        assert_eq!(me.system_prompt, MODEL_ESCALATION_SYSTEM_PROMPT);
        assert_eq!(
            me.post_barge_in_directive,
            POST_BARGE_IN_CONTINUATION_DIRECTIVE
        );
        assert_eq!(me.max_history_turns, MAX_ESCALATION_HISTORY_TURNS);
        for ctx in [
            ConversationContext::UrgentFollowUp,
            ConversationContext::Analytical,
            ConversationContext::Casual,
            ConversationContext::LowEnergy,
        ] {
            assert_eq!(
                me.context_directives.for_context(ctx),
                ctx.system_prompt_directive()
            );
            assert_eq!(
                build_escalation_system_prompt_with_harness(ctx, false, &harness),
                build_escalation_system_prompt(ctx, false)
            );
            assert_eq!(
                build_escalation_system_prompt_with_harness(ctx, true, &harness),
                build_escalation_system_prompt(ctx, true)
            );
        }
        let cc = &me.context_classifier;
        assert_eq!(
            cc.urgent_followup_cues.len()
                + cc.analytical_zh_cues.len()
                + cc.analytical_en_cues.len(),
            58
        );
        for sig in [
            UserUtteranceSignals {
                text: "直接说结论",
                audio_ms: 800,
                mean_rms_db: Some(-25.0),
                just_barged_in: false,
            },
            UserUtteranceSignals {
                text: "解释一下 Rust 异步内存模型",
                audio_ms: 2000,
                mean_rms_db: Some(-24.0),
                just_barged_in: false,
            },
            UserUtteranceSignals {
                text: "今天天气真不错",
                audio_ms: 1500,
                mean_rms_db: Some(-26.0),
                just_barged_in: false,
            },
            UserUtteranceSignals {
                text: "嗯我有点累",
                audio_ms: 2500,
                mean_rms_db: Some(-36.0),
                just_barged_in: false,
            },
            UserUtteranceSignals {
                text: "你好",
                audio_ms: 500,
                mean_rms_db: Some(-20.0),
                just_barged_in: true,
            },
        ] {
            assert_eq!(
                classify_conversation_context_with_harness(&sig, &harness),
                classify_conversation_context(&sig)
            );
        }

        let history = vec![LiveHistoryEntry::Qa {
            user_text: "我叫小明".to_string(),
            assistant_text: "你好小明".to_string(),
        }];
        assert_eq!(
            build_escalation_chat_messages_with_harness(
                Some("用户叫小明"),
                &history,
                "帮我分析一下并发锁",
                ConversationContext::Analytical,
                true,
                &harness
            ),
            build_escalation_chat_messages_with_context(
                Some("用户叫小明"),
                &history,
                "帮我分析一下并发锁",
                ConversationContext::Analytical,
                true
            )
        );

        // Group 3: Tool router criteria, instructions, compact tool schemas, history snippets.
        let registry = ToolRegistry::with_builtins();
        let specs = registry.specs_for_front_model();
        let catalog: Vec<ToolCatalogEntry> =
            specs.iter().map(ToolCatalogEntry::from_spec).collect();
        assert_eq!(
            request_tool_chat_template_def_with_harness(&harness),
            request_tool_chat_template_def()
        );
        assert_eq!(
            compact_post_arbitrate_tool_defs_with_harness(&specs, &harness),
            compact_post_arbitrate_tool_defs(&specs)
        );
        assert_eq!(
            format_recent_history_snippets_with_harness(&history, &harness),
            format_recent_history_snippets(&history)
        );
        for (unified_mode, allow_escalation) in [(true, true), (true, false), (false, false)] {
            let req = ToolRouteRequest {
                user_text: "帮我查下现在几点了".to_string(),
                recent_history: vec!["U:你好 A:你好".to_string()],
                candidate_tool: None,
                catalog: catalog.clone(),
                unified_mode,
                allow_escalation,
                allow_background_delegation: true,
            };
            assert_eq!(
                build_system_one_request_body_with_harness(DEFAULT_DECISION_MODEL, &req, &harness),
                build_system_one_request_body(DEFAULT_DECISION_MODEL, &req)
            );
        }

        // Group 4: ClauseAudio TTS prompt, prohibited zh suffixes, split policy, pauses.
        let default_ca = ClauseAudioConfig::default();
        assert_eq!(
            harness.clause_audio().tts_system_prompt,
            P1A_OFFICIAL_AUDIO_TTS_SYSTEM_PROMPT
        );
        let from_harness_ca = harness.clause_audio_config();
        assert_eq!(
            from_harness_ca.first_clause_max_chars,
            default_ca.first_clause_max_chars
        );
        assert_eq!(
            from_harness_ca.clause_max_chars,
            default_ca.clause_max_chars
        );
        assert_eq!(
            from_harness_ca.min_clause_chars,
            default_ca.min_clause_chars
        );
        assert_eq!(from_harness_ca.comma_pause_ms, default_ca.comma_pause_ms);
        assert_eq!(
            from_harness_ca.sentence_pause_ms,
            default_ca.sentence_pause_ms
        );
        assert_eq!(from_harness_ca.max_pause_ms, default_ca.max_pause_ms);
        assert_eq!(
            harness.escalation_clause_split_policy(),
            ClauseSplitPolicy::escalation_default()
        );
        for sample in ["今天星期", "如果", "这是一个的", "正常结尾"] {
            assert_eq!(
                ends_with_prohibited_zh_boundary_with_harness(sample, &harness),
                ends_with_prohibited_zh_boundary(sample)
            );
            assert_eq!(
                should_cut_clause_with_harness(sample, true, default_ca, &harness),
                should_cut_clause(sample, true, default_ca)
            );
        }
        let split_sample = "今天天气很好，我们可以出去散步。";
        assert_eq!(
            find_clause_split_byte_with_harness(
                split_sample,
                true,
                ClauseSplitPolicy::escalation_default(),
                &harness
            ),
            find_clause_split_byte(split_sample, true, ClauseSplitPolicy::escalation_default())
        );
        assert_eq!(
            inter_clause_pause_samples_with_harness("你好。", AUDIO_OUT_SAMPLE_RATE, &harness),
            inter_clause_pause_samples("你好。", AUDIO_OUT_SAMPLE_RATE, default_ca)
        );

        // Group 5: Backend delegation & session summary messages.
        assert_eq!(
            build_backend_chat_messages_with_harness(
                Some("摘要"),
                &history,
                "帮我调研方案",
                "深度调研",
                &harness
            ),
            build_backend_chat_messages(Some("摘要"), &history, "帮我调研方案", "深度调研")
        );
        assert_eq!(
            build_session_summary_messages_with_harness(Some("旧摘要"), &history, &harness),
            build_session_summary_messages(Some("旧摘要"), &history)
        );

        // Group 6: Backchannel, fillers, and empty PronunciationTable.
        assert_eq!(harness.backchannel().phrases, BACKCHANNEL_PHRASES);
        assert!((harness.backchannel().gain_linear() - backchannel_gain_linear()).abs() < 1e-6);
        let fake_pcm: Vec<f32> = (0..12_000)
            .map(|i| ((i as f32) * 0.05).sin() * 0.4)
            .collect();
        assert_eq!(
            postprocess_backchannel_pcm_with_harness(&fake_pcm, AUDIO_OUT_SAMPLE_RATE, &harness),
            postprocess_backchannel_pcm(
                &fake_pcm,
                AUDIO_OUT_SAMPLE_RATE,
                default_ca.silence_thresh_db,
                default_ca.edge_pad_ms,
                default_ca.fade_ms,
            )
        );
        assert_eq!(harness.fillers().tool_phrases, TOOL_FILLER_PHRASES);
        assert_eq!(harness.fillers().thinking_phrases, THINKING_FILLER_PHRASES);
        assert_eq!(
            trim_filler_tail_pcm_with_harness(&fake_pcm, AUDIO_OUT_SAMPLE_RATE, &harness),
            trim_filler_tail_pcm(&fake_pcm, AUDIO_OUT_SAMPLE_RATE)
        );
        assert!(harness.pronunciation_table().is_empty());
        assert_eq!(
            normalize_for_spoken_tts_with_harness("今天12-20°C，湿度85%", &harness),
            normalize_for_spoken_tts("今天12-20°C，湿度85%")
        );
        assert_eq!(
            sanitize_spoken_escalation_text_with_harness("**延迟** 160ms", &harness),
            sanitize_spoken_escalation_text("**延迟** 160ms")
        );
    }

    #[test]
    fn partial_json_overlay_and_snapshot_roundtrip_preserve_fingerprint_determinism() {
        let partial = r#"{
            "name": "low-latency-cn",
            "dialogue": {
                "qa_system_prompt": "请用极简短句回答。"
            },
            "clause_audio": {
                "comma_pause_ms": 80,
                "sentence_pause_ms": 190
            },
            "backchannel": {
                "gain_db": -9.0
            },
            "pronunciation": {
                "entries": {
                    "LFM3": "艾尔艾夫エム三"
                }
            }
        }"#;
        let h1 = ExecutionHarness::from_json_str(partial).expect("valid partial overlay");
        let h2 = ExecutionHarness::from_json_str(partial).expect("repeat parse");
        assert_eq!(h1.fingerprint(), h2.fingerprint());
        assert_eq!(h1.short_fingerprint().len(), 12);
        assert_ne!(h1.fingerprint(), ExecutionHarness::default().fingerprint());

        // Overridden fields changed; untouched fields stayed at default baseline.
        assert_eq!(h1.name(), "low-latency-cn");
        assert_eq!(h1.dialogue().qa_system_prompt, "请用极简短句回答。");
        assert_eq!(
            h1.dialogue().qa_tools_system_prompt,
            P1A_QA_TOOLS_SYSTEM_PROMPT
        );
        assert_eq!(h1.clause_audio().comma_pause_ms, 80);
        assert_eq!(h1.clause_audio().sentence_pause_ms, 190);
        assert_eq!(
            h1.clause_audio().first_clause_max_chars,
            DEFAULT_FIRST_CLAUSE_MAX_CHARS
        );
        assert_eq!(h1.backchannel().gain_db, -9.0);
        assert_eq!(h1.backchannel().phrases, BACKCHANNEL_PHRASES);

        // Snapshot JSON round-trip yields identical fingerprint & content.
        let snap_json = serde_json::to_string(h1.snapshot()).expect("serialize snapshot");
        let decoded: ExecutionHarnessSnapshot =
            serde_json::from_str(&snap_json).expect("deserialize snapshot");
        let h3 = ExecutionHarness::from_snapshot(decoded).expect("rebuild from snapshot");
        assert_eq!(h1, h3);
        assert_eq!(h1.fingerprint(), h3.fingerprint());
        assert_eq!(h1.canonical_json(), h3.canonical_json());

        // Negative zero canonicalizes identically to positive zero.
        let mut neg_zero = ExecutionHarnessSnapshot::default();
        neg_zero.clause_audio.edge_pad_ms = -0.0;
        let mut pos_zero = ExecutionHarnessSnapshot::default();
        pos_zero.clause_audio.edge_pad_ms = 0.0;
        assert_eq!(
            ExecutionHarness::from_snapshot(neg_zero)
                .unwrap()
                .fingerprint(),
            ExecutionHarness::from_snapshot(pos_zero)
                .unwrap()
                .fingerprint()
        );
    }

    #[test]
    fn external_files_load_prompts_and_pronunciation_and_block_traversal() {
        let dir = unique_temp_dir("external_files");
        let prompts_dir = dir.join("prompts");
        fs::create_dir_all(&prompts_dir).unwrap();
        fs::write(prompts_dir.join("qa.md"), "  你是紧凑中文语音助手。 \n").unwrap();
        fs::write(
            prompts_dir.join("escalation.md"),
            "直接用口语短句回答，不要列清单。\n",
        )
        .unwrap();
        fs::write(
            prompts_dir.join("urgent.txt"),
            "当前语境：极速追问，一句话直给答案。",
        )
        .unwrap();
        fs::write(
            prompts_dir.join("tts.txt"),
            "Perform TTS in Chinese using a warm female voice.",
        )
        .unwrap();
        fs::write(prompts_dir.join("backend.md"), "后台调研请直接给结论。").unwrap();
        fs::write(prompts_dir.join("summary.md"), "摘要控制在 100 字内。").unwrap();
        fs::write(
            prompts_dir.join("router_inst.txt"),
            "Pick front_direct or escalate_foreground.",
        )
        .unwrap();
        fs::write(
            dir.join("pron.txt"),
            "# comment line\nomni-rs = 奥姆尼拉斯特\nLFM3 = 艾尔艾夫エム三\n",
        )
        .unwrap();
        fs::write(
            dir.join("pron.json"),
            r#"{"Magpie": "喜鹊网关", "Tokio": "东京运行时"}"#,
        )
        .unwrap();

        let harness_path = dir.join("harness.json");
        fs::write(
            &harness_path,
            r#"{
                "name": "file-backed",
                "dialogue": {
                    "qa_system_prompt_file": "prompts/qa.md"
                },
                "model_escalation": {
                    "system_prompt_file": "prompts/escalation.md",
                    "context_directives": {
                        "urgent_follow_up_file": "prompts/urgent.txt"
                    }
                },
                "tool_router": {
                    "unified_instructions_with_escalation_file": "prompts/router_inst.txt"
                },
                "clause_audio": {
                    "tts_system_prompt_file": "prompts/tts.txt"
                },
                "backend": {
                    "delegation_system_prompt_file": "prompts/backend.md",
                    "session_summary_system_prompt_file": "prompts/summary.md"
                },
                "pronunciation": {
                    "entries_file": "pron.txt",
                    "entries": {
                        "LFM3": "艾尔三模型"
                    }
                }
            }"#,
        )
        .unwrap();

        let h = ExecutionHarness::load_from_file(&harness_path).expect("load external files");
        assert_eq!(h.dialogue().qa_system_prompt, "你是紧凑中文语音助手。");
        assert_eq!(
            h.model_escalation().system_prompt,
            "直接用口语短句回答，不要列清单。"
        );
        assert_eq!(
            h.model_escalation().context_directives.urgent_follow_up,
            "当前语境：极速追问，一句话直给答案。"
        );
        assert_eq!(
            h.tool_router().unified_instructions_with_escalation,
            "Pick front_direct or escalate_foreground."
        );
        assert_eq!(
            h.clause_audio().tts_system_prompt,
            "Perform TTS in Chinese using a warm female voice."
        );
        assert_eq!(
            h.backend().delegation_system_prompt,
            "后台调研请直接给结论。"
        );
        assert_eq!(
            h.backend().session_summary_system_prompt,
            "摘要控制在 100 字内。"
        );
        // Inline pronunciation entry overrides file entry; other file entries remain.
        assert_eq!(
            h.normalize_for_spoken_tts("omni-rs 运行 LFM3"),
            "奥姆尼拉斯特 运行 艾尔三模型"
        );

        // External JSON pronunciation file also loads cleanly.
        let json_pron_path = dir.join("harness_json_pron.json");
        fs::write(
            &json_pron_path,
            r#"{"pronunciation": {"entries_file": "pron.json"}}"#,
        )
        .unwrap();
        let h_json = ExecutionHarness::load_from_file(&json_pron_path).expect("json pron file");
        assert_eq!(
            h_json.normalize_for_spoken_tts("Magpie 和 Tokio"),
            "喜鹊网关 和 东京运行时"
        );

        // Reject path traversal (`..`).
        let traversal = ExecutionHarness::from_json_str_with_base_dir(
            r#"{"dialogue": {"qa_system_prompt_file": "../secret.txt"}}"#,
            Some(&dir),
        );
        assert!(matches!(
            traversal,
            Err(ExecutionHarnessError::PathTraversal { .. })
        ));

        // Reject absolute path.
        let abs = ExecutionHarness::from_json_str_with_base_dir(
            r#"{"dialogue": {"qa_system_prompt_file": "/etc/hosts"}}"#,
            Some(&dir),
        );
        assert!(matches!(
            abs,
            Err(ExecutionHarnessError::PathTraversal { .. })
        ));

        // Reject external file without base_dir.
        let no_base = ExecutionHarness::from_json_str(
            r#"{"dialogue": {"qa_system_prompt_file": "prompts/qa.md"}}"#,
        );
        assert!(matches!(
            no_base,
            Err(ExecutionHarnessError::Validation { .. })
        ));

        // Reject missing external file.
        let missing = ExecutionHarness::from_json_str_with_base_dir(
            r#"{"dialogue": {"qa_system_prompt_file": "prompts/does_not_exist.md"}}"#,
            Some(&dir),
        );
        assert!(matches!(missing, Err(ExecutionHarnessError::Io { .. })));

        // Reject specifying both inline and *_file.
        let both = ExecutionHarness::from_json_str_with_base_dir(
            r#"{"dialogue": {"qa_system_prompt": "hi", "qa_system_prompt_file": "prompts/qa.md"}}"#,
            Some(&dir),
        );
        assert!(matches!(
            both,
            Err(ExecutionHarnessError::Validation { .. })
        ));

        // Reject symlink escape outside base_dir on Unix.
        #[cfg(unix)]
        {
            let outside_dir = unique_temp_dir("outside");
            let outside_file = outside_dir.join("escape.txt");
            fs::write(&outside_file, "escaped").unwrap();
            let link_path = dir.join("escape_link.txt");
            std::os::unix::fs::symlink(&outside_file, &link_path).unwrap();
            let symlink_err = ExecutionHarness::from_json_str_with_base_dir(
                r#"{"dialogue": {"qa_system_prompt_file": "escape_link.txt"}}"#,
                Some(&dir),
            );
            assert!(matches!(
                symlink_err,
                Err(ExecutionHarnessError::PathTraversal { .. })
            ));
            let _ = fs::remove_dir_all(&outside_dir);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_rejects_invalid_thresholds_empty_pools_and_out_of_range_values() {
        let invalid_cases = [
            // Unsupported schema version.
            r#"{"schema_version": 99}"#,
            // Unknown field rejected.
            r#"{"nonexistent_field": 123}"#,
            // Empty prompt.
            r#"{"dialogue": {"qa_system_prompt": "   "}}"#,
            // Empty cue pool.
            r#"{"model_escalation": {"context_classifier": {"urgent_followup_cues": []}}}"#,
            // Blank cue entry.
            r#"{"model_escalation": {"context_classifier": {"analytical_zh_cues": ["代码", " "]}}}"#,
            // Illegal inverted acoustic thresholds (low_energy_slow_max_rms_db >= urgent_burst_min_rms_db).
            r#"{"model_escalation": {"context_classifier": {"low_energy_slow_max_rms_db": -20.0, "urgent_burst_min_rms_db": -22.0}}}"#,
            // Illegal very-soft threshold (> slow threshold).
            r#"{"model_escalation": {"context_classifier": {"low_energy_very_soft_max_rms_db": -30.0, "low_energy_slow_max_rms_db": -34.0}}}"#,
            // Illegal inverted burst visible char range.
            r#"{"model_escalation": {"context_classifier": {"urgent_burst_min_visible_chars": 20, "urgent_burst_max_visible_chars": 10}}}"#,
            // Illegal clause budget (< MIN_FIRST_CLAUSE_MAX_CHARS).
            r#"{"clause_audio": {"first_clause_max_chars": 3}}"#,
            // Illegal first > subsequent clause budget.
            r#"{"clause_audio": {"first_clause_max_chars": 40, "clause_max_chars": 20}}"#,
            // Illegal pause > max_pause_ms.
            r#"{"clause_audio": {"comma_pause_ms": 500, "max_pause_ms": 300}}"#,
            // Illegal max_pause_ms > 600.
            r#"{"clause_audio": {"max_pause_ms": 900}}"#,
            // Empty backchannel pool.
            r#"{"backchannel": {"phrases": []}}"#,
            // Out-of-range backchannel gain.
            r#"{"backchannel": {"gain_db": 18.0}}"#,
            // Out-of-range backchannel duration.
            r#"{"backchannel": {"max_duration_ms": 10}}"#,
            // Empty tool filler pool.
            r#"{"fillers": {"tool_phrases": []}}"#,
            // Empty thinking filler pool.
            r#"{"fillers": {"thinking_phrases": []}}"#,
            // Empty backend prompt.
            r#"{"backend": {"delegation_system_prompt": ""}}"#,
            // Empty pronunciation key or value.
            r#"{"pronunciation": {"entries": {"": "空键"}}}"#,
            r#"{"pronunciation": {"entries": {"LFM3": "   "}}}"#,
        ];

        for (idx, raw) in invalid_cases.iter().enumerate() {
            let res = ExecutionHarness::from_json_str(raw);
            assert!(res.is_err(), "case #{idx} should have been rejected: {raw}");
        }
    }

    #[test]
    fn pure_policy_functions_honor_custom_harness_overrides_without_gpu() {
        let custom = Arc::new(
            ExecutionHarness::from_json_str(
                r#"{
                    "model_escalation": {
                        "system_prompt": "定制升级系统提示",
                        "post_barge_in_directive": "定制打断续接",
                        "max_history_turns": 2,
                        "context_directives": {
                            "analytical": "定制分析语境"
                        },
                        "context_classifier": {
                            "urgent_followup_cues": ["停一下"],
                            "analytical_zh_cues": ["量子退火"],
                            "analytical_en_cues": ["qaoa"],
                            "low_energy_very_soft_max_rms_db": -30.0,
                            "low_energy_slow_max_rms_db": -28.0,
                            "urgent_burst_min_rms_db": -18.0
                        }
                    },
                    "tool_router": {
                        "front_direct_criterion": "Custom front direct",
                        "escalate_foreground_criterion": "Custom escalate",
                        "unified_instructions_with_escalation": "Custom unified instructions",
                        "custom_tool_criteria": {
                            "weather_lookup": "Lookup live weather"
                        },
                        "max_history_snippets": 1
                    },
                    "clause_audio": {
                        "prohibited_zh_two_char_suffixes": ["例如"],
                        "prohibited_zh_single_char_suffixes": ["但"],
                        "first_clause_max_chars": 8,
                        "clause_max_chars": 16,
                        "comma_pause_ms": 60,
                        "sentence_pause_ms": 180
                    },
                    "backend": {
                        "delegation_system_prompt": "定制后台研究提示",
                        "session_summary_system_prompt": "定制摘要提示",
                        "max_history_turns": 1
                    },
                    "backchannel": {
                        "phrases": ["好的呀"],
                        "gain_db": -12.0,
                        "max_duration_ms": 200
                    },
                    "fillers": {
                        "tool_phrases": ["马上查一下。"],
                        "thinking_phrases": ["我琢磨一下。", "稍等片刻。", "我理理思路。", "让我分析下。"]
                    }
                }"#,
            )
            .expect("valid custom harness"),
        );

        // 1. 4-state context classifier reacts to custom lexicon & acoustic threshold.
        assert_eq!(
            classify_conversation_context_with_harness(
                &UserUtteranceSignals {
                    text: "请讲讲量子退火",
                    audio_ms: 1500,
                    mean_rms_db: Some(-22.0),
                    just_barged_in: false,
                },
                &custom,
            ),
            ConversationContext::Analytical
        );
        assert_eq!(
            classify_conversation_context_with_harness(
                &UserUtteranceSignals {
                    text: "停一下",
                    audio_ms: 700,
                    mean_rms_db: Some(-22.0),
                    just_barged_in: false,
                },
                &custom,
            ),
            ConversationContext::UrgentFollowUp
        );
        assert_eq!(
            classify_conversation_context_with_harness(
                &UserUtteranceSignals {
                    text: "今天还行",
                    audio_ms: 1200,
                    mean_rms_db: Some(-31.0),
                    just_barged_in: false,
                },
                &custom,
            ),
            ConversationContext::LowEnergy
        );
        let esc_prompt = build_escalation_system_prompt_with_harness(
            ConversationContext::Analytical,
            true,
            &custom,
        );
        assert!(esc_prompt.contains("定制升级系统提示"));
        assert!(esc_prompt.contains("定制分析语境"));
        assert!(esc_prompt.contains("定制打断续接"));

        // 2. Tool router request construction honors custom criteria, MCP tool overrides, and history cap.
        let req = ToolRouteRequest {
            user_text: "北京明天天气怎么样".to_string(),
            recent_history: vec!["U:1 A:1".to_string(), "U:2 A:2".to_string()],
            candidate_tool: None,
            catalog: vec![ToolCatalogEntry {
                name: "weather_lookup".to_string(),
                description: "Long raw weather description".to_string(),
                requires_arguments: true,
            }],
            unified_mode: true,
            allow_escalation: true,
            allow_background_delegation: false,
        };
        let body =
            build_system_one_request_body_with_harness(DEFAULT_DECISION_MODEL, &req, &custom);
        assert_eq!(body["state"]["history"], json!(["U:2 A:2"]));
        assert_eq!(
            body["questions"]["tool_choice"]["instructions"],
            "Custom unified instructions"
        );
        assert_eq!(
            body["questions"]["tool_choice"]["criteria"]["front_direct"],
            "Custom front direct"
        );
        assert_eq!(
            body["questions"]["tool_choice"]["criteria"]["escalate_foreground"],
            "Custom escalate"
        );
        assert_eq!(
            body["questions"]["tool_choice"]["criteria"]["weather_lookup"],
            "Lookup live weather"
        );

        // 3. Chinese clause splitting honors custom prohibited suffixes and pauses.
        assert!(ends_with_prohibited_zh_boundary_with_harness(
            "比如这里例如",
            &custom
        ));
        assert!(ends_with_prohibited_zh_boundary_with_harness(
            "虽然如此但",
            &custom
        ));
        assert!(!ends_with_prohibited_zh_boundary_with_harness(
            "今天星期",
            &custom
        ));
        assert!(!should_cut_clause_for_harness(
            "我们这里举个例子例如",
            true,
            &custom
        ));
        assert_eq!(
            inter_clause_pause_samples_with_harness("你好，", AUDIO_OUT_SAMPLE_RATE, &custom),
            (AUDIO_OUT_SAMPLE_RATE as usize * 60) / 1000
        );
        assert_eq!(
            inter_clause_pause_samples_with_harness("你好。", AUDIO_OUT_SAMPLE_RATE, &custom),
            (AUDIO_OUT_SAMPLE_RATE as usize * 180) / 1000
        );

        // 4. Backend delegation & session summary honor custom prompts & history turn cap.
        let entries = vec![
            LiveHistoryEntry::Qa {
                user_text: "第一句".to_string(),
                assistant_text: "回复一".to_string(),
            },
            LiveHistoryEntry::Qa {
                user_text: "第二句".to_string(),
                assistant_text: "回复二".to_string(),
            },
        ];
        let bg_msgs =
            build_backend_chat_messages_with_harness(None, &entries, "目标", "目标", &custom);
        assert_eq!(bg_msgs[0]["content"], "定制后台研究提示");
        // Only 1 history turn (2 messages) + system + current user = 4 messages.
        assert_eq!(bg_msgs.len(), 4);
        assert_eq!(bg_msgs[1]["content"], "第二句");

        let sum_msgs = build_session_summary_messages_with_harness(None, &entries, &custom);
        assert_eq!(sum_msgs[0]["content"], "定制摘要提示");

        // 5. Backchannel post-processing & FillerAudioCache honor custom harness values.
        let loud_pcm = vec![0.8_f32; 24_000]; // 1 full second
        let bc_chunks =
            postprocess_backchannel_pcm_with_harness(&loud_pcm, AUDIO_OUT_SAMPLE_RATE, &custom);
        let total_samples: usize = bc_chunks.iter().map(Vec::len).sum();
        assert_eq!(total_samples, (AUDIO_OUT_SAMPLE_RATE as usize * 200) / 1000);
        let peak = bc_chunks
            .iter()
            .flatten()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let expected_peak = 0.8 * 10.0_f32.powf(-12.0 / 20.0);
        assert!((peak - expected_peak).abs() < 0.02);

        let filler_cache = FillerAudioCache::from_tool_and_thinking_clips_with_harness(
            vec![vec![100i16; 3840]],
            vec![
                vec![101i16; 3840],
                vec![102i16; 3840],
                vec![103i16; 3840],
                vec![104i16; 3840],
            ],
            &custom,
        );
        let tool_meta = filler_cache
            .next_clip_with_meta(FillerKind::Tool)
            .expect("tool filler");
        assert_eq!(tool_meta.phrase_text, "马上查一下。");
        let analytical_meta = filler_cache
            .next_thinking_clip_with_meta_for_bucket(ThinkingFillerBucket::Analytical)
            .expect("analytical filler");
        assert_eq!(analytical_meta.phrase_text, "我理理思路。");

        // 6. Runtime component seams accept and expose the shared Arc<ExecutionHarness>.
        let router =
            SystemOneToolRouter::with_harness(ToolRouterConfig::disabled(), Arc::clone(&custom));
        assert_eq!(router.harness().fingerprint(), custom.fingerprint());
        let esc_provider = MagpieSseEscalationProvider::with_harness(
            ModelEscalationConfig::disabled(),
            Arc::clone(&custom),
        );
        assert_eq!(esc_provider.harness().fingerprint(), custom.fingerprint());
        let exec_rt = crate::execution::ExecutionRuntime::builder()
            .config(crate::execution::ExecutionRuntimeConfig {
                delegation: BackendDelegationConfig::default(),
                ..crate::execution::ExecutionRuntimeConfig::default()
            })
            .harness(Arc::clone(&custom))
            .build()
            .expect("build ExecutionRuntime with custom harness");
        assert_eq!(exec_rt.snapshot().harness_fingerprint, custom.fingerprint());
        let default_h = ExecutionHarness::shared_default();
        exec_rt
            .dispatch(crate::turn_core::ExecCommand::ReloadHarness {
                harness: Arc::clone(&default_h),
            })
            .expect("reload harness via ExecCommand::ReloadHarness");
        assert_eq!(
            exec_rt.snapshot().harness_fingerprint,
            default_h.fingerprint()
        );
        let sum_coord = SessionSummaryCoordinator::with_harness(None, Arc::clone(&custom));
        assert_eq!(sum_coord.harness().fingerprint(), custom.fingerprint());
    }

    #[test]
    fn pronunciation_table_is_wired_across_all_four_production_call_sites() {
        let default_harness = ExecutionHarness::shared_default();
        let custom_harness = Arc::new(
            ExecutionHarness::from_json_str(
                r#"{
                    "pronunciation": {
                        "entries": {
                            "omni-rs": "奥姆尼拉斯特",
                            "LFM3": "艾尔三",
                            "CubeCL": "库布计算"
                        }
                    }
                }"#,
            )
            .expect("custom pronunciation harness"),
        );

        // Empty-table zero-allocation check on local ClauseAudio non-tools path.
        let borrowed = normalize_local_clause_for_tts("这是 LFM3 原文", false, &default_harness);
        assert!(matches!(borrowed, Cow::Borrowed("这是 LFM3 原文")));

        // Call site #1: foreground Model escalation (`sanitize_spoken_escalation_text_with_harness`
        // + `SpokenClauseSplitter::with_harness`).
        let esc_clean = sanitize_spoken_escalation_text_with_harness(
            "**omni-rs** 基于 LFM3 和 CubeCL，延迟 160ms。",
            &custom_harness,
        );
        assert_eq!(
            esc_clean,
            "奥姆尼拉斯特 基于 艾尔三 和 库布计算，延迟 160毫秒。"
        );

        let mut splitter = SpokenClauseSplitter::with_harness(200, Arc::clone(&custom_harness));
        let mut emitted = splitter.push_delta("omni-rs 跑在 LFM3 上，今天温度12-20°C。");
        emitted.extend(splitter.finish());
        let joined = emitted.join("");
        assert!(joined.contains("奥姆尼拉斯特"));
        assert!(joined.contains("艾尔三"));
        assert!(joined.contains("12到20摄氏度"));

        // Call site #2: local 2B `SpeakMode::ClauseAudio` (`p1a_engine::normalize_local_clause_for_tts`).
        let local_tools =
            normalize_local_clause_for_tts("LFM3 在 omni-rs 延迟160ms", true, &custom_harness);
        assert_eq!(local_tools.as_ref(), "艾尔三 在 奥姆尼拉斯特 延迟160毫秒");
        let local_no_tools =
            normalize_local_clause_for_tts("LFM3 在 omni-rs 延迟160ms", false, &custom_harness);
        assert_eq!(local_no_tools.as_ref(), "艾尔三 在 奥姆尼拉斯特 延迟160ms");

        // Call site #3: external streaming `ClauseAudio` TTS (`p1a_engine::normalize_external_clause_for_tts`).
        let ext_tts =
            normalize_external_clause_for_tts("CubeCL 加速 omni-rs，湿度85%", &custom_harness);
        assert_eq!(ext_tts, "库布计算 加速 奥姆尼拉斯特，湿度百分之85");

        // Call site #4: interleaved `clause_emit` telemetry (`p1a_event_log::EventLogger`).
        let dir = unique_temp_dir("event_log_pron");
        let log_path = dir.join("events.jsonl");
        let logger =
            EventLogger::open_with_harness(Some(log_path.clone()), Arc::clone(&custom_harness))
                .expect("open event logger");
        assert_eq!(logger.harness().fingerprint(), custom_harness.fingerprint());
        let chunk_out = LiveP1aChunkOutput {
            chunk_index: 1,
            turn_id: 1,
            turn_epoch: 1,
            state: P1aLiveState::Speaking,
            event: Some("SPEAK_CHUNK".to_string()),
            flush_playback: false,
            text_delta: "LFM3 跑在 omni-rs 延迟160ms".to_string(),
            audio_pcm_24k: Some(vec![0.1_f32; 3_840]),
            audio_frame_count: 2,
            p_spk: 0.9,
            p_bc: 0.0,
            p_barge: 0.0,
            rms_db: -20.0,
            snr_db: 12.0,
            is_speech: false,
            latency_ms: 12.0,
            stage_timings: Default::default(),
            gate_ms: 0.05,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 1,
            turn_audio_ms: 160,
            echo_corr: 0.0,
            echo_resid_rms_db: -40.0,
            echo_suppressed: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: Some("front_2b".to_string()),
            completed_clauses: Vec::new(),
            is_clause_audio_chunk: false,
            barge_in_flushed_samples: 0,
            barge_in_interrupted_source: None,
            barge_in_spoken_prefix: None,
            interface_mismatch: None,
            playback_gain: None,
            acoustic_trace: Default::default(),
        };
        logger.log_chunk_observability_with_audio(1, &chunk_out, None);
        drop(logger);

        let lines = fs::read_to_string(&log_path).expect("read jsonl");
        let clause_event: Value = lines
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .find(|v| v["event"] == "clause_emit")
            .expect("clause_emit event logged");
        assert_eq!(
            clause_event["data"]["normalized_text"],
            "艾尔三 跑在 奥姆尼拉斯特 延迟160毫秒"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
