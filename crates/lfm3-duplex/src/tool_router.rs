//! Probabilistic `Tool router` backed by Magpie System One (`POST /v1/systemone`, ADR-0022).
//!
//! Decouples tool selection from the 2B `Front model`'s KV-cache:
//! - In `ToolRoutingMode::TwoStage` (Q7=A), the 2B `Front model` mounts only a single compact
//!   trigger schema (`request_tool`, ~80–110 tok fixed prefix) while ordinary chat incurs 0 ASR
//!   and 0 decision-model round-trips. Upon trigger, fast turn ASR feeds `ToolRouter` to pick
//!   among the full built-in + MCP tool catalog plus `none`.
//! - In `ToolRoutingMode::PostArbitrate` (Q7=C fallback), the 2B `Front model` retains core tool
//!   declarations (amortized by Wave 2 `prefix_checkpoint`), and every `<tool_call>` is audited
//!   and corrected (confirm / reroute / suppress to `none`) by `ToolRouter` over the full catalog.
//! - Strictly **fail-open**: any HTTP error, 1500 ms timeout, unreachable host, or malformed
//!   response degrades smoothly without stalling live 160 ms duplex conversation.

use std::{
    collections::{BTreeMap, HashSet},
    future::Future,
    pin::Pin,
    sync::Arc,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    background_tasks::{
        CANCEL_BACKGROUND_TASK_TOOL_NAME, DELEGATE_ACP_TOOL_NAME, DELEGATE_BACKGROUND_TOOL_NAME,
    },
    error::{DuplexError, Result},
    eval_io::round3,
    execution_harness::{
        DEFAULT_ESCALATE_FOREGROUND_CRITERION, DEFAULT_ESCALATE_FOREGROUND_CRITERION_WITH_ACP,
        DEFAULT_UNIFIED_INSTRUCTIONS_WITH_ESCALATION,
        DEFAULT_UNIFIED_INSTRUCTIONS_WITH_ESCALATION_AND_ACP, ExecutionHarness,
    },
    live_mic::LiveHistoryEntry,
    outbound_http::{JsonPostRequest, OutboundHttpClient},
    tool_runtime::{GetCurrentTimeTool, ToolSpec},
};

/// Default local Magpie System One base URL (`POST /v1/systemone`).
pub const DEFAULT_DECISION_BASE_URL: &str = "http://127.0.0.1:3425";

/// Default decision model served by local Magpie System One (supports switching to
/// `devnas/spark-thx02/THX-02` or `"off"` / `""` to disable).
pub const DEFAULT_DECISION_MODEL: &str = "devnas/spark-nv35/nemotron-3.5-decision-8b";

/// Default HTTP timeout (ms) for System One `Tool router` requests.
pub const DEFAULT_DECISION_TIMEOUT_MS: u64 = 1500;

/// Minimum calibrated decision confidence required to dispatch a concrete tool instead of `none`.
pub const DEFAULT_DECISION_CONFIDENCE_THRESHOLD: f64 = 0.55;

/// Single compact generic trigger function name mounted in `ToolRoutingMode::TwoStage`.
pub const REQUEST_TOOL_TRIGGER_NAME: &str = "request_tool";

/// Unified pre-speak choice selecting local 2B `Front model` direct answer.
pub const FRONT_DIRECT_CHOICE: &str = "front_direct";

/// Unified pre-speak choice selecting foreground streaming `Model escalation`.
pub const ESCALATE_FOREGROUND_CHOICE: &str = "escalate_foreground";

pub(crate) const MAX_CRITERION_CHARS: usize = 84;
pub(crate) const MAX_USER_UTTERANCE_CHARS: usize = 160;
pub(crate) const MAX_HISTORY_SNIPPETS: usize = 2;
pub(crate) const MAX_HISTORY_SNIPPET_CHARS: usize = 48;

fn is_false(v: &bool) -> bool {
    !*v
}

/// Returns `true` when `text` contains no Unicode alphanumeric characters (empty, whitespace,
/// or punctuation-only false-trigger noise).
pub fn is_empty_or_punctuation_only(text: &str) -> bool {
    !text.chars().any(char::is_alphanumeric)
}

/// Computes the Euclidean L2 norm of a float vector (used for lightweight `unified_route_trace`
/// telemetry of onset hidden state `h_t` without dumping full 2048-dim arrays into default logs).
pub fn l2_norm_f32(vec: &[f32]) -> f64 {
    vec.iter()
        .map(|&v| {
            let x = f64::from(v);
            x * x
        })
        .sum::<f64>()
        .sqrt()
}

/// Tool routing strategy bridging the 2B `Front model` and the probabilistic `Tool router`.
///
/// Defaults to `UnifiedPreSpeak` (ADR-0023): intercepts `SPEAK_ONSET` before the 2B model speaks,
/// removes `<tools>` from the 2B main KV prefix (clean 36-token system prompt), runs fast
/// zero-reencode ASR, and issues one System One `choice` across `front_direct`,
/// `escalate_foreground`, concrete tools, and `delegate_background`. `PostArbitrate` and
/// `TwoStage` remain available for explicit opt-in to local-2B-first latency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "native", derive(clap::ValueEnum))]
#[serde(rename_all = "kebab-case")]
pub enum ToolRoutingMode {
    /// Intercept `SPEAK_ONSET` before 2B speaks; zero `<tools>` in 2B KV; 1-shot 4-way System One routing.
    #[default]
    UnifiedPreSpeak,
    /// Mount a single generic trigger (`request_tool`) in 2B KV; System One selects the tool.
    TwoStage,
    /// Retain compact core tool declarations in 2B KV; System One arbitrates & corrects every `<tool_call>`.
    PostArbitrate,
}

impl ToolRoutingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnifiedPreSpeak => "unified-pre-speak",
            Self::TwoStage => "two-stage",
            Self::PostArbitrate => "post-arbitrate",
        }
    }
}

/// High-level dispatch target resolved from a unified pre-speak [`ToolRouteDecision`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnifiedRouteTarget {
    FrontDirect,
    EscalateForeground,
    Tool(String),
}

/// Configuration for the Magpie System One `Tool router`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolRouterConfig {
    pub decision_base_url: String,
    pub decision_model: String,
    pub routing_mode: ToolRoutingMode,
    pub timeout_ms: u64,
    pub confidence_threshold: f64,
}

impl Default for ToolRouterConfig {
    fn default() -> Self {
        Self {
            decision_base_url: DEFAULT_DECISION_BASE_URL.to_string(),
            decision_model: DEFAULT_DECISION_MODEL.to_string(),
            routing_mode: ToolRoutingMode::default(),
            timeout_ms: DEFAULT_DECISION_TIMEOUT_MS,
            confidence_threshold: DEFAULT_DECISION_CONFIDENCE_THRESHOLD,
        }
    }
}

impl ToolRouterConfig {
    /// Returns a disabled configuration (`decision_model = "off"`).
    pub fn disabled() -> Self {
        Self {
            decision_model: "off".to_string(),
            ..Self::default()
        }
    }

    /// Returns `true` when both `decision_base_url` and `decision_model` are configured and
    /// `decision_model` is not `"off"`.
    pub fn is_enabled(&self) -> bool {
        let model = self.decision_model.trim();
        !model.is_empty()
            && !model.eq_ignore_ascii_case("off")
            && !self.decision_base_url.trim().is_empty()
    }

    /// Resolves the normalized `POST /v1/systemone` endpoint URL.
    pub fn endpoint_url(&self) -> String {
        let trimmed = self.decision_base_url.trim().trim_end_matches('/');
        if trimmed.ends_with("/v1/systemone") {
            trimmed.to_string()
        } else if trimmed.ends_with("/v1") {
            format!("{trimmed}/systemone")
        } else {
            format!("{trimmed}/v1/systemone")
        }
    }
}

/// One candidate tool exposed to the probabilistic `Tool router`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCatalogEntry {
    pub name: String,
    pub description: String,
    pub requires_arguments: bool,
}

impl ToolCatalogEntry {
    pub fn from_spec(spec: &ToolSpec) -> Self {
        Self {
            name: spec.name.clone(),
            description: spec.description.clone(),
            requires_arguments: tool_spec_requires_arguments(spec),
        }
    }
}

/// Input context supplied to [`ToolRouter::route`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolRouteRequest {
    pub user_text: String,
    pub recent_history: Vec<String>,
    pub candidate_tool: Option<String>,
    pub catalog: Vec<ToolCatalogEntry>,
    /// When `true`, builds the 4-way `UnifiedPreSpeak` choice schema (`front_direct`,
    /// optional `escalate_foreground`, tools, optional `delegate_background`).
    pub unified_mode: bool,
    /// Exposes `escalate_foreground` as a valid choice when foreground `Model escalation` is enabled.
    pub allow_escalation: bool,
    /// Exposes `delegate_background` as a valid choice when `--backend-model` is available.
    pub allow_background_delegation: bool,
}

impl Default for ToolRouteRequest {
    fn default() -> Self {
        Self {
            user_text: String::new(),
            recent_history: Vec::new(),
            candidate_tool: None,
            catalog: Vec::new(),
            unified_mode: false,
            allow_escalation: false,
            allow_background_delegation: true,
        }
    }
}

/// Calibrated decision returned by [`ToolRouter::route`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolRouteDecision {
    /// Selected concrete tool name (`None` means direct answer / `"none"` / `"front_direct"`
    /// or foreground `Model escalation` when `escalate_foreground == true`).
    pub selected_tool: Option<String>,
    /// True when System One selected `escalate_foreground` above confidence threshold.
    #[serde(default, skip_serializing_if = "is_false")]
    pub escalate_foreground: bool,
    /// Raw choice string returned by System One (or `"fail_open"` / `"disabled"`).
    pub raw_choice: String,
    /// Calibrated confidence reported by System One (`0.0..=1.0`).
    pub confidence: f64,
    /// Full probability distribution across candidate choices.
    pub probabilities: BTreeMap<String, f64>,
    /// End-to-end decision request latency (ms).
    pub latency_ms: f64,
    /// Non-empty when fail-open degradation or low-confidence fallback occurred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

impl ToolRouteDecision {
    pub fn is_fail_open(&self) -> bool {
        self.fallback_reason.is_some()
            && self.raw_choice != "none"
            && self.raw_choice != FRONT_DIRECT_CHOICE
            && !self
                .fallback_reason
                .as_deref()
                .is_some_and(|r| r.starts_with("below_confidence_threshold"))
    }

    /// Resolves this decision to the canonical 3-branch unified dispatch target (`FrontDirect`,
    /// `EscalateForeground`, or `Tool(name)`). Strictly fails open to `FrontDirect`.
    pub fn unified_target(&self) -> UnifiedRouteTarget {
        if self.escalate_foreground {
            UnifiedRouteTarget::EscalateForeground
        } else if let Some(ref tool) = self.selected_tool {
            UnifiedRouteTarget::Tool(tool.clone())
        } else {
            UnifiedRouteTarget::FrontDirect
        }
    }
}

/// Boxed `Send` future alias keeping [`ToolRouter`] dyn-compatible (`Arc<dyn ToolRouter>`).
pub type ToolRouteFuture<'a> = Pin<Box<dyn Future<Output = ToolRouteDecision> + Send + 'a>>;

/// Pluggable probabilistic `Tool router` seam (real `SystemOneToolRouter` in production;
/// deterministic `StaticToolRouter` in weight-free / zero-network tests).
pub trait ToolRouter: Send + Sync {
    fn is_enabled(&self) -> bool;
    fn routing_mode(&self) -> ToolRoutingMode;
    fn route<'a>(&'a self, req: ToolRouteRequest) -> ToolRouteFuture<'a>;
    /// Atomically updates the active [`ExecutionHarness`] during an idle-only reload.
    fn update_harness(&self, _harness: Arc<ExecutionHarness>) {}
}

/// Returns the ultra-compact single-trigger function schema mounted in 2B KV-cache under
/// `ToolRoutingMode::TwoStage` (shrinking fixed tool prefix from ~341–962 tok to ~80–110 tok).
#[cfg(test)]
pub fn request_tool_chat_template_def() -> Value {
    request_tool_chat_template_def_with_harness(&ExecutionHarness::shared_default())
}

/// Harness-backed variant of [`request_tool_chat_template_def`].
pub fn request_tool_chat_template_def_with_harness(harness: &ExecutionHarness) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": REQUEST_TOOL_TRIGGER_NAME,
            "description": harness.tool_router().request_tool_trigger_description,
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    })
}

/// Returns compact core tool declarations for `ToolRoutingMode::PostArbitrate` so the 2B
/// `Front model` retains native in-distribution recall while keeping `<tools>` tight inside the
/// 256-token sliding-attention window (amortized by Wave 2 `prefix_checkpoint`); full tool
/// catalog arbitration and rerouting are handled by `SystemOneToolRouter`.
#[cfg(test)]
pub fn compact_post_arbitrate_tool_defs(specs: &[ToolSpec]) -> Vec<Value> {
    compact_post_arbitrate_tool_defs_with_harness(specs, &ExecutionHarness::shared_default())
}

/// Default concise English routing criterion for opt-in `delegate_acp` (matching sibling criteria,
/// overrideable via `ExecutionHarness::tool_router().custom_tool_criteria["delegate_acp"]`).
pub const DEFAULT_DELEGATE_ACP_CRITERION: &str = "Perform an imperative macOS desktop or browser GUI action right now: open, launch, switch to, or close apps (e.g. Music, Safari, Finder, Settings), inspect the screen, click buttons, type text, scroll, or toggle settings (not questions asking how or where to enable/use features).";

/// Harness-backed variant of [`compact_post_arbitrate_tool_defs`].
pub fn compact_post_arbitrate_tool_defs_with_harness(
    specs: &[ToolSpec],
    harness: &ExecutionHarness,
) -> Vec<Value> {
    let tr = harness.tool_router();
    let mut defs = Vec::with_capacity(specs.len());
    for spec in specs {
        let compact_desc: String = tr
            .post_arbitrate_tool_descriptions
            .get(&spec.name)
            .cloned()
            .unwrap_or_else(|| truncate_chars(&spec.description, tr.max_history_snippet_chars));
        let compact_params = match spec.name.as_str() {
            GetCurrentTimeTool::NAME | CANCEL_BACKGROUND_TASK_TOOL_NAME => json!({
                "type": "object",
                "properties": {},
                "required": []
            }),
            DELEGATE_BACKGROUND_TOOL_NAME | DELEGATE_ACP_TOOL_NAME => json!({
                "type": "object",
                "properties": {
                    "goal": {"type": "string"}
                },
                "required": ["goal"]
            }),
            _ => spec.parameters_schema.clone(),
        };
        defs.push(json!({
            "type": "function",
            "function": {
                "name": spec.name,
                "description": compact_desc,
                "parameters": compact_params,
            }
        }));
    }
    defs
}

/// Returns `true` when `spec` declares required parameters (or non-empty object properties).
pub fn tool_spec_requires_arguments(spec: &ToolSpec) -> bool {
    let required_non_empty = spec
        .parameters_schema
        .get("required")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    if required_non_empty {
        return true;
    }
    spec.parameters_schema
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|obj| !obj.is_empty())
}

/// Formats a native LFM3-Omni `<tool_call>` XML block for a routed tool invocation.
pub fn format_lfm3_tool_call_xml(tool_name: &str, arguments: &BTreeMap<String, String>) -> String {
    let mut xml = format!("<tool_call>\n<function={tool_name}>\n");
    for (k, v) in arguments {
        xml.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    xml.push_str("</function>\n</tool_call>");
    xml
}

/// Extracts compact recent-turn text snippets (`<= 2` turns) for `ToolRouteRequest.recent_history`.
#[cfg(test)]
pub fn format_recent_history_snippets(entries: &[LiveHistoryEntry]) -> Vec<String> {
    format_recent_history_snippets_with_harness(entries, &ExecutionHarness::shared_default())
}

/// Harness-backed variant of [`format_recent_history_snippets`].
pub fn format_recent_history_snippets_with_harness(
    entries: &[LiveHistoryEntry],
    harness: &ExecutionHarness,
) -> Vec<String> {
    let tr = harness.tool_router();
    let max_snippets = tr.max_history_snippets;
    let max_chars = tr.max_history_snippet_chars;
    let mut out = Vec::new();
    for entry in entries.iter().rev().take(max_snippets).rev() {
        match entry {
            LiveHistoryEntry::Qa {
                user_text,
                assistant_text,
            } => {
                out.push(format!(
                    "U:{} A:{}",
                    truncate_chars(user_text, max_chars / 2),
                    truncate_chars(assistant_text, max_chars / 2),
                ));
            }
            LiveHistoryEntry::ToolInteraction {
                user_text,
                final_assistant_text,
                ..
            } => {
                let asst = final_assistant_text.as_deref().unwrap_or("");
                out.push(format!(
                    "U:{} A:{}",
                    truncate_chars(user_text, max_chars / 2),
                    truncate_chars(asst, max_chars / 2),
                ));
            }
            LiveHistoryEntry::BackgroundAnnouncement { summary, .. } => {
                out.push(format!("BG:{}", truncate_chars(summary, max_chars)));
            }
        }
    }
    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    trimmed.chars().take(max_chars).collect()
}

fn concise_criterion_for_tool(
    entry: &ToolCatalogEntry,
    unified_mode: bool,
    harness: &ExecutionHarness,
) -> String {
    let tr = harness.tool_router();
    if let Some(custom) = tr.custom_tool_criteria.get(&entry.name) {
        return truncate_chars(custom, tr.max_criterion_chars);
    }
    match entry.name.as_str() {
        GetCurrentTimeTool::NAME => tr.get_current_time_criterion.clone(),
        DELEGATE_BACKGROUND_TOOL_NAME => {
            if unified_mode {
                tr.delegate_background_unified_criterion.clone()
            } else {
                tr.delegate_background_legacy_criterion.clone()
            }
        }
        DELEGATE_ACP_TOOL_NAME => DEFAULT_DELEGATE_ACP_CRITERION.to_string(),
        CANCEL_BACKGROUND_TASK_TOOL_NAME => tr.cancel_background_task_criterion.clone(),
        _ => truncate_chars(&entry.description, tr.max_criterion_chars),
    }
}

/// Builds a compact `POST /v1/systemone` request JSON guaranteed to fit well inside the
/// 512-token physical batch ceiling of `nemotron-3.5-decision-8b` (typically ~230–380 tokens).
#[cfg(test)]
pub fn build_system_one_request_body(model: &str, req: &ToolRouteRequest) -> Value {
    build_system_one_request_body_with_harness(model, req, &ExecutionHarness::shared_default())
}

/// Harness-backed variant of [`build_system_one_request_body`].
pub fn build_system_one_request_body_with_harness(
    model: &str,
    req: &ToolRouteRequest,
    harness: &ExecutionHarness,
) -> Value {
    let tr = harness.tool_router();
    let mut state = Map::new();
    state.insert(
        "user".to_string(),
        Value::String(truncate_chars(&req.user_text, tr.max_user_utterance_chars)),
    );
    let hist: Vec<Value> = req
        .recent_history
        .iter()
        .rev()
        .take(tr.max_history_snippets)
        .rev()
        .map(|s| Value::String(truncate_chars(s, tr.max_history_snippet_chars)))
        .collect();
    if !hist.is_empty() {
        state.insert("history".to_string(), Value::Array(hist));
    }

    let has_acp = req
        .catalog
        .iter()
        .any(|entry| entry.name == DELEGATE_ACP_TOOL_NAME);

    let mut criteria = Map::new();
    if req.unified_mode {
        criteria.insert(
            FRONT_DIRECT_CHOICE.to_string(),
            Value::String(tr.front_direct_criterion.clone()),
        );
        if req.allow_escalation {
            let esc_criterion = if has_acp
                && tr.escalate_foreground_criterion == DEFAULT_ESCALATE_FOREGROUND_CRITERION
            {
                DEFAULT_ESCALATE_FOREGROUND_CRITERION_WITH_ACP.to_string()
            } else {
                tr.escalate_foreground_criterion.clone()
            };
            criteria.insert(
                ESCALATE_FOREGROUND_CHOICE.to_string(),
                Value::String(esc_criterion),
            );
        }
        for entry in &req.catalog {
            if entry.name == REQUEST_TOOL_TRIGGER_NAME
                || entry.name == "none"
                || entry.name == FRONT_DIRECT_CHOICE
                || entry.name == ESCALATE_FOREGROUND_CHOICE
            {
                continue;
            }
            if entry.name == DELEGATE_BACKGROUND_TOOL_NAME && !req.allow_background_delegation {
                continue;
            }
            criteria.insert(
                entry.name.clone(),
                Value::String(concise_criterion_for_tool(entry, true, harness)),
            );
        }

        let instructions = if req.allow_escalation {
            if has_acp
                && tr.unified_instructions_with_escalation
                    == DEFAULT_UNIFIED_INSTRUCTIONS_WITH_ESCALATION
            {
                DEFAULT_UNIFIED_INSTRUCTIONS_WITH_ESCALATION_AND_ACP
            } else {
                tr.unified_instructions_with_escalation.as_str()
            }
        } else {
            tr.unified_instructions_without_escalation.as_str()
        };
        return json!({
            "model": model,
            "state": Value::Object(state),
            "questions": {
                "tool_choice": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": Value::Object(criteria),
                }
            }
        });
    }

    for entry in &req.catalog {
        if entry.name == REQUEST_TOOL_TRIGGER_NAME
            || entry.name == "none"
            || entry.name == FRONT_DIRECT_CHOICE
            || entry.name == ESCALATE_FOREGROUND_CHOICE
        {
            continue;
        }
        if entry.name == DELEGATE_BACKGROUND_TOOL_NAME && !req.allow_background_delegation {
            continue;
        }
        criteria.insert(
            entry.name.clone(),
            Value::String(concise_criterion_for_tool(entry, false, harness)),
        );
    }
    criteria.insert("none".to_string(), Value::String(tr.none_criterion.clone()));

    json!({
        "model": model,
        "state": Value::Object(state),
        "questions": {
            "tool_choice": {
                "type": "choice",
                "instructions": tr.legacy_instructions,
                "criteria": Value::Object(criteria),
            }
        }
    })
}

/// Parses the live-verified Magpie System One `POST /v1/systemone` choice response JSON:
/// `answers.tool_choice.{choice, confidence, probabilities}`.
pub fn parse_system_one_choice_response(
    raw: &Value,
    allowed_tools: &HashSet<String>,
    confidence_threshold: f64,
    latency_ms: f64,
) -> Result<ToolRouteDecision> {
    let answer = raw
        .get("answers")
        .and_then(|a| a.get("tool_choice"))
        .ok_or_else(|| {
            DuplexError::Protocol("systemone response missing answers.tool_choice".into())
        })?;
    let choice = answer
        .get("choice")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            DuplexError::Protocol("systemone response missing tool_choice.choice".into())
        })?;

    let mut probabilities = BTreeMap::new();
    if let Some(probs) = answer.get("probabilities").and_then(Value::as_object) {
        for (k, v) in probs {
            if let Some(p) = v.as_f64()
                && p.is_finite()
            {
                probabilities.insert(k.clone(), p);
            }
        }
    }

    let confidence = answer
        .get("confidence")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .or_else(|| probabilities.get(choice).copied())
        .unwrap_or(0.0);

    if choice.eq_ignore_ascii_case("none") || choice.eq_ignore_ascii_case(FRONT_DIRECT_CHOICE) {
        let canonical = if choice.eq_ignore_ascii_case(FRONT_DIRECT_CHOICE) {
            FRONT_DIRECT_CHOICE
        } else {
            "none"
        };
        return Ok(ToolRouteDecision {
            selected_tool: None,
            escalate_foreground: false,
            raw_choice: canonical.to_string(),
            confidence,
            probabilities,
            latency_ms,
            fallback_reason: None,
        });
    }

    if !allowed_tools.contains(choice) {
        return Ok(ToolRouteDecision {
            selected_tool: None,
            escalate_foreground: false,
            raw_choice: choice.to_string(),
            confidence,
            probabilities,
            latency_ms,
            fallback_reason: Some(format!("unknown_choice:{choice}")),
        });
    }

    let choice_prob = probabilities.get(choice).copied().unwrap_or(confidence);
    if confidence < confidence_threshold || choice_prob < confidence_threshold {
        return Ok(ToolRouteDecision {
            selected_tool: None,
            escalate_foreground: false,
            raw_choice: choice.to_string(),
            confidence,
            probabilities,
            latency_ms,
            fallback_reason: Some(format!(
                "below_confidence_threshold:{confidence:.3}<{confidence_threshold:.2}"
            )),
        });
    }

    if choice == ESCALATE_FOREGROUND_CHOICE {
        return Ok(ToolRouteDecision {
            selected_tool: None,
            escalate_foreground: true,
            raw_choice: ESCALATE_FOREGROUND_CHOICE.to_string(),
            confidence,
            probabilities,
            latency_ms,
            fallback_reason: None,
        });
    }

    Ok(ToolRouteDecision {
        selected_tool: Some(choice.to_string()),
        escalate_foreground: false,
        raw_choice: choice.to_string(),
        confidence,
        probabilities,
        latency_ms,
        fallback_reason: None,
    })
}

/// Classifies a System One [`ToolRouteDecision`] fallback into a privacy-safe TIMR `detail_code`
/// when the failure stems from an upstream response schema / JSON / unknown-choice mismatch
/// (returns `None` for normal routing decisions, disabled router, or confidence thresholding).
pub fn classify_tool_router_interface_mismatch(
    decision: &ToolRouteDecision,
) -> Option<&'static str> {
    let reason = decision.fallback_reason.as_deref()?;
    let lower = reason.to_ascii_lowercase();
    if lower.contains("missing answers.tool_choice") {
        Some("missing_tool_choice")
    } else if lower.contains("missing tool_choice.choice") {
        Some("missing_choice_field")
    } else if lower.starts_with("unknown_choice:") {
        Some("unknown_choice")
    } else if lower.contains("invalid json") || lower.contains("invalidjson") {
        Some("invalid_json")
    } else if lower.contains("parse") {
        Some("response_parse_error")
    } else {
        None
    }
}

/// Production HTTP [`ToolRouter`] calling local Magpie System One via `ureq` inside
/// `tokio::task::spawn_blocking` with strict fail-open semantics.
pub struct SystemOneToolRouter {
    config: ToolRouterConfig,
    harness: std::sync::RwLock<Arc<ExecutionHarness>>,
}

impl SystemOneToolRouter {
    #[cfg(test)]
    pub fn new(config: ToolRouterConfig) -> Self {
        Self::with_harness(config, ExecutionHarness::shared_default())
    }

    pub fn with_harness(config: ToolRouterConfig, harness: Arc<ExecutionHarness>) -> Self {
        Self {
            config,
            harness: std::sync::RwLock::new(harness),
        }
    }

    pub fn harness(&self) -> Arc<ExecutionHarness> {
        self.harness
            .read()
            .map(|g| Arc::clone(&g))
            .unwrap_or_else(|e| Arc::clone(&e.into_inner()))
    }

    pub fn set_harness(&self, harness: Arc<ExecutionHarness>) {
        if let Ok(mut g) = self.harness.write() {
            *g = harness;
        }
    }
}

impl ToolRouter for SystemOneToolRouter {
    fn is_enabled(&self) -> bool {
        self.config.is_enabled()
    }

    fn routing_mode(&self) -> ToolRoutingMode {
        self.config.routing_mode
    }

    fn update_harness(&self, harness: Arc<ExecutionHarness>) {
        self.set_harness(harness);
    }

    fn route<'a>(&'a self, req: ToolRouteRequest) -> ToolRouteFuture<'a> {
        let cfg = self.config.clone();
        let harness = self.harness();
        Box::pin(async move {
            if !cfg.is_enabled() {
                return ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: false,
                    raw_choice: "disabled".to_string(),
                    confidence: 0.0,
                    probabilities: BTreeMap::new(),
                    latency_ms: 0.0,
                    fallback_reason: Some("router_disabled".to_string()),
                };
            }
            if req.user_text.trim().is_empty() {
                return ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: false,
                    raw_choice: if req.unified_mode {
                        FRONT_DIRECT_CHOICE.to_string()
                    } else {
                        "none".to_string()
                    },
                    confidence: 1.0,
                    probabilities: BTreeMap::new(),
                    latency_ms: 0.0,
                    fallback_reason: Some("empty_user_text".to_string()),
                };
            }

            let t0 = Instant::now();
            let endpoint = cfg.endpoint_url();
            let model = cfg.decision_model.clone();
            let timeout = Duration::from_millis(cfg.timeout_ms.max(100));
            let threshold = cfg.confidence_threshold;
            let mut allowed_tools: HashSet<String> = req
                .catalog
                .iter()
                .filter(|e| {
                    e.name != DELEGATE_BACKGROUND_TOOL_NAME || req.allow_background_delegation
                })
                .map(|e| e.name.clone())
                .collect();
            if req.unified_mode && req.allow_escalation {
                allowed_tools.insert(ESCALATE_FOREGROUND_CHOICE.to_string());
            }
            let body = build_system_one_request_body_with_harness(&model, &req, &harness);

            let response = OutboundHttpClient::shared()
                .post_json(JsonPostRequest::new(endpoint, body, timeout))
                .await;

            let latency_ms = round3(t0.elapsed().as_secs_f64() * 1000.0);
            match response {
                Ok(raw) => match parse_system_one_choice_response(
                    &raw,
                    &allowed_tools,
                    threshold,
                    latency_ms,
                ) {
                    Ok(decision) => decision,
                    Err(err) => ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: false,
                        raw_choice: "fail_open".to_string(),
                        confidence: 0.0,
                        probabilities: BTreeMap::new(),
                        latency_ms,
                        fallback_reason: Some(err.to_string()),
                    },
                },
                Err(err) => ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: false,
                    raw_choice: "fail_open".to_string(),
                    confidence: 0.0,
                    probabilities: BTreeMap::new(),
                    latency_ms,
                    fallback_reason: Some(err.into_duplex_error("systemone").to_string()),
                },
            }
        })
    }
}

/// Deterministic zero-network [`ToolRouter`] for weight-free unit & WebSocket loopback tests.
#[cfg(test)]
pub struct StaticToolRouter<F>
where
    F: Fn(&ToolRouteRequest) -> ToolRouteDecision + Send + Sync,
{
    enabled: bool,
    mode: ToolRoutingMode,
    handler: F,
}

#[cfg(test)]
impl<F> StaticToolRouter<F>
where
    F: Fn(&ToolRouteRequest) -> ToolRouteDecision + Send + Sync,
{
    pub fn new(mode: ToolRoutingMode, handler: F) -> Self {
        Self {
            enabled: true,
            mode,
            handler,
        }
    }
}

#[cfg(test)]
impl<F> ToolRouter for StaticToolRouter<F>
where
    F: Fn(&ToolRouteRequest) -> ToolRouteDecision + Send + Sync,
{
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn routing_mode(&self) -> ToolRoutingMode {
        self.mode
    }

    fn route<'a>(&'a self, req: ToolRouteRequest) -> ToolRouteFuture<'a> {
        let out = (self.handler)(&req);
        Box::pin(async move { out })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn sample_catalog() -> Vec<ToolCatalogEntry> {
        vec![
            ToolCatalogEntry {
                name: GetCurrentTimeTool::NAME.into(),
                description: "Get local date and time".into(),
                requires_arguments: false,
            },
            ToolCatalogEntry {
                name: DELEGATE_BACKGROUND_TOOL_NAME.into(),
                description: "Delegate deep async research to background agent".into(),
                requires_arguments: true,
            },
            ToolCatalogEntry {
                name: CANCEL_BACKGROUND_TASK_TOOL_NAME.into(),
                description: "Cancel background task".into(),
                requires_arguments: false,
            },
        ]
    }

    #[test]
    fn config_handles_off_empty_and_endpoint_normalization() {
        let def = ToolRouterConfig::default();
        assert!(def.is_enabled());
        assert_eq!(def.endpoint_url(), "http://127.0.0.1:3425/v1/systemone");

        let with_v1 = ToolRouterConfig {
            decision_base_url: "http://127.0.0.1:3425/v1/".into(),
            decision_model: "devnas/spark-thx02/THX-02".into(),
            ..ToolRouterConfig::default()
        };
        assert!(with_v1.is_enabled());
        assert_eq!(with_v1.endpoint_url(), "http://127.0.0.1:3425/v1/systemone");

        for off in ["off", "OFF", "", "   "] {
            let cfg = ToolRouterConfig {
                decision_model: off.into(),
                ..ToolRouterConfig::default()
            };
            assert!(!cfg.is_enabled(), "model={off:?} must disable ToolRouter");
        }
    }

    #[test]
    fn parser_matches_live_probed_systemone_schema_and_enforces_confidence_threshold() {
        let allowed: HashSet<String> = ["get_current_time", "delegate_background"]
            .into_iter()
            .map(ToString::to_string)
            .collect();

        // Exact live-probed Magpie response structure.
        let live_ok = json!({
            "model": "nemotron-3.5-decision-8b",
            "answers": {
                "tool_choice": {
                    "type": "choice",
                    "choice": "get_current_time",
                    "probabilities": {
                        "get_current_time": 0.9977,
                        "delegate_background": 0.0006,
                        "none": 0.0017
                    },
                    "confidence": 0.9966
                }
            },
            "usage": {"input_tokens": 194, "output_tokens": 0}
        });
        let dec = parse_system_one_choice_response(&live_ok, &allowed, 0.55, 102.5).unwrap();
        assert_eq!(dec.selected_tool.as_deref(), Some("get_current_time"));
        assert!((dec.confidence - 0.9966).abs() < 1e-6);
        assert!(dec.fallback_reason.is_none());

        // Explicit `none` choice.
        let live_none = json!({
            "answers": {
                "tool_choice": {
                    "type": "choice",
                    "choice": "none",
                    "probabilities": {"get_current_time": 0.001, "none": 0.998},
                    "confidence": 0.997
                }
            }
        });
        let dec_none = parse_system_one_choice_response(&live_none, &allowed, 0.55, 98.0).unwrap();
        assert!(dec_none.selected_tool.is_none());
        assert_eq!(dec_none.raw_choice, "none");
        assert!(dec_none.fallback_reason.is_none());

        // Low-confidence tool choice (< 0.55) degrades cleanly to direct answer (`None`).
        let low_conf = json!({
            "answers": {
                "tool_choice": {
                    "type": "choice",
                    "choice": "delegate_background",
                    "probabilities": {"delegate_background": 0.49, "none": 0.45},
                    "confidence": 0.48
                }
            }
        });
        let dec_low = parse_system_one_choice_response(&low_conf, &allowed, 0.55, 95.0).unwrap();
        assert!(dec_low.selected_tool.is_none());
        assert!(
            dec_low
                .fallback_reason
                .as_deref()
                .unwrap_or("")
                .starts_with("below_confidence_threshold")
        );
    }

    #[test]
    fn request_body_uses_object_criteria_and_compact_single_trigger_schema() {
        let req = ToolRouteRequest {
            user_text: "现在几点了".into(),
            recent_history: vec!["U:你好 A:你好".into()],
            candidate_tool: Some(REQUEST_TOOL_TRIGGER_NAME.into()),
            catalog: sample_catalog(),
            ..ToolRouteRequest::default()
        };
        let body = build_system_one_request_body(DEFAULT_DECISION_MODEL, &req);
        assert_eq!(body["model"], DEFAULT_DECISION_MODEL);
        let criteria = body["questions"]["tool_choice"]["criteria"]
            .as_object()
            .expect("criteria must be a JSON object");
        assert!(criteria.contains_key("get_current_time"));
        assert!(criteria.contains_key("delegate_background"));
        assert!(criteria.contains_key("none"));
        assert!(!criteria.contains_key(REQUEST_TOOL_TRIGGER_NAME));

        let trig = request_tool_chat_template_def();
        assert_eq!(trig["function"]["name"], REQUEST_TOOL_TRIGGER_NAME);
        assert!(
            trig["function"]["parameters"]["required"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn systemone_router_succeeds_against_local_mock_and_fails_open_on_error_or_unreachable() {
        // 1. Mock local HTTP server returning live-compatible System One choice JSON.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_thread = std::thread::spawn(move || {
            for idx in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 1024];
                let mut header_end = None;
                while header_end.is_none() {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                    header_end = req_buf.windows(4).position(|w| w == b"\r\n\r\n");
                }
                if let Some(end) = header_end {
                    let headers = String::from_utf8_lossy(&req_buf[..end]);
                    let content_len = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    while req_buf.len() < end + 4 + content_len {
                        let n = stream.read(&mut tmp).unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        req_buf.extend_from_slice(&tmp[..n]);
                    }
                }
                if idx == 0 {
                    let body = r#"{"model":"nemotron-3.5-decision-8b","answers":{"tool_choice":{"type":"choice","choice":"get_current_time","probabilities":{"get_current_time":0.996,"none":0.004},"confidence":0.995}},"usage":{"input_tokens":240,"output_tokens":0}}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                } else {
                    let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 5\r\nConnection: close\r\n\r\nerror";
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                }
            }
        });

        let router = SystemOneToolRouter::new(ToolRouterConfig {
            decision_base_url: format!("http://{addr}"),
            timeout_ms: 1500,
            ..ToolRouterConfig::default()
        });
        let req = ToolRouteRequest {
            user_text: "现在几点了".into(),
            recent_history: Vec::new(),
            candidate_tool: Some(REQUEST_TOOL_TRIGGER_NAME.into()),
            catalog: sample_catalog(),
            ..ToolRouteRequest::default()
        };

        let ok_dec = router.route(req.clone()).await;
        assert_eq!(ok_dec.selected_tool.as_deref(), Some("get_current_time"));
        assert!(!ok_dec.is_fail_open());

        // 2. HTTP 500 fails open cleanly without panicking or hanging.
        let err_dec = router.route(req.clone()).await;
        assert!(err_dec.selected_tool.is_none());
        assert!(err_dec.is_fail_open());
        server_thread.join().unwrap();

        // 3. Unreachable port fails open cleanly.
        let dead_router = SystemOneToolRouter::new(ToolRouterConfig {
            decision_base_url: "http://127.0.0.1:1".into(),
            timeout_ms: 400,
            ..ToolRouterConfig::default()
        });
        let dead_dec = dead_router.route(req).await;
        assert!(dead_dec.selected_tool.is_none());
        assert!(dead_dec.is_fail_open());
    }

    #[test]
    fn unified_pre_speak_schema_and_parser_cover_all_four_routes_and_helpers() {
        assert_eq!(ToolRoutingMode::default(), ToolRoutingMode::UnifiedPreSpeak);
        assert_eq!(
            ToolRoutingMode::UnifiedPreSpeak.as_str(),
            "unified-pre-speak"
        );
        assert!(is_empty_or_punctuation_only(""));
        assert!(is_empty_or_punctuation_only("   ，。！？...  "));
        assert!(!is_empty_or_punctuation_only("你好！"));
        assert!(!is_empty_or_punctuation_only("42"));
        assert!((l2_norm_f32(&[3.0, 4.0]) - 5.0).abs() < 1e-6);

        // Request body includes front_direct + escalate_foreground + tools + delegate_background.
        let req_all = ToolRouteRequest {
            user_text: "解释一下量子纠缠".into(),
            recent_history: vec!["U:你好 A:你好".into()],
            candidate_tool: None,
            catalog: sample_catalog(),
            unified_mode: true,
            allow_escalation: true,
            allow_background_delegation: true,
        };
        let body_all = build_system_one_request_body(DEFAULT_DECISION_MODEL, &req_all);
        let criteria = body_all["questions"]["tool_choice"]["criteria"]
            .as_object()
            .unwrap();
        assert!(criteria.contains_key(FRONT_DIRECT_CHOICE));
        assert!(criteria.contains_key(ESCALATE_FOREGROUND_CHOICE));
        assert!(
            criteria[ESCALATE_FOREGROUND_CHOICE]
                .as_str()
                .unwrap()
                .contains("open app")
        );
        assert!(criteria.contains_key("get_current_time"));
        assert!(criteria.contains_key("delegate_background"));
        assert!(!criteria.contains_key("none"));

        // When escalation and background delegation are disabled, both are omitted from criteria.
        let req_min = ToolRouteRequest {
            allow_escalation: false,
            allow_background_delegation: false,
            ..req_all
        };
        let body_min = build_system_one_request_body(DEFAULT_DECISION_MODEL, &req_min);
        let criteria_min = body_min["questions"]["tool_choice"]["criteria"]
            .as_object()
            .unwrap();
        assert!(criteria_min.contains_key(FRONT_DIRECT_CHOICE));
        assert!(!criteria_min.contains_key(ESCALATE_FOREGROUND_CHOICE));
        assert!(!criteria_min.contains_key("delegate_background"));
        assert!(criteria_min.contains_key("get_current_time"));

        let allowed: HashSet<String> = [
            "get_current_time",
            "delegate_background",
            ESCALATE_FOREGROUND_CHOICE,
        ]
        .into_iter()
        .map(ToString::to_string)
        .collect();

        // 1. front_direct
        let dec_front = parse_system_one_choice_response(
            &json!({
                "answers": {
                    "tool_choice": {
                        "choice": "front_direct",
                        "probabilities": {"front_direct": 0.98, "escalate_foreground": 0.02},
                        "confidence": 0.98
                    }
                }
            }),
            &allowed,
            0.55,
            88.0,
        )
        .unwrap();
        assert_eq!(dec_front.unified_target(), UnifiedRouteTarget::FrontDirect);
        assert!(!dec_front.is_fail_open());

        // 2. escalate_foreground
        let dec_esc = parse_system_one_choice_response(
            &json!({
                "answers": {
                    "tool_choice": {
                        "choice": "escalate_foreground",
                        "probabilities": {"escalate_foreground": 0.94, "front_direct": 0.05},
                        "confidence": 0.94
                    }
                }
            }),
            &allowed,
            0.55,
            91.0,
        )
        .unwrap();
        assert_eq!(
            dec_esc.unified_target(),
            UnifiedRouteTarget::EscalateForeground
        );
        assert!(dec_esc.escalate_foreground);
        assert!(dec_esc.selected_tool.is_none());

        // 3. escalate_foreground rejected if not in allowed set (e.g. --escalation-model off)
        let allowed_no_esc: HashSet<String> = ["get_current_time"]
            .into_iter()
            .map(ToString::to_string)
            .collect();
        let dec_esc_off = parse_system_one_choice_response(
            &json!({
                "answers": {
                    "tool_choice": {
                        "choice": "escalate_foreground",
                        "confidence": 0.99
                    }
                }
            }),
            &allowed_no_esc,
            0.55,
            90.0,
        )
        .unwrap();
        assert_eq!(
            dec_esc_off.unified_target(),
            UnifiedRouteTarget::FrontDirect
        );

        // 4. concrete tool & delegate_background
        let dec_bg = parse_system_one_choice_response(
            &json!({
                "answers": {
                    "tool_choice": {
                        "choice": "delegate_background",
                        "probabilities": {"delegate_background": 0.91, "escalate_foreground": 0.07},
                        "confidence": 0.91
                    }
                }
            }),
            &allowed,
            0.55,
            94.0,
        )
        .unwrap();
        assert_eq!(
            dec_bg.unified_target(),
            UnifiedRouteTarget::Tool("delegate_background".into())
        );
    }

    #[test]
    fn classify_tool_router_interface_mismatch_distinguishes_parse_errors_from_normal_fallbacks() {
        let mk = |reason: Option<&str>| ToolRouteDecision {
            selected_tool: None,
            escalate_foreground: false,
            raw_choice: "fail_open".into(),
            confidence: 0.0,
            probabilities: BTreeMap::new(),
            latency_ms: 1.0,
            fallback_reason: reason.map(ToString::to_string),
        };
        assert_eq!(
            classify_tool_router_interface_mismatch(&mk(Some(
                "protocol error: systemone response missing answers.tool_choice"
            ))),
            Some("missing_tool_choice")
        );
        assert_eq!(
            classify_tool_router_interface_mismatch(&mk(Some(
                "protocol error: systemone response missing tool_choice.choice"
            ))),
            Some("missing_choice_field")
        );
        assert_eq!(
            classify_tool_router_interface_mismatch(&mk(Some("unknown_choice:hallucinated_tool"))),
            Some("unknown_choice")
        );
        assert_eq!(
            classify_tool_router_interface_mismatch(&mk(Some("systemone invalid json: EOF"))),
            Some("invalid_json")
        );
        assert_eq!(
            classify_tool_router_interface_mismatch(&mk(Some(
                "below_confidence_threshold:0.420<0.55"
            ))),
            None
        );
        assert_eq!(
            classify_tool_router_interface_mismatch(&mk(Some("router_disabled"))),
            None
        );
        assert_eq!(classify_tool_router_interface_mismatch(&mk(None)), None);
    }

    #[test]
    fn unified_request_body_strips_app_control_from_escalation_only_when_delegate_acp_present() {
        // Without delegate_acp: pre-ACP refusal routing stays intact.
        let req_without_acp = ToolRouteRequest {
            user_text: "帮我打开音乐app".into(),
            recent_history: Vec::new(),
            candidate_tool: None,
            catalog: sample_catalog(),
            unified_mode: true,
            allow_escalation: true,
            allow_background_delegation: true,
        };
        let body_without_acp =
            build_system_one_request_body(DEFAULT_DECISION_MODEL, &req_without_acp);
        let q_off = &body_without_acp["questions"]["tool_choice"];
        let esc_off = q_off["criteria"][ESCALATE_FOREGROUND_CHOICE]
            .as_str()
            .unwrap();
        let instr_off = q_off["instructions"].as_str().unwrap();
        assert!(esc_off.contains("open app"));
        assert!(esc_off.contains("device control"));
        assert!(instr_off.contains("app control"));
        assert!(q_off["criteria"].get(DELEGATE_ACP_TOOL_NAME).is_none());

        // With delegate_acp: escalate_foreground drops app/device control while keeping weather,
        // instructions explicitly reference delegate_acp, and delegate_acp criterion is clear English.
        let mut catalog_with_acp = sample_catalog();
        let acp_tool = crate::background_tasks::DelegateAcpTool::new();
        let acp_spec = crate::tool_runtime::ToolExecutor::spec(&acp_tool);
        catalog_with_acp.push(ToolCatalogEntry {
            name: DELEGATE_ACP_TOOL_NAME.into(),
            description: acp_spec.description.clone(),
            requires_arguments: true,
        });
        let req_with_acp = ToolRouteRequest {
            catalog: catalog_with_acp,
            ..req_without_acp
        };
        let body_with_acp = build_system_one_request_body(DEFAULT_DECISION_MODEL, &req_with_acp);
        let q_on = &body_with_acp["questions"]["tool_choice"];
        let esc_on = q_on["criteria"][ESCALATE_FOREGROUND_CHOICE]
            .as_str()
            .unwrap();
        let instr_on = q_on["instructions"].as_str().unwrap();
        let acp_crit = q_on["criteria"][DELEGATE_ACP_TOOL_NAME].as_str().unwrap();

        assert!(!esc_on.contains("open app"));
        assert!(!esc_on.contains("device control"));
        assert!(!esc_on.contains("app control"));
        assert!(esc_on.contains("weather"));
        assert!(instr_on.contains(DELEGATE_ACP_TOOL_NAME));
        assert!(!instr_on.contains("app control"));
        assert!(acp_crit.contains("open"));
        assert!(acp_crit.contains("Safari"));
        assert!(acp_crit.contains("screen"));
        assert!(acp_crit.contains("click"));
    }

    #[tokio::test]
    #[ignore = "requires live local Magpie System One server on http://127.0.0.1:3425/v1/systemone"]
    async fn live_system_one_nine_utterance_acp_routing_probe() {
        let registry = crate::tool_runtime::ToolRegistry::with_builtins_and_acp(true);
        let catalog: Vec<ToolCatalogEntry> = registry
            .specs_for_front_model()
            .into_iter()
            .map(|spec| ToolCatalogEntry {
                requires_arguments: tool_spec_requires_arguments(&spec),
                name: spec.name,
                description: spec.description,
            })
            .collect();

        let router = SystemOneToolRouter::new(ToolRouterConfig::default());
        let cases: [(&str, &str); 9] = [
            ("帮我打开音乐app", DELEGATE_ACP_TOOL_NAME),
            ("帮我打开音乐", DELEGATE_ACP_TOOL_NAME),
            ("帮我打开Safari浏览器", DELEGATE_ACP_TOOL_NAME),
            (
                "看一下当前屏幕画面，帮我点右上角的设置",
                DELEGATE_ACP_TOOL_NAME,
            ),
            ("把微信切到前台", DELEGATE_ACP_TOOL_NAME),
            ("你好", FRONT_DIRECT_CHOICE),
            ("今天北京天气怎么样", ESCALATE_FOREGROUND_CHOICE),
            ("解释一下快速排序的时间复杂度", ESCALATE_FOREGROUND_CHOICE),
            ("在哪儿开那个电脑控制呀", ESCALATE_FOREGROUND_CHOICE),
        ];

        let mut failures = Vec::new();
        for (idx, (utterance, expected)) in cases.iter().enumerate() {
            let req = ToolRouteRequest {
                user_text: (*utterance).to_string(),
                recent_history: Vec::new(),
                candidate_tool: None,
                catalog: catalog.clone(),
                unified_mode: true,
                allow_escalation: true,
                allow_background_delegation: true,
            };
            let dec = router.route(req).await;
            let actual = match dec.unified_target() {
                UnifiedRouteTarget::FrontDirect => FRONT_DIRECT_CHOICE.to_string(),
                UnifiedRouteTarget::EscalateForeground => ESCALATE_FOREGROUND_CHOICE.to_string(),
                UnifiedRouteTarget::Tool(name) => name,
            };
            let probs_json = serde_json::to_string(&dec.probabilities).unwrap_or_default();
            println!(
                "PROBE|{}|{}|expected={}|actual={}|raw={}|conf={:.4}|lat_ms={:.1}|fallback={:?}|probs={}",
                idx + 1,
                utterance,
                expected,
                actual,
                dec.raw_choice,
                dec.confidence,
                dec.latency_ms,
                dec.fallback_reason,
                probs_json
            );
            if actual != *expected {
                failures.push(format!(
                    "#{}: {:?} expected={} got={} (raw={}, conf={:.4}, probs={})",
                    idx + 1,
                    utterance,
                    expected,
                    actual,
                    dec.raw_choice,
                    dec.confidence,
                    probs_json
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "live System One 9-utterance routing probe failed:\n{}",
            failures.join("\n")
        );
    }
}
