//! Zero-weight, zero-GPU, zero-network offline [`ExecutionHarness`] policy replay over
//! `serve-p1a` daily flywheel `events.jsonl` traces (`#145`).
//!
//! Strictly read-only on the input directory/file. Replays four deterministic policy axes per
//! trace turn without loading model weights, touching Metal, or opening network sockets:
//! 1. 4-state `ConversationContext` classification (`context_state` drift);
//! 2. `Tool router` (`POST /v1/systemone`) offline request body & criteria construction diff;
//! 3. `ClauseAudio` / `SpokenClauseSplitter` clause segmentation, pause duration, and violation
//!    checks (`prohibited_zh_boundary`, `overlong_clause`);
//! 4. `PronunciationTable` spoken TTS normalization, replacement hit details, and
//!    `empty_normalization` violation checks.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    clause_audio::{
        count_visible_chars, inter_clause_pause_samples_with_harness,
        split_text_into_clauses_with_harness,
    },
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    live_mic::LiveHistoryEntry,
    model_escalation::{
        SpokenClauseSplitter, UserUtteranceSignals, build_escalation_system_prompt_with_harness,
        classify_conversation_context_with_harness,
    },
    protocol::AUDIO_OUT_SAMPLE_RATE,
    tool_router::{
        DEFAULT_DECISION_MODEL, ToolCatalogEntry, ToolRouteRequest,
        build_system_one_request_body_with_harness, format_recent_history_snippets_with_harness,
    },
    tool_runtime::{PronunciationHit, ToolRegistry},
};

/// Canonical report format identifier for offline Execution Harness replay output.
pub const HARNESS_REPLAY_FORMAT: &str = "lfm3-duplex-harness-replay-v1";
/// Canonical schema version for [`HarnessReplayReport`].
pub const HARNESS_REPLAY_VERSION: u32 = 1;

/// Safety ceiling on single-clause visible character length beyond which TTS prosody degrades.
const HARD_OVERLONG_CLAUSE_CHARS: usize = 48;

/// Offline options governing how [`replay_flywheel_events_with_harnesses`] constructs synthetic
/// `Tool router` requests (purely offline, zero network calls).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessReplayOptions {
    pub decision_model: String,
    pub allow_escalation: bool,
    pub allow_background_delegation: bool,
}

impl Default for HarnessReplayOptions {
    fn default() -> Self {
        Self {
            decision_model: DEFAULT_DECISION_MODEL.to_string(),
            allow_escalation: true,
            allow_background_delegation: true,
        }
    }
}

/// Compact identity block describing one [`ExecutionHarness`] participating in a replay run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessIdentity {
    pub name: String,
    pub schema_version: u32,
    pub fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_path: Option<String>,
}

impl HarnessIdentity {
    pub fn from_harness(harness: &ExecutionHarness, profile_path: Option<&Path>) -> Self {
        Self {
            name: harness.name().to_string(),
            schema_version: harness.schema_version(),
            fingerprint: harness.fingerprint().to_string(),
            profile_path: profile_path.map(|p| p.display().to_string()),
        }
    }
}

/// One assembled chronological turn extracted read-only from `serve-p1a` `events.jsonl`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReplayTurnRecord {
    pub ws_epoch: u64,
    pub turn_id: u64,
    pub turn_epoch: u64,
    pub user_text: String,
    pub user_audio_ms: u64,
    pub mean_rms_db: Option<f32>,
    pub just_barged_in: bool,
    pub recorded_context_state: Option<String>,
    pub recorded_resolved_route: Option<String>,
    pub response_source: Option<String>,
    pub emitted_clauses: Vec<String>,
    pub assistant_text: String,
    pub recent_history: Vec<LiveHistoryEntry>,
}

/// Per-turn 4-state `ConversationContext` replay comparison.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextReplayDiff {
    pub evaluated: bool,
    pub changed: bool,
    pub recorded_context_state: Option<String>,
    pub base_context_state: String,
    pub candidate_context_state: String,
    pub escalation_prompt_changed: bool,
}

/// Per-turn offline `Tool router` request body & criteria comparison (zero network calls).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRouterReplayDiff {
    pub evaluated: bool,
    pub changed: bool,
    pub changed_fields: Vec<String>,
    pub base_criteria_keys: Vec<String>,
    pub candidate_criteria_keys: Vec<String>,
}

/// Per-turn `ClauseAudio` / `SpokenClauseSplitter` segmentation & pause comparison.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClauseSplitReplayDiff {
    pub evaluated: bool,
    pub changed: bool,
    pub split_profile: String,
    pub base_clauses: Vec<String>,
    pub candidate_clauses: Vec<String>,
    pub base_char_counts: Vec<usize>,
    pub candidate_char_counts: Vec<usize>,
    pub clause_count_delta: isize,
    pub base_total_pause_ms: usize,
    pub candidate_total_pause_ms: usize,
    pub pause_ms_delta: isize,
}

/// Per-clause spoken normalization change detail.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PronunciationClauseDiff {
    pub clause_index: usize,
    pub raw_text: String,
    pub base_normalized: String,
    pub candidate_normalized: String,
}

/// Per-turn `PronunciationTable` + built-in spoken normalization comparison.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PronunciationReplayDiff {
    pub evaluated: bool,
    pub changed: bool,
    pub base_hits: Vec<PronunciationHit>,
    pub candidate_hits: Vec<PronunciationHit>,
    pub changed_clauses: Vec<PronunciationClauseDiff>,
}

/// Policy safety violation detected while replaying a candidate [`ExecutionHarness`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayViolation {
    pub ws_epoch: u64,
    pub turn_id: u64,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clause_index: Option<usize>,
    pub detail: String,
}

/// Complete per-turn behavioral comparison emitted in [`HarnessReplayReport::turns`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnReplayDiff {
    pub ws_epoch: u64,
    pub turn_id: u64,
    pub turn_epoch: u64,
    pub status: String,
    pub changed_axes: Vec<String>,
    pub user_text: String,
    pub assistant_text: String,
    pub context: ContextReplayDiff,
    pub tool_router: ToolRouterReplayDiff,
    pub clause_split: ClauseSplitReplayDiff,
    pub pronunciation: PronunciationReplayDiff,
}

/// Aggregate counters across all replayed turns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HarnessReplaySummary {
    pub zero_diff_turns: usize,
    pub divergent_turns: usize,
    pub context_drift_turns: usize,
    pub escalation_prompt_changed_turns: usize,
    pub tool_router_changed_turns: usize,
    pub clause_split_evaluated_turns: usize,
    pub clause_split_changed_turns: usize,
    pub clause_split_change_rate: f64,
    pub pronunciation_changed_turns: usize,
    pub pronunciation_hit_total: usize,
    pub violation_count: usize,
    pub violations_by_kind: BTreeMap<String, usize>,
}

/// Deterministic structured JSON report emitted by `lfm3-duplex replay-harness`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HarnessReplayReport {
    pub format: String,
    pub version: u32,
    pub input_path: String,
    pub events_loaded: usize,
    pub turns_replayed: usize,
    pub base_harness: HarnessIdentity,
    pub candidate_harness: HarnessIdentity,
    pub summary: HarnessReplaySummary,
    pub violations: Vec<ReplayViolation>,
    pub turns: Vec<TurnReplayDiff>,
}

/// Resolves a daily flywheel directory (containing `events.jsonl`) or direct `events.jsonl` path
/// strictly read-only without modifying the filesystem.
pub fn resolve_replay_events_path(input: &Path) -> Result<PathBuf> {
    if input.is_dir() {
        let candidate = input.join("events.jsonl");
        if candidate.is_file() {
            return Ok(candidate);
        }
        return Err(DuplexError::Protocol(format!(
            "flywheel directory {} does not contain events.jsonl",
            input.display()
        )));
    }
    if input.is_file() {
        return Ok(input.to_path_buf());
    }
    Err(DuplexError::Protocol(format!(
        "replay input path does not exist: {}",
        input.display()
    )))
}

/// Loads `events.jsonl` read-only from `events_path` and assembles chronological [`ReplayTurnRecord`]s.
pub fn load_flywheel_turns_from_file(events_path: &Path) -> Result<(usize, Vec<ReplayTurnRecord>)> {
    let raw = fs::read_to_string(events_path).map_err(|e| {
        DuplexError::Protocol(format!(
            "read flywheel events file {}: {e}",
            events_path.display()
        ))
    })?;
    parse_flywheel_events_jsonl(&raw)
}

/// Parses `events.jsonl` text into chronological [`ReplayTurnRecord`]s (pure in-memory function).
pub fn parse_flywheel_events_jsonl(raw: &str) -> Result<(usize, Vec<ReplayTurnRecord>)> {
    let mut events_loaded = 0usize;
    let mut turn_order: Vec<(u64, u64)> = Vec::new();
    let mut turns_map: BTreeMap<(u64, u64), ReplayTurnRecord> = BTreeMap::new();
    let mut last_barge_by_ws: BTreeMap<u64, bool> = BTreeMap::new();

    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: Value = serde_json::from_str(trimmed).map_err(|e| {
            DuplexError::Protocol(format!(
                "invalid JSON in events.jsonl at line {}: {e}",
                line_idx + 1
            ))
        })?;
        events_loaded += 1;

        let event_name = rec.get("event").and_then(Value::as_str).unwrap_or("");
        let ws_epoch = rec.get("ws_epoch").and_then(Value::as_u64).unwrap_or(0);
        let data = rec.get("data").unwrap_or(&Value::Null);

        let Some(turn_id) = data.get("turn_id").and_then(Value::as_u64) else {
            continue;
        };
        let key = (ws_epoch, turn_id);
        let is_new = !turns_map.contains_key(&key);
        let entry = turns_map.entry(key).or_insert_with(|| {
            let prior_barged = last_barge_by_ws.get(&ws_epoch).copied().unwrap_or(false);
            ReplayTurnRecord {
                ws_epoch,
                turn_id,
                just_barged_in: prior_barged,
                ..ReplayTurnRecord::default()
            }
        });
        if is_new {
            turn_order.push(key);
        }
        if let Some(ep) = data.get("turn_epoch").and_then(Value::as_u64)
            && entry.turn_epoch == 0
        {
            entry.turn_epoch = ep;
        }

        match event_name {
            "user_asr" => {
                if let Some(text) = data.get("text").and_then(Value::as_str)
                    && !text.trim().is_empty()
                {
                    entry.user_text = text.to_string();
                }
                if let Some(ms) = data.get("audio_ms").and_then(Value::as_u64) {
                    entry.user_audio_ms = ms;
                }
                if let Some(rms) = data
                    .get("mean_rms_db")
                    .or_else(|| data.get("rms_db"))
                    .and_then(Value::as_f64)
                {
                    entry.mean_rms_db = Some(rms as f32);
                }
                if data
                    .get("interrupted")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    entry.just_barged_in = true;
                }
            }
            "unified_route_trace" => {
                if entry.user_text.is_empty()
                    && let Some(text) = data.get("user_text").and_then(Value::as_str)
                {
                    entry.user_text = text.to_string();
                }
                if let Some(ctx) = data.get("context_state").and_then(Value::as_str) {
                    entry.recorded_context_state = Some(ctx.to_string());
                }
                if let Some(route) = data.get("resolved_route").and_then(Value::as_str) {
                    entry.recorded_resolved_route = Some(route.to_string());
                }
            }
            "speak_onset" => {
                if entry.mean_rms_db.is_none()
                    && let Some(rms) = data.get("rms_db").and_then(Value::as_f64)
                {
                    entry.mean_rms_db = Some(rms as f32);
                }
                if let Some(src) = data.get("response_source").and_then(Value::as_str) {
                    entry.response_source = Some(src.to_string());
                }
            }
            "clause_emit" => {
                if let Some(src) = data.get("response_source").and_then(Value::as_str)
                    && entry.response_source.is_none()
                {
                    entry.response_source = Some(src.to_string());
                }
                if let Some(text) = data.get("text").and_then(Value::as_str)
                    && !text.trim().is_empty()
                {
                    entry.emitted_clauses.push(text.to_string());
                }
            }
            "barge_in" => {
                last_barge_by_ws.insert(ws_epoch, true);
                if entry.emitted_clauses.is_empty()
                    && let Some(prefix) = data.get("spoken_prefix").and_then(Value::as_str)
                    && !prefix.trim().is_empty()
                {
                    entry.emitted_clauses.push(prefix.to_string());
                }
            }
            "speak_done" => {
                last_barge_by_ws.insert(ws_epoch, false);
                if let Some(src) = data.get("response_source").and_then(Value::as_str)
                    && entry.response_source.is_none()
                {
                    entry.response_source = Some(src.to_string());
                }
            }
            _ => {}
        }
    }

    let mut history_by_ws: BTreeMap<u64, Vec<LiveHistoryEntry>> = BTreeMap::new();
    let mut turns = Vec::with_capacity(turn_order.len());
    for key in turn_order {
        if let Some(mut turn) = turns_map.remove(&key) {
            turn.assistant_text = turn.emitted_clauses.concat();
            let hist = history_by_ws.entry(turn.ws_epoch).or_default();
            turn.recent_history = hist.clone();
            if !turn.user_text.trim().is_empty() || !turn.assistant_text.trim().is_empty() {
                hist.push(LiveHistoryEntry::Qa {
                    user_text: turn.user_text.clone(),
                    assistant_text: turn.assistant_text.clone(),
                });
            }
            turns.push(turn);
        }
    }

    Ok((events_loaded, turns))
}

fn default_replay_tool_catalog() -> Vec<ToolCatalogEntry> {
    ToolRegistry::with_builtins()
        .specs_for_front_model()
        .iter()
        .map(ToolCatalogEntry::from_spec)
        .collect()
}

fn diff_tool_router_bodies(base: &Value, cand: &Value) -> Vec<String> {
    let mut changed = Vec::new();
    if base.get("model") != cand.get("model") {
        changed.push("model".to_string());
    }
    if base.pointer("/state/user") != cand.pointer("/state/user") {
        changed.push("state.user".to_string());
    }
    if base.pointer("/state/history") != cand.pointer("/state/history") {
        changed.push("state.history".to_string());
    }
    if base.pointer("/questions/tool_choice/instructions")
        != cand.pointer("/questions/tool_choice/instructions")
    {
        changed.push("instructions".to_string());
    }
    let base_crit = base
        .pointer("/questions/tool_choice/criteria")
        .and_then(Value::as_object);
    let cand_crit = cand
        .pointer("/questions/tool_choice/criteria")
        .and_then(Value::as_object);
    let mut all_keys = BTreeSet::new();
    if let Some(m) = base_crit {
        all_keys.extend(m.keys().cloned());
    }
    if let Some(m) = cand_crit {
        all_keys.extend(m.keys().cloned());
    }
    for k in all_keys {
        let bv = base_crit.and_then(|m| m.get(&k));
        let cv = cand_crit.and_then(|m| m.get(&k));
        if bv != cv {
            changed.push(format!("criteria.{k}"));
        }
    }
    changed
}

fn extract_criteria_keys(body: &Value) -> Vec<String> {
    body.pointer("/questions/tool_choice/criteria")
        .and_then(Value::as_object)
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default()
}

fn split_turn_clauses(
    text: &str,
    is_escalation: bool,
    harness: &Arc<ExecutionHarness>,
) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    if is_escalation {
        let mut splitter = SpokenClauseSplitter::with_harness(usize::MAX, Arc::clone(harness));
        let mut clauses = splitter.push_delta(text);
        clauses.extend(splitter.finish());
        clauses
    } else {
        split_text_into_clauses_with_harness(text, harness.clause_audio_config(), harness)
    }
}

fn clause_pause_ms_total(clauses: &[String], harness: &ExecutionHarness) -> usize {
    if clauses.len() <= 1 {
        return 0;
    }
    clauses[..clauses.len() - 1]
        .iter()
        .map(|c| {
            let samples =
                inter_clause_pause_samples_with_harness(c, AUDIO_OUT_SAMPLE_RATE, harness);
            (samples * 1000) / (AUDIO_OUT_SAMPLE_RATE as usize)
        })
        .sum()
}

fn merge_pronunciation_hits(per_clause_hits: Vec<Vec<PronunciationHit>>) -> Vec<PronunciationHit> {
    let mut totals: BTreeMap<(String, String), usize> = BTreeMap::new();
    for hits in per_clause_hits {
        for hit in hits {
            *totals.entry((hit.source, hit.spoken)).or_insert(0) += hit.count;
        }
    }
    totals
        .into_iter()
        .map(|((source, spoken), count)| PronunciationHit {
            source,
            spoken,
            count,
        })
        .collect()
}

/// Runs deterministic offline 4-axis policy replay comparing `base` vs `candidate`
/// [`ExecutionHarness`] across pre-loaded [`ReplayTurnRecord`]s (zero GPU, zero network).
#[allow(clippy::too_many_arguments)]
pub fn replay_turns_with_harnesses(
    input_path_label: impl Into<String>,
    events_loaded: usize,
    turns: &[ReplayTurnRecord],
    base: &Arc<ExecutionHarness>,
    base_profile_path: Option<&Path>,
    candidate: &Arc<ExecutionHarness>,
    candidate_profile_path: Option<&Path>,
    options: &HarnessReplayOptions,
) -> HarnessReplayReport {
    let catalog = default_replay_tool_catalog();
    let mut turn_diffs = Vec::with_capacity(turns.len());
    let mut violations = Vec::new();
    let mut violations_by_kind: BTreeMap<String, usize> = BTreeMap::from([
        ("prohibited_zh_boundary".to_string(), 0),
        ("overlong_clause".to_string(), 0),
        ("empty_normalization".to_string(), 0),
    ]);

    let mut zero_diff_turns = 0usize;
    let mut divergent_turns = 0usize;
    let mut context_drift_turns = 0usize;
    let mut escalation_prompt_changed_turns = 0usize;
    let mut tool_router_changed_turns = 0usize;
    let mut clause_split_evaluated_turns = 0usize;
    let mut clause_split_changed_turns = 0usize;
    let mut pronunciation_changed_turns = 0usize;
    let mut pronunciation_hit_total = 0usize;

    for turn in turns {
        let has_user = !turn.user_text.trim().is_empty();
        let has_asst = !turn.assistant_text.trim().is_empty();

        // 1. 4-state conversation context classification + escalation prompt diff.
        let signals = UserUtteranceSignals {
            text: &turn.user_text,
            audio_ms: turn.user_audio_ms,
            mean_rms_db: turn.mean_rms_db,
            just_barged_in: turn.just_barged_in,
        };
        let base_ctx = classify_conversation_context_with_harness(&signals, base);
        let cand_ctx = classify_conversation_context_with_harness(&signals, candidate);
        let base_esc_prompt =
            build_escalation_system_prompt_with_harness(base_ctx, turn.just_barged_in, base);
        let cand_esc_prompt =
            build_escalation_system_prompt_with_harness(cand_ctx, turn.just_barged_in, candidate);
        let context_changed = has_user && (base_ctx != cand_ctx);
        let esc_prompt_changed = has_user && (base_esc_prompt != cand_esc_prompt);
        if context_changed {
            context_drift_turns += 1;
        }
        if esc_prompt_changed {
            escalation_prompt_changed_turns += 1;
        }
        let context_diff = ContextReplayDiff {
            evaluated: has_user,
            changed: context_changed,
            recorded_context_state: turn.recorded_context_state.clone(),
            base_context_state: base_ctx.as_str().to_string(),
            candidate_context_state: cand_ctx.as_str().to_string(),
            escalation_prompt_changed: esc_prompt_changed,
        };

        // 2. Offline Tool router request body / criteria diff (zero network).
        let tool_router_diff = if has_user {
            let base_req = ToolRouteRequest {
                user_text: turn.user_text.clone(),
                recent_history: format_recent_history_snippets_with_harness(
                    &turn.recent_history,
                    base,
                ),
                candidate_tool: None,
                catalog: catalog.clone(),
                allow_background_delegation: options.allow_background_delegation,
                unified_mode: true,
                allow_escalation: options.allow_escalation,
            };
            let cand_req = ToolRouteRequest {
                user_text: turn.user_text.clone(),
                recent_history: format_recent_history_snippets_with_harness(
                    &turn.recent_history,
                    candidate,
                ),
                candidate_tool: None,
                catalog: catalog.clone(),
                allow_background_delegation: options.allow_background_delegation,
                unified_mode: true,
                allow_escalation: options.allow_escalation,
            };
            let base_body = build_system_one_request_body_with_harness(
                &options.decision_model,
                &base_req,
                base,
            );
            let cand_body = build_system_one_request_body_with_harness(
                &options.decision_model,
                &cand_req,
                candidate,
            );
            let changed_fields = diff_tool_router_bodies(&base_body, &cand_body);
            let changed = !changed_fields.is_empty();
            if changed {
                tool_router_changed_turns += 1;
            }
            ToolRouterReplayDiff {
                evaluated: true,
                changed,
                changed_fields,
                base_criteria_keys: extract_criteria_keys(&base_body),
                candidate_criteria_keys: extract_criteria_keys(&cand_body),
            }
        } else {
            ToolRouterReplayDiff {
                evaluated: false,
                changed: false,
                changed_fields: Vec::new(),
                base_criteria_keys: Vec::new(),
                candidate_criteria_keys: Vec::new(),
            }
        };

        // 3. ClauseAudio / SpokenClauseSplitter segmentation & violation checks.
        let is_escalation = turn.response_source.as_deref() == Some("model_escalation");
        let clause_split_diff = if has_asst {
            clause_split_evaluated_turns += 1;
            let base_clauses = split_turn_clauses(&turn.assistant_text, is_escalation, base);
            let cand_clauses = split_turn_clauses(&turn.assistant_text, is_escalation, candidate);
            let base_chars: Vec<usize> = base_clauses
                .iter()
                .map(|c| count_visible_chars(c))
                .collect();
            let cand_chars: Vec<usize> = cand_clauses
                .iter()
                .map(|c| count_visible_chars(c))
                .collect();
            let base_pause = clause_pause_ms_total(&base_clauses, base);
            let cand_pause = clause_pause_ms_total(&cand_clauses, candidate);
            let changed = base_clauses != cand_clauses || base_pause != cand_pause;
            if changed {
                clause_split_changed_turns += 1;
            }

            // Violation checks on candidate clauses.
            let (first_budget, next_budget) = if is_escalation {
                let p = candidate.clause_audio().to_escalation_split_policy();
                (p.first_clause_max_chars, p.clause_max_chars)
            } else {
                let p = candidate.clause_audio().to_local_split_policy();
                (p.first_clause_max_chars, p.clause_max_chars)
            };
            for (idx, clause) in cand_clauses.iter().enumerate() {
                let trimmed = clause.trim();
                let is_non_final = idx + 1 < cand_clauses.len();
                if is_non_final
                    && (candidate.ends_with_prohibited_zh_boundary(trimmed)
                        || base.ends_with_prohibited_zh_boundary(trimmed))
                {
                    *violations_by_kind
                        .entry("prohibited_zh_boundary".to_string())
                        .or_insert(0) += 1;
                    violations.push(ReplayViolation {
                        ws_epoch: turn.ws_epoch,
                        turn_id: turn.turn_id,
                        kind: "prohibited_zh_boundary".to_string(),
                        clause_index: Some(idx),
                        detail: format!(
                            "non-final clause #{idx} ends on prohibited Chinese boundary: {trimmed:?}"
                        ),
                    });
                }
                let budget = if idx == 0 { first_budget } else { next_budget };
                let vis = cand_chars[idx];
                if vis > budget.saturating_add(6) || vis > HARD_OVERLONG_CLAUSE_CHARS {
                    *violations_by_kind
                        .entry("overlong_clause".to_string())
                        .or_insert(0) += 1;
                    violations.push(ReplayViolation {
                        ws_epoch: turn.ws_epoch,
                        turn_id: turn.turn_id,
                        kind: "overlong_clause".to_string(),
                        clause_index: Some(idx),
                        detail: format!(
                            "clause #{idx} has {vis} visible chars (budget={budget}, hard_cap={HARD_OVERLONG_CLAUSE_CHARS}): {trimmed:?}"
                        ),
                    });
                }
            }

            ClauseSplitReplayDiff {
                evaluated: true,
                changed,
                split_profile: if is_escalation {
                    "escalation".to_string()
                } else {
                    "local_clause_audio".to_string()
                },
                clause_count_delta: (cand_clauses.len() as isize) - (base_clauses.len() as isize),
                pause_ms_delta: (cand_pause as isize) - (base_pause as isize),
                base_clauses,
                candidate_clauses: cand_clauses,
                base_char_counts: base_chars,
                candidate_char_counts: cand_chars,
                base_total_pause_ms: base_pause,
                candidate_total_pause_ms: cand_pause,
            }
        } else {
            ClauseSplitReplayDiff {
                evaluated: false,
                changed: false,
                split_profile: "none".to_string(),
                base_clauses: Vec::new(),
                candidate_clauses: Vec::new(),
                base_char_counts: Vec::new(),
                candidate_char_counts: Vec::new(),
                clause_count_delta: 0,
                base_total_pause_ms: 0,
                candidate_total_pause_ms: 0,
                pause_ms_delta: 0,
            }
        };

        // 4. PronunciationTable + spoken normalization replay & empty-normalization checks.
        let norm_inputs: Vec<&str> = if !turn.emitted_clauses.is_empty() {
            turn.emitted_clauses.iter().map(String::as_str).collect()
        } else if has_asst {
            vec![turn.assistant_text.as_str()]
        } else {
            Vec::new()
        };
        let pronunciation_diff = if !norm_inputs.is_empty() {
            let mut base_hit_lists = Vec::with_capacity(norm_inputs.len());
            let mut cand_hit_lists = Vec::with_capacity(norm_inputs.len());
            let mut changed_clauses = Vec::new();
            for (idx, raw_clause) in norm_inputs.iter().enumerate() {
                let (_, b_hits) = base.pronunciation_table().apply_with_hits(raw_clause);
                let (_, c_hits) = candidate.pronunciation_table().apply_with_hits(raw_clause);
                base_hit_lists.push(b_hits);
                cand_hit_lists.push(c_hits);

                let base_norm = base.normalize_for_spoken_tts(raw_clause);
                let cand_norm = candidate.normalize_for_spoken_tts(raw_clause);
                if count_visible_chars(raw_clause) > 0 && count_visible_chars(&cand_norm) == 0 {
                    *violations_by_kind
                        .entry("empty_normalization".to_string())
                        .or_insert(0) += 1;
                    violations.push(ReplayViolation {
                        ws_epoch: turn.ws_epoch,
                        turn_id: turn.turn_id,
                        kind: "empty_normalization".to_string(),
                        clause_index: Some(idx),
                        detail: format!(
                            "spoken normalization emptied non-empty clause #{idx}: raw={raw_clause:?} -> normalized={cand_norm:?}"
                        ),
                    });
                }
                if base_norm != cand_norm {
                    changed_clauses.push(PronunciationClauseDiff {
                        clause_index: idx,
                        raw_text: (*raw_clause).to_string(),
                        base_normalized: base_norm,
                        candidate_normalized: cand_norm,
                    });
                }
            }
            let base_hits = merge_pronunciation_hits(base_hit_lists);
            let cand_hits = merge_pronunciation_hits(cand_hit_lists);
            pronunciation_hit_total += cand_hits.iter().map(|h| h.count).sum::<usize>();
            let changed = !changed_clauses.is_empty();
            if changed {
                pronunciation_changed_turns += 1;
            }
            PronunciationReplayDiff {
                evaluated: true,
                changed,
                base_hits,
                candidate_hits: cand_hits,
                changed_clauses,
            }
        } else {
            PronunciationReplayDiff {
                evaluated: false,
                changed: false,
                base_hits: Vec::new(),
                candidate_hits: Vec::new(),
                changed_clauses: Vec::new(),
            }
        };

        let mut changed_axes = Vec::new();
        if context_diff.changed {
            changed_axes.push("context_state".to_string());
        }
        if tool_router_diff.changed {
            changed_axes.push("tool_router".to_string());
        }
        if clause_split_diff.changed {
            changed_axes.push("clause_split".to_string());
        }
        if pronunciation_diff.changed {
            changed_axes.push("pronunciation".to_string());
        }
        let status = if changed_axes.is_empty() {
            zero_diff_turns += 1;
            "zero_diff".to_string()
        } else {
            divergent_turns += 1;
            "divergent".to_string()
        };

        turn_diffs.push(TurnReplayDiff {
            ws_epoch: turn.ws_epoch,
            turn_id: turn.turn_id,
            turn_epoch: turn.turn_epoch,
            status,
            changed_axes,
            user_text: turn.user_text.clone(),
            assistant_text: turn.assistant_text.clone(),
            context: context_diff,
            tool_router: tool_router_diff,
            clause_split: clause_split_diff,
            pronunciation: pronunciation_diff,
        });
    }

    let clause_split_change_rate = if clause_split_evaluated_turns == 0 {
        0.0
    } else {
        ((clause_split_changed_turns as f64) / (clause_split_evaluated_turns as f64) * 10_000.0)
            .round()
            / 10_000.0
    };

    HarnessReplayReport {
        format: HARNESS_REPLAY_FORMAT.to_string(),
        version: HARNESS_REPLAY_VERSION,
        input_path: input_path_label.into(),
        events_loaded,
        turns_replayed: turn_diffs.len(),
        base_harness: HarnessIdentity::from_harness(base, base_profile_path),
        candidate_harness: HarnessIdentity::from_harness(candidate, candidate_profile_path),
        summary: HarnessReplaySummary {
            zero_diff_turns,
            divergent_turns,
            context_drift_turns,
            escalation_prompt_changed_turns,
            tool_router_changed_turns,
            clause_split_evaluated_turns,
            clause_split_changed_turns,
            clause_split_change_rate,
            pronunciation_changed_turns,
            pronunciation_hit_total,
            violation_count: violations.len(),
            violations_by_kind,
        },
        violations,
        turns: turn_diffs,
    }
}

/// High-level read-only entry point loading a flywheel directory or `events.jsonl` file and
/// comparing `base_harness` (default built-in baseline when `None`) vs `candidate_harness`.
pub fn replay_flywheel_path(
    input: &Path,
    base_harness_path: Option<&Path>,
    candidate_harness_path: &Path,
    options: &HarnessReplayOptions,
) -> Result<HarnessReplayReport> {
    let events_path = resolve_replay_events_path(input)?;
    let base = match base_harness_path {
        Some(p) => Arc::new(
            ExecutionHarness::load_from_file(p)
                .map_err(|e| DuplexError::Protocol(format!("load base harness: {e}")))?,
        ),
        None => ExecutionHarness::shared_default(),
    };
    let candidate = Arc::new(
        ExecutionHarness::load_from_file(candidate_harness_path)
            .map_err(|e| DuplexError::Protocol(format!("load candidate harness: {e}")))?,
    );
    let (events_loaded, turns) = load_flywheel_turns_from_file(&events_path)?;
    Ok(replay_turns_with_harnesses(
        events_path.display().to_string(),
        events_loaded,
        &turns,
        &base,
        base_harness_path,
        &candidate,
        Some(candidate_harness_path),
        options,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_events_jsonl() -> String {
        let records = [
            json!({
                "ts": "2026-12-29T01:00:00.000Z",
                "ws_epoch": 1,
                "event": "user_asr",
                "data": {
                    "turn_id": 1,
                    "turn_epoch": 1,
                    "text": "帮我看看今天天气怎么样",
                    "audio_ms": 1400,
                    "interrupted": false,
                    "skipped": false
                }
            }),
            json!({
                "ts": "2026-12-29T01:00:00.100Z",
                "ws_epoch": 1,
                "event": "unified_route_trace",
                "data": {
                    "turn_id": 1,
                    "turn_epoch": 1,
                    "user_text": "帮我看看今天天气怎么样",
                    "resolved_route": "front_direct",
                    "context_state": "casual"
                }
            }),
            json!({
                "ts": "2026-12-29T01:00:00.200Z",
                "ws_epoch": 1,
                "event": "speak_onset",
                "data": {
                    "turn_id": 1,
                    "turn_epoch": 1,
                    "response_source": "front_2b",
                    "rms_db": -24.0
                }
            }),
            json!({
                "ts": "2026-12-29T01:00:00.350Z",
                "ws_epoch": 1,
                "event": "clause_emit",
                "data": {
                    "turn_id": 1,
                    "turn_epoch": 1,
                    "response_source": "front_2b",
                    "clause_index": 0,
                    "text": "今天天气不错，"
                }
            }),
            json!({
                "ts": "2026-12-29T01:00:00.550Z",
                "ws_epoch": 1,
                "event": "clause_emit",
                "data": {
                    "turn_id": 1,
                    "turn_epoch": 1,
                    "response_source": "front_2b",
                    "clause_index": 1,
                    "text": "适合出去散步和跑 CUDA 测试。"
                }
            }),
            json!({
                "ts": "2026-12-29T01:00:00.800Z",
                "ws_epoch": 1,
                "event": "speak_done",
                "data": {
                    "turn_id": 1,
                    "turn_epoch": 1,
                    "response_source": "front_2b",
                    "reason": "UTTERANCE_EOS"
                }
            }),
            json!({
                "ts": "2026-12-29T01:00:03.000Z",
                "ws_epoch": 1,
                "event": "user_asr",
                "data": {
                    "turn_id": 2,
                    "turn_epoch": 2,
                    "text": "今天聊聊星际探索计划",
                    "audio_ms": 1800,
                    "interrupted": false,
                    "skipped": false
                }
            }),
            json!({
                "ts": "2026-12-29T01:00:03.200Z",
                "ws_epoch": 1,
                "event": "clause_emit",
                "data": {
                    "turn_id": 2,
                    "turn_epoch": 2,
                    "response_source": "front_2b",
                    "clause_index": 0,
                    "text": "这个计划包含很多步骤，而且需要大家一起慢慢完成并且不断复盘总结。"
                }
            }),
        ];
        records
            .into_iter()
            .map(|r| serde_json::to_string(&r).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn default_baseline_self_replay_reports_zero_diff_on_every_turn() {
        let raw = sample_events_jsonl();
        let (events_loaded, turns) = parse_flywheel_events_jsonl(&raw).unwrap();
        assert_eq!(events_loaded, 8);
        assert_eq!(turns.len(), 2);

        let base = ExecutionHarness::shared_default();
        let report = replay_turns_with_harnesses(
            "memory://events.jsonl",
            events_loaded,
            &turns,
            &base,
            None,
            &base,
            None,
            &HarnessReplayOptions::default(),
        );
        assert_eq!(report.format, HARNESS_REPLAY_FORMAT);
        assert_eq!(report.version, HARNESS_REPLAY_VERSION);
        assert_eq!(report.turns_replayed, 2);
        assert_eq!(report.summary.zero_diff_turns, 2);
        assert_eq!(report.summary.divergent_turns, 0);
        assert_eq!(report.summary.context_drift_turns, 0);
        assert_eq!(report.summary.tool_router_changed_turns, 0);
        assert_eq!(report.summary.clause_split_changed_turns, 0);
        assert_eq!(report.summary.clause_split_change_rate, 0.0);
        assert_eq!(report.summary.pronunciation_changed_turns, 0);
        assert!(report.violations.is_empty());
        assert!(report.turns.iter().all(|t| t.status == "zero_diff"));
    }

    #[test]
    fn candidate_harness_detects_all_four_policy_diffs_and_violations() {
        let raw = sample_events_jsonl();
        let (events_loaded, turns) = parse_flywheel_events_jsonl(&raw).unwrap();
        let base = ExecutionHarness::shared_default();

        // Candidate changes:
        // 1. Context classifier: add "星际探索" as analytical cue (turn 2 drifts casual -> analytical).
        // 2. Tool router: customize front_direct_criterion (every user turn router request changes).
        // 3. Clause audio: raise first_clause_max_chars to 40 + comma_pause_ms to 150 (changes cuts & pauses).
        // 4. Pronunciation: map "CUDA" -> "库达" (hits on turn 1).
        let candidate = Arc::new(
            ExecutionHarness::from_json_str(
                r#"{
                    "name": "probe-candidate-1",
                    "model_escalation": {
                        "context_classifier": {
                            "analytical_zh_cues": ["星际探索"]
                        }
                    },
                    "tool_router": {
                        "front_direct_criterion": "简短闲聊直接回复"
                    },
                    "clause_audio": {
                        "first_clause_max_chars": 40,
                        "clause_max_chars": 60,
                        "comma_pause_ms": 150
                    },
                    "pronunciation": {
                        "entries": {
                            "CUDA": "库达"
                        }
                    }
                }"#,
            )
            .expect("valid candidate"),
        );

        let report = replay_turns_with_harnesses(
            "memory://events.jsonl",
            events_loaded,
            &turns,
            &base,
            None,
            &candidate,
            None,
            &HarnessReplayOptions::default(),
        );
        assert_eq!(report.summary.divergent_turns, 2);
        assert_eq!(report.summary.zero_diff_turns, 0);
        assert_eq!(report.summary.context_drift_turns, 1);
        assert_eq!(report.summary.tool_router_changed_turns, 2);
        assert_eq!(report.summary.clause_split_changed_turns, 2);
        assert_eq!(report.summary.pronunciation_changed_turns, 1);
        assert_eq!(report.summary.pronunciation_hit_total, 1);

        // Turn 1 checks: pronunciation hit CUDA -> 库达, tool router criteria.front_direct changed.
        let t1 = &report.turns[0];
        assert_eq!(t1.status, "divergent");
        assert!(t1.changed_axes.contains(&"pronunciation".to_string()));
        assert!(t1.changed_axes.contains(&"tool_router".to_string()));
        assert!(
            t1.tool_router
                .changed_fields
                .contains(&"criteria.front_direct".to_string())
        );
        assert_eq!(t1.pronunciation.candidate_hits.len(), 1);
        assert_eq!(t1.pronunciation.candidate_hits[0].source, "CUDA");
        assert_eq!(t1.pronunciation.candidate_hits[0].spoken, "库达");
        assert!(
            t1.pronunciation.changed_clauses[0]
                .candidate_normalized
                .contains("库达")
        );

        // Turn 2 checks: context drifted casual -> analytical.
        let t2 = &report.turns[1];
        assert!(t2.context.changed);
        assert_eq!(t2.context.base_context_state, "casual");
        assert_eq!(t2.context.candidate_context_state, "analytical");
    }

    #[test]
    fn replay_detects_prohibited_boundary_overlong_clause_and_empty_normalization_violations() {
        let turns = vec![
            ReplayTurnRecord {
                ws_epoch: 1,
                turn_id: 1,
                turn_epoch: 1,
                user_text: "请说明一下".into(),
                user_audio_ms: 800,
                assistant_text: "这是一段非常长而且中间没有任何标点符号用来故意触发超长分句告警和检测边界的完整中文句子测试文本一共超过五十个可见字符".into(),
                emitted_clauses: vec!["ONLYTOKEN".into()],
                ..ReplayTurnRecord::default()
            },
            ReplayTurnRecord {
                ws_epoch: 1,
                turn_id: 2,
                turn_epoch: 2,
                user_text: "第二句".into(),
                user_audio_ms: 800,
                assistant_text: "我们今天聊因为接下来还有重点内容要补充说明".into(),
                emitted_clauses: vec!["我们今天聊因为接下来还有重点内容要补充说明".into()],
                ..ReplayTurnRecord::default()
            },
        ];

        let base = ExecutionHarness::shared_default();
        let candidate = Arc::new(
            ExecutionHarness::from_json_str(
                r#"{
                    "name": "violation-probe",
                    "clause_audio": {
                        "first_clause_max_chars": 7,
                        "clause_max_chars": 64,
                        "prohibited_zh_two_char_suffixes": [],
                        "prohibited_zh_single_char_suffixes": []
                    },
                    "pronunciation": {
                        "entries": {
                            "ONLYTOKEN": "..."
                        }
                    }
                }"#,
            )
            .expect("valid violation probe"),
        );

        let report = replay_turns_with_harnesses(
            "memory://violations.jsonl",
            2,
            &turns,
            &base,
            None,
            &candidate,
            None,
            &HarnessReplayOptions::default(),
        );
        assert!(
            report.summary.violations_by_kind["overlong_clause"] >= 1,
            "expected overlong_clause violation: {:?}",
            report.violations
        );
        assert!(
            report.summary.violations_by_kind["empty_normalization"] >= 1,
            "expected empty_normalization violation: {:?}",
            report.violations
        );
        assert!(
            report.summary.violations_by_kind["prohibited_zh_boundary"] >= 1,
            "expected prohibited_zh_boundary violation when candidate strips boundary guards: {:?}",
            report.violations
        );
    }
}
