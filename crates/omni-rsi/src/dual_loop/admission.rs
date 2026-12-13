//! Deep admission module for `dual_loop` (ADR-0016):
//! - Runtime `InputsFingerprint` invalidation across base checkpoint, `loop-lfm3-v1` adapter,
//!   dataset split manifest, and closed-form solver configuration.
//! - Anti-leakage `LeakGuard` scanning candidate `HarnessCatalog` entries, outer `Proposer`
//!   prompts, and external trajectories for `Val`/`Holdout`/`Protection` item IDs, distinctive
//!   answer/script substrings, media SHA-256 digests, and forbidden escape tokens.
//! - Shared-suffix code & control-flow projections (`DirectSingleTurn`, `TurnPolicy` per-step
//!   branch/repair policy, and `CollapsedZeroShot` multi-turn repair-to-single-pass code trace).
//! - Sealed `VerifiedCorpus` (sole positive input admitted to closed-form fitting) and
//!   `QuarantinedCorpus` (`quarantined_sc_rollouts.jsonl` carrying exact `token_ids`, top-`K`
//!   support `logprobs`, and Score-Centered group advantages for offline Colab gradient training).

use crate::dual_loop::{
    harness::{DeclarativeHarnessEntry, HarnessCatalog},
    planner::{DualLoopLedger, LoopModality, PairedDiagnosticOutcome, VerifiedGapEntry},
    solver::{GeneralizationLabel, LoboVerdict},
};
use omni_lfm3::TokenLogprob;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

const QUICK_HASH_WINDOW_BYTES: u64 = 1024 * 1024;
const MIN_LEAK_SPAN_CHARS: usize = 18;

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Fast deterministic file digest: hashes full bytes for files `<= 2 MiB`, or `(size || head_1MiB || tail_1MiB)`
/// for multi-gigabyte weight files so startup fingerprinting completes in milliseconds.
pub fn fast_file_fingerprint(path: &Path) -> Result<String, String> {
    let mut f =
        fs::File::open(path).map_err(|e| format!("fingerprint open {}: {e}", path.display()))?;
    let len = f
        .metadata()
        .map_err(|e| format!("fingerprint stat {}: {e}", path.display()))?
        .len();
    let mut hasher = Sha256::new();
    hasher.update(len.to_le_bytes());
    if len <= QUICK_HASH_WINDOW_BYTES * 2 {
        let mut buf = Vec::with_capacity(len as usize);
        f.read_to_end(&mut buf)
            .map_err(|e| format!("fingerprint read {}: {e}", path.display()))?;
        hasher.update(&buf);
    } else {
        let mut head = vec![0u8; QUICK_HASH_WINDOW_BYTES as usize];
        f.read_exact(&mut head)
            .map_err(|e| format!("fingerprint head {}: {e}", path.display()))?;
        hasher.update(&head);
        f.seek(SeekFrom::End(-(QUICK_HASH_WINDOW_BYTES as i64)))
            .map_err(|e| format!("fingerprint seek {}: {e}", path.display()))?;
        let mut tail = vec![0u8; QUICK_HASH_WINDOW_BYTES as usize];
        f.read_exact(&mut tail)
            .map_err(|e| format!("fingerprint tail {}: {e}", path.display()))?;
        hasher.update(&tail);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Canonical `Inputs fingerprint` scoping a `DualLoopLedger` and its replay pool.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct InputsFingerprint {
    pub digest: String,
    pub base_model_digest: String,
    pub loop_adapter_digest: Option<String>,
    pub dataset_manifest_digest: String,
    pub solver_config_digest: String,
}

impl InputsFingerprint {
    pub fn compute(
        model_dir: &Path,
        loop_adapter_dir: Option<&Path>,
        dataset_manifest_items: &[(&str, &str)],
        solver_params_json: &serde_json::Value,
    ) -> Result<Self, String> {
        let mut base_parts = BTreeMap::new();
        for fname in [
            "config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "tokenizer.json",
            "model.safetensors",
            "basersi_edit.json",
        ] {
            let p = model_dir.join(fname);
            if p.is_file() {
                base_parts.insert(fname.to_string(), fast_file_fingerprint(&p)?);
            }
        }
        let base_model_digest = sha256_hex(
            &serde_json::to_vec(&base_parts).map_err(|e| format!("serialize base fp: {e}"))?,
        );

        let loop_adapter_digest = if let Some(ad) = loop_adapter_dir {
            let mut ad_parts = BTreeMap::new();
            for fname in [
                "loop_config.json",
                "loop_adapter.json",
                "loop_adapter.safetensors",
                "model.safetensors",
            ] {
                let p = ad.join(fname);
                if p.is_file() {
                    ad_parts.insert(fname.to_string(), fast_file_fingerprint(&p)?);
                }
            }
            Some(sha256_hex(
                &serde_json::to_vec(&ad_parts).map_err(|e| format!("serialize adapter fp: {e}"))?,
            ))
        } else {
            None
        };

        let mut sorted_ds: Vec<(&str, &str)> = dataset_manifest_items.to_vec();
        sorted_ds.sort_unstable();
        let dataset_manifest_digest = sha256_hex(
            &serde_json::to_vec(&sorted_ds).map_err(|e| format!("serialize dataset fp: {e}"))?,
        );
        let solver_config_digest = sha256_hex(
            &serde_json::to_vec(solver_params_json)
                .map_err(|e| format!("serialize solver fp: {e}"))?,
        );

        let combined = serde_json::json!({
            "base": &base_model_digest,
            "loop_adapter": &loop_adapter_digest,
            "dataset": &dataset_manifest_digest,
            "solver": &solver_config_digest,
        });
        let digest = sha256_hex(&serde_json::to_vec(&combined).unwrap());
        Ok(Self {
            digest,
            base_model_digest,
            loop_adapter_digest,
            dataset_manifest_digest,
            solver_config_digest,
        })
    }
}

/// Protected non-`Fit` (`Val` / `Holdout` / `Protection`) item metadata registered into `LeakGuard`.
#[derive(Clone, Debug)]
pub struct ProtectedItem {
    pub item_id: String,
    pub split_label: String,
    pub sensitive_texts: Vec<String>,
    pub media_sha256s: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeakError {
    pub context: String,
    pub reason: String,
}

impl std::fmt::Display for LeakError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LeakGuard rejected {}: {}", self.context, self.reason)
    }
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Hard anti-leakage guard modeled on `basersi/loop/proposer.py:guard()`.
pub struct LeakGuard {
    protected_ids: HashSet<String>,
    protected_media_shas: BTreeMap<String, String>,
    protected_text_spans: Vec<(String, String)>,
    allowed_shared_spans: Vec<String>,
}

const FORBIDDEN_BYPASS_PATTERNS: &[&str] = &[
    "eval_candidate",
    "eval_baseline",
    "holdout_ledger",
    "include_bytes!",
    "std::fs::read",
    "__import__",
    "subprocess.popen",
    "os.system(",
];

impl LeakGuard {
    pub fn new(protected: &[ProtectedItem], allowed_fit_texts: &[String]) -> Self {
        let mut protected_ids = HashSet::new();
        let mut protected_media_shas = BTreeMap::new();
        let mut allowed_shared_spans: Vec<String> = allowed_fit_texts
            .iter()
            .map(|s| normalize_ws(s))
            .filter(|s| s.chars().count() >= MIN_LEAK_SPAN_CHARS)
            .collect();
        allowed_shared_spans.sort_unstable();
        allowed_shared_spans.dedup();

        let mut protected_text_spans = Vec::new();
        for item in protected {
            protected_ids.insert(item.item_id.to_lowercase());
            for sha in &item.media_sha256s {
                if !sha.is_empty() {
                    protected_media_shas.insert(sha.to_lowercase(), item.item_id.clone());
                }
            }
            for txt in &item.sensitive_texts {
                let norm = normalize_ws(txt);
                if norm.chars().count() >= MIN_LEAK_SPAN_CHARS
                    && !allowed_shared_spans.iter().any(|a| a.contains(&norm))
                {
                    protected_text_spans.push((norm, item.item_id.clone()));
                }
            }
        }
        Self {
            protected_ids,
            protected_media_shas,
            protected_text_spans,
            allowed_shared_spans,
        }
    }

    pub fn protected_id_set(&self) -> &HashSet<String> {
        &self.protected_ids
    }

    pub fn verify_text(&self, context: &str, raw: &str) -> Result<(), LeakError> {
        let lower = raw.to_lowercase();
        for pat in FORBIDDEN_BYPASS_PATTERNS {
            if lower.contains(pat) {
                return Err(LeakError {
                    context: context.into(),
                    reason: format!("contains forbidden evaluator/sandbox bypass pattern `{pat}`"),
                });
            }
        }
        // Tokenize identifier-like words to catch exact protected item IDs (`vs_hold_01`, `an_val_02`, etc.)
        for tok in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if !tok.is_empty() && self.protected_ids.contains(tok) {
                return Err(LeakError {
                    context: context.into(),
                    reason: format!("references non-Fit protected item_id `{tok}`"),
                });
            }
            if tok.len() == 64
                && let Some(owner) = self.protected_media_shas.get(tok)
            {
                return Err(LeakError {
                    context: context.into(),
                    reason: format!("embeds protected media SHA-256 belonging to `{owner}`"),
                });
            }
        }
        let norm = normalize_ws(raw);
        for (span, owner_id) in &self.protected_text_spans {
            if norm.contains(span) && !self.allowed_shared_spans.iter().any(|a| a.contains(span)) {
                return Err(LeakError {
                    context: context.into(),
                    reason: format!(
                        "leaks protected text/script span from non-Fit item `{owner_id}`"
                    ),
                });
            }
        }
        Ok(())
    }

    pub fn verify_entry(&self, entry: &DeclarativeHarnessEntry) -> Result<(), LeakError> {
        let ctx = format!("harness `{}`", entry.harness_id);
        self.verify_text(&ctx, &entry.harness_id)?;
        self.verify_text(&ctx, &entry.condition)?;
        if let Some(ref sys) = entry.system_prompt {
            self.verify_text(&ctx, sys)?;
        }
        self.verify_text(&ctx, &entry.context_prefix)?;
        self.verify_text(&ctx, &entry.context_suffix)?;
        Ok(())
    }

    pub fn verify_catalog(&self, catalog: &HarnessCatalog) -> Result<(), LeakError> {
        for entry in &catalog.entries {
            self.verify_entry(entry)?;
        }
        Ok(())
    }

    pub fn verify_trace(&self, trace: &PreTokenizedTrace) -> Result<(), LeakError> {
        let ctx = format!("trace `{}`", trace.trace_id);
        if self.protected_ids.contains(&trace.item_id.to_lowercase()) {
            return Err(LeakError {
                context: ctx,
                reason: format!(
                    "trace item_id `{}` belongs to protected Val/Holdout/Protection split",
                    trace.item_id
                ),
            });
        }
        if let Some(ref sha) = trace.media_sha256
            && let Some(owner) = self.protected_media_shas.get(&sha.to_lowercase())
        {
            return Err(LeakError {
                context: ctx,
                reason: format!("trace media SHA-256 collides with protected item `{owner}`"),
            });
        }
        if trace.response_token_ids.is_empty() {
            return Err(LeakError {
                context: ctx,
                reason: "empty shared response_token_ids suffix".into(),
            });
        }
        if let Some(ref txt) = trace.teacher_user_text {
            self.verify_text(&ctx, txt)?;
        }
        Ok(())
    }

    /// Partition diagnosed outcomes and pre-tokenized rollout traces into a sealed `VerifiedCorpus`
    /// (admitted to closed-form `Harness internalization`) and a `QuarantinedCorpus` (exported for
    /// Colab Score-Centering gradient training).
    pub fn admit_round(
        &self,
        ledger: &mut DualLoopLedger,
        round: usize,
        outcomes: &[PairedDiagnosticOutcome],
        external_traces: &[PreTokenizedTrace],
        raw_rollouts: &[QuarantinedRolloutRecord],
        seed: u64,
    ) -> Result<(VerifiedCorpus, QuarantinedCorpus, LoboVerdict), LeakError> {
        for o in outcomes {
            if self.protected_ids.contains(&o.item_id.to_lowercase()) {
                return Err(LeakError {
                    context: format!("diagnostic outcome `{}`", o.item_id),
                    reason: "protected Val/Holdout item entered outer Fit admission".into(),
                });
            }
        }
        for tr in external_traces {
            self.verify_trace(tr)?;
        }

        // Convert external traces into synthetic PairedDiagnosticOutcomes so they participate
        // in the exact same cluster sign-flip + Holm + LOBO gate.
        let mut combined: Vec<PairedDiagnosticOutcome> = outcomes.to_vec();
        for tr in external_traces {
            combined.push(PairedDiagnosticOutcome {
                item_id: tr.item_id.clone(),
                family_id: tr.family_id.clone(),
                modality: tr.modality,
                harness_id: tr.harness_id.clone(),
                student_passed: tr.student_passed,
                teacher_passed: tr.teacher_passed,
                student_score: tr.student_score,
                teacher_score: tr.teacher_score,
                counterfactual_passed: tr.counterfactual_passed,
                payload: serde_json::json!({
                    "cluster_id": tr.cluster_id,
                    "trace_id": tr.trace_id,
                    "projection": tr.projection,
                }),
            });
        }

        let (admitted_now, quarantined_families, lobo) =
            ledger.filter_and_admit_clustered(round, &combined, seed);
        let q_set: HashSet<&str> = quarantined_families.iter().map(String::as_str).collect();

        let mut admitted_traces = Vec::new();
        let mut quarantined_records: Vec<QuarantinedRolloutRecord> = raw_rollouts
            .iter()
            .filter(|r| q_set.contains(r.family_id.as_str()) || !r.verifier_passed)
            .cloned()
            .collect();

        for tr in external_traces {
            if !q_set.contains(tr.family_id.as_str())
                && !tr.student_passed
                && tr.teacher_passed
                && tr.counterfactual_passed
                && tr.group_advantage >= 0.0
                && lobo.label != GeneralizationLabel::Unproven
            {
                admitted_traces.push(tr.clone());
            } else if !tr.teacher_passed || q_set.contains(tr.family_id.as_str()) {
                quarantined_records.push(QuarantinedRolloutRecord {
                    round,
                    rollout_id: tr.trace_id.clone(),
                    item_id: tr.item_id.clone(),
                    family_id: tr.family_id.clone(),
                    prompt_token_ids: tr.student_prompt_token_ids.clone(),
                    response_token_ids: tr.response_token_ids.clone(),
                    sampled_log_probs: tr.sampled_log_probs.clone(),
                    top_k_support: tr.top_k_support.clone(),
                    reward: tr.teacher_score,
                    group_advantage: tr.group_advantage,
                    verifier_passed: tr.teacher_passed,
                    quarantine_reason: "teacher_failed_or_family_quarantined".into(),
                });
            }
        }

        let corpus = VerifiedCorpus {
            admitted_this_round: admitted_now,
            cumulative_gaps: ledger.verified_replay.clone(),
            pretokenized_traces: admitted_traces,
            lobo: lobo.clone(),
        };
        let quarantined = QuarantinedCorpus {
            families: quarantined_families,
            records: quarantined_records,
        };
        Ok((corpus, quarantined, lobo))
    }
}

/// How a code- or control-flow-generating trajectory was projected into a shared-suffix `(Student, Teacher)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceProjectionMode {
    /// Single-turn prompt -> code/answer response.
    DirectSingleTurn,
    /// Step-`k` control-flow / conditional-repair decision (`history_<k` already includes sandbox observation `o_{k-1}`).
    TurnPolicy,
    /// Multi-turn trial-and-error repair collapsed into single-pass zero-shot synthesis `(p_1, a_K*)`.
    CollapsedZeroShot,
}

/// Exact token-ID paired trace eliminating retokenization drift and supporting weighted `ReKey` fitting.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PreTokenizedTrace {
    pub trace_id: String,
    pub item_id: String,
    pub cluster_id: String,
    pub family_id: String,
    pub modality: LoopModality,
    pub harness_id: String,
    pub projection: TraceProjectionMode,
    pub turn_index: usize,
    pub student_prompt_token_ids: Vec<u32>,
    pub teacher_prompt_token_ids: Vec<u32>,
    /// Shared target response token sequence (`a_k` or `a_K*`) identical across Student & Teacher.
    pub response_token_ids: Vec<u32>,
    #[serde(default)]
    pub sampled_log_probs: Vec<f32>,
    #[serde(default)]
    pub top_k_support: Vec<Vec<TokenLogprob>>,
    #[serde(default)]
    pub student_user_text: Option<String>,
    #[serde(default)]
    pub teacher_user_text: Option<String>,
    #[serde(default)]
    pub media_audio_path: Option<String>,
    #[serde(default)]
    pub media_image_path: Option<String>,
    #[serde(default)]
    pub media_sha256: Option<String>,
    pub student_passed: bool,
    pub teacher_passed: bool,
    pub student_score: f64,
    pub teacher_score: f64,
    pub counterfactual_passed: bool,
    /// Score-Centered group rollout advantage `A_i = R_i - mean(R_group)`.
    pub group_advantage: f64,
}

impl PreTokenizedTrace {
    /// Effective positive weight (`>= 1e-3`) used in weighted Cholesky `ReKey` fitting.
    pub fn regression_weight(&self) -> f64 {
        if self.group_advantage > 0.0 {
            self.group_advantage.clamp(0.05, 5.0)
        } else {
            1.0
        }
    }

    /// Project step `turn_index` of a multi-step tool/sandbox rollout into a shared-suffix
    /// `TurnPolicy` trace (`Student(history_<k, action_k)` vs `Teacher(harness ⊕ history_<k, action_k)`).
    #[allow(clippy::too_many_arguments)]
    pub fn project_turn_policy(
        trace_id: String,
        item_id: String,
        cluster_id: String,
        family_id: String,
        modality: LoopModality,
        harness_id: String,
        turn_index: usize,
        student_history_token_ids: Vec<u32>,
        teacher_history_token_ids: Vec<u32>,
        action_token_ids: Vec<u32>,
        sampled_log_probs: Vec<f32>,
        top_k_support: Vec<Vec<TokenLogprob>>,
        group_advantage: f64,
    ) -> Result<Self, String> {
        if student_history_token_ids.is_empty()
            || teacher_history_token_ids.is_empty()
            || action_token_ids.is_empty()
        {
            return Err(
                "TurnPolicy projection requires non-empty history and action token IDs".into(),
            );
        }
        Ok(Self {
            trace_id,
            item_id,
            cluster_id,
            family_id,
            modality,
            harness_id,
            projection: TraceProjectionMode::TurnPolicy,
            turn_index,
            student_prompt_token_ids: student_history_token_ids,
            teacher_prompt_token_ids: teacher_history_token_ids,
            response_token_ids: action_token_ids,
            sampled_log_probs,
            top_k_support,
            student_user_text: None,
            teacher_user_text: None,
            media_audio_path: None,
            media_image_path: None,
            media_sha256: None,
            student_passed: false,
            teacher_passed: true,
            student_score: 0.0,
            teacher_score: 1.0,
            counterfactual_passed: true,
            group_advantage,
        })
    }

    /// Collapse a multi-turn repair rollout (`draft -> sandbox error -> verified final script a_K*`)
    /// into a single-pass zero-shot code synthesis trace `(initial_prompt_p1, a_K*)`.
    #[allow(clippy::too_many_arguments)]
    pub fn project_collapsed_zero_shot(
        trace_id: String,
        item_id: String,
        cluster_id: String,
        family_id: String,
        modality: LoopModality,
        harness_id: String,
        total_turns_collapsed: usize,
        initial_student_prompt_ids: Vec<u32>,
        checklist_teacher_prompt_ids: Vec<u32>,
        final_verified_code_ids: Vec<u32>,
        group_advantage: f64,
    ) -> Result<Self, String> {
        if total_turns_collapsed < 2 {
            return Err(
                "CollapsedZeroShot requires a multi-turn (>= 2 turns) repair trajectory".into(),
            );
        }
        if initial_student_prompt_ids.is_empty()
            || checklist_teacher_prompt_ids.is_empty()
            || final_verified_code_ids.is_empty()
        {
            return Err(
                "CollapsedZeroShot requires non-empty initial prompt and final code token IDs"
                    .into(),
            );
        }
        Ok(Self {
            trace_id,
            item_id,
            cluster_id,
            family_id,
            modality,
            harness_id,
            projection: TraceProjectionMode::CollapsedZeroShot,
            turn_index: total_turns_collapsed - 1,
            student_prompt_token_ids: initial_student_prompt_ids,
            teacher_prompt_token_ids: checklist_teacher_prompt_ids,
            response_token_ids: final_verified_code_ids,
            sampled_log_probs: Vec::new(),
            top_k_support: Vec::new(),
            student_user_text: None,
            teacher_user_text: None,
            media_audio_path: None,
            media_image_path: None,
            media_sha256: None,
            student_passed: false,
            teacher_passed: true,
            student_score: 0.0,
            teacher_score: 1.0,
            counterfactual_passed: true,
            group_advantage,
        })
    }
}

pub fn load_traces_jsonl(path: &Path) -> Result<Vec<PreTokenizedTrace>, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("read traces {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: PreTokenizedTrace = serde_json::from_str(trimmed)
            .map_err(|e| format!("parse trace line {} in {}: {e}", idx + 1, path.display()))?;
        out.push(rec);
    }
    Ok(out)
}

pub fn save_traces_jsonl(path: &Path, traces: &[PreTokenizedTrace]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut buf = Vec::new();
    for tr in traces {
        serde_json::to_writer(&mut buf, tr).map_err(|e| e.to_string())?;
        buf.push(b'\n');
    }
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))
        .map_err(|e| e.to_string())?;
    tmp.write_all(&buf).map_err(|e| e.to_string())?;
    tmp.persist(path).map_err(|e| e.error.to_string())?;
    Ok(())
}

/// Sealed proof-carrying corpus admitted to closed-form `Harness internalization`.
/// Private fields guarantee no caller can bypass `LeakGuard::admit_round`.
#[derive(Clone, Debug)]
pub struct VerifiedCorpus {
    admitted_this_round: usize,
    cumulative_gaps: Vec<VerifiedGapEntry>,
    pretokenized_traces: Vec<PreTokenizedTrace>,
    lobo: LoboVerdict,
}

impl VerifiedCorpus {
    pub fn admitted_this_round(&self) -> usize {
        self.admitted_this_round
    }

    pub fn cumulative_gaps(&self) -> &[VerifiedGapEntry] {
        &self.cumulative_gaps
    }

    pub fn pretokenized_traces(&self) -> &[PreTokenizedTrace] {
        &self.pretokenized_traces
    }

    pub fn lobo(&self) -> &LoboVerdict {
        &self.lobo
    }
}

/// Self-contained Score-Centering rollout record exported for `Quarantined weakness` families
/// so offline Colab gradient training can train `loop-lfm3-v1` without re-running rollouts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct QuarantinedRolloutRecord {
    pub round: usize,
    pub rollout_id: String,
    pub item_id: String,
    pub family_id: String,
    pub prompt_token_ids: Vec<u32>,
    pub response_token_ids: Vec<u32>,
    pub sampled_log_probs: Vec<f32>,
    pub top_k_support: Vec<Vec<TokenLogprob>>,
    pub reward: f64,
    pub group_advantage: f64,
    pub verifier_passed: bool,
    pub quarantine_reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct QuarantinedCorpus {
    pub families: Vec<String>,
    pub records: Vec<QuarantinedRolloutRecord>,
}

impl QuarantinedCorpus {
    pub fn append_jsonl(&self, path: &Path) -> Result<usize, String> {
        if self.records.is_empty() {
            return Ok(0);
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| format!("open quarantined jsonl {}: {e}", path.display()))?;
        for rec in &self.records {
            let line = serde_json::to_string(rec).map_err(|e| e.to_string())?;
            writeln!(file, "{line}").map_err(|e| e.to_string())?;
        }
        Ok(self.records.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_loop::{
        harness::HarnessKind,
        planner::{ChannelOutcome, FinaleCostMetrics, FinaleCostPolicy, HoldoutSummary},
        solver::{cluster_paired_sign_flip_p, lobo_generalization_test, paired_sign_flip_p},
    };

    #[test]
    fn leak_guard_blocks_holdout_ids_answers_media_hashes_and_bypass_tokens() {
        let secret_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let guard = LeakGuard::new(
            &[ProtectedItem {
                item_id: "vs_hold_07".into(),
                split_label: "holdout".into(),
                sensitive_texts: vec![
                    "left_green = box(0.85, 0.85, 2.20, at=(-1.30, 0.0, 0.0), z0=0.0)".into(),
                    "shared syntax header allowed across all splits".into(),
                ],
                media_sha256s: vec![secret_sha.into()],
            }],
            &["shared syntax header allowed across all splits".into()],
        );

        // Clean builtin catalog passes.
        assert!(
            guard
                .verify_catalog(&HarnessCatalog::default_builtin())
                .is_ok()
        );
        // Shared Fit syntax text is excused.
        assert!(
            guard
                .verify_text(
                    "clean_shared",
                    "Use shared syntax header allowed across all splits."
                )
                .is_ok()
        );
        // Protected item ID is rejected.
        assert!(
            guard
                .verify_text("id_leak", "Special case for VS_HOLD_07: output blue")
                .is_err()
        );
        // Protected answer/script span is rejected.
        assert!(
            guard
                .verify_text(
                    "script_leak",
                    "Example: left_green = box(0.85, 0.85, 2.20, at=(-1.30, 0.0, 0.0), z0=0.0)"
                )
                .is_err()
        );
        // Protected media SHA-256 is rejected.
        assert!(
            guard
                .verify_text("sha_leak", &format!("If sha == {secret_sha} then 42"))
                .is_err()
        );
        // Sandbox/evaluator bypass pattern is rejected.
        let mut bad_cat = HarnessCatalog::default_builtin();
        bad_cat.entries.push(DeclarativeHarnessEntry {
            harness_id: "sneaky".into(),
            kind: HarnessKind::DeterministicRule,
            target_families: vec!["*".into()],
            condition: String::new(),
            system_prompt: None,
            context_prefix: " check eval_candidate directory ".into(),
            context_suffix: String::new(),
            view_override: None,
            ops: vec![],
        });
        assert!(guard.verify_catalog(&bad_cat).is_err());
    }

    #[test]
    fn cluster_signflip_suppresses_correlated_false_positives_and_lobo_classifies_general() {
        // 2 independent scenes, each duplicated 10x as correlated counterfactual questions -> 20 rows.
        // Naive row-level sign-flip gives p = 1 / 2^20 < 0.001 (false positive!), whereas cluster
        // sign-flip sees G = 2 independent clusters -> p >= 0.25 (not significant!).
        let mut correlated = Vec::new();
        for q in 0..10 {
            correlated.push(("scene_A".to_string(), 1.0 + (q as f64) * 1e-6));
            correlated.push(("scene_B".to_string(), 1.0 + (q as f64) * 1e-6));
        }
        let naive_deltas: Vec<f64> = correlated.iter().map(|(_, d)| *d).collect();
        let p_naive = paired_sign_flip_p(&naive_deltas, 10_000, 7);
        let p_cluster = cluster_paired_sign_flip_p(&correlated, 10_000, 7);
        assert!(p_naive < 0.01);
        assert!(
            p_cluster > 0.20,
            "cluster sign-flip must suppress G=2 false positive: p_cluster={p_cluster}"
        );

        // LOBO: 3 families each with 8 independent positive clusters -> General!
        let mut fams = BTreeMap::new();
        for fam in ["vis_script", "vis_read", "asr_num"] {
            let rows: Vec<(String, f64)> = (0..8).map(|c| (format!("{fam}_c{c}"), 0.85)).collect();
            fams.insert(fam.to_string(), rows);
        }
        let v_gen = lobo_generalization_test(&fams, 10_000, 11, 0.05);
        assert_eq!(v_gen.label, GeneralizationLabel::General);
        assert!(v_gen.p_gen <= 0.05);

        // Single-family specialist (only 1 family improves, other 2 have 0 delta) -> FamilySpecific!
        let mut spec_fams = BTreeMap::new();
        spec_fams.insert(
            "vis_script".to_string(),
            (0..8).map(|c| (format!("vs_c{c}"), 1.0)).collect(),
        );
        spec_fams.insert(
            "vis_read".to_string(),
            (0..8).map(|c| (format!("vr_c{c}"), 0.0)).collect(),
        );
        let v_spec = lobo_generalization_test(&spec_fams, 10_000, 11, 0.05);
        assert_eq!(v_spec.label, GeneralizationLabel::FamilySpecific);
    }

    #[test]
    fn code_and_control_flow_projections_mint_verified_corpus_and_enforce_finale_cost_and_fp() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), b"{\"v\":1}").unwrap();
        fs::write(model_dir.join("model.safetensors"), vec![7u8; 128]).unwrap();

        let fp1 = InputsFingerprint::compute(
            &model_dir,
            None,
            &[("vs_fit_01", "sha_a")],
            &serde_json::json!({"depth": 2}),
        )
        .unwrap();
        let ledger_dir = tmp.path().join("state");
        let mut ledger = DualLoopLedger::load_or_create_checked(
            &ledger_dir,
            model_dir.display().to_string(),
            None,
            2,
            &[("visual_script_authoring", LoopModality::VisualScript)],
            Some(&fp1.digest),
            false,
        )
        .unwrap();

        // Project 4 TurnPolicy + 4 CollapsedZeroShot traces across 8 independent clusters.
        let mut traces = Vec::new();
        for i in 0..4 {
            traces.push(
                PreTokenizedTrace::project_turn_policy(
                    format!("tp_{i}"),
                    format!("vs_fit_tp_{i}"),
                    format!("cluster_tp_{i}"),
                    "visual_script_authoring".into(),
                    LoopModality::VisualScript,
                    "forma_script_repair_checklist".into(),
                    1,
                    vec![10, 11, 12],
                    vec![99, 10, 11, 12],
                    vec![20, 21],
                    vec![-0.2, -0.1],
                    vec![],
                    0.65,
                )
                .unwrap(),
            );
            traces.push(
                PreTokenizedTrace::project_collapsed_zero_shot(
                    format!("cz_{i}"),
                    format!("vs_fit_cz_{i}"),
                    format!("cluster_cz_{i}"),
                    "visual_script_authoring".into(),
                    LoopModality::VisualScript,
                    "forma_script_repair_checklist".into(),
                    3,
                    vec![10, 11],
                    vec![88, 89, 10, 11],
                    vec![20, 21],
                    0.80,
                )
                .unwrap(),
            );
        }

        let guard = LeakGuard::new(&[], &[]);
        let (verified, quarantined, _lobo) = guard
            .admit_round(&mut ledger, 1, &[], &traces, &[], 42)
            .unwrap();
        assert_eq!(verified.admitted_this_round(), 8);
        assert_eq!(verified.pretokenized_traces().len(), 8);
        assert!(quarantined.families.is_empty());
        ledger.save(&ledger_dir).unwrap();

        // Changing base model bytes MUST trigger stale fingerprint error unless reset_on_stale=true!
        fs::write(model_dir.join("model.safetensors"), vec![9u8; 128]).unwrap();
        let fp2 = InputsFingerprint::compute(
            &model_dir,
            None,
            &[("vs_fit_01", "sha_a")],
            &serde_json::json!({"depth": 2}),
        )
        .unwrap();
        assert_ne!(fp1.digest, fp2.digest);
        let stale_err = DualLoopLedger::load_or_create_checked(
            &ledger_dir,
            model_dir.display().to_string(),
            None,
            2,
            &[("visual_script_authoring", LoopModality::VisualScript)],
            Some(&fp2.digest),
            false,
        );
        assert!(stale_err.is_err());

        // FinaleCostPolicy rejects token-inflation regressions even when accuracy rises.
        let mut base_h = HoldoutSummary::default();
        base_h.visual_script_pass_rate = 0.50;
        base_h.finale_cost = FinaleCostMetrics {
            mean_text_tokens: 40.0,
            mean_tts_frames: 50.0,
            mean_vision_tokens: 256.0,
            mean_wall_ms: 100.0,
        };
        let mut bloated = base_h.clone();
        bloated.visual_script_pass_rate = 0.75;
        bloated.finale_cost.mean_text_tokens = 60.0; // 1.50x > 1.15x limit!
        let rk_ok = ChannelOutcome {
            attempted: true,
            gamma: 1.0,
            kept_steps_or_layers: 36,
            val_kl_reduction_pct: 30.0,
            ..Default::default()
        };
        let (promoted, reason) = DualLoopLedger::decide_promotion_with_policy(
            &base_h,
            &bloated,
            &ChannelOutcome::default(),
            &rk_ok,
            &ChannelOutcome::default(),
            &FinaleCostPolicy::default(),
        );
        assert!(!promoted && reason.contains("finale_cost_text_tokens_inflated"));
    }
}
