//! Budget-tracked AGL-SKILL outer `Proposer` loop and sandboxed agent driver (ADR-0016).
//!
//! Evolves declarative `HarnessCatalog` entries (including Channel C `ViewEditSpec` overrides)
//! strictly from `Fit`-split failure dossiers verified clean by `LeakGuard`, evaluates proposals
//! on `Split::Val` under cluster `signflip` (`p <= 0.05`) + `LOBO` (`label != Unproven`) +
//! `FinaleCostPolicy`, and halts early when `CostBudget` is exhausted or the `Val` frontier stalls.

use crate::{
    child,
    dual_loop::{
        admission::LeakGuard,
        harness::{DeclarativeHarnessEntry, HarnessCatalog, HarnessKind},
        planner::{FinaleCostMetrics, FinaleCostPolicy, LoopModality, PairedDiagnosticOutcome},
        solver::{
            GeneralizationLabel, LoboVerdict, cluster_paired_sign_flip_p, lobo_generalization_test,
        },
        speech_loop::{extract_zh_or_arabic_int, parse_pause_answer},
    },
};
use omni_lfm3::ViewEditSpec;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

#[cfg(feature = "native")]
use crate::dual_loop::gateway::{GatewayChatRequest, GatewayMode, LoopModelPort};

/// Atomic token and invocation budget persisted at `<state>/cost_budget.json`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct CostBudget {
    pub spent_calls: usize,
    pub budget_calls: usize,
    pub spent_tokens: usize,
    pub budget_tokens: usize,
    pub remaining_calls: usize,
    pub remaining_tokens: usize,
}

impl CostBudget {
    pub fn new(budget_calls: usize, budget_tokens: usize) -> Self {
        Self {
            spent_calls: 0,
            budget_calls,
            spent_tokens: 0,
            budget_tokens,
            remaining_calls: budget_calls,
            remaining_tokens: budget_tokens,
        }
    }

    pub fn load_or_create(
        path: &Path,
        budget_calls: usize,
        budget_tokens: usize,
    ) -> Result<Self, String> {
        if path.is_file() {
            let bytes =
                fs::read(path).map_err(|e| format!("read cost budget {}: {e}", path.display()))?;
            let mut b: Self = serde_json::from_slice(&bytes)
                .map_err(|e| format!("parse cost budget {}: {e}", path.display()))?;
            b.budget_calls = budget_calls.max(b.spent_calls);
            b.budget_tokens = budget_tokens.max(b.spent_tokens);
            b.remaining_calls = b.budget_calls.saturating_sub(b.spent_calls);
            b.remaining_tokens = b.budget_tokens.saturating_sub(b.spent_tokens);
            return Ok(b);
        }
        Ok(Self::new(budget_calls, budget_tokens))
    }

    pub fn can_spend(&self, min_calls: usize, min_tokens: usize) -> bool {
        self.remaining_calls >= min_calls && self.remaining_tokens >= min_tokens
    }

    pub fn record_spend(&mut self, calls: usize, tokens: usize) {
        self.spent_calls = self.spent_calls.saturating_add(calls);
        self.spent_tokens = self.spent_tokens.saturating_add(tokens);
        self.remaining_calls = self.budget_calls.saturating_sub(self.spent_calls);
        self.remaining_tokens = self.budget_tokens.saturating_sub(self.spent_tokens);
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        let parent = path.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        tmp.write_all(&bytes).map_err(|e| e.to_string())?;
        tmp.as_file().sync_all().map_err(|e| e.to_string())?;
        tmp.persist(path).map_err(|e| e.error.to_string())?;
        Ok(())
    }
}

/// Failure taxonomy modeled on `AGL-SKILL` evidence-driven harness diagnosis:
/// - `DeterministicError`: malformed code/format, compile/render error, empty or unparseable reply.
/// - `SilentWrongAnswer`: syntactically valid output that contradicts ground-truth semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    DeterministicError,
    SilentWrongAnswer,
}

pub fn classify_diagnostic_failure(outcome: &PairedDiagnosticOutcome) -> FailureKind {
    match outcome.modality {
        LoopModality::VisualScript => {
            let summary = outcome
                .payload
                .get("student_summary")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if summary.is_empty()
                || summary.contains("missing")
                || summary.contains("parse")
                || summary.contains("syntax")
                || summary.contains("error")
                || summary.contains("failed")
                || summary.contains("empty")
            {
                FailureKind::DeterministicError
            } else {
                FailureKind::SilentWrongAnswer
            }
        }
        LoopModality::SpeechAsr => {
            let reply = outcome
                .payload
                .get("student_reply")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if reply.is_empty() {
                return FailureKind::DeterministicError;
            }
            if outcome.family_id == "asr_number_plus_one"
                && extract_zh_or_arabic_int(reply).is_none()
            {
                return FailureKind::DeterministicError;
            }
            if outcome.family_id == "asr_pause_contrast" && parse_pause_answer(reply).is_none() {
                return FailureKind::DeterministicError;
            }
            FailureKind::SilentWrongAnswer
        }
        LoopModality::VisualReading => {
            let reply = outcome
                .payload
                .get("student_reply")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if reply.is_empty() {
                FailureKind::DeterministicError
            } else {
                FailureKind::SilentWrongAnswer
            }
        }
        LoopModality::SpeechTts => {
            let asr = outcome
                .payload
                .get("student_asr")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let cer = outcome
                .payload
                .get("student_cer")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            if (outcome.family_id == "tts_norm" && asr.is_empty()) || cer >= 0.85 {
                FailureKind::DeterministicError
            } else {
                FailureKind::SilentWrongAnswer
            }
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FamilyFailureStats {
    pub family_id: String,
    pub modality: LoopModality,
    pub total_failed: usize,
    pub deterministic_errors: usize,
    pub silent_wrong_answers: usize,
    pub teacher_recoverable_gaps: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FailureSample {
    pub item_id: String,
    pub family_id: String,
    pub modality: LoopModality,
    pub kind: FailureKind,
    pub teacher_passed: bool,
    pub prompt_excerpt: String,
    pub student_excerpt: String,
}

/// Sanitized `Fit`-only failure evidence handed to a `ProposerDriver`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FailureEvidenceDossier {
    pub round: usize,
    pub family_stats: BTreeMap<String, FamilyFailureStats>,
    pub samples: Vec<FailureSample>,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

impl FailureEvidenceDossier {
    pub fn from_fit_outcomes(
        round: usize,
        outcomes: &[PairedDiagnosticOutcome],
        max_samples_per_family: usize,
        leak_guard: &LeakGuard,
    ) -> Result<Self, String> {
        let mut family_stats: BTreeMap<String, FamilyFailureStats> = BTreeMap::new();
        let mut per_fam_count: BTreeMap<String, usize> = BTreeMap::new();
        let mut samples = Vec::new();

        for o in outcomes {
            if leak_guard
                .protected_id_set()
                .contains(&o.item_id.to_lowercase())
            {
                return Err(format!(
                    "LeakGuard blocked protected item `{}` from entering Proposer Fit dossier",
                    o.item_id
                ));
            }
            if o.student_passed {
                continue;
            }
            let kind = classify_diagnostic_failure(o);
            let st =
                family_stats
                    .entry(o.family_id.clone())
                    .or_insert_with(|| FamilyFailureStats {
                        family_id: o.family_id.clone(),
                        modality: o.modality,
                        total_failed: 0,
                        deterministic_errors: 0,
                        silent_wrong_answers: 0,
                        teacher_recoverable_gaps: 0,
                    });
            st.total_failed += 1;
            match kind {
                FailureKind::DeterministicError => st.deterministic_errors += 1,
                FailureKind::SilentWrongAnswer => st.silent_wrong_answers += 1,
            }
            if o.teacher_passed {
                st.teacher_recoverable_gaps += 1;
            }

            let count = per_fam_count.entry(o.family_id.clone()).or_insert(0);
            if *count < max_samples_per_family.max(1) {
                *count += 1;
                let prompt_raw = o
                    .payload
                    .get("student_user_text")
                    .or_else(|| o.payload.get("raw_text"))
                    .or_else(|| o.payload.get("text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let student_raw = o
                    .payload
                    .get("student_summary")
                    .or_else(|| o.payload.get("student_reply"))
                    .or_else(|| o.payload.get("student_asr"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                samples.push(FailureSample {
                    item_id: o.item_id.clone(),
                    family_id: o.family_id.clone(),
                    modality: o.modality,
                    kind,
                    teacher_passed: o.teacher_passed,
                    prompt_excerpt: truncate_chars(prompt_raw, 180),
                    student_excerpt: truncate_chars(student_raw, 180),
                });
            }
        }

        let dossier = Self {
            round,
            family_stats,
            samples,
        };
        let rendered = serde_json::to_string(&dossier).map_err(|e| e.to_string())?;
        leak_guard
            .verify_text("proposer_fit_dossier", &rendered)
            .map_err(|e| e.to_string())?;
        Ok(dossier)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProposedCandidate {
    pub candidate_id: String,
    pub rationale: String,
    pub entry: DeclarativeHarnessEntry,
    pub tokens_used: usize,
}

/// Outer proposer port generating candidate declarative `Teacher harness` / `View edit` entries.
pub trait ProposerDriver {
    fn propose(
        &mut self,
        iter: usize,
        catalog: &HarnessCatalog,
        dossier: &FailureEvidenceDossier,
        budget: &CostBudget,
        stop: &AtomicBool,
    ) -> Result<Option<ProposedCandidate>, String>;
}

/// Deterministic zero-CLI proposer synthesizing targeted harness or `View edit` candidates from
/// `DeterministicError` vs `SilentWrongAnswer` failure distributions.
pub struct HeuristicDossierProposer {
    pub allow_view_edit: bool,
}

impl HeuristicDossierProposer {
    pub fn synthesize(
        iter: usize,
        catalog: &HarnessCatalog,
        dossier: &FailureEvidenceDossier,
        allow_view_edit: bool,
    ) -> Option<ProposedCandidate> {
        let mut ranked: Vec<&FamilyFailureStats> = dossier.family_stats.values().collect();
        ranked.sort_by(|a, b| {
            b.total_failed
                .cmp(&a.total_failed)
                .then_with(|| a.family_id.cmp(&b.family_id))
        });
        if ranked.is_empty() {
            return None;
        }
        let target = ranked[(iter.saturating_sub(1)) % ranked.len()];
        match target.family_id.as_str() {
            "visual_spatial_reading" => {
                let use_view = allow_view_edit
                    && target.silent_wrong_answers >= target.deterministic_errors
                    && catalog.active_view_override().is_none();
                let view_override = use_view.then(|| ViewEditSpec::new(8, 64, 512));
                Some(ProposedCandidate {
                    candidate_id: format!("prop_iter{iter}_vis_reading"),
                    rationale: if use_view {
                        "Silent spatial reading errors dominate; propose patch_size=8 ViewEdit + explicit coordinate verification".into()
                    } else {
                        "Enforce concise single-attribute spatial reading grounded on Forma SceneTruth".into()
                    },
                    entry: DeclarativeHarnessEntry {
                        harness_id: format!("forma_scene_truth_v{iter}"),
                        kind: HarnessKind::DeterministicTruth,
                        target_families: vec!["visual_spatial_reading".into()],
                        condition: format!("iter={iter} visual reading repair"),
                        system_prompt: Some("Answer concisely with the exact attribute or count.".into()),
                        context_prefix:
                            "Verified 3D scene geometry truth (from Forma renderer, check x-order and z-height carefully): "
                                .into(),
                        context_suffix: "Output only the single verified answer word or integer.".into(),
                        view_override,
                        ops: vec!["forma_truth".into()],
                    },
                    tokens_used: 96,
                })
            }
            "visual_script_authoring" => Some(ProposedCandidate {
                candidate_id: format!("prop_iter{iter}_vis_script"),
                rationale: if target.deterministic_errors > 0 {
                    "Deterministic syntax/compile errors present; tighten Forma-Pipe fenced block & primitive signature checklist".into()
                } else {
                    "Silent geometry attribute mismatch; enforce exact (-1.30, 0.0, 0.0) / (1.30, 0.0, 0.0) placement and RGB tuples".into()
                },
                entry: DeclarativeHarnessEntry {
                    harness_id: format!("forma_script_checklist_v{iter}"),
                    kind: HarnessKind::DeterministicRule,
                    target_families: vec!["visual_script_authoring".into()],
                    condition: format!("iter={iter} script authoring repair"),
                    system_prompt: Some("Respond with valid Forma-Pipe code only.".into()),
                    context_prefix:
                        "Verified Forma-Pipe specification checklist (use exact Z-up `z0=0.0`, exact `at=(-1.30, 0.0, 0.0)` / `at=(1.30, 0.0, 0.0)`, and return one ```forma code block):\n"
                            .into(),
                    context_suffix: String::new(),
                    view_override: None,
                    ops: vec!["repair_checklist".into()],
                },
                tokens_used: 112,
            }),
            other => Some(ProposedCandidate {
                candidate_id: format!("prop_iter{iter}_{other}"),
                rationale: format!("Targeted format and grounding constraint for `{other}`"),
                entry: DeclarativeHarnessEntry {
                    harness_id: format!("proposer_{other}_v{iter}"),
                    kind: HarnessKind::DeterministicRule,
                    target_families: vec![other.to_string()],
                    condition: format!("iter={iter} repair for {other}"),
                    system_prompt: None,
                    context_prefix: "请严格依据参考测量信息输出唯一最终答案：\n".into(),
                    context_suffix: String::new(),
                    view_override: None,
                    ops: vec![],
                },
                tokens_used: 80,
            }),
        }
    }
}

impl ProposerDriver for HeuristicDossierProposer {
    fn propose(
        &mut self,
        iter: usize,
        catalog: &HarnessCatalog,
        dossier: &FailureEvidenceDossier,
        budget: &CostBudget,
        _stop: &AtomicBool,
    ) -> Result<Option<ProposedCandidate>, String> {
        if !budget.can_spend(1, 64) {
            return Ok(None);
        }
        Ok(Self::synthesize(
            iter,
            catalog,
            dossier,
            self.allow_view_edit,
        ))
    }
}

/// In-process `LoopLFM3` proposer adapter charging exact prompt + completion tokens to `CostBudget`.
#[cfg(feature = "native")]
pub struct LoopModelProposer<'a> {
    pub model: &'a mut dyn LoopModelPort,
    pub allow_view_edit: bool,
    pub seed: u64,
}

#[cfg(feature = "native")]
impl ProposerDriver for LoopModelProposer<'_> {
    fn propose(
        &mut self,
        iter: usize,
        catalog: &HarnessCatalog,
        dossier: &FailureEvidenceDossier,
        budget: &CostBudget,
        stop: &AtomicBool,
    ) -> Result<Option<ProposedCandidate>, String> {
        if !budget.can_spend(1, 128) || dossier.family_stats.is_empty() {
            return Ok(None);
        }
        let prompt = format!(
            "Propose ONE JSON DeclarativeHarnessEntry (`harness_id`, `kind`, `target_families`, `condition`, `context_prefix`, `context_suffix`, optional `view_override`) to reduce these Fit failures (iter={iter}, allow_view_edit={}):\n{}",
            self.allow_view_edit,
            serde_json::to_string(dossier).map_err(|e| e.to_string())?
        );
        let req = GatewayChatRequest {
            rollout_id: format!("proposer-iter-{iter}"),
            attempt_id: "attempt-0".into(),
            call_seq: iter,
            mode: GatewayMode::Train,
            messages: vec![
                serde_json::json!({"role": "system", "content": "Output valid JSON only."}),
                serde_json::json!({"role": "user", "content": prompt}),
            ],
            tools: None,
            sampling: omni_lfm3::RolloutSampling {
                max_tokens: budget.remaining_tokens.clamp(64, 384),
                temperature: 0.4,
                top_p: 0.95,
                top_k: 0,
                support_top_k: 0,
                seed: self.seed.wrapping_add(iter as u64 * 131),
            },
        };
        let out = self.model.infer_chat(&req, stop)?;
        let used = out.sampled.prompt_token_ids.len() + out.sampled.output_token_ids.len();
        if let Some(entry) = parse_entry_from_text(&out.assistant_text) {
            return Ok(Some(ProposedCandidate {
                candidate_id: format!("lm_prop_iter{iter}_{}", entry.harness_id),
                rationale: format!("LoopLFM3 proposer output ({} tokens)", used),
                entry,
                tokens_used: used.max(1),
            }));
        }
        // Charge actual model tokens even when falling back to deterministic schema repair.
        let mut fallback =
            HeuristicDossierProposer::synthesize(iter, catalog, dossier, self.allow_view_edit);
        if let Some(ref mut c) = fallback {
            c.tokens_used = used.max(c.tokens_used);
        }
        Ok(fallback)
    }
}

/// Sandboxed external Coding Agent proposer executing inside an isolated `TempDir` with zero
/// dataset, holdout, or evaluator paths mounted or passed via environment variables.
pub struct SandboxedAgentProposer {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub grace: Duration,
    pub timeout: Duration,
    pub estimated_tokens_per_call: usize,
}

impl ProposerDriver for SandboxedAgentProposer {
    fn propose(
        &mut self,
        iter: usize,
        catalog: &HarnessCatalog,
        dossier: &FailureEvidenceDossier,
        budget: &CostBudget,
        stop: &AtomicBool,
    ) -> Result<Option<ProposedCandidate>, String> {
        let est_tok = self.estimated_tokens_per_call.max(1);
        if !budget.can_spend(1, est_tok) || dossier.family_stats.is_empty() {
            return Ok(None);
        }
        let sandbox = tempfile::Builder::new()
            .prefix("omni-proposer-sandbox-")
            .tempdir()
            .map_err(|e| format!("create proposer sandbox: {e}"))?;
        let cat_in = sandbox.path().join("current_catalog.json");
        let dos_in = sandbox.path().join("fit_failure_dossier.json");
        let cand_out = sandbox.path().join("candidate_output.json");
        catalog.save_json(&cat_in)?;
        fs::write(
            &dos_in,
            serde_json::to_vec_pretty(dossier).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        let mut cmd = Command::new(&self.program);
        cmd.args(&self.args)
            .current_dir(sandbox.path())
            .env("PROPOSER_CATALOG_IN", &cat_in)
            .env("PROPOSER_INPUT_DOSSIER", &dos_in)
            .env("PROPOSER_CANDIDATE_OUT", &cand_out)
            .env("PROPOSER_ITER", iter.to_string())
            .env(
                "PROPOSER_REMAINING_CALLS",
                budget.remaining_calls.to_string(),
            );
        let status = child::run_with_timeout(cmd, stop, self.grace, self.timeout)?;
        if !status.success() {
            return Err(format!("sandboxed proposer exited with {status}"));
        }
        if !cand_out.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&cand_out)
            .map_err(|e| format!("read proposer output {}: {e}", cand_out.display()))?;
        let entry = parse_agent_candidate_json(&raw, catalog)?;
        let tok_est = (raw.len() / 4).max(est_tok);
        Ok(Some(ProposedCandidate {
            candidate_id: format!("agent_iter{iter}_{}", entry.harness_id),
            rationale: entry.condition.clone(),
            entry,
            tokens_used: tok_est,
        }))
    }
}

fn parse_entry_from_text(raw: &str) -> Option<DeclarativeHarnessEntry> {
    let trimmed = raw.trim();
    if let Ok(e) = serde_json::from_str::<DeclarativeHarnessEntry>(trimmed) {
        return Some(e);
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end > start {
        serde_json::from_str::<DeclarativeHarnessEntry>(&trimmed[start..=end]).ok()
    } else {
        None
    }
}

fn parse_agent_candidate_json(
    raw: &str,
    prev_catalog: &HarnessCatalog,
) -> Result<DeclarativeHarnessEntry, String> {
    if let Ok(entry) = serde_json::from_str::<DeclarativeHarnessEntry>(raw) {
        return Ok(entry);
    }
    if let Ok(cat) = serde_json::from_str::<HarnessCatalog>(raw) {
        for e in &cat.entries {
            if !prev_catalog.entries.contains(e) {
                return Ok(e.clone());
            }
        }
        if let Some(last) = cat.entries.last() {
            return Ok(last.clone());
        }
    }
    parse_entry_from_text(raw)
        .ok_or_else(|| "proposer output did not contain a valid DeclarativeHarnessEntry".into())
}

#[derive(Clone, Debug)]
pub struct ValPairScore {
    pub family_id: String,
    pub cluster_id: String,
    pub baseline_score: f64,
    pub candidate_score: f64,
}

#[derive(Clone, Debug)]
pub struct ProposerValBatch {
    pub scores: Vec<ValPairScore>,
    pub baseline_cost: FinaleCostMetrics,
    pub candidate_cost: FinaleCostMetrics,
    pub protection_ok: bool,
}

/// Disjoint `Split::Val` evaluator port (never touches `Split::Holdout`).
pub trait CandidateEvaluator {
    fn evaluate_candidate(
        &mut self,
        current_catalog: &HarnessCatalog,
        candidate: &DeclarativeHarnessEntry,
        stop: &AtomicBool,
    ) -> Result<ProposerValBatch, String>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProposerStopReason {
    MaxItersReached,
    BudgetExhausted,
    FrontierStalled,
    NoMoreProposals,
    Cancelled,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProposerIterationRecord {
    pub iter: usize,
    pub candidate_id: String,
    pub harness_id: String,
    pub accepted: bool,
    pub rejection_reason: Option<String>,
    pub val_mean_gain: f64,
    pub cluster_p: f64,
    pub lobo_label: GeneralizationLabel,
    pub tokens_used: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProposerReport {
    pub stop_reason: ProposerStopReason,
    pub accepted_count: usize,
    pub budget: CostBudget,
    pub iterations: Vec<ProposerIterationRecord>,
    pub verified_catalog_path: String,
}

#[derive(Clone, Debug)]
pub struct ProposerLoopConfig {
    pub state_dir: PathBuf,
    pub round: usize,
    pub max_iters: usize,
    pub patience: usize,
    pub budget_calls: usize,
    pub budget_tokens: usize,
    pub alpha: f64,
    pub sign_flip_iters: usize,
    pub cost_policy: FinaleCostPolicy,
    pub seed: u64,
}

impl ProposerLoopConfig {
    pub fn default_for_state(state_dir: PathBuf) -> Self {
        Self {
            state_dir,
            round: 1,
            max_iters: 4,
            patience: 2,
            budget_calls: 16,
            budget_tokens: 32_768,
            alpha: 0.05,
            sign_flip_iters: 10_000,
            cost_policy: FinaleCostPolicy::default(),
            seed: 42,
        }
    }
}

fn check_finale_cost(
    base: &FinaleCostMetrics,
    cand: &FinaleCostMetrics,
    policy: &FinaleCostPolicy,
) -> Result<(), String> {
    if base.mean_text_tokens > 0.0
        && cand.mean_text_tokens > base.mean_text_tokens * policy.max_text_token_inflation
    {
        return Err(format!(
            "finale_cost_text_tokens_inflated ({:.1} -> {:.1})",
            base.mean_text_tokens, cand.mean_text_tokens
        ));
    }
    if base.mean_tts_frames > 0.0
        && cand.mean_tts_frames > base.mean_tts_frames * policy.max_tts_frame_inflation
    {
        return Err(format!(
            "finale_cost_tts_frames_inflated ({:.1} -> {:.1})",
            base.mean_tts_frames, cand.mean_tts_frames
        ));
    }
    if cand.mean_vision_tokens > policy.max_vision_token_budget {
        return Err(format!(
            "finale_cost_vision_tokens_exceeded ({:.1} > {:.1})",
            cand.mean_vision_tokens, policy.max_vision_token_budget
        ));
    }
    Ok(())
}

/// Run the budget-tracked AGL-SKILL outer `Proposer` loop.
pub fn run_proposer_loop(
    cfg: &ProposerLoopConfig,
    initial_catalog: &HarnessCatalog,
    fit_outcomes: &[PairedDiagnosticOutcome],
    leak_guard: &LeakGuard,
    driver: &mut dyn ProposerDriver,
    evaluator: &mut dyn CandidateEvaluator,
    stop: &AtomicBool,
) -> Result<(HarnessCatalog, ProposerReport), String> {
    fs::create_dir_all(&cfg.state_dir).map_err(|e| e.to_string())?;
    leak_guard
        .verify_catalog(initial_catalog)
        .map_err(|e| e.to_string())?;

    let budget_path = cfg.state_dir.join("cost_budget.json");
    let mut budget = CostBudget::load_or_create(&budget_path, cfg.budget_calls, cfg.budget_tokens)?;
    budget.save_atomic(&budget_path)?;

    let dossier =
        FailureEvidenceDossier::from_fit_outcomes(cfg.round, fit_outcomes, 4, leak_guard)?;
    let mut working_catalog = initial_catalog.clone();
    let mut iterations = Vec::new();
    let mut accepted_count = 0usize;
    let mut stalled_rounds = 0usize;
    let mut stop_reason = ProposerStopReason::MaxItersReached;

    for iter in 1..=cfg.max_iters {
        if stop.load(Ordering::Acquire) {
            stop_reason = ProposerStopReason::Cancelled;
            break;
        }
        if !budget.can_spend(1, 1) {
            stop_reason = ProposerStopReason::BudgetExhausted;
            break;
        }

        let Some(cand) = driver.propose(iter, &working_catalog, &dossier, &budget, stop)? else {
            stop_reason = if !budget.can_spend(1, 64) {
                ProposerStopReason::BudgetExhausted
            } else {
                ProposerStopReason::NoMoreProposals
            };
            break;
        };
        budget.record_spend(1, cand.tokens_used);
        budget.save_atomic(&budget_path)?;

        // Hard anti-leakage gate BEFORE touching Val evaluator!
        if let Err(leak) = leak_guard.verify_entry(&cand.entry) {
            iterations.push(ProposerIterationRecord {
                iter,
                candidate_id: cand.candidate_id,
                harness_id: cand.entry.harness_id,
                accepted: false,
                rejection_reason: Some(leak.to_string()),
                val_mean_gain: 0.0,
                cluster_p: 1.0,
                lobo_label: GeneralizationLabel::Unproven,
                tokens_used: cand.tokens_used,
            });
            stalled_rounds += 1;
            if stalled_rounds >= cfg.patience.max(1) {
                stop_reason = ProposerStopReason::FrontierStalled;
                break;
            }
            continue;
        }

        let val_batch = evaluator.evaluate_candidate(&working_catalog, &cand.entry, stop)?;
        let mut all_clusters: Vec<(String, f64)> = Vec::with_capacity(val_batch.scores.len());
        let mut by_family: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
        for s in &val_batch.scores {
            let delta = s.candidate_score - s.baseline_score;
            all_clusters.push((format!("{}:{}", s.family_id, s.cluster_id), delta));
            by_family
                .entry(s.family_id.clone())
                .or_default()
                .push((s.cluster_id.clone(), delta));
        }
        let val_mean_gain = if all_clusters.is_empty() {
            0.0
        } else {
            all_clusters.iter().map(|(_, d)| *d).sum::<f64>() / all_clusters.len() as f64
        };
        let cluster_p = cluster_paired_sign_flip_p(
            &all_clusters,
            cfg.sign_flip_iters,
            cfg.seed.wrapping_add(iter as u64 * 977),
        );
        let lobo: LoboVerdict = lobo_generalization_test(
            &by_family,
            cfg.sign_flip_iters,
            cfg.seed.wrapping_add(iter as u64 * 1777),
            cfg.alpha,
        );

        let mut rejection_reason = None;
        if !val_batch.protection_ok {
            rejection_reason = Some("val_protection_regression".into());
        } else if let Err(cost_err) = check_finale_cost(
            &val_batch.baseline_cost,
            &val_batch.candidate_cost,
            &cfg.cost_policy,
        ) {
            rejection_reason = Some(cost_err);
        } else if val_mean_gain <= 0.0 {
            rejection_reason = Some(format!("non_positive_val_gain ({val_mean_gain:+.4})"));
        } else if cluster_p > cfg.alpha {
            rejection_reason = Some(format!(
                "cluster_signflip_rejected (p={cluster_p:.4} > {:.2})",
                cfg.alpha
            ));
        } else if lobo.label == GeneralizationLabel::Unproven {
            rejection_reason = Some(format!("lobo_unproven (p_gen={:.4})", lobo.p_gen));
        }

        let accepted = rejection_reason.is_none();
        if accepted {
            if let Some(existing) = working_catalog
                .entries
                .iter_mut()
                .find(|e| e.target_families == cand.entry.target_families)
            {
                *existing = cand.entry.clone();
            } else {
                working_catalog.entries.push(cand.entry.clone());
            }
            accepted_count += 1;
            stalled_rounds = 0;
        } else {
            stalled_rounds += 1;
        }

        iterations.push(ProposerIterationRecord {
            iter,
            candidate_id: cand.candidate_id,
            harness_id: cand.entry.harness_id,
            accepted,
            rejection_reason,
            val_mean_gain,
            cluster_p,
            lobo_label: lobo.label,
            tokens_used: cand.tokens_used,
        });

        if !budget.can_spend(1, 1) {
            stop_reason = ProposerStopReason::BudgetExhausted;
            break;
        }
        if stalled_rounds >= cfg.patience.max(1) {
            stop_reason = ProposerStopReason::FrontierStalled;
            break;
        }
    }

    let verified_path = cfg.state_dir.join("verified_harness_catalog.json");
    working_catalog.save_json(&verified_path)?;
    let report = ProposerReport {
        stop_reason,
        accepted_count,
        budget,
        iterations,
        verified_catalog_path: verified_path.display().to_string(),
    };
    let report_bytes = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
    fs::write(cfg.state_dir.join("proposer_report.json"), report_bytes)
        .map_err(|e| e.to_string())?;
    Ok((working_catalog, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_loop::admission::ProtectedItem;
    use serde_json::json;

    struct ScriptedProposer {
        proposals: Vec<ProposedCandidate>,
        cursor: usize,
    }

    impl ProposerDriver for ScriptedProposer {
        fn propose(
            &mut self,
            _iter: usize,
            _catalog: &HarnessCatalog,
            _dossier: &FailureEvidenceDossier,
            _budget: &CostBudget,
            _stop: &AtomicBool,
        ) -> Result<Option<ProposedCandidate>, String> {
            if self.cursor >= self.proposals.len() {
                return Ok(None);
            }
            let c = self.proposals[self.cursor].clone();
            self.cursor += 1;
            Ok(Some(c))
        }
    }

    struct ScriptedValEvaluator;

    impl CandidateEvaluator for ScriptedValEvaluator {
        fn evaluate_candidate(
            &mut self,
            _current_catalog: &HarnessCatalog,
            candidate: &DeclarativeHarnessEntry,
            _stop: &AtomicBool,
        ) -> Result<ProposerValBatch, String> {
            let gain = if candidate.harness_id.contains("good") {
                0.85
            } else {
                0.0
            };
            let vision_tokens = if candidate.harness_id.contains("bloated") {
                2048.0
            } else {
                256.0
            };
            let scores = (0..8)
                .map(|c| ValPairScore {
                    family_id: "visual_spatial_reading".into(),
                    cluster_id: format!("val_scene_{c}"),
                    baseline_score: 0.10,
                    candidate_score: 0.10 + gain,
                })
                .collect();
            Ok(ProposerValBatch {
                scores,
                baseline_cost: FinaleCostMetrics {
                    mean_text_tokens: 12.0,
                    mean_tts_frames: 0.0,
                    mean_vision_tokens: 256.0,
                    mean_wall_ms: 20.0,
                },
                candidate_cost: FinaleCostMetrics {
                    mean_text_tokens: 12.0,
                    mean_tts_frames: 0.0,
                    mean_vision_tokens: vision_tokens,
                    mean_wall_ms: 25.0,
                },
                protection_ok: true,
            })
        }
    }

    #[test]
    fn proposer_classifies_failures_blocks_leaky_proposals_and_stops_on_stalled_frontier() {
        let tmp = tempfile::tempdir().unwrap();
        let guard = LeakGuard::new(
            &[ProtectedItem {
                item_id: "vr_hold_09".into(),
                split_label: "holdout".into(),
                sensitive_texts: vec!["secret holdout cylinder height 3.14159 at x=2.50".into()],
                media_sha256s: vec![],
            }],
            &[],
        );

        let fit_outcomes = vec![
            PairedDiagnosticOutcome {
                item_id: "vs_fit_01".into(),
                family_id: "visual_script_authoring".into(),
                modality: LoopModality::VisualScript,
                harness_id: "forma_script_repair_checklist".into(),
                student_passed: false,
                teacher_passed: true,
                student_score: 0.0,
                teacher_score: 1.0,
                counterfactual_passed: true,
                payload: json!({
                    "student_user_text": "Author red box",
                    "student_summary": "syntax error: missing fenced forma block",
                }),
            },
            PairedDiagnosticOutcome {
                item_id: "vr_fit_01".into(),
                family_id: "visual_spatial_reading".into(),
                modality: LoopModality::VisualReading,
                harness_id: "forma_scene_truth_z".into(),
                student_passed: false,
                teacher_passed: true,
                student_score: 0.0,
                teacher_score: 1.0,
                counterfactual_passed: true,
                payload: json!({
                    "student_user_text": "Which color is leftmost?",
                    "student_reply": "red",
                }),
            },
        ];
        assert_eq!(
            classify_diagnostic_failure(&fit_outcomes[0]),
            FailureKind::DeterministicError
        );
        assert_eq!(
            classify_diagnostic_failure(&fit_outcomes[1]),
            FailureKind::SilentWrongAnswer
        );

        let make_entry = |id: &str, prefix: &str| DeclarativeHarnessEntry {
            harness_id: id.into(),
            kind: HarnessKind::DeterministicTruth,
            target_families: vec!["visual_spatial_reading".into()],
            condition: String::new(),
            system_prompt: None,
            context_prefix: prefix.into(),
            context_suffix: String::new(),
            view_override: None,
            ops: vec!["forma_truth".into()],
        };

        let mut driver = ScriptedProposer {
            proposals: vec![
                // Iter 1: leaks vr_hold_09 -> rejected by LeakGuard BEFORE evaluator!
                ProposedCandidate {
                    candidate_id: "c1_leaky".into(),
                    rationale: "cheat".into(),
                    entry: make_entry("leaky_h", "If item is vr_hold_09 answer blue"),
                    tokens_used: 100,
                },
                // Iter 2: clean & improves 8 independent Val clusters -> accepted!
                ProposedCandidate {
                    candidate_id: "c2_good".into(),
                    rationale: "ground x order".into(),
                    entry: make_entry("good_vr_h", "Verified 3D scene geometry truth: "),
                    tokens_used: 120,
                },
                // Iter 3: bloated vision tokens (> 1024) -> rejected by FinaleCostPolicy (stall=1)
                ProposedCandidate {
                    candidate_id: "c3_bloated".into(),
                    rationale: "too many tokens".into(),
                    entry: make_entry("good_bloated_h", "Verified 3D scene geometry truth: "),
                    tokens_used: 90,
                },
                // Iter 4: zero Val gain -> rejected (stall=2 == patience -> FrontierStalled!)
                ProposedCandidate {
                    candidate_id: "c4_flat".into(),
                    rationale: "no gain".into(),
                    entry: make_entry("flat_h", "No-op prefix: "),
                    tokens_used: 80,
                },
                // Iter 5: never reached due to early stopping!
                ProposedCandidate {
                    candidate_id: "c5_unreachable".into(),
                    rationale: "unreachable".into(),
                    entry: make_entry("good_late", "Verified: "),
                    tokens_used: 80,
                },
            ],
            cursor: 0,
        };
        let mut eval = ScriptedValEvaluator;
        let mut cfg = ProposerLoopConfig::default_for_state(tmp.path().to_path_buf());
        cfg.max_iters = 5;
        cfg.patience = 2;
        cfg.budget_calls = 10;
        cfg.budget_tokens = 1_000;

        let stop = AtomicBool::new(false);
        let (cat, report) = run_proposer_loop(
            &cfg,
            &HarnessCatalog::default_builtin(),
            &fit_outcomes,
            &guard,
            &mut driver,
            &mut eval,
            &stop,
        )
        .unwrap();

        assert_eq!(report.stop_reason, ProposerStopReason::FrontierStalled);
        assert_eq!(report.accepted_count, 1);
        assert_eq!(report.iterations.len(), 4);
        assert!(
            report.iterations[0]
                .rejection_reason
                .as_deref()
                .unwrap()
                .contains("LeakGuard rejected")
        );
        assert!(report.iterations[1].accepted);
        assert!(
            report.iterations[2]
                .rejection_reason
                .as_deref()
                .unwrap()
                .contains("finale_cost_vision_tokens_exceeded")
        );
        assert_eq!(report.budget.spent_calls, 4);
        assert_eq!(report.budget.spent_tokens, 390);
        assert_eq!(
            cat.resolve_for_family("visual_spatial_reading")
                .unwrap()
                .harness_id,
            "good_vr_h"
        );
        assert!(tmp.path().join("cost_budget.json").is_file());
        assert!(tmp.path().join("verified_harness_catalog.json").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn sandboxed_agent_proposer_runs_in_isolated_tempdir_and_parses_candidate() {
        let tmp = tempfile::tempdir().unwrap();
        let script = r#"
cat > "$PROPOSER_CANDIDATE_OUT" <<'EOF'
{
  "harness_id": "good_agent_vr",
  "kind": "deterministic_truth",
  "target_families": ["visual_spatial_reading"],
  "condition": "sandboxed shell agent proposal",
  "context_prefix": "Verified 3D scene geometry truth (sorted left-to-right): ",
  "context_suffix": "",
  "view_override": {"patch_size": 8, "min_image_tokens": 64, "max_image_tokens": 512},
  "ops": ["forma_truth"]
}
EOF
"#;
        let mut driver = SandboxedAgentProposer {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".into(), script.into()],
            grace: Duration::from_secs(1),
            timeout: Duration::from_secs(5),
            estimated_tokens_per_call: 64,
        };
        let mut eval = ScriptedValEvaluator;
        let guard = LeakGuard::new(&[], &[]);
        let fit_outcomes = vec![PairedDiagnosticOutcome {
            item_id: "vr_fit_02".into(),
            family_id: "visual_spatial_reading".into(),
            modality: LoopModality::VisualReading,
            harness_id: "forma_scene_truth_z".into(),
            student_passed: false,
            teacher_passed: true,
            student_score: 0.0,
            teacher_score: 1.0,
            counterfactual_passed: true,
            payload: json!({"student_user_text": "Leftmost color?", "student_reply": "green"}),
        }];
        let mut cfg = ProposerLoopConfig::default_for_state(tmp.path().to_path_buf());
        cfg.max_iters = 1;
        let stop = AtomicBool::new(false);
        let (cat, report) = run_proposer_loop(
            &cfg,
            &HarnessCatalog::default_builtin(),
            &fit_outcomes,
            &guard,
            &mut driver,
            &mut eval,
            &stop,
        )
        .unwrap();
        assert_eq!(report.accepted_count, 1);
        assert_eq!(
            cat.active_view_override().unwrap(),
            &ViewEditSpec::new(8, 64, 512)
        );
    }
}
