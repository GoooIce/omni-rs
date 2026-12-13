//! Multi-round weakness-weighted outer planner, asymmetric `Verified gap` filter,
//! `Quarantined weakness` isolation ledger, cumulative verified replay pool,
//! `Controlled self-replay` separation guard, and atomic snapshot promotion/rollback.

use crate::dual_loop::solver::{
    GeneralizationLabel, LoboVerdict, cluster_paired_sign_flip_p, holm_adjust,
    lobo_generalization_test, paired_sign_flip_p,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub const WEAKNESS_WEIGHT_CAP: f64 = 3.0;
pub const UNIFORM_EXPLORATION_FLOOR: f64 = 0.20;
pub const HOLM_ALPHA: f64 = 0.05;
pub const SIGN_FLIP_ITERS: usize = 20_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopModality {
    SpeechTts,
    SpeechAsr,
    VisualScript,
    VisualReading,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FamilyStatus {
    Active,
    Quarantined,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FamilyState {
    pub family_id: String,
    pub modality: LoopModality,
    pub attempts: usize,
    pub failures: usize,
    pub error_rate: f64,
    pub sampling_weight: f64,
    pub sampling_prob: f64,
    pub last_holm_p: Option<f64>,
    pub status: FamilyStatus,
    pub quarantine_reason: Option<String>,
}

/// One diagnosed item outcome comparing bare `Student(M_t)` vs `Teacher(M_0 + Harness)`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PairedDiagnosticOutcome {
    pub item_id: String,
    pub family_id: String,
    pub modality: LoopModality,
    pub harness_id: String,
    pub student_passed: bool,
    pub teacher_passed: bool,
    /// Higher is better (e.g., `1.0 - CER`, accuracy `0/1`, acoustic target closeness).
    pub student_score: f64,
    pub teacher_score: f64,
    pub counterfactual_passed: bool,
    /// Arbitrary task-specific JSON payload required to reconstruct Student/Teacher prompts.
    pub payload: serde_json::Value,
}

/// Sole positive signal admitted to zero-backprop closed-form `Harness internalization`.
/// Hard invariant: `!student_passed && teacher_passed`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VerifiedGapEntry {
    pub item_id: String,
    pub round_discovered: usize,
    pub family_id: String,
    pub modality: LoopModality,
    pub harness_id: String,
    pub student_score: f64,
    pub teacher_score: f64,
    pub counterfactual_passed: bool,
    pub payload: serde_json::Value,
}

/// Hard weakness family withheld from closed-form weight updates (`Teacher FAIL` or Holm reject).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct QuarantinedWeaknessEntry {
    pub round: usize,
    pub family_id: String,
    pub modality: LoopModality,
    pub reason: String,
    pub n_pairs: usize,
    pub student_pass_rate: f64,
    pub teacher_pass_rate: f64,
    pub raw_p: f64,
    pub holm_p: f64,
}

/// Self-generated speech or script-rendered scene that passed independent external verification
/// before re-entering the opposite-modality understanding training pool (NEVER holdout!).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ControlledReplayEntry {
    pub replay_id: String,
    pub round_created: usize,
    pub source_family: String,
    pub target_modality: LoopModality,
    pub asset_path: String,
    pub ground_truth: String,
    pub verifier_summary: String,
    pub provenance: String, // Always "controlled_self_replay"
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ChannelOutcome {
    pub attempted: bool,
    pub gamma: f32,
    pub kept_steps_or_layers: usize,
    pub val_kl_before: f64,
    pub val_kl_after: f64,
    pub val_kl_reduction_pct: f64,
    pub plain_kl_drift: f64,
    pub artifact_dir: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct FinaleCostMetrics {
    pub mean_text_tokens: f64,
    pub mean_tts_frames: f64,
    pub mean_vision_tokens: f64,
    pub mean_wall_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct FinaleCostPolicy {
    pub max_text_token_inflation: f64,
    pub max_tts_frame_inflation: f64,
    pub max_vision_token_budget: f64,
}

impl Default for FinaleCostPolicy {
    fn default() -> Self {
        Self {
            max_text_token_inflation: 1.15,
            max_tts_frame_inflation: 1.15,
            max_vision_token_budget: 1024.0,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct HoldoutSummary {
    pub speech_tts_pass_rate: f64,
    pub speech_asr_pass_rate: f64,
    pub speech_cf_pass_rate: f64,
    pub visual_script_pass_rate: f64,
    pub visual_read_pass_rate: f64,
    pub visual_cf_pass_rate: f64,
    pub protection_tts_cer: f64,
    pub protection_text_acc: f64,
    pub protection_vision_acc: f64,
    pub tts_prosody_f0_hz: Option<f64>,
    pub tts_prosody_target_gap_hz: Option<f64>,
    #[serde(default)]
    pub finale_cost: FinaleCostMetrics,
}

impl HoldoutSummary {
    /// Mean task pass rate across all evaluated target families & counterfactuals.
    pub fn target_composite(&self) -> f64 {
        (self.speech_tts_pass_rate
            + self.speech_asr_pass_rate
            + self.speech_cf_pass_rate
            + self.visual_script_pass_rate
            + self.visual_read_pass_rate
            + self.visual_cf_pass_rate)
            / 6.0
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RoundSnapshot {
    pub round: usize,
    pub timestamp_unix: u64,
    pub promoted: bool,
    pub promotion_reason: String,
    pub admitted_verified_gaps: usize,
    pub cumulative_replay_size: usize,
    pub quarantined_families: Vec<String>,
    pub controlled_replay_added: usize,
    pub depth_channel: ChannelOutcome,
    pub rekey_channel: ChannelOutcome,
    #[serde(default)]
    pub view_channel: ChannelOutcome,
    #[serde(default)]
    pub lobo_verdict: Option<LoboVerdict>,
    pub baseline_holdout: HoldoutSummary,
    pub candidate_holdout: HoldoutSummary,
}

/// Resumable multi-round evolution ledger persisted at `<state>/ledger.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DualLoopLedger {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub inputs_fingerprint: Option<String>,
    pub base_model_path: String,
    pub loop_adapter_path: Option<String>,
    pub loop_depth: usize,
    pub active_round: Option<usize>,
    pub families: BTreeMap<String, FamilyState>,
    pub verified_replay: Vec<VerifiedGapEntry>,
    pub quarantined: Vec<QuarantinedWeaknessEntry>,
    pub controlled_replay: Vec<ControlledReplayEntry>,
    pub rounds: Vec<RoundSnapshot>,
}

pub const LEDGER_FORMAT: &str = "omni-rsi-dual-loop-ledger-v1";

impl DualLoopLedger {
    pub fn new(
        base_model_path: String,
        loop_adapter_path: Option<String>,
        loop_depth: usize,
        initial_families: &[(&str, LoopModality)],
    ) -> Self {
        let mut families = BTreeMap::new();
        let n = initial_families.len().max(1) as f64;
        for &(id, modality) in initial_families {
            families.insert(
                id.to_string(),
                FamilyState {
                    family_id: id.to_string(),
                    modality,
                    attempts: 0,
                    failures: 0,
                    error_rate: 0.5,
                    sampling_weight: 1.0,
                    sampling_prob: 1.0 / n,
                    last_holm_p: None,
                    status: FamilyStatus::Active,
                    quarantine_reason: None,
                },
            );
        }
        Self {
            format: LEDGER_FORMAT.into(),
            version: 1,
            inputs_fingerprint: None,
            base_model_path,
            loop_adapter_path,
            loop_depth,
            active_round: None,
            families,
            verified_replay: Vec::new(),
            quarantined: Vec::new(),
            controlled_replay: Vec::new(),
            rounds: Vec::new(),
        }
    }

    pub fn load_or_create(
        state_dir: &Path,
        base_model_path: String,
        loop_adapter_path: Option<String>,
        loop_depth: usize,
        initial_families: &[(&str, LoopModality)],
    ) -> Result<Self, String> {
        Self::load_or_create_checked(
            state_dir,
            base_model_path,
            loop_adapter_path,
            loop_depth,
            initial_families,
            None,
            false,
        )
    }

    /// Load an existing ledger while enforcing runtime `Inputs fingerprint` parity.
    /// If `expected_fingerprint` differs from the recorded ledger's `inputs_fingerprint`, fails
    /// closed unless `reset_on_stale` is true (which archives the stale ledger and starts clean).
    pub fn load_or_create_checked(
        state_dir: &Path,
        base_model_path: String,
        loop_adapter_path: Option<String>,
        loop_depth: usize,
        initial_families: &[(&str, LoopModality)],
        expected_fingerprint: Option<&str>,
        reset_on_stale: bool,
    ) -> Result<Self, String> {
        let path = state_dir.join("ledger.json");
        if path.is_file() {
            let bytes = fs::read(&path).map_err(|e| format!("read ledger: {e}"))?;
            let mut ledger: Self =
                serde_json::from_slice(&bytes).map_err(|e| format!("parse ledger: {e}"))?;
            if ledger.format != LEDGER_FORMAT {
                return Err(format!("unexpected ledger format: {}", ledger.format));
            }
            if let Some(exp) = expected_fingerprint {
                if let Some(ref have) = ledger.inputs_fingerprint {
                    if have != exp {
                        if reset_on_stale {
                            let archive =
                                state_dir.join(format!("ledger.stale.{}.json", now_unix_secs()));
                            let _ = fs::rename(&path, archive);
                            let mut fresh = Self::new(
                                base_model_path,
                                loop_adapter_path,
                                loop_depth,
                                initial_families,
                            );
                            fresh.inputs_fingerprint = Some(exp.to_string());
                            return Ok(fresh);
                        }
                        return Err(format!(
                            "stale ledger inputs_fingerprint mismatch (recorded `{have}` != current `{exp}`); pass --reset-on-stale to archive and rebuild"
                        ));
                    }
                } else {
                    ledger.inputs_fingerprint = Some(exp.to_string());
                }
            }
            return Ok(ledger);
        }
        let mut fresh = Self::new(
            base_model_path,
            loop_adapter_path,
            loop_depth,
            initial_families,
        );
        fresh.inputs_fingerprint = expected_fingerprint.map(str::to_string);
        Ok(fresh)
    }

    pub fn save(&self, state_dir: &Path) -> Result<PathBuf, String> {
        fs::create_dir_all(state_dir).map_err(|e| e.to_string())?;
        let path = state_dir.join("ledger.json");
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        let mut temp = tempfile::NamedTempFile::new_in(state_dir).map_err(|e| e.to_string())?;
        temp.write_all(&bytes).map_err(|e| e.to_string())?;
        temp.as_file().sync_all().map_err(|e| e.to_string())?;
        temp.persist(&path).map_err(|e| e.error.to_string())?;
        Ok(path)
    }

    /// Recompute weakness-weighted sampling probabilities:
    /// `raw_w_k = clamp(err_k / mean_err, 1.0, 3.0)` mixed with `20%` uniform exploration floor.
    pub fn recompute_weakness_weights(&mut self) {
        let k = self.families.len();
        if k == 0 {
            return;
        }
        let rates: Vec<f64> = self
            .families
            .values()
            .map(|f| f.error_rate.clamp(0.0, 1.0))
            .collect();
        let mean_err = (rates.iter().sum::<f64>() / (k as f64)).max(1e-4);
        let mut weight_sum = 0.0_f64;
        for f in self.families.values_mut() {
            let raw = (f.error_rate.clamp(0.0, 1.0) / mean_err).clamp(1.0, WEAKNESS_WEIGHT_CAP);
            f.sampling_weight = raw;
            weight_sum += raw;
        }
        let uniform = UNIFORM_EXPLORATION_FLOOR / (k as f64);
        for f in self.families.values_mut() {
            f.sampling_prob =
                uniform + (1.0 - UNIFORM_EXPLORATION_FLOOR) * (f.sampling_weight / weight_sum);
        }
    }

    /// Allocate `total_budget` diagnostic slots across families using current weakness probabilities
    /// while guaranteeing at least 1 slot per family for `20%` uniform exploration coverage.
    pub fn allocate_round_budgets(&self, total_budget: usize) -> BTreeMap<String, usize> {
        let mut out = BTreeMap::new();
        let k = self.families.len();
        if k == 0 {
            return out;
        }
        let effective_budget = total_budget.max(k);
        let mut assigned = 0usize;
        for (id, fam) in &self.families {
            let share = ((effective_budget as f64) * fam.sampling_prob).floor() as usize;
            let n = share.max(1);
            out.insert(id.clone(), n);
            assigned += n;
        }
        // Distribute any remaining slots to highest-weight families deterministically.
        if assigned < effective_budget {
            let mut order: Vec<(&String, f64)> = self
                .families
                .iter()
                .map(|(id, f)| (id, f.sampling_weight))
                .collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let mut idx = 0usize;
            while assigned < effective_budget {
                let id = order[idx % order.len()].0;
                *out.get_mut(id).unwrap() += 1;
                assigned += 1;
                idx += 1;
            }
        }
        out
    }

    /// Apply the asymmetric `Verified gap` filter + 20,000-flip Holm precheck across all
    /// diagnosed families in `round`.
    ///
    /// - Updates family error rates & weakness weights (`<= 3.0x` + `20%` uniform floor).
    /// - Admits ONLY `Student FAIL && Teacher PASS` items from families passing `p_holm <= 0.05`
    ///   into the cumulative replay pool (`verified_replay`, deduplicated by `item_id`).
    /// - Quarantines any family where Teacher fails to beat Student or fails Holm precheck into
    ///   `quarantined` (red slot!), NEVER admitting its failures into `verified_replay`.
    pub fn filter_and_admit_round(
        &mut self,
        round: usize,
        outcomes: &[PairedDiagnosticOutcome],
        seed: u64,
    ) -> (usize, Vec<String>) {
        // Group outcomes by family_id
        let mut by_family: BTreeMap<String, Vec<&PairedDiagnosticOutcome>> = BTreeMap::new();
        for o in outcomes {
            by_family.entry(o.family_id.clone()).or_default().push(o);
        }

        let family_ids: Vec<String> = by_family.keys().cloned().collect();
        let mut raw_ps = Vec::with_capacity(family_ids.len());
        let mut family_stats_tmp = Vec::with_capacity(family_ids.len());

        for (i, fid) in family_ids.iter().enumerate() {
            let items = &by_family[fid];
            let n = items.len();
            let s_pass = items.iter().filter(|x| x.student_passed).count();
            let t_pass = items.iter().filter(|x| x.teacher_passed).count();
            let deltas: Vec<f64> = items
                .iter()
                .map(|x| x.teacher_score - x.student_score)
                .collect();
            let raw_p = paired_sign_flip_p(&deltas, SIGN_FLIP_ITERS, seed + (i as u64) * 97);
            raw_ps.push(raw_p);
            family_stats_tmp.push((fid.clone(), n, s_pass, t_pass, raw_p));
        }
        let holm_ps = holm_adjust(&raw_ps);

        let mut existing_ids: HashSet<String> = self
            .verified_replay
            .iter()
            .map(|v| format!("{}:{}", v.family_id, v.item_id))
            .collect();

        let mut admitted_now = 0usize;
        let mut quarantined_now = Vec::new();

        for ((fid, n, s_pass, t_pass, raw_p), holm_p) in family_stats_tmp.into_iter().zip(holm_ps) {
            let items = &by_family[&fid];
            let modality = items[0].modality;
            let failures = n - s_pass;
            let err_rate = if n == 0 {
                0.0
            } else {
                failures as f64 / n as f64
            };
            let s_rate = if n == 0 {
                0.0
            } else {
                s_pass as f64 / n as f64
            };
            let t_rate = if n == 0 {
                0.0
            } else {
                t_pass as f64 / n as f64
            };

            // Strictly count asymmetric Verified Gaps: Student FAIL && Teacher PASS
            let verified_items: Vec<&PairedDiagnosticOutcome> = items
                .iter()
                .copied()
                .filter(|x| !x.student_passed && x.teacher_passed)
                .collect();

            let passed_precheck = holm_p <= HOLM_ALPHA && !verified_items.is_empty();

            let fam = self
                .families
                .entry(fid.clone())
                .or_insert_with(|| FamilyState {
                    family_id: fid.clone(),
                    modality,
                    attempts: 0,
                    failures: 0,
                    error_rate: err_rate,
                    sampling_weight: 1.0,
                    sampling_prob: 0.25,
                    last_holm_p: None,
                    status: FamilyStatus::Active,
                    quarantine_reason: None,
                });
            fam.attempts += n;
            fam.failures += failures;
            fam.error_rate = err_rate;
            fam.last_holm_p = Some(holm_p);

            if passed_precheck {
                fam.status = FamilyStatus::Active;
                fam.quarantine_reason = None;
                for v in verified_items {
                    let key = format!("{}:{}", v.family_id, v.item_id);
                    if existing_ids.insert(key) {
                        self.verified_replay.push(VerifiedGapEntry {
                            item_id: v.item_id.clone(),
                            round_discovered: round,
                            family_id: v.family_id.clone(),
                            modality: v.modality,
                            harness_id: v.harness_id.clone(),
                            student_score: v.student_score,
                            teacher_score: v.teacher_score,
                            counterfactual_passed: v.counterfactual_passed,
                            payload: v.payload.clone(),
                        });
                        admitted_now += 1;
                    }
                }
            } else {
                let reason = if verified_items.is_empty() && failures > 0 {
                    format!(
                        "teacher_also_failed_all_weaknesses (student={s_pass}/{n}, teacher={t_pass}/{n})"
                    )
                } else if failures == 0 {
                    "student_already_passed_all_items".into()
                } else {
                    format!(
                        "holm_precheck_rejected (raw_p={raw_p:.4}, holm_p={holm_p:.4} > {HOLM_ALPHA})"
                    )
                };
                if failures > 0 {
                    fam.status = FamilyStatus::Quarantined;
                    fam.quarantine_reason = Some(reason.clone());
                    quarantined_now.push(fid.clone());
                    self.quarantined.push(QuarantinedWeaknessEntry {
                        round,
                        family_id: fid,
                        modality,
                        reason,
                        n_pairs: n,
                        student_pass_rate: s_rate,
                        teacher_pass_rate: t_rate,
                        raw_p,
                        holm_p,
                    });
                }
            }
        }

        self.recompute_weakness_weights();
        (admitted_now, quarantined_now)
    }

    /// Cluster-aggregated `Verified gap` filter + Holm precheck + cross-family `LOBO` (`p_gen`)
    /// generalization verdict. Groups items sharing a source `cluster_id` (extracted from
    /// `payload["cluster_id"]` or prefix before `_cf`/`_rot`) into one independent cluster.
    pub fn filter_and_admit_clustered(
        &mut self,
        round: usize,
        outcomes: &[PairedDiagnosticOutcome],
        seed: u64,
    ) -> (usize, Vec<String>, LoboVerdict) {
        let cluster_of = |o: &PairedDiagnosticOutcome| -> String {
            if let Some(c) = o.payload.get("cluster_id").and_then(|v| v.as_str())
                && !c.is_empty()
            {
                return c.to_string();
            }
            o.item_id
                .split("__")
                .next()
                .unwrap_or(&o.item_id)
                .to_string()
        };

        let mut by_family: BTreeMap<String, Vec<&PairedDiagnosticOutcome>> = BTreeMap::new();
        let mut family_clusters: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
        for o in outcomes {
            by_family.entry(o.family_id.clone()).or_default().push(o);
            family_clusters
                .entry(o.family_id.clone())
                .or_default()
                .push((cluster_of(o), o.teacher_score - o.student_score));
        }

        let lobo = lobo_generalization_test(
            &family_clusters,
            SIGN_FLIP_ITERS,
            seed.wrapping_add(7919),
            HOLM_ALPHA,
        );

        let family_ids: Vec<String> = by_family.keys().cloned().collect();
        let mut raw_ps = Vec::with_capacity(family_ids.len());
        let mut family_stats_tmp = Vec::with_capacity(family_ids.len());
        for (i, fid) in family_ids.iter().enumerate() {
            let items = &by_family[fid];
            let n = items.len();
            let s_pass = items.iter().filter(|x| x.student_passed).count();
            let t_pass = items.iter().filter(|x| x.teacher_passed).count();
            let raw_p = cluster_paired_sign_flip_p(
                &family_clusters[fid],
                SIGN_FLIP_ITERS,
                seed + (i as u64) * 97,
            );
            raw_ps.push(raw_p);
            family_stats_tmp.push((fid.clone(), n, s_pass, t_pass, raw_p));
        }
        let holm_ps = holm_adjust(&raw_ps);

        let mut existing_ids: HashSet<String> = self
            .verified_replay
            .iter()
            .map(|v| format!("{}:{}", v.family_id, v.item_id))
            .collect();
        let mut admitted_now = 0usize;
        let mut quarantined_now = Vec::new();

        for ((fid, n, s_pass, t_pass, raw_p), holm_p) in family_stats_tmp.into_iter().zip(holm_ps) {
            let items = &by_family[&fid];
            let modality = items[0].modality;
            let failures = n - s_pass;
            let err_rate = if n == 0 {
                0.0
            } else {
                failures as f64 / n as f64
            };
            let s_rate = if n == 0 {
                0.0
            } else {
                s_pass as f64 / n as f64
            };
            let t_rate = if n == 0 {
                0.0
            } else {
                t_pass as f64 / n as f64
            };
            let verified_items: Vec<&PairedDiagnosticOutcome> = items
                .iter()
                .copied()
                .filter(|x| !x.student_passed && x.teacher_passed && x.counterfactual_passed)
                .collect();

            let passed_precheck = holm_p <= HOLM_ALPHA
                && !verified_items.is_empty()
                && lobo.label != GeneralizationLabel::Unproven;

            let fam = self
                .families
                .entry(fid.clone())
                .or_insert_with(|| FamilyState {
                    family_id: fid.clone(),
                    modality,
                    attempts: 0,
                    failures: 0,
                    error_rate: err_rate,
                    sampling_weight: 1.0,
                    sampling_prob: 0.25,
                    last_holm_p: None,
                    status: FamilyStatus::Active,
                    quarantine_reason: None,
                });
            fam.attempts += n;
            fam.failures += failures;
            fam.error_rate = err_rate;
            fam.last_holm_p = Some(holm_p);

            if passed_precheck {
                fam.status = FamilyStatus::Active;
                fam.quarantine_reason = None;
                for v in verified_items {
                    let key = format!("{}:{}", v.family_id, v.item_id);
                    if existing_ids.insert(key) {
                        self.verified_replay.push(VerifiedGapEntry {
                            item_id: v.item_id.clone(),
                            round_discovered: round,
                            family_id: v.family_id.clone(),
                            modality: v.modality,
                            harness_id: v.harness_id.clone(),
                            student_score: v.student_score,
                            teacher_score: v.teacher_score,
                            counterfactual_passed: v.counterfactual_passed,
                            payload: v.payload.clone(),
                        });
                        admitted_now += 1;
                    }
                }
            } else if failures > 0 {
                let reason = if verified_items.is_empty() {
                    format!(
                        "teacher_or_counterfactual_failed (student={s_pass}/{n}, teacher={t_pass}/{n})"
                    )
                } else {
                    format!(
                        "cluster_holm_or_lobo_rejected (raw_p={raw_p:.4}, holm_p={holm_p:.4}, lobo={:?})",
                        lobo.label
                    )
                };
                fam.status = FamilyStatus::Quarantined;
                fam.quarantine_reason = Some(reason.clone());
                quarantined_now.push(fid.clone());
                self.quarantined.push(QuarantinedWeaknessEntry {
                    round,
                    family_id: fid,
                    modality,
                    reason,
                    n_pairs: n,
                    student_pass_rate: s_rate,
                    teacher_pass_rate: t_rate,
                    raw_p,
                    holm_p,
                });
            }
        }

        self.recompute_weakness_weights();
        (admitted_now, quarantined_now, lobo)
    }

    /// Register an independently verified self-generated artifact for opposite-modality
    /// `Controlled self-replay`. Enforces that holdout item IDs can never collide with replay.
    pub fn add_controlled_replay(
        &mut self,
        entry: ControlledReplayEntry,
        holdout_ids: &HashSet<String>,
    ) -> Result<bool, String> {
        if holdout_ids.contains(&entry.replay_id) {
            return Err(format!(
                "isolation violation: controlled self-replay ID `{}` collides with holdout set",
                entry.replay_id
            ));
        }
        if self
            .controlled_replay
            .iter()
            .any(|e| e.replay_id == entry.replay_id)
        {
            return Ok(false);
        }
        self.controlled_replay.push(entry);
        Ok(true)
    }

    /// Evaluate partial-channel promotion policy (ADR-0011):
    /// - Either channel may honestly select `gamma = 0` without blocking the other.
    /// - Requires at least one channel with `gamma > 0`, non-negative net target holdout gain
    ///   (either composite pass-rate gain or prosody/KL gain when one channel is acoustic-only),
    ///   and strict protection-stream non-regression across plain TTS / text / vision!
    pub fn decide_promotion(
        baseline: &HoldoutSummary,
        candidate: &HoldoutSummary,
        depth: &ChannelOutcome,
        rekey: &ChannelOutcome,
    ) -> (bool, String) {
        Self::decide_promotion_with_policy(
            baseline,
            candidate,
            depth,
            rekey,
            &ChannelOutcome::default(),
            &FinaleCostPolicy::default(),
        )
    }

    /// Evaluate 3-channel promotion (`DepthDecoder` + `ReKeyBank` + `View edit`) with strict
    /// protection non-regression AND `Finale cost frontier` inflation guards.
    pub fn decide_promotion_with_policy(
        baseline: &HoldoutSummary,
        candidate: &HoldoutSummary,
        depth: &ChannelOutcome,
        rekey: &ChannelOutcome,
        view: &ChannelOutcome,
        cost_policy: &FinaleCostPolicy,
    ) -> (bool, String) {
        let depth_active = depth.attempted && depth.gamma > 0.0 && depth.kept_steps_or_layers > 0;
        let rekey_active = rekey.attempted && rekey.gamma > 0.0 && rekey.kept_steps_or_layers > 0;
        let view_active = view.attempted && view.gamma > 0.0 && view.kept_steps_or_layers > 0;
        if !depth_active && !rekey_active && !view_active {
            return (
                false,
                "no_channel_selected_nonzero_gamma (honest gamma=0 auto-reject)".into(),
            );
        }

        // Finale cost frontier enforcement (only enforced when baseline recorded positive metrics)
        if baseline.finale_cost.mean_text_tokens > 0.0
            && candidate.finale_cost.mean_text_tokens
                > baseline.finale_cost.mean_text_tokens * cost_policy.max_text_token_inflation
        {
            return (
                false,
                format!(
                    "finale_cost_text_tokens_inflated ({:.1} -> {:.1}, max_ratio={:.2})",
                    baseline.finale_cost.mean_text_tokens,
                    candidate.finale_cost.mean_text_tokens,
                    cost_policy.max_text_token_inflation
                ),
            );
        }
        if baseline.finale_cost.mean_tts_frames > 0.0
            && candidate.finale_cost.mean_tts_frames
                > baseline.finale_cost.mean_tts_frames * cost_policy.max_tts_frame_inflation
        {
            return (
                false,
                format!(
                    "finale_cost_tts_frames_inflated ({:.1} -> {:.1}, max_ratio={:.2})",
                    baseline.finale_cost.mean_tts_frames,
                    candidate.finale_cost.mean_tts_frames,
                    cost_policy.max_tts_frame_inflation
                ),
            );
        }
        if candidate.finale_cost.mean_vision_tokens > cost_policy.max_vision_token_budget {
            return (
                false,
                format!(
                    "finale_cost_vision_tokens_exceeded ({:.1} > {:.1})",
                    candidate.finale_cost.mean_vision_tokens, cost_policy.max_vision_token_budget
                ),
            );
        }

        // Strict protection non-regression guards (2 pp tolerance on discrete accuracy, 5 pp on CER)
        if candidate.protection_tts_cer > baseline.protection_tts_cer + 0.05 {
            return (
                false,
                format!(
                    "protection_tts_cer_regressed ({:.3} -> {:.3})",
                    baseline.protection_tts_cer, candidate.protection_tts_cer
                ),
            );
        }
        if candidate.protection_text_acc + 0.02 < baseline.protection_text_acc {
            return (
                false,
                format!(
                    "protection_text_acc_regressed ({:.3} -> {:.3})",
                    baseline.protection_text_acc, candidate.protection_text_acc
                ),
            );
        }
        if candidate.protection_vision_acc + 0.02 < baseline.protection_vision_acc {
            return (
                false,
                format!(
                    "protection_vision_acc_regressed ({:.3} -> {:.3})",
                    baseline.protection_vision_acc, candidate.protection_vision_acc
                ),
            );
        }

        // Check counterfactual non-regression
        if candidate.speech_cf_pass_rate + 0.02 < baseline.speech_cf_pass_rate {
            return (
                false,
                format!(
                    "speech_counterfactual_regressed ({:.3} -> {:.3})",
                    baseline.speech_cf_pass_rate, candidate.speech_cf_pass_rate
                ),
            );
        }
        if candidate.visual_cf_pass_rate + 0.02 < baseline.visual_cf_pass_rate {
            return (
                false,
                format!(
                    "visual_counterfactual_regressed ({:.3} -> {:.3})",
                    baseline.visual_cf_pass_rate, candidate.visual_cf_pass_rate
                ),
            );
        }

        // Net improvement check: either discrete target composite improved OR acoustic F0 gap narrowed
        let comp_delta = candidate.target_composite() - baseline.target_composite();
        let prosody_improved = match (
            baseline.tts_prosody_target_gap_hz,
            candidate.tts_prosody_target_gap_hz,
        ) {
            (Some(b), Some(c)) => c < b - 5.0,
            _ => false,
        };
        let kl_improved = (depth_active && depth.val_kl_reduction_pct >= 5.0)
            || (rekey_active && rekey.val_kl_reduction_pct >= 5.0)
            || (view_active && view.val_kl_reduction_pct >= 5.0);

        if comp_delta >= 0.01 || (comp_delta >= -1e-6 && (prosody_improved || kl_improved)) {
            let mut tags = Vec::new();
            if depth_active {
                tags.push(format!(
                    "depth(g={:.2},kl={:+.1}%)",
                    depth.gamma, depth.val_kl_reduction_pct
                ));
            }
            if rekey_active {
                tags.push(format!(
                    "rekey(g={:.2},kl={:+.1}%)",
                    rekey.gamma, rekey.val_kl_reduction_pct
                ));
            }
            if view_active {
                tags.push(format!(
                    "view(g={:.2},kl={:+.1}%)",
                    view.gamma, view.val_kl_reduction_pct
                ));
            }
            return (
                true,
                format!(
                    "promoted: {} | target_delta={:+.3} | prosody_improved={}",
                    tags.join("+"),
                    comp_delta,
                    prosody_improved
                ),
            );
        }

        (
            false,
            format!(
                "no_net_holdout_gain (target_delta={:+.3}, prosody_improved={})",
                comp_delta, prosody_improved
            ),
        )
    }

    pub fn active_snapshot(&self) -> Option<&RoundSnapshot> {
        let target = self.active_round?;
        self.rounds.iter().find(|r| r.round == target)
    }

    /// Atomic rollback to a previously promoted round or `None` (frozen `M_0`).
    pub fn rollback(&mut self, target_round: Option<usize>) -> Result<(), String> {
        if let Some(r) = target_round {
            let Some(snap) = self.rounds.iter().find(|s| s.round == r) else {
                return Err(format!("round {r} not found in ledger"));
            };
            if !snap.promoted {
                return Err(format!(
                    "round {r} was not promoted and cannot be activated"
                ));
            }
        }
        self.active_round = target_round;
        Ok(())
    }
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_gap_filter_quarantines_teacher_failures_and_caps_weakness_weights() {
        let mut ledger = DualLoopLedger::new(
            "/models/LFM3".into(),
            Some("/models/loop".into()),
            2,
            &[
                ("tts_norm", LoopModality::SpeechTts),
                ("hard_noise", LoopModality::SpeechAsr),
                ("visual_read", LoopModality::VisualReading),
            ],
        );

        let mut outcomes = Vec::new();
        // Family 1: Student fails 10/10, Teacher passes 10/10 -> MUST pass Holm & enter replay!
        for i in 0..10 {
            outcomes.push(PairedDiagnosticOutcome {
                item_id: format!("tn_{i}"),
                family_id: "tts_norm".into(),
                modality: LoopModality::SpeechTts,
                harness_id: "det_norm".into(),
                student_passed: false,
                teacher_passed: true,
                student_score: 0.2,
                teacher_score: 0.95,
                counterfactual_passed: true,
                payload: serde_json::json!({}),
            });
        }
        // Family 2: Student fails 10/10 AND Teacher ALSO fails 10/10 -> MUST be quarantined!
        for i in 0..10 {
            outcomes.push(PairedDiagnosticOutcome {
                item_id: format!("hn_{i}"),
                family_id: "hard_noise".into(),
                modality: LoopModality::SpeechAsr,
                harness_id: "det_noise".into(),
                student_passed: false,
                teacher_passed: false,
                student_score: 0.1,
                teacher_score: 0.1,
                counterfactual_passed: false,
                payload: serde_json::json!({}),
            });
        }
        // Family 3: Student already passes 9/10 -> low error rate
        for i in 0..10 {
            outcomes.push(PairedDiagnosticOutcome {
                item_id: format!("vr_{i}"),
                family_id: "visual_read".into(),
                modality: LoopModality::VisualReading,
                harness_id: "forma_truth".into(),
                student_passed: i > 0,
                teacher_passed: true,
                student_score: if i > 0 { 1.0 } else { 0.0 },
                teacher_score: 1.0,
                counterfactual_passed: true,
                payload: serde_json::json!({}),
            });
        }

        let (admitted, quarantined) = ledger.filter_and_admit_round(1, &outcomes, 42);
        assert_eq!(admitted, 10, "only tts_norm verified gaps may be admitted");
        assert!(quarantined.contains(&"hard_noise".to_string()));
        assert!(
            ledger
                .verified_replay
                .iter()
                .all(|v| v.family_id == "tts_norm"),
            "quarantined family must NEVER enter verified_replay"
        );
        for f in ledger.families.values() {
            assert!(f.sampling_weight <= WEAKNESS_WEIGHT_CAP + 1e-9);
            assert!(f.sampling_prob >= UNIFORM_EXPLORATION_FLOOR / 3.0 - 1e-9);
        }
    }

    #[test]
    fn partial_channel_promotion_and_protection_regression_guard() {
        let base = HoldoutSummary {
            speech_tts_pass_rate: 0.50,
            speech_asr_pass_rate: 0.60,
            speech_cf_pass_rate: 0.80,
            visual_script_pass_rate: 0.40,
            visual_read_pass_rate: 0.50,
            visual_cf_pass_rate: 0.50,
            protection_tts_cer: 0.05,
            protection_text_acc: 0.90,
            protection_vision_acc: 0.85,
            tts_prosody_f0_hz: Some(220.0),
            tts_prosody_target_gap_hz: Some(80.0),
            finale_cost: FinaleCostMetrics::default(),
        };
        let depth_ok = ChannelOutcome {
            attempted: true,
            gamma: 1.5,
            kept_steps_or_layers: 1,
            val_kl_reduction_pct: 41.5,
            ..Default::default()
        };
        let rekey_zero = ChannelOutcome {
            attempted: true,
            gamma: 0.0,
            kept_steps_or_layers: 0,
            ..Default::default()
        };

        // Case 1: Depth channel improves prosody while ReKey honestly returns gamma=0 -> PROMOTE!
        let mut cand_good = base.clone();
        cand_good.tts_prosody_f0_hz = Some(170.0);
        cand_good.tts_prosody_target_gap_hz = Some(30.0);
        let (ok, _) = DualLoopLedger::decide_promotion(&base, &cand_good, &depth_ok, &rekey_zero);
        assert!(ok);

        // Case 2: Protection text acc regresses -> REJECT!
        let mut cand_bad = cand_good.clone();
        cand_bad.protection_text_acc = 0.80;
        let (ok, reason) =
            DualLoopLedger::decide_promotion(&base, &cand_bad, &depth_ok, &rekey_zero);
        assert!(!ok && reason.contains("protection_text_acc_regressed"));

        // Case 3: Both channels return gamma=0 -> REJECT!
        let (ok, _) = DualLoopLedger::decide_promotion(&base, &cand_good, &rekey_zero, &rekey_zero);
        assert!(!ok);
    }
}
