//! End-to-end pure-Rust dual verifiable outer-loop + zero-backprop BaseRSI closed-form
//! evolution engine on `LoopLFM3` (`LFM3-Omni-2B` + `loop-lfm3-v1`).
//!
//! Each round `t`:
//! 1. Evaluates active bare student `M_t` across all 6 task families (`tts_norm`, `tts_prosody`,
//!    `asr_number_plus_one`, `asr_pause_contrast`, `visual_script_authoring`,
//!    `visual_spatial_reading`) using weakness-weighted budgets (`<= 3.0x` + `20%` uniform).
//! 2. Resets strictly to frozen `M_0`, evaluates `Teacher(M_0 + Harness)` (deterministic rules /
//!    Forma scene truth `z` / external `Confucius4-R2T2`), and verifies
//!    every output with independent deterministic verifiers.
//! 3. Filters via asymmetric `Verified gap` (`Student FAIL && Teacher PASS`) + 20,000-flip
//!    Holm-Bonferroni (`p_holm <= 0.05`). Families where Teacher also fails or Holm rejects go
//!    to `Quarantined weakness` (red slot) and NEVER enter closed-form fitting.
//! 4. Routes verified self-generated TTS & Forma scenes into `Controlled self-replay` (strictly
//!    isolated from external `Breeze-TTS-2` & disjoint Forma holdouts).
//! 5. Full refit from frozen `M_0` over cumulative verified replay + protection streams:
//!    - Channel A: `DepthDecoder` (`use_sandwich_norm=false`) sequential in-place SwiGLU rewrite
//!      (`r+1` lowest-activity neurons, 0 FLOPs) with 12-codebook KL line search + plain-TTS guard.
//!    - Channel B: `LoopLFM3` 36-step unrolled post-`post_ffn_norm` `ReKeyBank` (`rekey-lfm3-v1`)
//!      with telescopic `ReGap`, 3-class routing, and held-out KL line search + protection guard.
//! 6. Bare candidate evaluation on isolated external holdouts + dual-modality counterfactuals +
//!    protection streams -> atomic snapshot promotion `M_t -> M_{t+1}` or honest `no_promotion`.

use crate::dual_loop::{
    admission::{
        InputsFingerprint, LeakGuard, PreTokenizedTrace, ProtectedItem, QuarantinedCorpus,
        VerifiedCorpus, load_traces_jsonl, save_traces_jsonl,
    },
    forma_sandbox::{FormaSandboxConfig, FormaSandboxRenderer, SceneRenderer},
    harness::{
        DeclarativeHarnessEntry, HarnessCatalog, HarnessInput, HarnessProvider,
        format_r2t2_teacher_prompt,
    },
    planner::{
        ChannelOutcome, ControlledReplayEntry, DualLoopLedger, FinaleCostMetrics, FinaleCostPolicy,
        HoldoutSummary, LoopModality, PairedDiagnosticOutcome, RoundSnapshot, now_unix_secs,
    },
    proposer::{
        CandidateEvaluator, ProposerDriver, ProposerLoopConfig, ProposerReport, ProposerValBatch,
        SandboxedAgentProposer, ValPairScore, run_proposer_loop,
    },
    solver::{
        FastCpuMatmul, FitReKeyOptions, StepGapRecord, StepRouteBatch, fit_rekey_step_with,
        fit_rekey_steps_parallel_weighted, fold_step_into_depth_patch, select_dormant_neurons,
    },
    speech_loop::{
        ASR_NUMBER_PROMPT, ASR_PAUSE_PROMPT, AsrNumberItem, AsrPauseItem, PlainTtsProtectionItem,
        R2T2Verifier, TTS_PROSODY_TEACHER_SYS, TTS_STUDENT_SYS, TtsNormItem, TtsProsodyItem,
        analyze_acoustics, build_asr_number_dataset, build_asr_pause_dataset,
        build_plain_tts_protection_dataset, build_tts_norm_dataset, build_tts_prosody_dataset,
        extract_zh_or_arabic_int, make_silence_like, parse_pause_answer, read_wav_mono_f32,
        resample_linear, splice_mid_pause, synthesize_breeze_cached, write_wav_f32,
    },
    visual_loop::{
        ScriptAuthoringItem, Split, VisualProtectionItem, VisualQuestionKind, VisualReadingItem,
        build_script_authoring_dataset, build_visual_protection_dataset,
        build_visual_reading_dataset, expected_visual_answer, parse_visual_answer,
        verify_authored_script,
    },
};
use burn::tensor::{Device, Tensor};
use omni_lfm3::{
    DepthInplacePatch, DepthLayerPatch, InternalizationBundle, LoopCdRef, Precision, ReKeyBankHost,
    ReKeyConfig, ReKeyStepHost, ViewEditSpec, export_internalized_checkpoint,
    generate::{EndReason, OmniOptions, OutputMode},
    model::{InputPart, OmniModel},
    prepared::PreparedMedia,
    rekey::{REKEY_FORMAT_NAME, REKEY_FORMAT_VERSION, unit_gate_scale},
    text::mean_kl_logp_tensors,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

#[cfg(feature = "native")]
use crate::dual_loop::{
    gateway::{
        GatewayChatOutput, GatewayChatRequest, GatewayConfig, GatewayMode, LocalReconciler,
        LoopModelPort, OmniLoopModelAdapter, RolloutGateway, RolloutTaskSpec,
    },
    proposer::LoopModelProposer,
};

pub const ALL_FAMILIES: &[(&str, LoopModality)] = &[
    ("tts_norm", LoopModality::SpeechTts),
    ("tts_prosody", LoopModality::SpeechTts),
    ("asr_number_plus_one", LoopModality::SpeechAsr),
    ("asr_pause_contrast", LoopModality::SpeechAsr),
    ("visual_script_authoring", LoopModality::VisualScript),
    ("visual_spatial_reading", LoopModality::VisualReading),
];

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DualLoopConfig {
    pub model_dir: PathBuf,
    pub loop_adapter_dir: Option<PathBuf>,
    pub loop_depth: usize,
    pub state_dir: PathBuf,
    pub forma_bin: PathBuf,
    pub r2t2_bin: PathBuf,
    pub r2t2_model: PathBuf,
    pub breeze_bin: PathBuf,
    pub rounds: usize,
    pub round_budget: usize,
    pub dd_rank: usize,
    pub lm_rank: usize,
    pub tail_positions: usize,
    pub max_tts_frames: usize,
    pub seed: u64,
    #[serde(default)]
    pub harness_catalog_path: Option<PathBuf>,
    #[serde(default)]
    pub teacher_traces_path: Option<PathBuf>,
    #[serde(default)]
    pub enable_view_edit: bool,
    #[serde(default)]
    pub reset_on_stale: bool,
    #[serde(default)]
    pub finale_cost_policy: FinaleCostPolicy,
}

impl DualLoopConfig {
    pub fn default_with_paths(model_dir: PathBuf, state_dir: PathBuf) -> Self {
        let default_adapter = PathBuf::from("artifacts/looplfm3/v2_stage1/v2_stage1/final");
        let loop_adapter_dir = default_adapter.is_dir().then_some(default_adapter);
        let forma_bin = FormaSandboxConfig::default().forma_bin;
        Self {
            model_dir,
            loop_adapter_dir,
            loop_depth: 2,
            state_dir,
            forma_bin,
            r2t2_bin: PathBuf::from("target/release/r2t2"),
            r2t2_model: PathBuf::from("models/Confucius4-R2T2"),
            breeze_bin: PathBuf::from("target/release/breeze-tts"),
            rounds: 2,
            round_budget: 72,
            dd_rank: 128,
            lm_rank: 64,
            tail_positions: 4,
            max_tts_frames: 120,
            seed: 42,
            harness_catalog_path: None,
            teacher_traces_path: None,
            enable_view_edit: false,
            reset_on_stale: false,
            finale_cost_policy: FinaleCostPolicy::default(),
        }
    }
}

/// Text protection items (general knowledge, unrouted, deterministic exact match).
const TEXT_PROTECTION_QA: &[(&str, &str, &[&str])] = &[
    (
        "tq_01",
        "What is 7 + 8? Reply with just the number.",
        &["15"],
    ),
    (
        "tq_02",
        "What is the capital of France? Reply with one word.",
        &["paris"],
    ),
    ("tq_03", "中国的首都是哪个城市？只回答城市名。", &["北京"]),
    ("tq_04", "一分钟有多少秒？只回答数字。", &["60", "六十"]),
    (
        "tq_05",
        "What is 9 * 6? Reply with just the number.",
        &["54"],
    ),
    ("tq_06", "一年有多少个月？只回答数字。", &["12", "十二"]),
];

struct TextPairForReKey {
    row_id: String,
    student_messages: Vec<serde_json::Value>,
    teacher_messages: Vec<serde_json::Value>,
    media_parts: Vec<InputPart>,
    target_tokens: Vec<u32>,
}

struct TtsPairForDepth {
    row_id: String,
    student_messages: Vec<serde_json::Value>,
    teacher_messages: Vec<serde_json::Value>,
    codes: Vec<Vec<u32>>,
}

struct PlainTtsForDepth {
    messages: Vec<serde_json::Value>,
    codes: Vec<Vec<u32>>,
}

/// Top-level entry point for running `cfg.rounds` of the dual-loop engine on `LoopLFM3`.
pub fn run_dual_loop(
    cfg: &DualLoopConfig,
    precision: Precision,
    device: &Device,
    stop: &AtomicBool,
) -> Result<DualLoopLedger, String> {
    std::fs::create_dir_all(&cfg.state_dir).map_err(|e| e.to_string())?;
    let renderer = FormaSandboxRenderer::new(FormaSandboxConfig {
        forma_bin: cfg.forma_bin.clone(),
        ..Default::default()
    });

    // 1. Load frozen base M_0 (`LFM3-Omni-2B` + `loop-lfm3-v1`)
    let t_load = Instant::now();
    eprintln!(
        "[dual-loop] Loading LoopLFM3 base M_0 from {} (precision={precision:?})...",
        cfg.model_dir.display()
    );
    let mut model = OmniModel::load(&cfg.model_dir, precision, device)
        .map_err(|e| format!("load LFM3-Omni-2B: {e}"))?;
    if let Some(ref ad_dir) = cfg.loop_adapter_dir {
        model
            .text
            .install_loop_adapter_from_dir(ad_dir, None)
            .map_err(|e| format!("install loop-lfm3-v1 adapter: {e}"))?;
    }
    if let Some(mut rt) = model.text.loop_runtime() {
        rt.depth = cfg.loop_depth;
        rt.cd_omega = 0.0;
        rt.cd_ref = LoopCdRef::Prev;
        rt.anchor_only = false;
        model
            .text
            .set_loop_runtime(rt)
            .map_err(|e| format!("set loop runtime depth={}: {e}", cfg.loop_depth))?;
    }
    let active_depth = model.text.active_depth();
    let unrolled_count = model.text.unrolled_steps().len();
    eprintln!(
        "[dual-loop] Loaded LoopLFM3 in {:.1}s | loop_depth={} | unrolled_steps={} | dd_layers={} (hidden={}, inter={})",
        t_load.elapsed().as_secs_f64(),
        active_depth,
        unrolled_count,
        model.depth.layer_count(),
        model.depth.hidden_size(),
        model.depth.intermediate_size(),
    );

    // 2. Build disjoint datasets & pre-cache strictly external audio (Breeze-TTS-2) and Forma scenes
    let tts_norm_all = build_tts_norm_dataset();
    let tts_prosody_all = build_tts_prosody_dataset();
    let asr_num_all = build_asr_number_dataset();
    let asr_pause_all = build_asr_pause_dataset();
    let plain_tts_all = build_plain_tts_protection_dataset();
    let vis_script_all = build_script_authoring_dataset();
    let vis_read_all = build_visual_reading_dataset();
    let vis_prot_all = build_visual_protection_dataset();

    let holdout_ids: HashSet<String> = tts_norm_all
        .iter()
        .filter(|i| i.split == Split::Holdout)
        .map(|i| i.item_id.clone())
        .chain(
            tts_prosody_all
                .iter()
                .filter(|i| i.split == Split::Holdout)
                .map(|i| i.item_id.clone()),
        )
        .chain(
            asr_num_all
                .iter()
                .filter(|i| i.split == Split::Holdout)
                .map(|i| i.item_id.clone()),
        )
        .chain(
            asr_pause_all
                .iter()
                .filter(|i| i.split == Split::Holdout)
                .map(|i| i.item_id.clone()),
        )
        .chain(
            vis_script_all
                .iter()
                .filter(|i| i.split == Split::Holdout)
                .map(|i| i.item_id.clone()),
        )
        .chain(
            vis_read_all
                .iter()
                .filter(|i| i.split == Split::Holdout)
                .map(|i| i.item_id.clone()),
        )
        .collect();

    let ext_audio_dir = cfg.state_dir.join("external_audio");
    let scene_cache_dir = cfg.state_dir.join("rendered_scenes");
    prepare_external_assets(
        cfg,
        &renderer,
        &asr_num_all,
        &asr_pause_all,
        &vis_read_all,
        &vis_prot_all,
        &ext_audio_dir,
        &scene_cache_dir,
    )?;

    // 3. Compute runtime InputsFingerprint, build LeakGuard over Val/Holdout/Protection, and verify catalog + traces
    let (manifest_pairs, leak_guard) = build_dataset_manifest_and_leak_guard(
        &tts_norm_all,
        &tts_prosody_all,
        &asr_num_all,
        &asr_pause_all,
        &plain_tts_all,
        &vis_script_all,
        &vis_read_all,
        &vis_prot_all,
        &ext_audio_dir,
        &scene_cache_dir,
    );
    let manifest_refs: Vec<(&str, &str)> = manifest_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let solver_fp_json = json!({
        "loop_depth": active_depth,
        "dd_rank": cfg.dd_rank,
        "lm_rank": cfg.lm_rank,
        "tail_positions": cfg.tail_positions,
        "enable_view_edit": cfg.enable_view_edit,
    });
    let inputs_fp = InputsFingerprint::compute(
        &cfg.model_dir,
        cfg.loop_adapter_dir.as_deref(),
        &manifest_refs,
        &solver_fp_json,
    )?;
    let mut ledger = DualLoopLedger::load_or_create_checked(
        &cfg.state_dir,
        cfg.model_dir.display().to_string(),
        cfg.loop_adapter_dir
            .as_ref()
            .map(|p| p.display().to_string()),
        active_depth,
        ALL_FAMILIES,
        Some(&inputs_fp.digest),
        cfg.reset_on_stale,
    )?;

    let catalog = match cfg.harness_catalog_path {
        Some(ref path) => HarnessCatalog::load_json(path)?,
        None => HarnessCatalog::default_builtin(),
    };
    leak_guard
        .verify_catalog(&catalog)
        .map_err(|e| e.to_string())?;

    let external_traces: Vec<PreTokenizedTrace> = match cfg.teacher_traces_path {
        Some(ref path) => {
            let loaded = load_traces_jsonl(path)?;
            for tr in &loaded {
                leak_guard.verify_trace(tr).map_err(|e| e.to_string())?;
            }
            loaded
        }
        None => Vec::new(),
    };

    // Load persistent in-process Confucius4-R2T2 verifier once (reused across all rounds)
    let r2t2_verifier =
        R2T2Verifier::load_or_fallback(cfg.r2t2_bin.clone(), cfg.r2t2_model.clone(), device);

    // Baseline holdout evaluation on frozen M_0 (or current active M_t)
    let initial_bundle = load_active_bundle(&model, &ledger)?;
    model
        .apply_internalization(initial_bundle.as_ref())
        .map_err(|e| format!("apply active snapshot: {e}"))?;
    let mut current_holdout = evaluate_full_holdout(
        &model,
        cfg,
        &renderer,
        &r2t2_verifier,
        &tts_norm_all,
        &tts_prosody_all,
        &asr_num_all,
        &asr_pause_all,
        &plain_tts_all,
        &vis_script_all,
        &vis_read_all,
        &vis_prot_all,
        &ext_audio_dir,
        &scene_cache_dir,
        &cfg.state_dir.join("eval_baseline"),
        stop,
    )?;
    eprintln!(
        "[dual-loop] Baseline M_t holdout: tts={:.2} asr={:.2} speech_cf={:.2} vis_script={:.2} vis_read={:.2} vis_cf={:.2} | prot(tts_cer={:.3}, txt={:.2}, vis={:.2}) | prosody_f0={:?} | cost(txt_tok={:.1}, tts_f={:.1}, vis_tok={:.1})",
        current_holdout.speech_tts_pass_rate,
        current_holdout.speech_asr_pass_rate,
        current_holdout.speech_cf_pass_rate,
        current_holdout.visual_script_pass_rate,
        current_holdout.visual_read_pass_rate,
        current_holdout.visual_cf_pass_rate,
        current_holdout.protection_tts_cer,
        current_holdout.protection_text_acc,
        current_holdout.protection_vision_acc,
        current_holdout.tts_prosody_f0_hz,
        current_holdout.finale_cost.mean_text_tokens,
        current_holdout.finale_cost.mean_tts_frames,
        current_holdout.finale_cost.mean_vision_tokens,
    );

    let start_round = ledger.rounds.len() + 1;
    for round in start_round..start_round + cfg.rounds {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        let t_round = Instant::now();
        let round_dir = cfg.state_dir.join(format!("rounds/round_{round:03}"));
        std::fs::create_dir_all(&round_dir).map_err(|e| e.to_string())?;
        let budgets = ledger.allocate_round_budgets(cfg.round_budget);
        eprintln!(
            "\n==================== [dual-loop] Round {round} ====================\n  Weakness budgets: {:?}",
            budgets
        );

        // --- STAGE 1: Diagnose Student M_t vs Frozen Teacher(M_0 + Harness) ---
        let mut outcomes: Vec<PairedDiagnosticOutcome> = Vec::new();
        let mut new_controlled_replay: Vec<ControlledReplayEntry> = Vec::new();
        let active_bundle = load_active_bundle(&model, &ledger)?;

        let t_diag_sp = Instant::now();
        diagnose_speech_families(
            &mut model,
            active_bundle.as_ref(),
            cfg,
            round,
            &budgets,
            &tts_norm_all,
            &tts_prosody_all,
            &asr_num_all,
            &asr_pause_all,
            &ext_audio_dir,
            &round_dir,
            &r2t2_verifier,
            &mut outcomes,
            &mut new_controlled_replay,
            stop,
        )?;
        let diag_sp_s = t_diag_sp.elapsed().as_secs_f64();

        let t_diag_vis = Instant::now();
        diagnose_visual_families(
            &mut model,
            active_bundle.as_ref(),
            cfg,
            &catalog,
            cfg.harness_catalog_path.is_some(),
            &renderer,
            round,
            &budgets,
            &vis_script_all,
            &vis_read_all,
            &scene_cache_dir,
            &round_dir,
            &mut outcomes,
            &mut new_controlled_replay,
            stop,
        )?;
        let diag_vis_s = t_diag_vis.elapsed().as_secs_f64();
        eprintln!(
            "[round {round}] Diagnostics finished: speech={diag_sp_s:.1}s, visual={diag_vis_s:.1}s"
        );

        // --- STAGE 2: LeakGuard + Cluster Sign-Flip + Holm + LOBO -> VerifiedCorpus / QuarantinedCorpus ---
        let (verified_corpus, quarantined_corpus, lobo_verdict) = leak_guard
            .admit_round(
                &mut ledger,
                round,
                &outcomes,
                &external_traces,
                &[],
                cfg.seed + round as u64 * 1009,
            )
            .map_err(|e| e.to_string())?;
        let quarantined_exported = quarantined_corpus
            .append_jsonl(&cfg.state_dir.join("quarantined_sc_rollouts.jsonl"))?;
        let admitted_now = verified_corpus.admitted_this_round();
        let quarantined_now = quarantined_corpus.families.clone();
        let mut replay_added = 0usize;
        for cr in new_controlled_replay {
            if ledger.add_controlled_replay(cr, &holdout_ids)? {
                replay_added += 1;
            }
        }
        eprintln!(
            "[round {round}] Verified gap gate: admitted_now={} (cumulative={}, traces={}), lobo={:?} (p_gen={:.4}), quarantined={:?} (exported_sc={}), controlled_self_replay_added={}",
            admitted_now,
            verified_corpus.cumulative_gaps().len(),
            verified_corpus.pretokenized_traces().len(),
            lobo_verdict.label,
            lobo_verdict.p_gen,
            quarantined_now,
            quarantined_exported,
            replay_added
        );

        // --- STAGE 3: Full 3-Channel Refit from Frozen M_0 (NEVER stack on M_t!) ---
        model
            .apply_internalization(None)
            .map_err(|e| format!("reset to frozen M_0 before Channel A: {e}"))?;

        let (depth_channel, candidate_depth_patch) = fit_depth_channel_from_m0(
            &mut model,
            cfg,
            &verified_corpus,
            &tts_prosody_all,
            &tts_norm_all,
            &plain_tts_all,
            &round_dir,
            stop,
        )?;

        model
            .apply_internalization(None)
            .map_err(|e| format!("reset to frozen M_0 before Channel B: {e}"))?;

        let (rekey_channel, candidate_rekey_host) = fit_rekey_channel_from_m0(
            &mut model,
            cfg,
            &verified_corpus,
            &r2t2_verifier,
            &asr_num_all,
            &asr_pause_all,
            &vis_script_all,
            &vis_read_all,
            &vis_prot_all,
            &ext_audio_dir,
            &scene_cache_dir,
            &round_dir,
            stop,
        )?;

        model
            .apply_internalization(None)
            .map_err(|e| format!("reset to frozen M_0 before Channel C: {e}"))?;

        let (view_channel, candidate_view_spec) = fit_view_channel_from_m0(
            &mut model,
            cfg,
            &catalog,
            &verified_corpus,
            &renderer,
            &vis_read_all,
            &vis_prot_all,
            &scene_cache_dir,
            &round_dir,
            stop,
        )?;

        // --- STAGE 4: Bare Candidate Evaluation on Strictly Isolated Holdouts + Counterfactuals ---
        let candidate_bundle = InternalizationBundle {
            depth: candidate_depth_patch
                .filter(|_| depth_channel.gamma > 0.0 && depth_channel.kept_steps_or_layers > 0),
            rekey: candidate_rekey_host
                .filter(|_| rekey_channel.gamma > 0.0 && rekey_channel.kept_steps_or_layers > 0)
                .map(|rk| (rk, rekey_channel.gamma)),
            view: candidate_view_spec
                .filter(|_| view_channel.gamma > 0.0 && view_channel.kept_steps_or_layers > 0),
        };
        model
            .apply_internalization(Some(&candidate_bundle))
            .map_err(|e| format!("apply 3-channel candidate bundle: {e}"))?;

        let t_eval = Instant::now();
        let candidate_holdout = if !candidate_bundle.is_empty() {
            evaluate_full_holdout(
                &model,
                cfg,
                &renderer,
                &r2t2_verifier,
                &tts_norm_all,
                &tts_prosody_all,
                &asr_num_all,
                &asr_pause_all,
                &plain_tts_all,
                &vis_script_all,
                &vis_read_all,
                &vis_prot_all,
                &ext_audio_dir,
                &scene_cache_dir,
                &round_dir.join("eval_candidate"),
                stop,
            )?
        } else {
            current_holdout.clone()
        };
        eprintln!(
            "[round {round}] Candidate holdout eval: {:.1}s",
            t_eval.elapsed().as_secs_f64()
        );

        let (promoted, reason) = DualLoopLedger::decide_promotion_with_policy(
            &current_holdout,
            &candidate_holdout,
            &depth_channel,
            &rekey_channel,
            &view_channel,
            &cfg.finale_cost_policy,
        );

        let snap = RoundSnapshot {
            round,
            timestamp_unix: now_unix_secs(),
            promoted,
            promotion_reason: reason.clone(),
            admitted_verified_gaps: admitted_now,
            cumulative_replay_size: ledger.verified_replay.len(),
            quarantined_families: quarantined_now,
            controlled_replay_added: replay_added,
            depth_channel,
            rekey_channel,
            view_channel,
            lobo_verdict: Some(lobo_verdict),
            baseline_holdout: current_holdout.clone(),
            candidate_holdout: candidate_holdout.clone(),
        };
        std::fs::write(
            round_dir.join("round_report.json"),
            serde_json::to_vec_pretty(&snap).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        ledger.rounds.push(snap);
        if promoted {
            ledger.active_round = Some(round);
            current_holdout = candidate_holdout;
        }
        ledger.save(&cfg.state_dir)?;

        eprintln!(
            "[round {round}] DONE in {:.1}s | promoted={} ({}) | active_round={:?}",
            t_round.elapsed().as_secs_f64(),
            promoted,
            reason,
            ledger.active_round
        );
    }

    let final_bundle = load_active_bundle(&model, &ledger)?;
    model
        .apply_internalization(final_bundle.as_ref())
        .map_err(|e| format!("restore final active snapshot: {e}"))?;

    Ok(ledger)
}

/// Export the active promoted snapshot (or specified round) to standalone deployment artifacts:
/// - Materializes a standard standalone `LFM3-Omni-2B` checkpoint directory when Channel A
///   (`DepthInplacePatch`) or Channel C (`ViewEditSpec`) is active, enforcing mandatory post-write
///   disk re-read `verify_safetensors_byte_check` and writing `basersi_edit.json`.
/// - Copies `rekey_config.json` + `rekey.safetensors` into `rekey_lfm3_v1/` when Channel B is active.
pub fn export_promoted_artifacts(
    state_dir: &Path,
    round_override: Option<usize>,
    out_dir: &Path,
) -> Result<serde_json::Value, String> {
    let ledger_path = state_dir.join("ledger.json");
    let ledger: DualLoopLedger = serde_json::from_slice(
        &std::fs::read(&ledger_path).map_err(|e| format!("read ledger: {e}"))?,
    )
    .map_err(|e| format!("parse ledger: {e}"))?;
    let target_round = round_override
        .or(ledger.active_round)
        .ok_or_else(|| "no active promoted round to export".to_string())?;
    let snap = ledger
        .rounds
        .iter()
        .find(|r| r.round == target_round)
        .ok_or_else(|| format!("round {target_round} not found"))?;
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let depth_patch = match snap.depth_channel.artifact_dir {
        Some(ref dp_dir) if snap.depth_channel.gamma > 0.0 => Some(
            DepthInplacePatch::load(Path::new(dp_dir))
                .map_err(|e| format!("load depth patch: {e}"))?,
        ),
        _ => None,
    };
    let view_spec = match snap.view_channel.artifact_dir {
        Some(ref v_dir) if snap.view_channel.gamma > 0.0 => {
            let p = Path::new(v_dir).join("view_edit_config.json");
            let bytes =
                std::fs::read(&p).map_err(|e| format!("read view_edit_config.json: {e}"))?;
            let spec: ViewEditSpec = serde_json::from_slice(&bytes)
                .map_err(|e| format!("parse view_edit_config.json: {e}"))?;
            Some(spec)
        }
        _ => None,
    };

    let bundle = InternalizationBundle {
        depth: depth_patch,
        rekey: None,
        view: view_spec.clone(),
    };
    let receipt =
        export_internalized_checkpoint(Path::new(&ledger.base_model_path), &bundle, out_dir, false)
            .map_err(|e| format!("export internalized checkpoint: {e}"))?;

    let mut exported_rekey = None;
    if let Some(ref rk_dir) = snap.rekey_channel.artifact_dir
        && snap.rekey_channel.gamma > 0.0
    {
        let dst = out_dir.join("rekey_lfm3_v1");
        std::fs::create_dir_all(&dst).map_err(|e| e.to_string())?;
        for fname in ["rekey_config.json", "rekey.safetensors"] {
            let src_f = Path::new(rk_dir).join(fname);
            if src_f.is_file() {
                std::fs::copy(&src_f, dst.join(fname)).map_err(|e| e.to_string())?;
            }
        }
        exported_rekey = Some(dst.display().to_string());
    }

    Ok(json!({
        "round": target_round,
        "promoted": snap.promoted,
        "standalone_checkpoint": receipt.checkpoint_dir.as_ref().map(|p| p.display().to_string()),
        "rekey_dir": exported_rekey,
        "view_edit": view_spec,
        "marker_path": receipt.marker_path.as_ref().map(|p| p.display().to_string()),
        "marker_sha256": receipt.marker_sha256,
        "byte_check": receipt.byte_check,
    }))
}

// ---------------------------------------------------------------------------
// CLI subcommand orchestrators: `dual-capture` and `dual-propose`
// ---------------------------------------------------------------------------

#[cfg(feature = "native")]
#[derive(Clone, Debug)]
pub struct DualCaptureConfig {
    pub model_dir: PathBuf,
    pub loop_adapter_dir: Option<PathBuf>,
    pub loop_depth: usize,
    pub state_dir: PathBuf,
    pub forma_bin: PathBuf,
    pub agent_program: PathBuf,
    pub agent_args: Vec<String>,
    pub rollouts_per_task: usize,
    pub limit_tasks: usize,
    pub pool_size: usize,
    pub timeout_secs: u64,
    pub output_path: PathBuf,
    pub seed: u64,
}

#[cfg(feature = "native")]
pub fn run_dual_capture(
    cfg: &DualCaptureConfig,
    precision: Precision,
    device: &Device,
    stop: &AtomicBool,
) -> Result<serde_json::Value, String> {
    std::fs::create_dir_all(&cfg.state_dir).map_err(|e| e.to_string())?;
    let renderer = FormaSandboxRenderer::new(FormaSandboxConfig {
        forma_bin: cfg.forma_bin.clone(),
        ..Default::default()
    });
    let mut model = OmniModel::load(&cfg.model_dir, precision, device)
        .map_err(|e| format!("load LFM3-Omni-2B: {e}"))?;
    if let Some(ref ad_dir) = cfg.loop_adapter_dir {
        model
            .text
            .install_loop_adapter_from_dir(ad_dir, None)
            .map_err(|e| format!("install loop-lfm3-v1 adapter: {e}"))?;
    }
    if let Some(mut rt) = model.text.loop_runtime() {
        rt.depth = cfg.loop_depth;
        model
            .text
            .set_loop_runtime(rt)
            .map_err(|e| format!("set loop runtime: {e}"))?;
    }

    let tts_norm_all = build_tts_norm_dataset();
    let tts_prosody_all = build_tts_prosody_dataset();
    let asr_num_all = build_asr_number_dataset();
    let asr_pause_all = build_asr_pause_dataset();
    let plain_tts_all = build_plain_tts_protection_dataset();
    let vis_script_all = build_script_authoring_dataset();
    let vis_read_all = build_visual_reading_dataset();
    let vis_prot_all = build_visual_protection_dataset();
    let (_, leak_guard) = build_dataset_manifest_and_leak_guard(
        &tts_norm_all,
        &tts_prosody_all,
        &asr_num_all,
        &asr_pause_all,
        &plain_tts_all,
        &vis_script_all,
        &vis_read_all,
        &vis_prot_all,
        &cfg.state_dir.join("external_audio"),
        &cfg.state_dir.join("rendered_scenes"),
    );

    let catalog = HarnessCatalog::default_builtin();
    let checklist_prefix = catalog
        .resolve_for_family("visual_script_authoring")
        .map(|e| e.context_prefix.clone())
        .unwrap_or_default();
    let teacher_prefix_ids = model
        .tokenizer
        .encode(&checklist_prefix)
        .map_err(|e| format!("encode teacher prefix: {e}"))?;

    let fit_items: Vec<ScriptAuthoringItem> = vis_script_all
        .into_iter()
        .filter(|i| i.split == Split::Fit)
        .take(cfg.limit_tasks.max(1))
        .collect();
    let item_lookup: BTreeMap<String, ScriptAuthoringItem> = fit_items
        .iter()
        .map(|i| (i.item_id.clone(), i.clone()))
        .collect();

    let mut tasks = Vec::new();
    let g_count = cfg.rollouts_per_task.max(1);
    for item in &fit_items {
        for r_idx in 0..g_count {
            tasks.push(RolloutTaskSpec {
                rollout_id: format!("{}_g{}", item.item_id, r_idx),
                task_id: item.item_id.clone(),
                cluster_id: item.item_id.clone(),
                family_id: "visual_script_authoring".into(),
                modality: LoopModality::VisualScript,
                harness_id: "forma_script_repair_checklist".into(),
                mode: GatewayMode::Train,
                input: json!({
                    "item_id": item.item_id,
                    "prompt_text": item.prompt_text,
                }),
                teacher_prefix_token_ids: teacher_prefix_ids.clone(),
            });
        }
    }

    let eval_dir = cfg.state_dir.join("capture_eval");
    std::fs::create_dir_all(&eval_dir).map_err(|e| e.to_string())?;
    let reconciler = LocalReconciler {
        program: cfg.agent_program.clone(),
        args: cfg.agent_args.clone(),
        env_map: BTreeMap::from([
            ("TASK_ID".into(), "input.item_id".into()),
            ("TASK_PROMPT".into(), "input.prompt_text".into()),
        ]),
        pool_size: cfg.pool_size.max(1),
        max_spawns_per_minute: 120,
        grace: Duration::from_secs(2),
        timeout: Duration::from_secs(cfg.timeout_secs.max(1)),
        evaluator: std::sync::Arc::new(move |task, triplets| {
            let Some(last) = triplets.last() else {
                return (0.0, false, false);
            };
            let Some(item) = item_lookup.get(&task.task_id) else {
                return (0.0, false, false);
            };
            let png = eval_dir.join(format!("{}.png", task.rollout_id));
            let (ok, score, _, _) =
                verify_authored_script(item, &last.assistant_text, &renderer, &png);
            (score, ok, ok)
        }),
    };

    let mut gw_cfg = GatewayConfig::default();
    gw_cfg.train_sampling.seed = cfg.seed;
    let mut gateway = RolloutGateway::new(gw_cfg);
    let mut adapter = OmniLoopModelAdapter::new(&mut model, "looplfm3-2b");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("build tokio runtime: {e}"))?;
    let batch =
        rt.block_on(gateway.serve_group(1, &mut adapter, &reconciler, &tasks, true, stop))?;

    let mut clean_traces = Vec::new();
    for tr in &batch.projected_traces {
        leak_guard.verify_trace(tr).map_err(|e| e.to_string())?;
        clean_traces.push(tr.clone());
    }
    save_traces_jsonl(&cfg.output_path, &clean_traces)?;
    let q_corpus = QuarantinedCorpus {
        families: Vec::new(),
        records: batch.quarantined.clone(),
    };
    let q_written = q_corpus.append_jsonl(&cfg.state_dir.join("quarantined_sc_rollouts.jsonl"))?;

    Ok(json!({
        "rollouts_total": batch.rollouts.len(),
        "projected_traces": clean_traces.len(),
        "quarantined_exported": q_written,
        "prefix_merges_clean": batch.prefix_merges_clean,
        "mismatches": batch.mismatches,
        "output_path": cfg.output_path.display().to_string(),
    }))
}

#[cfg(feature = "native")]
#[derive(Clone, Debug)]
pub struct DualProposeConfig {
    pub dual_cfg: DualLoopConfig,
    pub agent_cmd: Option<PathBuf>,
    pub agent_args: Vec<String>,
    pub max_iters: usize,
    pub patience: usize,
    pub budget_calls: usize,
    pub budget_tokens: usize,
}

#[cfg(feature = "native")]
struct RefCellModelPort<'a, 'm> {
    cell: &'a RefCell<&'m mut OmniModel>,
}

#[cfg(feature = "native")]
impl LoopModelPort for RefCellModelPort<'_, '_> {
    fn model_name(&self) -> &str {
        "looplfm3-2b"
    }

    fn infer_chat(
        &mut self,
        req: &GatewayChatRequest,
        stop: &AtomicBool,
    ) -> Result<GatewayChatOutput, String> {
        let mut guard = self.cell.borrow_mut();
        let mut adapter = OmniLoopModelAdapter::new(&mut guard, "looplfm3-2b");
        adapter.infer_chat(req, stop)
    }
}

#[cfg(feature = "native")]
struct DualLoopValEvaluator<'a, 'm> {
    cell: &'a RefCell<&'m mut OmniModel>,
    renderer: &'a FormaSandboxRenderer,
    vis_script_val: Vec<&'a ScriptAuthoringItem>,
    vis_read_val: Vec<&'a VisualReadingItem>,
    vis_prot: &'a [VisualProtectionItem],
    scene_cache_dir: &'a Path,
    eval_dir: PathBuf,
}

#[cfg(feature = "native")]
impl CandidateEvaluator for DualLoopValEvaluator<'_, '_> {
    fn evaluate_candidate(
        &mut self,
        current_catalog: &HarnessCatalog,
        candidate: &DeclarativeHarnessEntry,
        stop: &AtomicBool,
    ) -> Result<ProposerValBatch, String> {
        std::fs::create_dir_all(&self.eval_dir).map_err(|e| e.to_string())?;
        let mut model = self.cell.borrow_mut();

        let eval_under =
            |m: &mut OmniModel,
             entry: Option<&DeclarativeHarnessEntry>,
             tag: &str|
             -> Result<(Vec<(String, String, f64)>, FinaleCostMetrics, f64), String> {
                let bundle =
                    entry
                        .and_then(|e| e.view_override.clone())
                        .map(|v| InternalizationBundle {
                            depth: None,
                            rekey: None,
                            view: Some(v),
                        });
                m.apply_internalization(bundle.as_ref())
                    .map_err(|e| format!("apply proposer view override: {e}"))?;

                let mut scores = Vec::new();
                let mut txt_toks = 0usize;
                let mut txt_calls = 0usize;
                let mut vis_toks = 0usize;
                let mut vis_imgs = 0usize;
                let t0 = Instant::now();

                if entry.is_none_or(|e| e.matches_family("visual_spatial_reading")) {
                    for item in &self.vis_read_val {
                        let png = self
                            .scene_cache_dir
                            .join(format!("{}_base.png", item.item_id));
                        let ren = self.renderer.render_and_extract(
                            &item.base_script,
                            item.base_view,
                            &png,
                        )?;
                        let Some(exp) = expected_visual_answer(&ren.truth, item.question_kind)
                        else {
                            continue;
                        };
                        if let Ok(PreparedMedia::Image(t)) = m.prepare_image(&ren.png_bytes) {
                            vis_toks += t.dims()[0];
                            vis_imgs += 1;
                        }
                        let truth = ren.truth.to_privileged_context();
                        let (sys, u_txt) = if let Some(e) = entry {
                            let tp = e.build_teacher_prompt(&HarnessInput {
                                family_id: "visual_spatial_reading",
                                student_system: Some("Answer concisely."),
                                student_user_text: &item.question_text,
                                audio_path: None,
                                image_path: Some(&png),
                                deterministic_hint: Some(&truth),
                            })?;
                            (tp.system_prompt, tp.user_text)
                        } else {
                            (Some("Answer concisely.".into()), item.question_text.clone())
                        };
                        let (reply, toks) = generate_text_reply(
                            m,
                            sys.as_deref(),
                            &[InputPart::Image(ren.png_bytes), InputPart::Text(u_txt)],
                            16,
                            stop,
                        )?;
                        txt_toks += toks.len();
                        txt_calls += 1;
                        let ok = parse_visual_answer(&reply, item.question_kind).as_deref()
                            == Some(exp.as_str());
                        scores.push((
                            "visual_spatial_reading".to_string(),
                            item.item_id.clone(),
                            if ok { 1.0 } else { 0.0 },
                        ));
                    }
                }

                if entry.is_none_or(|e| e.matches_family("visual_script_authoring")) {
                    for item in &self.vis_script_val {
                        let (sys, u_txt) = if let Some(e) = entry {
                            let tp = e.build_teacher_prompt(&HarnessInput {
                                family_id: "visual_script_authoring",
                                student_system: Some("Respond with valid Forma-Pipe code only."),
                                student_user_text: &item.prompt_text,
                                audio_path: None,
                                image_path: None,
                                deterministic_hint: None,
                            })?;
                            (tp.system_prompt, tp.user_text)
                        } else {
                            (
                                Some("Respond with valid Forma-Pipe code only.".into()),
                                item.prompt_text.clone(),
                            )
                        };
                        let (reply, toks) = generate_text_reply(
                            m,
                            sys.as_deref(),
                            &[InputPart::Text(u_txt)],
                            160,
                            stop,
                        )?;
                        txt_toks += toks.len();
                        txt_calls += 1;
                        let out_png = self.eval_dir.join(format!("{tag}_{}.png", item.item_id));
                        let (_, sc, _, _) =
                            verify_authored_script(item, &reply, self.renderer, &out_png);
                        scores.push(("visual_script_authoring".into(), item.item_id.clone(), sc));
                    }
                }

                let mut prot_ok = 0usize;
                for p_item in self.vis_prot {
                    let png = self.scene_cache_dir.join(format!("{}.png", p_item.item_id));
                    let bytes = std::fs::read(&png).map_err(|e| e.to_string())?;
                    let (reply, _) = generate_text_reply(
                        m,
                        Some("Answer with one word."),
                        &[
                            InputPart::Image(bytes),
                            InputPart::Text(p_item.question_text.clone()),
                        ],
                        12,
                        stop,
                    )?;
                    if parse_visual_answer(&reply, VisualQuestionKind::LeftmostColor).as_deref()
                        == Some(p_item.expected_answer.as_str())
                    {
                        prot_ok += 1;
                    }
                }
                let prot_acc = if self.vis_prot.is_empty() {
                    1.0
                } else {
                    prot_ok as f64 / self.vis_prot.len() as f64
                };
                m.apply_internalization(None)
                    .map_err(|e| format!("restore M_0 after proposer val: {e}"))?;

                let cost = FinaleCostMetrics {
                    mean_text_tokens: if txt_calls == 0 {
                        0.0
                    } else {
                        txt_toks as f64 / txt_calls as f64
                    },
                    mean_tts_frames: 0.0,
                    mean_vision_tokens: if vis_imgs == 0 {
                        0.0
                    } else {
                        vis_toks as f64 / vis_imgs as f64
                    },
                    mean_wall_ms: t0.elapsed().as_secs_f64() * 1000.0 / txt_calls.max(1) as f64,
                };
                Ok((scores, cost, prot_acc))
            };

        let prev_entry = candidate
            .target_families
            .first()
            .and_then(|fid| current_catalog.resolve_for_family(fid));
        let (base_scores, base_cost, base_prot) = eval_under(&mut model, prev_entry, "base")?;
        let (cand_scores, cand_cost, cand_prot) = eval_under(&mut model, Some(candidate), "cand")?;

        let mut paired = Vec::new();
        for ((fam, cid, b_sc), (_, _, c_sc)) in base_scores.into_iter().zip(cand_scores) {
            paired.push(ValPairScore {
                family_id: fam,
                cluster_id: cid,
                baseline_score: b_sc,
                candidate_score: c_sc,
            });
        }
        Ok(ProposerValBatch {
            scores: paired,
            baseline_cost: base_cost,
            candidate_cost: cand_cost,
            protection_ok: cand_prot + 0.02 >= base_prot,
        })
    }
}

#[cfg(feature = "native")]
pub fn run_dual_propose(
    cfg: &DualProposeConfig,
    precision: Precision,
    device: &Device,
    stop: &AtomicBool,
) -> Result<ProposerReport, String> {
    let dcfg = &cfg.dual_cfg;
    std::fs::create_dir_all(&dcfg.state_dir).map_err(|e| e.to_string())?;
    let renderer = FormaSandboxRenderer::new(FormaSandboxConfig {
        forma_bin: dcfg.forma_bin.clone(),
        ..Default::default()
    });
    let mut model = OmniModel::load(&dcfg.model_dir, precision, device)
        .map_err(|e| format!("load LFM3-Omni-2B: {e}"))?;
    if let Some(ref ad_dir) = dcfg.loop_adapter_dir {
        model
            .text
            .install_loop_adapter_from_dir(ad_dir, None)
            .map_err(|e| format!("install loop-lfm3-v1 adapter: {e}"))?;
    }
    if let Some(mut rt) = model.text.loop_runtime() {
        rt.depth = dcfg.loop_depth;
        model
            .text
            .set_loop_runtime(rt)
            .map_err(|e| format!("set loop runtime: {e}"))?;
    }

    let tts_norm_all = build_tts_norm_dataset();
    let tts_prosody_all = build_tts_prosody_dataset();
    let asr_num_all = build_asr_number_dataset();
    let asr_pause_all = build_asr_pause_dataset();
    let plain_tts_all = build_plain_tts_protection_dataset();
    let vis_script_all = build_script_authoring_dataset();
    let vis_read_all = build_visual_reading_dataset();
    let vis_prot_all = build_visual_protection_dataset();
    let ext_audio_dir = dcfg.state_dir.join("external_audio");
    let scene_cache_dir = dcfg.state_dir.join("rendered_scenes");
    prepare_external_assets(
        dcfg,
        &renderer,
        &asr_num_all,
        &asr_pause_all,
        &vis_read_all,
        &vis_prot_all,
        &ext_audio_dir,
        &scene_cache_dir,
    )?;
    let (_, leak_guard) = build_dataset_manifest_and_leak_guard(
        &tts_norm_all,
        &tts_prosody_all,
        &asr_num_all,
        &asr_pause_all,
        &plain_tts_all,
        &vis_script_all,
        &vis_read_all,
        &vis_prot_all,
        &ext_audio_dir,
        &scene_cache_dir,
    );

    let initial_catalog = match dcfg.harness_catalog_path {
        Some(ref p) => HarnessCatalog::load_json(p)?,
        None => HarnessCatalog::default_builtin(),
    };
    leak_guard
        .verify_catalog(&initial_catalog)
        .map_err(|e| e.to_string())?;

    // Collect Fit-only diagnostic failures on visual families for proposer dossier construction.
    let mut fit_outcomes = Vec::new();
    let mut unused_cr = Vec::new();
    let fit_budgets = BTreeMap::from([
        ("visual_script_authoring".to_string(), 6usize),
        ("visual_spatial_reading".to_string(), 6usize),
    ]);
    let prop_diag_dir = dcfg.state_dir.join("proposer_fit_diag");
    std::fs::create_dir_all(&prop_diag_dir).map_err(|e| e.to_string())?;
    diagnose_visual_families(
        &mut model,
        None,
        dcfg,
        &initial_catalog,
        dcfg.harness_catalog_path.is_some(),
        &renderer,
        1,
        &fit_budgets,
        &vis_script_all,
        &vis_read_all,
        &scene_cache_dir,
        &prop_diag_dir,
        &mut fit_outcomes,
        &mut unused_cr,
        stop,
    )?;

    let model_cell = RefCell::new(&mut model);
    let mut eval = DualLoopValEvaluator {
        cell: &model_cell,
        renderer: &renderer,
        vis_script_val: vis_script_all
            .iter()
            .filter(|i| i.split == Split::Val)
            .collect(),
        vis_read_val: vis_read_all
            .iter()
            .filter(|i| i.split == Split::Val)
            .collect(),
        vis_prot: &vis_prot_all,
        scene_cache_dir: &scene_cache_dir,
        eval_dir: dcfg.state_dir.join("proposer_val_eval"),
    };
    let loop_cfg = ProposerLoopConfig {
        state_dir: dcfg.state_dir.clone(),
        round: 1,
        max_iters: cfg.max_iters,
        patience: cfg.patience,
        budget_calls: cfg.budget_calls,
        budget_tokens: cfg.budget_tokens,
        alpha: 0.05,
        sign_flip_iters: 10_000,
        cost_policy: dcfg.finale_cost_policy.clone(),
        seed: dcfg.seed,
    };

    let mut port = RefCellModelPort { cell: &model_cell };
    let mut driver_box: Box<dyn ProposerDriver + '_> = if let Some(ref prog) = cfg.agent_cmd {
        Box::new(SandboxedAgentProposer {
            program: prog.clone(),
            args: cfg.agent_args.clone(),
            grace: Duration::from_secs(2),
            timeout: Duration::from_secs(120),
            estimated_tokens_per_call: 256,
        })
    } else {
        Box::new(LoopModelProposer {
            model: &mut port,
            allow_view_edit: dcfg.enable_view_edit,
            seed: dcfg.seed,
        })
    };

    let (_, report) = run_proposer_loop(
        &loop_cfg,
        &initial_catalog,
        &fit_outcomes,
        &leak_guard,
        driver_box.as_mut(),
        &mut eval,
        stop,
    )?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Internal helpers: 3-channel bundle loader, LeakGuard builder, fitting, eval
// ---------------------------------------------------------------------------

fn sha256_str(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    format!("{:x}", h.finalize())
}

fn sha256_file_opt(p: &Path) -> Option<String> {
    let bytes = std::fs::read(p).ok()?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Some(format!("{:x}", h.finalize()))
}

#[allow(clippy::too_many_arguments)]
fn build_dataset_manifest_and_leak_guard(
    tts_norm_all: &[TtsNormItem],
    tts_prosody_all: &[TtsProsodyItem],
    asr_num_all: &[AsrNumberItem],
    asr_pause_all: &[AsrPauseItem],
    plain_tts_all: &[PlainTtsProtectionItem],
    vis_script_all: &[ScriptAuthoringItem],
    vis_read_all: &[VisualReadingItem],
    vis_prot_all: &[VisualProtectionItem],
    ext_audio_dir: &Path,
    scene_cache_dir: &Path,
) -> (Vec<(String, String)>, LeakGuard) {
    let mut manifest = Vec::new();
    let mut protected = Vec::new();
    let mut allowed_fit = Vec::new();

    for i in tts_norm_all {
        manifest.push((
            format!("tts_norm:{}:{:?}", i.item_id, i.split),
            sha256_str(&format!("{}||{}", i.raw_text, i.spoken_reference)),
        ));
        if i.split == Split::Fit {
            allowed_fit.push(i.raw_text.clone());
            allowed_fit.push(i.spoken_reference.clone());
        } else {
            protected.push(ProtectedItem {
                item_id: i.item_id.clone(),
                split_label: format!("{:?}", i.split),
                sensitive_texts: vec![i.raw_text.clone(), i.spoken_reference.clone()],
                media_sha256s: vec![],
            });
        }
    }
    for i in tts_prosody_all {
        manifest.push((
            format!("tts_prosody:{}:{:?}", i.item_id, i.split),
            sha256_str(&i.text),
        ));
        if i.split == Split::Fit {
            allowed_fit.push(i.text.clone());
        } else {
            protected.push(ProtectedItem {
                item_id: i.item_id.clone(),
                split_label: format!("{:?}", i.split),
                sensitive_texts: vec![i.text.clone()],
                media_sha256s: vec![],
            });
        }
    }
    for i in asr_num_all {
        manifest.push((
            format!("asr_num:{}:{:?}", i.item_id, i.split),
            sha256_str(&format!("{}:{}", i.number, i.swap_number)),
        ));
        if i.split == Split::Fit {
            allowed_fit.push(i.spoken_zh.clone());
        } else {
            let mut shas = Vec::new();
            for p in [
                ext_audio_dir.join(format!("{}_num_{}.wav", i.item_id, i.number)),
                ext_audio_dir.join(format!("{}_swap_{}.wav", i.item_id, i.swap_number)),
            ] {
                if let Some(s) = sha256_file_opt(&p) {
                    shas.push(s);
                }
            }
            protected.push(ProtectedItem {
                item_id: i.item_id.clone(),
                split_label: format!("{:?}", i.split),
                sensitive_texts: vec![i.spoken_zh.clone(), i.swap_spoken_zh.clone()],
                media_sha256s: shas,
            });
        }
    }
    for i in asr_pause_all {
        manifest.push((
            format!("asr_pause:{}:{:?}", i.item_id, i.split),
            sha256_str(&format!("{}||{}", i.part_a, i.part_b)),
        ));
        let joined = format!("{}{}", i.part_a, i.part_b);
        if i.split == Split::Fit {
            allowed_fit.push(joined);
        } else {
            let mut shas = Vec::new();
            for suffix in ["paused", "nopause"] {
                let p = ext_audio_dir.join(format!("{}_{}.wav", i.item_id, suffix));
                if let Some(s) = sha256_file_opt(&p) {
                    shas.push(s);
                }
            }
            for id_variant in [
                i.item_id.clone(),
                format!("{}_paused", i.item_id),
                format!("{}_nopause", i.item_id),
            ] {
                protected.push(ProtectedItem {
                    item_id: id_variant,
                    split_label: format!("{:?}", i.split),
                    sensitive_texts: vec![joined.clone()],
                    media_sha256s: shas.clone(),
                });
            }
        }
    }
    for i in vis_script_all {
        manifest.push((
            format!("vis_script:{}:{:?}", i.item_id, i.split),
            sha256_str(&format!("{}||{}", i.prompt_text, i.reference_script)),
        ));
        if i.split == Split::Fit {
            allowed_fit.push(i.prompt_text.clone());
            allowed_fit.push(i.reference_script.clone());
        } else {
            protected.push(ProtectedItem {
                item_id: i.item_id.clone(),
                split_label: format!("{:?}", i.split),
                sensitive_texts: vec![i.prompt_text.clone(), i.reference_script.clone()],
                media_sha256s: vec![],
            });
        }
    }
    for i in vis_read_all {
        manifest.push((
            format!("vis_read:{}:{:?}", i.item_id, i.split),
            sha256_str(&format!("{}||{}", i.base_script, i.question_text)),
        ));
        if i.split == Split::Fit {
            allowed_fit.push(i.question_text.clone());
            allowed_fit.push(i.base_script.clone());
        } else {
            let mut shas = Vec::new();
            for suffix in ["base", "rot180", "attr"] {
                let p = scene_cache_dir.join(format!("{}_{}.png", i.item_id, suffix));
                if let Some(s) = sha256_file_opt(&p) {
                    shas.push(s);
                }
            }
            protected.push(ProtectedItem {
                item_id: i.item_id.clone(),
                split_label: format!("{:?}", i.split),
                sensitive_texts: vec![i.base_script.clone(), i.attr_cf_script.clone()],
                media_sha256s: shas,
            });
        }
    }
    for i in plain_tts_all {
        manifest.push((format!("prot_tts:{}", i.item_id), sha256_str(&i.text)));
        protected.push(ProtectedItem {
            item_id: i.item_id.clone(),
            split_label: "Protection".into(),
            sensitive_texts: vec![i.text.clone()],
            media_sha256s: vec![],
        });
    }
    for i in vis_prot_all {
        manifest.push((format!("prot_vis:{}", i.item_id), sha256_str(&i.script)));
        let mut shas = Vec::new();
        if let Some(s) = sha256_file_opt(&scene_cache_dir.join(format!("{}.png", i.item_id))) {
            shas.push(s);
        }
        protected.push(ProtectedItem {
            item_id: i.item_id.clone(),
            split_label: "Protection".into(),
            sensitive_texts: vec![i.script.clone()],
            media_sha256s: shas,
        });
    }
    for &(id, q, _) in TEXT_PROTECTION_QA {
        manifest.push((format!("prot_txt:{id}"), sha256_str(q)));
        protected.push(ProtectedItem {
            item_id: id.into(),
            split_label: "Protection".into(),
            sensitive_texts: vec![q.into()],
            media_sha256s: vec![],
        });
    }

    let guard = LeakGuard::new(&protected, &allowed_fit);
    (manifest, guard)
}

fn load_round_bundle(
    model: &OmniModel,
    snap: &RoundSnapshot,
) -> Result<InternalizationBundle, String> {
    let depth = match snap.depth_channel.artifact_dir {
        Some(ref dp_dir) if snap.depth_channel.gamma > 0.0 && Path::new(dp_dir).is_dir() => Some(
            DepthInplacePatch::load(Path::new(dp_dir))
                .map_err(|e| format!("load active depth patch: {e}"))?,
        ),
        _ => None,
    };
    let rekey = match snap.rekey_channel.artifact_dir {
        Some(ref rk_dir) if snap.rekey_channel.gamma > 0.0 && Path::new(rk_dir).is_dir() => {
            let bank = ReKeyBankHost::load(
                Path::new(rk_dir),
                model.text.text_config(),
                model.text.loop_adapter_config(),
                model.text.active_depth(),
            )
            .map_err(|e| format!("load active rekey bank: {e}"))?;
            Some((bank, snap.rekey_channel.gamma))
        }
        _ => None,
    };
    let view = match snap.view_channel.artifact_dir {
        Some(ref v_dir) if snap.view_channel.gamma > 0.0 && Path::new(v_dir).is_dir() => {
            let p = Path::new(v_dir).join("view_edit_config.json");
            let bytes =
                std::fs::read(&p).map_err(|e| format!("read active view_edit_config.json: {e}"))?;
            let spec: ViewEditSpec = serde_json::from_slice(&bytes)
                .map_err(|e| format!("parse active view_edit_config.json: {e}"))?;
            Some(spec)
        }
        _ => None,
    };
    Ok(InternalizationBundle { depth, rekey, view })
}

fn load_active_bundle(
    model: &OmniModel,
    ledger: &DualLoopLedger,
) -> Result<Option<InternalizationBundle>, String> {
    let Some(snap) = ledger.active_snapshot() else {
        return Ok(None);
    };
    let bundle = load_round_bundle(model, snap)?;
    Ok((!bundle.is_empty()).then_some(bundle))
}

fn prepare_external_assets(
    cfg: &DualLoopConfig,
    renderer: &FormaSandboxRenderer,
    asr_num: &[AsrNumberItem],
    asr_pause: &[AsrPauseItem],
    vis_read: &[VisualReadingItem],
    vis_prot: &[VisualProtectionItem],
    ext_audio_dir: &Path,
    scene_cache_dir: &Path,
) -> Result<(), String> {
    std::fs::create_dir_all(ext_audio_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(scene_cache_dir).map_err(|e| e.to_string())?;

    // 1. Pre-render deterministic Forma 3D scenes (base + 180° rotation + single-attribute CF)
    for item in vis_read {
        let base_png = scene_cache_dir.join(format!("{}_base.png", item.item_id));
        if !base_png.is_file() {
            renderer.render_and_extract(&item.base_script, item.base_view, &base_png)?;
        }
        let rot_png = scene_cache_dir.join(format!("{}_rot180.png", item.item_id));
        if !rot_png.is_file() {
            renderer.render_and_extract(&item.base_script, item.rot180_view, &rot_png)?;
        }
        let attr_png = scene_cache_dir.join(format!("{}_attr.png", item.item_id));
        if !attr_png.is_file() {
            renderer.render_and_extract(&item.attr_cf_script, item.base_view, &attr_png)?;
        }
    }
    for item in vis_prot {
        let png = scene_cache_dir.join(format!("{}.png", item.item_id));
        if !png.is_file() {
            renderer.render_and_extract(&item.script, item.view, &png)?;
        }
    }

    // 2. Pre-synthesize external Breeze-TTS-2 audio (cached on disk across rounds!)
    for (idx, item) in asr_num.iter().enumerate() {
        let wav = ext_audio_dir.join(format!("{}_num_{}.wav", item.item_id, item.number));
        synthesize_breeze_cached(&item.spoken_zh, &wav, &cfg.breeze_bin, 200 + idx as u64)?;
        let sw_wav = ext_audio_dir.join(format!("{}_swap_{}.wav", item.item_id, item.swap_number));
        synthesize_breeze_cached(
            &item.swap_spoken_zh,
            &sw_wav,
            &cfg.breeze_bin,
            400 + idx as u64,
        )?;
    }
    for (idx, item) in asr_pause.iter().enumerate() {
        let wa = ext_audio_dir.join(format!("{}_a.wav", item.item_id));
        let wb = ext_audio_dir.join(format!("{}_b.wav", item.item_id));
        synthesize_breeze_cached(&item.part_a, &wa, &cfg.breeze_bin, 600 + idx as u64)?;
        synthesize_breeze_cached(&item.part_b, &wb, &cfg.breeze_bin, 700 + idx as u64)?;
        let paused_wav = ext_audio_dir.join(format!("{}_paused.wav", item.item_id));
        let continuous_wav = ext_audio_dir.join(format!("{}_nopause.wav", item.item_id));
        if !paused_wav.is_file() || !continuous_wav.is_file() {
            let (sa, sr_a) = read_wav_mono_f32(&wa)?;
            let (sb, sr_b) = read_wav_mono_f32(&wb)?;
            let sb_rs = resample_linear(&sb, sr_b, sr_a);
            let p_wav = splice_mid_pause(&sa, &sb_rs, sr_a, 650);
            let c_wav = splice_mid_pause(&sa, &sb_rs, sr_a, 20);
            write_wav_f32(&paused_wav, &p_wav, sr_a)?;
            write_wav_f32(&continuous_wav, &c_wav, sr_a)?;
        }
    }
    Ok(())
}

fn generate_text_reply(
    model: &OmniModel,
    system: Option<&str>,
    parts: &[InputPart],
    max_tokens: usize,
    stop: &AtomicBool,
) -> Result<(String, Vec<u32>), String> {
    let (user_msg, media) = model
        .prepare_parts(parts, stop)
        .map_err(|e| format!("prepare_parts: {e}"))?;
    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(json!({"role": "system", "content": sys}));
    }
    messages.push(user_msg);
    let mut cache = model.new_text_cache();
    let opts = OmniOptions {
        mode: OutputMode::Text,
        max_slots: max_tokens,
        seed: 0,
        enable_thinking: false,
        ..Default::default()
    };
    let res = model
        .generate_omni(&messages, None, &media, &mut cache, &opts, stop, |_| true)
        .map_err(|e| format!("generate_omni text: {e}"))?;
    let text = model
        .tokenizer
        .decode(&res.tokens, true)
        .map_err(|e| format!("decode tokens: {e}"))?
        .trim()
        .to_string();
    Ok((text, res.tokens))
}

fn generate_tts_reply(
    model: &OmniModel,
    system: &str,
    user_text: &str,
    max_frames: usize,
    seed: u64,
    out_wav: &Path,
    stop: &AtomicBool,
) -> Result<(Vec<Vec<u32>>, bool), String> {
    let messages = vec![
        json!({"role": "system", "content": system}),
        json!({"role": "user", "content": [{"type": "text", "text": user_text}]}),
    ];
    let mut cache = model.new_text_cache();
    let opts = OmniOptions {
        mode: OutputMode::Audio,
        max_slots: max_frames,
        seed,
        audio_temperature: None, // use official checkpoint audio_temperature=0.4 + repetition_penalty=1.2
        enable_thinking: false,
        batch_codec_decode: true, // decode all frames in one batched codec pass at end (saves ~40 GPU syncs/utt)
        ..Default::default()
    };
    let res = model
        .generate_omni(&messages, None, &[], &mut cache, &opts, stop, |_| true)
        .map_err(|e| format!("generate_omni tts: {e}"))?;
    let clean_eos = matches!(res.reason, EndReason::Stop(_));
    let sr = model.codec.sample_rate();
    write_wav_f32(out_wav, &res.samples, sr)?;
    Ok((res.audio_frames, clean_eos))
}

/// Deterministically select `count` Fit items rotating across rounds so Round 2+ draws fresh
/// unseen items from the expanded Fit pool rather than repeating index `0..count`.
fn select_round_items<T>(items: &[T], round: usize, count: usize) -> Vec<(usize, &T)> {
    if items.is_empty() || count == 0 {
        return Vec::new();
    }
    let take = count.min(items.len());
    let start = ((round.saturating_sub(1)) * take) % items.len();
    (0..take)
        .map(|i| {
            let idx = (start + i) % items.len();
            (idx, &items[idx])
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn diagnose_speech_families(
    model: &mut OmniModel,
    active_bundle: Option<&InternalizationBundle>,
    cfg: &DualLoopConfig,
    round: usize,
    budgets: &std::collections::BTreeMap<String, usize>,
    tts_norm_all: &[TtsNormItem],
    tts_prosody_all: &[TtsProsodyItem],
    asr_num_all: &[AsrNumberItem],
    asr_pause_all: &[AsrPauseItem],
    ext_audio_dir: &Path,
    round_dir: &Path,
    r2t2: &R2T2Verifier,
    outcomes: &mut Vec<PairedDiagnosticOutcome>,
    controlled_replay: &mut Vec<ControlledReplayEntry>,
    stop: &AtomicBool,
) -> Result<(), String> {
    // 1. Family `tts_norm` (TTS semi-structured reading normalization)
    let fit_norm: Vec<&TtsNormItem> = tts_norm_all
        .iter()
        .filter(|i| i.split == Split::Fit)
        .collect();
    let take_norm = budgets
        .get("tts_norm")
        .copied()
        .unwrap_or(8)
        .min(fit_norm.len());
    for (orig_idx, &item) in select_round_items(&fit_norm, round, take_norm) {
        model
            .apply_internalization(active_bundle)
            .map_err(|e| format!("activate student M_t: {e}"))?;
        let s_wav = round_dir.join(format!("diag_{}_student.wav", item.item_id));
        let (_s_codes, s_eos) = generate_tts_reply(
            model,
            TTS_STUDENT_SYS,
            &item.raw_text,
            cfg.max_tts_frames,
            100 + orig_idx as u64,
            &s_wav,
            stop,
        )?;
        let (s_asr, s_cer, s_ac) = r2t2.verify_tts(&s_wav, &item.spoken_reference, s_eos)?;
        let s_pass = s_eos && s_ac.rms_dbfs > -42.0 && s_cer <= 0.12;

        // Frozen Teacher(M_0 + Deterministic Spoken Expansion Harness)
        model
            .apply_internalization(None)
            .map_err(|e| format!("activate frozen M_0: {e}"))?;
        let t_wav = round_dir.join(format!("diag_{}_teacher.wav", item.item_id));
        let (t_codes, t_eos) = generate_tts_reply(
            model,
            TTS_STUDENT_SYS,
            &item.spoken_reference,
            cfg.max_tts_frames,
            100 + orig_idx as u64,
            &t_wav,
            stop,
        )?;
        let (t_asr, t_cer, t_ac) = r2t2.verify_tts(&t_wav, &item.spoken_reference, t_eos)?;
        let t_pass = t_eos && t_ac.rms_dbfs > -42.0 && t_cer <= 0.12;

        if s_pass {
            controlled_replay.push(ControlledReplayEntry {
                replay_id: format!("cr_r{round}_{}", item.item_id),
                round_created: round,
                source_family: "tts_norm".into(),
                target_modality: LoopModality::SpeechAsr,
                asset_path: s_wav.display().to_string(),
                ground_truth: item.spoken_reference.clone(),
                verifier_summary: format!("r2t2='{s_asr}' cer={s_cer:.3}"),
                provenance: "controlled_self_replay".into(),
            });
        }
        outcomes.push(PairedDiagnosticOutcome {
            item_id: item.item_id.clone(),
            family_id: "tts_norm".into(),
            modality: LoopModality::SpeechTts,
            harness_id: "det_spoken_expansion".into(),
            student_passed: s_pass,
            teacher_passed: t_pass,
            student_score: (1.0 - s_cer).clamp(0.0, 1.0),
            teacher_score: (1.0 - t_cer).clamp(0.0, 1.0),
            counterfactual_passed: t_pass,
            payload: json!({
                "cluster_id": item.item_id,
                "raw_text": item.raw_text,
                "spoken_reference": item.spoken_reference,
                "student_asr": s_asr,
                "teacher_asr": t_asr,
                "student_cer": s_cer,
                "teacher_codes_len": t_codes.len(),
                "teacher_codes": t_codes,
            }),
        });
    }

    // 2. Family `tts_prosody` (Acoustic voice style / low-F0 target -> DepthDecoder in-place channel!)
    let fit_pros: Vec<&TtsProsodyItem> = tts_prosody_all
        .iter()
        .filter(|i| i.split == Split::Fit)
        .collect();
    let take_pros = budgets
        .get("tts_prosody")
        .copied()
        .unwrap_or(8)
        .min(fit_pros.len());
    for (orig_idx, &item) in select_round_items(&fit_pros, round, take_pros) {
        model
            .apply_internalization(active_bundle)
            .map_err(|e| format!("activate student M_t: {e}"))?;
        let s_wav = round_dir.join(format!("diag_{}_student.wav", item.item_id));
        let (_s_codes, s_eos) = generate_tts_reply(
            model,
            &item.student_sys,
            &item.text,
            cfg.max_tts_frames,
            300 + orig_idx as u64,
            &s_wav,
            stop,
        )?;
        let (_s_asr, s_cer, s_ac) = r2t2.verify_tts(&s_wav, &item.text, s_eos)?;
        let s_f0 = s_ac.median_f0_hz.unwrap_or(230.0);
        // Target acoustic band: clear low-register voice (< 170 Hz) + intelligible (CER <= 0.25)
        let s_pass = s_eos && s_cer <= 0.25 && s_f0 <= 170.0;
        let s_score = (1.0 - ((s_f0 - 130.0).abs() / 150.0)).clamp(0.0, 1.0)
            * if s_cer <= 0.25 { 1.0 } else { 0.3 };

        model
            .apply_internalization(None)
            .map_err(|e| format!("activate frozen M_0: {e}"))?;
        let t_wav = round_dir.join(format!("diag_{}_teacher.wav", item.item_id));
        let (t_codes, t_eos) = generate_tts_reply(
            model,
            &item.teacher_sys,
            &item.text,
            cfg.max_tts_frames,
            300 + orig_idx as u64,
            &t_wav,
            stop,
        )?;
        let (_t_asr, t_cer, t_ac) = r2t2.verify_tts(&t_wav, &item.text, t_eos)?;
        let t_f0 = t_ac.median_f0_hz.unwrap_or(230.0);
        let t_pass = t_eos && t_cer <= 0.25 && t_f0 <= 170.0;
        let t_score = (1.0 - ((t_f0 - 130.0).abs() / 150.0)).clamp(0.0, 1.0)
            * if t_cer <= 0.25 { 1.0 } else { 0.3 };

        outcomes.push(PairedDiagnosticOutcome {
            item_id: item.item_id.clone(),
            family_id: "tts_prosody".into(),
            modality: LoopModality::SpeechTts,
            harness_id: "det_male_voice_sys".into(),
            student_passed: s_pass,
            teacher_passed: t_pass,
            student_score: s_score,
            teacher_score: t_score,
            counterfactual_passed: t_pass,
            payload: json!({
                "cluster_id": item.item_id,
                "text": item.text,
                "student_sys": item.student_sys,
                "teacher_sys": item.teacher_sys,
                "student_f0_hz": s_f0,
                "teacher_f0_hz": t_f0,
                "student_cer": s_cer,
                "teacher_cer": t_cer,
                "teacher_codes_len": t_codes.len(),
                "teacher_codes": t_codes,
            }),
        });
    }

    // 3. Family `asr_number_plus_one` (with Controlled Self-Replay + External R2T2 Harness + Silence/Swap CF)
    let fit_num: Vec<&AsrNumberItem> = asr_num_all
        .iter()
        .filter(|i| i.split == Split::Fit)
        .collect();
    let take_num = budgets
        .get("asr_number_plus_one")
        .copied()
        .unwrap_or(8)
        .min(fit_num.len());
    for (orig_idx, &item) in select_round_items(&fit_num, round, take_num) {
        // Attempt Controlled Self-Replay: synthesize spoken number with LoopLFM3, verify via external R2T2!
        let ext_wav = ext_audio_dir.join(format!("{}_num_{}.wav", item.item_id, item.number));
        let mut train_wav = ext_wav.clone();
        if orig_idx % 2 == 0 {
            model
                .apply_internalization(active_bundle)
                .map_err(|e| format!("activate student M_t: {e}"))?;
            let self_wav = round_dir.join(format!("self_replay_{}.wav", item.item_id));
            if let Ok((_c, eos)) = generate_tts_reply(
                model,
                TTS_STUDENT_SYS,
                &item.spoken_zh,
                90,
                500 + orig_idx as u64,
                &self_wav,
                stop,
            ) {
                if let Ok((r2t2_txt, cer, ac)) = r2t2.verify_tts(&self_wav, &item.spoken_zh, eos) {
                    if eos && ac.rms_dbfs > -42.0 && cer <= 0.15 {
                        controlled_replay.push(ControlledReplayEntry {
                            replay_id: format!("cr_num_r{round}_{}", item.item_id),
                            round_created: round,
                            source_family: "tts_number_self_replay".into(),
                            target_modality: LoopModality::SpeechAsr,
                            asset_path: self_wav.display().to_string(),
                            ground_truth: item.spoken_zh.clone(),
                            verifier_summary: format!("r2t2='{r2t2_txt}' cer={cer:.3}"),
                            provenance: "controlled_self_replay".into(),
                        });
                        train_wav = self_wav;
                    }
                }
            }
        }

        let audio_bytes = std::fs::read(&train_wav).map_err(|e| e.to_string())?;
        model
            .apply_internalization(active_bundle)
            .map_err(|e| format!("activate student M_t: {e}"))?;
        let (s_txt, _) = generate_text_reply(
            model,
            None,
            &[
                InputPart::Audio(audio_bytes.clone()),
                InputPart::Text(ASR_NUMBER_PROMPT.into()),
            ],
            24,
            stop,
        )?;
        let s_ans = extract_zh_or_arabic_int(&s_txt);
        let s_pass = s_ans == Some(item.expected_answer);

        // Frozen Teacher(M_0 + External Confucius4-R2T2 Transcript + Deterministic Arithmetic Harness)
        model
            .apply_internalization(None)
            .map_err(|e| format!("activate frozen M_0: {e}"))?;
        let (t_txt, t_pass, t_user_text) = match r2t2.transcribe_zh(&train_wav) {
            Ok(transcript) if !transcript.is_empty() => {
                let tp = format_r2t2_teacher_prompt(
                    "asr_number_plus_one",
                    None,
                    ASR_NUMBER_PROMPT,
                    &transcript,
                );
                let (txt, _) = generate_text_reply(
                    model,
                    tp.system_prompt.as_deref(),
                    &[
                        InputPart::Audio(audio_bytes.clone()),
                        InputPart::Text(tp.user_text.clone()),
                    ],
                    24,
                    stop,
                )?;
                let ok = extract_zh_or_arabic_int(&txt) == Some(item.expected_answer);
                (txt, ok, tp.user_text)
            }
            Ok(_) => (
                "harness_err:empty_r2t2_transcript".into(),
                false,
                String::new(),
            ),
            Err(err) => (format!("harness_err:{err}"), false, String::new()),
        };

        // Modality counterfactual: swap audio -> verify teacher flips to swap_number + 1
        let sw_wav = ext_audio_dir.join(format!("{}_swap_{}.wav", item.item_id, item.swap_number));
        let sw_bytes = std::fs::read(&sw_wav).map_err(|e| e.to_string())?;
        let cf_pass = match r2t2.transcribe_zh(&sw_wav) {
            Ok(sw_tr) if !sw_tr.is_empty() => {
                let tp_sw = format_r2t2_teacher_prompt(
                    "asr_number_plus_one",
                    None,
                    ASR_NUMBER_PROMPT,
                    &sw_tr,
                );
                let (sw_txt, _) = generate_text_reply(
                    model,
                    tp_sw.system_prompt.as_deref(),
                    &[InputPart::Audio(sw_bytes), InputPart::Text(tp_sw.user_text)],
                    24,
                    stop,
                )?;
                extract_zh_or_arabic_int(&sw_txt) == Some(item.swap_number + 1)
            }
            _ => false,
        };

        outcomes.push(PairedDiagnosticOutcome {
            item_id: item.item_id.clone(),
            family_id: "asr_number_plus_one".into(),
            modality: LoopModality::SpeechAsr,
            harness_id: "external_r2t2_transcript".into(),
            student_passed: s_pass,
            teacher_passed: t_pass,
            student_score: if s_pass { 1.0 } else { 0.0 },
            teacher_score: if t_pass { 1.0 } else { 0.0 },
            counterfactual_passed: cf_pass,
            payload: json!({
                "cluster_id": item.item_id,
                "audio_path": train_wav.display().to_string(),
                "student_user_text": ASR_NUMBER_PROMPT,
                "teacher_user_text": t_user_text,
                "target_text": item.expected_answer.to_string(),
                "student_reply": s_txt,
                "teacher_reply": t_txt,
            }),
        });
    }

    // 4. Family `asr_pause_contrast` (pause vs no-pause counterfactual grounding)
    let fit_pause: Vec<&AsrPauseItem> = asr_pause_all
        .iter()
        .filter(|i| i.split == Split::Fit)
        .collect();
    // Each pause item yields 2 paired contrasts (paused + nopause), so budget/2 pairs -> ~budget outcomes.
    let take_pause = (budgets.get("asr_pause_contrast").copied().unwrap_or(8) / 2)
        .max(4)
        .min(fit_pause.len());
    for (_, &item) in select_round_items(&fit_pause, round, take_pause) {
        for (has_pause, suffix, expected_str) in
            [(true, "paused", "有停顿"), (false, "nopause", "无停顿")]
        {
            let wav = ext_audio_dir.join(format!("{}_{}.wav", item.item_id, suffix));
            let audio_bytes = std::fs::read(&wav).map_err(|e| e.to_string())?;
            let (samples, sr) = read_wav_mono_f32(&wav)?;
            let ac = analyze_acoustics(&samples, sr, true);

            model
                .apply_internalization(active_bundle)
                .map_err(|e| format!("activate student M_t: {e}"))?;
            let (s_txt, _) = generate_text_reply(
                model,
                None,
                &[
                    InputPart::Audio(audio_bytes.clone()),
                    InputPart::Text(ASR_PAUSE_PROMPT.into()),
                ],
                16,
                stop,
            )?;
            let s_pass = parse_pause_answer(&s_txt) == Some(has_pause);

            model
                .apply_internalization(None)
                .map_err(|e| format!("activate frozen M_0: {e}"))?;
            // Deterministic acoustic measurement verdict computed strictly from the input WAV waveform
            let (cmp, verdict) = if ac.max_internal_pause_ms >= 450.0 {
                ("超过", "有停顿")
            } else {
                ("低于", "无停顿")
            };
            let hint = format!(
                "声学停顿检测工具测量结果：最大句内静音时长为 {:.0} 毫秒，{cmp} 450 毫秒阈值，判定结论：{verdict}。请严格只回答「{verdict}」。",
                ac.max_internal_pause_ms
            );
            let t_user = format!("{hint}\n{ASR_PAUSE_PROMPT}");
            let (t_txt, _) = generate_text_reply(
                model,
                None,
                &[
                    InputPart::Audio(audio_bytes),
                    InputPart::Text(t_user.clone()),
                ],
                16,
                stop,
            )?;
            let t_pass = parse_pause_answer(&t_txt) == Some(has_pause);

            outcomes.push(PairedDiagnosticOutcome {
                item_id: format!("{}_{}", item.item_id, suffix),
                family_id: "asr_pause_contrast".into(),
                modality: LoopModality::SpeechAsr,
                harness_id: "det_acoustic_pause_gap".into(),
                student_passed: s_pass,
                teacher_passed: t_pass,
                student_score: if s_pass { 1.0 } else { 0.0 },
                teacher_score: if t_pass { 1.0 } else { 0.0 },
                counterfactual_passed: t_pass,
                payload: json!({
                    "cluster_id": item.item_id,
                    "audio_path": wav.display().to_string(),
                    "student_user_text": ASR_PAUSE_PROMPT,
                    "teacher_user_text": t_user,
                    "target_text": expected_str,
                    "student_reply": s_txt,
                    "teacher_reply": t_txt,
                }),
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn diagnose_visual_families(
    model: &mut OmniModel,
    active_bundle: Option<&InternalizationBundle>,
    _cfg: &DualLoopConfig,
    catalog: &HarnessCatalog,
    custom_catalog: bool,
    renderer: &FormaSandboxRenderer,
    round: usize,
    budgets: &std::collections::BTreeMap<String, usize>,
    vis_script_all: &[ScriptAuthoringItem],
    vis_read_all: &[VisualReadingItem],
    scene_cache_dir: &Path,
    round_dir: &Path,
    outcomes: &mut Vec<PairedDiagnosticOutcome>,
    controlled_replay: &mut Vec<ControlledReplayEntry>,
    stop: &AtomicBool,
) -> Result<(), String> {
    // 5. Family `visual_script_authoring` (`txt -> Forma` sandboxed verification)
    let fit_vs: Vec<&ScriptAuthoringItem> = vis_script_all
        .iter()
        .filter(|i| i.split == Split::Fit)
        .collect();
    let take_vs = budgets
        .get("visual_script_authoring")
        .copied()
        .unwrap_or(8)
        .min(fit_vs.len());
    for (_, &item) in select_round_items(&fit_vs, round, take_vs) {
        model
            .apply_internalization(active_bundle)
            .map_err(|e| format!("activate student M_t: {e}"))?;
        let (s_txt, _) = generate_text_reply(
            model,
            Some("Respond with valid Forma-Pipe code only."),
            &[InputPart::Text(item.prompt_text.clone())],
            160,
            stop,
        )?;
        let s_png = round_dir.join(format!("diag_{}_student.png", item.item_id));
        let (s_pass, s_score, s_rendered, s_msg) =
            verify_authored_script(item, &s_txt, renderer, &s_png);
        if s_pass {
            if let Some(rendered) = s_rendered {
                controlled_replay.push(ControlledReplayEntry {
                    replay_id: format!("cr_vis_r{round}_{}", item.item_id),
                    round_created: round,
                    source_family: "visual_script_authoring".into(),
                    target_modality: LoopModality::VisualReading,
                    asset_path: rendered.png_path.display().to_string(),
                    ground_truth: rendered.truth.to_privileged_context(),
                    verifier_summary: s_msg.clone(),
                    provenance: "controlled_self_replay".into(),
                });
            }
        }

        // Frozen Teacher(M_0 + Declarative Catalog or Deterministic Forma Reference Template Harness)
        model
            .apply_internalization(None)
            .map_err(|e| format!("activate frozen M_0: {e}"))?;
        let ref_hint = format!(
            "Exact Forma-Pipe template satisfying the spec:\n```forma\n{}\n```\n\nOutput this exact valid Forma-Pipe script inside a ```forma block.",
            item.reference_script
        );
        let (t_harness_id, t_sys, t_user) = if custom_catalog
            && let Some(entry) = catalog.resolve_for_family("visual_script_authoring")
        {
            let tp = entry.build_teacher_prompt(&HarnessInput {
                family_id: "visual_script_authoring",
                student_system: Some("Respond with valid Forma-Pipe code only."),
                student_user_text: &item.prompt_text,
                audio_path: None,
                image_path: None,
                deterministic_hint: Some(&ref_hint),
            })?;
            (
                tp.harness_id,
                tp.system_prompt
                    .unwrap_or_else(|| "Respond with valid Forma-Pipe code only.".into()),
                tp.user_text,
            )
        } else {
            (
                "det_forma_spec_template".into(),
                "Respond with valid Forma-Pipe code only.".into(),
                format!("{ref_hint}\n{}", item.prompt_text),
            )
        };
        let (t_txt, _) = generate_text_reply(
            model,
            Some(&t_sys),
            &[InputPart::Text(t_user.clone())],
            160,
            stop,
        )?;
        let t_png = round_dir.join(format!("diag_{}_teacher.png", item.item_id));
        let (t_pass, t_score, _t_ren, t_msg) =
            verify_authored_script(item, &t_txt, renderer, &t_png);

        outcomes.push(PairedDiagnosticOutcome {
            item_id: item.item_id.clone(),
            family_id: "visual_script_authoring".into(),
            modality: LoopModality::VisualScript,
            harness_id: t_harness_id,
            student_passed: s_pass,
            teacher_passed: t_pass,
            student_score: s_score,
            teacher_score: t_score,
            counterfactual_passed: t_pass,
            payload: json!({
                "cluster_id": item.item_id,
                "student_system": "Respond with valid Forma-Pipe code only.",
                "student_user_text": item.prompt_text,
                "teacher_user_text": t_user,
                "target_text": format!("```forma\n{}\n```", item.reference_script),
                "student_summary": s_msg,
                "teacher_summary": t_msg,
            }),
        });
    }

    // 6. Family `visual_spatial_reading` (`PNG -> Vision In` + single-attribute & 180° rotation CFs)
    let vr_harness = catalog
        .resolve_for_family("visual_spatial_reading")
        .cloned()
        .unwrap_or_else(|| {
            HarnessCatalog::default_builtin()
                .resolve_for_family("visual_spatial_reading")
                .expect("builtin visual_spatial_reading harness")
                .clone()
        });
    let fit_vr: Vec<&VisualReadingItem> = vis_read_all
        .iter()
        .filter(|i| i.split == Split::Fit)
        .collect();
    let take_vr = budgets
        .get("visual_spatial_reading")
        .copied()
        .unwrap_or(8)
        .min(fit_vr.len());
    for (_, &item) in select_round_items(&fit_vr, round, take_vr) {
        let base_png = scene_cache_dir.join(format!("{}_base.png", item.item_id));
        let base_ren = renderer.render_and_extract(&item.base_script, item.base_view, &base_png)?;
        let expected = expected_visual_answer(&base_ren.truth, item.question_kind)
            .ok_or_else(|| format!("ambiguous ground truth for {}", item.item_id))?;

        model
            .apply_internalization(active_bundle)
            .map_err(|e| format!("activate student M_t: {e}"))?;
        let (s_txt, _) = generate_text_reply(
            model,
            Some("Answer concisely."),
            &[
                InputPart::Image(base_ren.png_bytes.clone()),
                InputPart::Text(item.question_text.clone()),
            ],
            16,
            stop,
        )?;
        let s_pass =
            parse_visual_answer(&s_txt, item.question_kind).as_deref() == Some(expected.as_str());

        // Frozen Teacher(M_0 + Forma SceneTruth z Harness)
        model
            .apply_internalization(None)
            .map_err(|e| format!("activate frozen M_0: {e}"))?;
        let truth_json = base_ren.truth.to_privileged_context();
        let h_input = HarnessInput {
            family_id: "visual_spatial_reading",
            student_system: Some("Answer concisely."),
            student_user_text: &item.question_text,
            audio_path: None,
            image_path: Some(&base_png),
            deterministic_hint: Some(&truth_json),
        };
        let tp = vr_harness.build_teacher_prompt(&h_input)?;
        let (t_txt, _) = generate_text_reply(
            model,
            tp.system_prompt.as_deref(),
            &[
                InputPart::Image(base_ren.png_bytes.clone()),
                InputPart::Text(tp.user_text.clone()),
            ],
            16,
            stop,
        )?;
        let t_pass =
            parse_visual_answer(&t_txt, item.question_kind).as_deref() == Some(expected.as_str());

        // Counterfactual check on Teacher: single-attribute or 180° rotation flip!
        let cf_png = if item.question_kind == VisualQuestionKind::LeftmostColor {
            scene_cache_dir.join(format!("{}_rot180.png", item.item_id))
        } else {
            scene_cache_dir.join(format!("{}_attr.png", item.item_id))
        };
        let cf_ren = if item.question_kind == VisualQuestionKind::LeftmostColor {
            renderer.render_and_extract(&item.base_script, item.rot180_view, &cf_png)?
        } else {
            renderer.render_and_extract(&item.attr_cf_script, item.base_view, &cf_png)?
        };
        let cf_expected = expected_visual_answer(&cf_ren.truth, item.question_kind)
            .ok_or_else(|| format!("ambiguous CF truth for {}", item.item_id))?;
        let cf_truth_json = cf_ren.truth.to_privileged_context();
        let tp_cf = vr_harness.build_teacher_prompt(&HarnessInput {
            family_id: "visual_spatial_reading",
            student_system: Some("Answer concisely."),
            student_user_text: &item.question_text,
            audio_path: None,
            image_path: Some(&cf_png),
            deterministic_hint: Some(&cf_truth_json),
        })?;
        let (cf_txt, _) = generate_text_reply(
            model,
            tp_cf.system_prompt.as_deref(),
            &[
                InputPart::Image(cf_ren.png_bytes),
                InputPart::Text(tp_cf.user_text),
            ],
            16,
            stop,
        )?;
        let cf_pass = parse_visual_answer(&cf_txt, item.question_kind).as_deref()
            == Some(cf_expected.as_str());

        outcomes.push(PairedDiagnosticOutcome {
            item_id: item.item_id.clone(),
            family_id: "visual_spatial_reading".into(),
            modality: LoopModality::VisualReading,
            harness_id: tp.harness_id,
            student_passed: s_pass,
            teacher_passed: t_pass,
            student_score: if s_pass { 1.0 } else { 0.0 },
            teacher_score: if t_pass { 1.0 } else { 0.0 },
            counterfactual_passed: cf_pass,
            payload: json!({
                "cluster_id": item.item_id,
                "image_path": base_png.display().to_string(),
                "student_system": "Answer concisely.",
                "student_user_text": item.question_text,
                "teacher_user_text": tp.user_text,
                "target_text": expected,
                "student_reply": s_txt,
                "teacher_reply": t_txt,
            }),
        });
    }
    Ok(())
}

/// Channel A: Sequential 3-layer `DepthDecoder` In-Place SwiGLU neuron rewrite from frozen `M_0`.
#[allow(clippy::too_many_arguments)]
fn fit_depth_channel_from_m0(
    model: &mut OmniModel,
    cfg: &DualLoopConfig,
    corpus: &VerifiedCorpus,
    tts_prosody_all: &[TtsProsodyItem],
    tts_norm_all: &[TtsNormItem],
    plain_tts_all: &[PlainTtsProtectionItem],
    round_dir: &Path,
    stop: &AtomicBool,
) -> Result<(ChannelOutcome, Option<DepthInplacePatch>), String> {
    // Collect cumulative verified TTS gaps (tts_prosody + tts_norm)
    let verified_tts: Vec<_> = corpus
        .cumulative_gaps()
        .iter()
        .filter(|v| v.modality == LoopModality::SpeechTts)
        .collect();
    if verified_tts.is_empty() {
        return Ok((ChannelOutcome::default(), None));
    }
    let base_depth = model.depth.snapshot_weights();
    // Prefer `tts_prosody` for DepthDecoder (acoustic timbre/prosody lives in the 12-codebook
    // depth decoder, whereas semiotic normalization `tts_norm` primarily lives in the backbone).
    let prosody_tts: Vec<_> = verified_tts
        .iter()
        .copied()
        .filter(|v| v.family_id == "tts_prosody")
        .collect();
    let use_prosody_val = !prosody_tts.is_empty();
    let selected_tts = if use_prosody_val {
        prosody_tts
    } else {
        verified_tts.clone()
    };
    let t0 = Instant::now();
    eprintln!(
        "[channel-A: DepthDecoder in-place] Fitting from frozen M_0 on {} {} verified gaps (out of {} total TTS, rank={})...",
        selected_tts.len(),
        if use_prosody_val {
            "tts_prosody"
        } else {
            "tts_norm"
        },
        verified_tts.len(),
        cfg.dd_rank
    );

    // Build fit triples reusing Teacher audio codes already captured during Stage 1 diagnosis!
    // Only synthesizes if a legacy ledger entry lacks `teacher_codes`.
    let mut fit_pairs: Vec<TtsPairForDepth> = Vec::new();
    let mut reused_codes = 0usize;
    for (idx, v) in selected_tts.iter().take(16).enumerate() {
        let (s_sys, s_txt, t_sys, t_txt) = if v.family_id == "tts_prosody" {
            let txt = v.payload["text"].as_str().unwrap_or_default().to_string();
            let s_sys = v.payload["student_sys"]
                .as_str()
                .unwrap_or(TTS_STUDENT_SYS)
                .to_string();
            let t_sys = v.payload["teacher_sys"]
                .as_str()
                .unwrap_or(TTS_PROSODY_TEACHER_SYS)
                .to_string();
            (s_sys, txt.clone(), t_sys, txt)
        } else {
            let raw = v.payload["raw_text"]
                .as_str()
                .unwrap_or_default()
                .to_string();
            let spoken = v.payload["spoken_reference"]
                .as_str()
                .unwrap_or_default()
                .to_string();
            (
                TTS_STUDENT_SYS.to_string(),
                raw,
                TTS_STUDENT_SYS.to_string(),
                spoken,
            )
        };
        if s_txt.is_empty() || t_txt.is_empty() {
            continue;
        }
        let cached_codes: Option<Vec<Vec<u32>>> =
            serde_json::from_value(v.payload["teacher_codes"].clone()).ok();
        let codes = if let Some(c) = cached_codes.filter(|c| c.len() >= 4) {
            reused_codes += 1;
            c
        } else {
            let wav = round_dir.join(format!("dd_fit_teacher_{idx}.wav"));
            let (c, _) =
                generate_tts_reply(model, &t_sys, &t_txt, 90, 900 + idx as u64, &wav, stop)?;
            c
        };
        if codes.len() < 4 {
            continue;
        }
        fit_pairs.push(TtsPairForDepth {
            row_id: v.item_id.clone(),
            student_messages: vec![
                json!({"role": "system", "content": s_sys}),
                json!({"role": "user", "content": [{"type": "text", "text": s_txt}]}),
            ],
            teacher_messages: vec![
                json!({"role": "system", "content": t_sys}),
                json!({"role": "user", "content": [{"type": "text", "text": t_txt}]}),
            ],
            codes,
        });
    }
    if fit_pairs.is_empty() {
        return Ok((ChannelOutcome::default(), None));
    }

    // Disjoint Val set for exact 12-codebook KL line search (cached on disk across rounds since M_0 is frozen!)
    let dd_cache_dir = cfg.state_dir.join("dd_frozen_cache");
    std::fs::create_dir_all(&dd_cache_dir).map_err(|e| e.to_string())?;
    let load_or_gen_codes = |m: &OmniModel,
                             cache_name: &str,
                             sys: &str,
                             txt: &str,
                             max_f: usize,
                             seed: u64|
     -> Result<Vec<Vec<u32>>, String> {
        let json_path = dd_cache_dir.join(format!("{cache_name}.json"));
        if let Ok(bytes) = std::fs::read(&json_path) {
            if let Ok(codes) = serde_json::from_slice::<Vec<Vec<u32>>>(&bytes) {
                if codes.len() >= 4 {
                    return Ok(codes);
                }
            }
        }
        let wav = dd_cache_dir.join(format!("{cache_name}.wav"));
        let (codes, _) = generate_tts_reply(m, sys, txt, max_f, seed, &wav, stop)?;
        if codes.len() >= 4 {
            let _ = std::fs::write(
                &json_path,
                serde_json::to_vec(&codes).map_err(|e| e.to_string())?,
            );
        }
        Ok(codes)
    };

    let mut val_pairs: Vec<TtsPairForDepth> = Vec::new();
    if use_prosody_val {
        for (idx, item) in tts_prosody_all
            .iter()
            .filter(|i| i.split == Split::Val)
            .take(5)
            .enumerate()
        {
            let codes = load_or_gen_codes(
                model,
                &format!("val_pros_{}", item.item_id),
                &item.teacher_sys,
                &item.text,
                90,
                950 + idx as u64,
            )?;
            if codes.len() >= 4 {
                val_pairs.push(TtsPairForDepth {
                    row_id: item.item_id.clone(),
                    student_messages: vec![
                        json!({"role": "system", "content": item.student_sys}),
                        json!({"role": "user", "content": [{"type": "text", "text": item.text}]}),
                    ],
                    teacher_messages: vec![
                        json!({"role": "system", "content": item.teacher_sys}),
                        json!({"role": "user", "content": [{"type": "text", "text": item.text}]}),
                    ],
                    codes,
                });
            }
        }
    } else {
        for (idx, item) in tts_norm_all
            .iter()
            .filter(|i| i.split == Split::Val)
            .take(3)
            .enumerate()
        {
            let codes = load_or_gen_codes(
                model,
                &format!("val_norm_{}", item.item_id),
                TTS_STUDENT_SYS,
                &item.spoken_reference,
                90,
                960 + idx as u64,
            )?;
            if codes.len() >= 4 {
                val_pairs.push(TtsPairForDepth {
                    row_id: item.item_id.clone(),
                    student_messages: vec![
                        json!({"role": "system", "content": TTS_STUDENT_SYS}),
                        json!({"role": "user", "content": [{"type": "text", "text": item.raw_text}]}),
                    ],
                    teacher_messages: vec![
                        json!({"role": "system", "content": TTS_STUDENT_SYS}),
                        json!({"role": "user", "content": [{"type": "text", "text": item.spoken_reference}]}),
                    ],
                    codes,
                });
            }
        }
    }

    // Plain TTS protection pairs (unrouted, also cached across rounds)
    let mut plain_pairs: Vec<PlainTtsForDepth> = Vec::new();
    for (idx, item) in plain_tts_all.iter().take(4).enumerate() {
        let codes = load_or_gen_codes(
            model,
            &format!("plain_{}", item.item_id),
            TTS_STUDENT_SYS,
            &item.text,
            70,
            980 + idx as u64,
        )?;
        if codes.len() >= 4 {
            plain_pairs.push(PlainTtsForDepth {
                messages: vec![
                    json!({"role": "system", "content": TTS_STUDENT_SYS}),
                    json!({"role": "user", "content": [{"type": "text", "text": item.text}]}),
                ],
                codes,
            });
        }
    }

    // Precompute batched frozen backbone hidden states `[F, 2048]` per utterance (runs all F frames
    // through DepthDecoder in ONE batched GPU forward per MaskGIT pass instead of F single-frame syncs!).
    let extract_frames_batch = |m: &OmniModel,
                                msgs: &[serde_json::Value],
                                codes: &[Vec<u32>],
                                max_f: usize|
     -> Result<(Tensor<2>, Vec<Vec<u32>>), String> {
        let h_all = m
            .teacher_forced_speech_states(msgs, codes)
            .map_err(|e| format!("teacher_forced_speech_states: {e}"))?;
        let [_, n_f, w] = h_all.dims();
        let stride = (n_f / max_f).max(1);
        let mut h_slices = Vec::new();
        let mut sel_codes = Vec::new();
        let mut f = 0usize;
        while f < n_f && sel_codes.len() < max_f {
            h_slices.push(h_all.clone().slice([0..1, f..f + 1, 0..w]).reshape([1, w]));
            sel_codes.push(codes[f].clone());
            f += stride;
        }
        Ok((Tensor::cat(h_slices, 0), sel_codes))
    };

    let mut fit_hs = Vec::new();
    let mut fit_ht = Vec::new();
    for p in &fit_pairs {
        fit_hs.push(extract_frames_batch(
            model,
            &p.student_messages,
            &p.codes,
            12,
        )?);
        fit_ht.push(extract_frames_batch(
            model,
            &p.teacher_messages,
            &p.codes,
            12,
        )?);
    }
    let mut val_hs = Vec::new();
    let mut val_ht = Vec::new();
    for p in &val_pairs {
        val_hs.push(extract_frames_batch(
            model,
            &p.student_messages,
            &p.codes,
            10,
        )?);
        val_ht.push(extract_frames_batch(
            model,
            &p.teacher_messages,
            &p.codes,
            10,
        )?);
    }
    let mut plain_h = Vec::new();
    for p in &plain_pairs {
        plain_h.push(extract_frames_batch(model, &p.messages, &p.codes, 10)?);
    }

    let n_dd = model.depth.layer_count();
    let dd_h = model.depth.hidden_size();
    let dd_inter = model.depth.intermediate_size();
    let rank = cfg.dd_rank.min(dd_h).min(dd_inter.saturating_sub(1));

    // 1. Measure neuron activity on student + plain protection TTS using batched GPU reduction
    let mut neu_sums = vec![vec![0.0_f64; dd_inter]; n_dd];
    let mut neu_tokens = 0usize;
    for (hf, codes) in fit_hs.iter().chain(plain_h.iter()) {
        let (layer_sums, toks) = model
            .depth
            .count_3pass_neurons_gpu(hf, codes)
            .map_err(|e| format!("count_3pass_neurons_gpu: {e}"))?;
        for (li, s_vec) in layer_sums.iter().enumerate() {
            for (j, &v) in s_vec.iter().enumerate() {
                neu_sums[li][j] += v;
            }
        }
        neu_tokens += toks;
    }
    let mut free_neurons = Vec::with_capacity(n_dd);
    for l in 0..n_dd {
        let col_norms = model
            .depth
            .layer_w2_col_norms(l)
            .map_err(|e| format!("layer_w2_col_norms: {e}"))?;
        free_neurons.push(select_dormant_neurons(
            &neu_sums[l],
            neu_tokens,
            &col_norms,
            rank + 1,
        )?);
    }

    // 2. Precompute unmodified teacher GPU log-probs on val + plain_val & batched per-layer fit I/O
    let mut val_t_lps: Vec<Tensor<2>> = Vec::with_capacity(val_ht.len());
    for (hf, codes) in &val_ht {
        val_t_lps.push(
            model
                .depth
                .eval_3pass_logp_gpu(hf, codes)
                .map_err(|e| format!("eval_3pass_logp_gpu val teacher: {e}"))?,
        );
    }
    let mut plain_base_lps: Vec<Tensor<2>> = Vec::with_capacity(plain_h.len());
    for (hf, codes) in &plain_h {
        plain_base_lps.push(
            model
                .depth
                .eval_3pass_logp_gpu(hf, codes)
                .map_err(|e| format!("eval_3pass_logp_gpu plain base: {e}"))?,
        );
    }
    let mut teacher_fit_outs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_dd];
    let mut plain_fit_xs: Vec<Vec<f32>> = vec![Vec::new(); n_dd];
    for l in 0..n_dd {
        for (hf, codes) in &fit_ht {
            let (_, outs) = model
                .depth
                .capture_3pass_layer_io(hf, codes, l)
                .map_err(|e| format!("capture_3pass_layer_io teacher L{l}: {e}"))?;
            teacher_fit_outs[l].push(outs);
        }
        for (hf, codes) in &plain_h {
            let (xs, _) = model
                .depth
                .capture_3pass_layer_io(hf, codes, l)
                .map_err(|e| format!("capture_3pass_layer_io plain L{l}: {e}"))?;
            plain_fit_xs[l].extend_from_slice(&xs);
        }
    }

    // All 3 MaskGIT passes + KL(teacher || student) stay 100% on GPU; reads back ONLY 1 f32 scalar per utt!
    let eval_dd_val = |m: &OmniModel| -> Result<(f64, f64), String> {
        let mut k_vals = Vec::with_capacity(val_hs.len());
        for (i, (hf, codes)) in val_hs.iter().enumerate() {
            let s_lp = m
                .depth
                .eval_3pass_logp_gpu(hf, codes)
                .map_err(|e| format!("eval_3pass_logp_gpu val student: {e}"))?;
            k_vals.push(
                mean_kl_logp_tensors(&val_t_lps[i], &s_lp)
                    .map_err(|e| format!("gpu kl val: {e}"))?,
            );
        }
        let mut k_plain = Vec::with_capacity(plain_h.len());
        for (i, (hf, codes)) in plain_h.iter().enumerate() {
            let s_lp = m
                .depth
                .eval_3pass_logp_gpu(hf, codes)
                .map_err(|e| format!("eval_3pass_logp_gpu plain student: {e}"))?;
            k_plain.push(
                mean_kl_logp_tensors(&plain_base_lps[i], &s_lp)
                    .map_err(|e| format!("gpu kl plain: {e}"))?,
            );
        }
        let mv = if k_vals.is_empty() {
            0.0
        } else {
            k_vals.iter().sum::<f64>() / k_vals.len() as f64
        };
        let mp = if k_plain.is_empty() {
            0.0
        } else {
            k_plain.iter().sum::<f64>() / k_plain.len() as f64
        };
        Ok((mv, mp))
    };

    let (base_val_kl, _) = eval_dd_val(model)?;
    let mut cur_val_kl = base_val_kl;
    let mut kept_patches: Vec<DepthLayerPatch> = Vec::new();
    let slope = 8.0_f32;
    let threshold = 0.25_f32;
    let dd_opts = FitReKeyOptions {
        rank,
        lambdas: vec![0.03, 0.3, 1.0, 3.0, 10.0, 30.0],
        key_ridge: 0.05,
        slope,
        threshold,
        n_folds: 5,
        val_fold: 0,
        use_route_key: true,
    };
    let gammas = [0.0_f32, 0.5, 1.0, 1.5, 2.0, 2.5];

    // 3. Sequential layer-by-layer fit + batched GPU 12-codebook KL line search
    for l_idx in 0..n_dd {
        let mut gap_records = Vec::new();
        let mut route_x = Vec::new();
        let mut route_cls = Vec::new();
        for (i, (hf, codes)) in fit_hs.iter().enumerate() {
            let (xs, os) = model
                .depth
                .capture_3pass_layer_io(hf, codes, l_idx)
                .map_err(|e| format!("capture_3pass_layer_io student L{l_idx}: {e}"))?;
            let ot = &teacher_fit_outs[l_idx][i];
            let gap: Vec<f32> = ot.iter().zip(&os).map(|(t, s)| t - s).collect();
            let toks = xs.len() / dd_h;
            route_x.extend_from_slice(&xs);
            route_cls.extend(std::iter::repeat_n(1u8, toks));
            gap_records.push(StepGapRecord {
                row_id: fit_pairs[i].row_id.clone(),
                tail_len: 0,
                mlpin: xs,
                gap,
            });
        }
        let plain_toks = plain_fit_xs[l_idx].len() / dd_h;
        route_x.extend_from_slice(&plain_fit_xs[l_idx]);
        route_cls.extend(std::iter::repeat_n(2u8, plain_toks));

        let step_meta = omni_lfm3::UnrolledStep {
            step_idx: l_idx,
            stage: omni_lfm3::UnrolledStage::Prelude,
            layer_idx: l_idx,
            pass_idx: 0,
            core_offset: -1,
        };
        let gap_sub = subsample_gap_records(&gap_records, dd_h, 384);
        let (rx_sub, rc_sub) = subsample_route_rows(&route_x, &route_cls, dd_h, 448);
        let (step_fit, diag) = fit_rekey_step_with(
            step_meta,
            dd_h,
            &gap_sub,
            &StepRouteBatch {
                hidden: dd_h,
                mlpin: rx_sub,
                classes: rc_sub,
            },
            &dd_opts,
            &FastCpuMatmul,
        )?;

        let pre_layer_backup = model.depth.snapshot_weights();
        // Snapshot host base weights ONCE per layer so gamma loop never downloads from GPU again!
        let host_base = model
            .depth
            .snapshot_layer_host_base(l_idx)
            .map_err(|e| format!("snapshot layer host base: {e}"))?;
        let mut best_g = 0.0_f32;
        let mut best_obj = f64::INFINITY;
        let mut best_kl = cur_val_kl;
        let mut best_plain = 0.0_f64;
        let mut best_patch: Option<DepthLayerPatch> = None;

        for &g in &gammas {
            let lp_opt = if g > 0.0 {
                let lp = fold_step_into_depth_patch(
                    l_idx,
                    free_neurons[l_idx].clone(),
                    &step_fit,
                    dd_h,
                    rank,
                    slope,
                    threshold,
                    g,
                )?;
                model
                    .depth
                    .apply_layer_patch_from_base(&host_base, &lp)
                    .map_err(|e| format!("apply dd layer patch: {e}"))?;
                Some(lp)
            } else {
                model
                    .depth
                    .restore_weights(&pre_layer_backup)
                    .map_err(|e| format!("restore layer backup: {e}"))?;
                None
            };
            let (kv, kp) = eval_dd_val(model)?;
            let obj = kv + 0.5 * kp;
            if g == 0.0 {
                best_obj = obj;
                best_kl = kv;
                best_plain = kp;
            } else if kp <= 0.12 && obj < best_obj - 1e-5 {
                best_obj = obj;
                best_g = g;
                best_kl = kv;
                best_plain = kp;
                best_patch = lp_opt;
            }
        }

        if let Some(lp) = best_patch {
            model
                .depth
                .apply_layer_patch_from_base(&host_base, &lp)
                .map_err(|e| format!("commit dd layer patch: {e}"))?;
            cur_val_kl = best_kl;
            kept_patches.push(lp);
        } else {
            model
                .depth
                .restore_weights(&pre_layer_backup)
                .map_err(|e| format!("restore layer backup: {e}"))?;
        }
        eprintln!(
            "  [DD L{l_idx}] exp_val={:+.3} lam={} p95_plain={:?} -> best_g={:.2} | KL12 {:.4}->{:.4} (plain_drift={:.4}) [reused_codes={}/{}]",
            diag.explained_val,
            diag.best_lambda,
            diag.route_score_unrouted_p95
                .map(|v| (v * 100.0).round() / 100.0),
            best_g,
            base_val_kl,
            best_kl,
            best_plain,
            reused_codes,
            fit_pairs.len(),
        );
    }

    let (final_val_kl, final_plain_kl) = eval_dd_val(model)?;
    let red_pct = if base_val_kl > 1e-8 {
        100.0 * (1.0 - final_val_kl / base_val_kl)
    } else {
        0.0
    };
    model
        .depth
        .restore_weights(&base_depth)
        .map_err(|e| format!("restore frozen M_0 depth: {e}"))?;

    if kept_patches.is_empty() {
        eprintln!(
            "[channel-A: DepthDecoder] Honest gamma=0 auto-reject ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        return Ok((
            ChannelOutcome {
                attempted: true,
                gamma: 0.0,
                kept_steps_or_layers: 0,
                val_kl_before: base_val_kl,
                val_kl_after: final_val_kl,
                val_kl_reduction_pct: 0.0,
                plain_kl_drift: 0.0,
                artifact_dir: None,
            },
            None,
        ));
    }

    let max_gamma = kept_patches.iter().map(|p| p.gamma).fold(0.0_f32, f32::max);
    let patch = DepthInplacePatch {
        hidden_size: dd_h,
        intermediate_size: dd_inter,
        num_layers: n_dd,
        layers: kept_patches,
        metadata: json!({
            "val_kl12_before": base_val_kl,
            "val_kl12_after": final_val_kl,
            "val_kl12_reduction_pct": red_pct,
            "plain_kl12_drift": final_plain_kl,
        }),
    };
    let patch_dir = round_dir.join("depth_patch");
    patch
        .save(&patch_dir)
        .map_err(|e| format!("save depth patch: {e}"))?;
    eprintln!(
        "[channel-A: DepthDecoder] Kept {}/{} layers | KL12 {:.4}->{:.4} ({:+.2}%) | plain_drift={:.4} | {:.1}s",
        patch.layers.len(),
        n_dd,
        base_val_kl,
        final_val_kl,
        red_pct,
        final_plain_kl,
        t0.elapsed().as_secs_f64()
    );

    Ok((
        ChannelOutcome {
            attempted: true,
            gamma: max_gamma,
            kept_steps_or_layers: patch.layers.len(),
            val_kl_before: base_val_kl,
            val_kl_after: final_val_kl,
            val_kl_reduction_pct: red_pct,
            plain_kl_drift: final_plain_kl,
            artifact_dir: Some(patch_dir.display().to_string()),
        },
        Some(patch),
    ))
}

/// Channel B: 36-step `LoopLFM3` post-`post_ffn_norm` `ReKeyBank` (`rekey-lfm3-v1`) fitted from `M_0`
/// over cumulative `VerifiedGapEntry` pairs AND pre-tokenized `TurnPolicy` / `CollapsedZeroShot`
/// trajectories weighted by Score-Centered positive group advantages.
#[allow(clippy::too_many_arguments)]
fn fit_rekey_channel_from_m0(
    model: &mut OmniModel,
    cfg: &DualLoopConfig,
    corpus: &VerifiedCorpus,
    r2t2: &R2T2Verifier,
    asr_num_all: &[AsrNumberItem],
    asr_pause_all: &[AsrPauseItem],
    vis_script_all: &[ScriptAuthoringItem],
    vis_read_all: &[VisualReadingItem],
    vis_prot_all: &[VisualProtectionItem],
    ext_audio_dir: &Path,
    scene_cache_dir: &Path,
    round_dir: &Path,
    stop: &AtomicBool,
) -> Result<(ChannelOutcome, Option<ReKeyBankHost>), String> {
    let verified_text_gaps: Vec<_> = corpus
        .cumulative_gaps()
        .iter()
        .filter(|v| {
            matches!(
                v.modality,
                LoopModality::SpeechAsr | LoopModality::VisualScript | LoopModality::VisualReading
            )
        })
        .collect();
    let pretokenized = corpus.pretokenized_traces();
    if verified_text_gaps.is_empty() && pretokenized.is_empty() {
        return Ok((ChannelOutcome::default(), None));
    }

    let t0 = Instant::now();
    let all_steps = model.text.unrolled_steps();
    let step_ids: Vec<usize> = all_steps.iter().map(|s| s.step_idx).collect();
    let hidden = model.text.hidden_size();
    eprintln!(
        "[channel-B: LoopLFM3 ReKeyBank] Fitting {} unrolled steps from frozen M_0 on {} cumulative gaps + {} pre-tokenized traces (rank={})...",
        all_steps.len(),
        verified_text_gaps.len(),
        pretokenized.len(),
        cfg.lm_rank
    );

    // 1. Balanced round-robin selection across admitted families from cumulative VerifiedGap pool
    let mut by_fam: std::collections::BTreeMap<&str, Vec<_>> = std::collections::BTreeMap::new();
    for &v in &verified_text_gaps {
        by_fam.entry(v.family_id.as_str()).or_default().push(v);
    }
    let mut selected_text_gaps = Vec::new();
    let max_fit_pairs = 24usize;
    let mut cursor = 0usize;
    while selected_text_gaps.len() < max_fit_pairs {
        let mut added = false;
        for items in by_fam.values() {
            if let Some(&v) = items.get(cursor) {
                selected_text_gaps.push(v);
                added = true;
                if selected_text_gaps.len() >= max_fit_pairs {
                    break;
                }
            }
        }
        if !added {
            break;
        }
        cursor += 1;
    }

    let mut fit_pairs: Vec<TextPairForReKey> = Vec::new();
    for v in selected_text_gaps {
        let target_text = v.payload["target_text"].as_str().unwrap_or_default();
        if target_text.is_empty() {
            continue;
        }
        let target_tokens = model
            .tokenizer
            .encode(target_text)
            .map_err(|e| format!("encode target: {e}"))?;
        if target_tokens.is_empty() {
            continue;
        }
        let s_sys = v.payload["student_system"].as_str();
        let s_user = v.payload["student_user_text"].as_str().unwrap_or_default();
        let t_user = v.payload["teacher_user_text"].as_str().unwrap_or_default();
        if s_user.is_empty() || t_user.is_empty() {
            continue;
        }
        let mut media_parts = Vec::new();
        if let Some(ap) = v.payload["audio_path"].as_str() {
            if Path::new(ap).is_file() {
                media_parts.push(InputPart::Audio(
                    std::fs::read(ap).map_err(|e| e.to_string())?,
                ));
            }
        }
        if let Some(ip) = v.payload["image_path"].as_str() {
            if Path::new(ip).is_file() {
                media_parts.push(InputPart::Image(
                    std::fs::read(ip).map_err(|e| e.to_string())?,
                ));
            }
        }
        let build_msgs =
            |u_txt: &str, has_audio: bool, has_image: bool| -> Vec<serde_json::Value> {
                let mut content = Vec::new();
                if has_audio {
                    content.push(json!({"type": "audio"}));
                }
                if has_image {
                    content.push(json!({"type": "image"}));
                }
                content.push(json!({"type": "text", "text": u_txt}));
                let mut msgs = Vec::new();
                if let Some(sys) = s_sys {
                    msgs.push(json!({"role": "system", "content": sys}));
                }
                msgs.push(json!({"role": "user", "content": content}));
                msgs
            };
        let has_audio = media_parts.iter().any(|p| matches!(p, InputPart::Audio(_)));
        let has_image = media_parts.iter().any(|p| matches!(p, InputPart::Image(_)));
        fit_pairs.push(TextPairForReKey {
            row_id: format!("{}:{}", v.family_id, v.item_id),
            student_messages: build_msgs(s_user, has_audio, has_image),
            teacher_messages: build_msgs(t_user, has_audio, has_image),
            media_parts,
            target_tokens,
        });
    }
    if fit_pairs.is_empty() && pretokenized.is_empty() {
        return Ok((ChannelOutcome::default(), None));
    }

    // 2. Capture exact telescopic ReGap across all 36 unrolled steps on frozen M_0
    let mut gaps_by_step: HashMap<usize, Vec<(StepGapRecord, f64)>> = HashMap::new();
    let mut route_x_by_step: HashMap<usize, Vec<f32>> = HashMap::new();
    let mut route_cls_by_step: HashMap<usize, Vec<u8>> = HashMap::new();
    let mut exactness_max: Option<f32> = None;

    for (idx, pair) in fit_pairs.iter().enumerate() {
        let mut prepared_media = Vec::new();
        for p in &pair.media_parts {
            match p {
                InputPart::Audio(bytes) => {
                    let pcm = omni_lfm3::media_io::decode_audio_bytes(bytes, stop)
                        .map_err(|e| format!("decode audio: {e}"))?;
                    prepared_media.push(
                        model
                            .prepare_audio(&pcm, 16_000)
                            .map_err(|e| format!("prepare audio: {e}"))?,
                    );
                }
                InputPart::Image(bytes) => {
                    prepared_media.push(
                        model
                            .prepare_image(bytes)
                            .map_err(|e| format!("prepare image: {e}"))?,
                    );
                }
                _ => {}
            }
        }
        let s_prompt = model
            .prepare_prompt(&pair.student_messages, None, &prepared_media)
            .map_err(|e| format!("prepare student prompt: {e}"))?;
        let t_prompt = model
            .prepare_prompt(&pair.teacher_messages, None, &prepared_media)
            .map_err(|e| format!("prepare teacher prompt: {e}"))?;
        let target_emb = model
            .text
            .embed_tokens(&pair.target_tokens)
            .map_err(|e| format!("embed target: {e}"))?;
        let s_full = Tensor::cat(vec![s_prompt.embeddings, target_emb.clone()], 1);
        let t_full = Tensor::cat(vec![t_prompt.embeddings, target_emb], 1);

        let cap = model
            .text
            .capture_regap_pair(
                s_full.clone(),
                s_prompt.ids.len(),
                t_full,
                t_prompt.ids.len(),
                cfg.tail_positions,
                &step_ids,
                idx == 0,
            )
            .map_err(|e| format!("capture_regap_pair: {e}"))?;
        if let Some(ex) = cap.exact_max_abs_diff {
            exactness_max = Some(ex);
        }
        for &sid in &step_ids {
            if let (Some(u), Some(j)) = (cap.mlpin_by_step.get(&sid), cap.gap_by_step.get(&sid)) {
                gaps_by_step.entry(sid).or_default().push((
                    StepGapRecord {
                        row_id: pair.row_id.clone(),
                        tail_len: cap.tail_len,
                        mlpin: u.clone(),
                        gap: j.clone(),
                    },
                    1.0,
                ));
            }
        }
        // Route capture (class 0=ctx, 1=routed_stream)
        let rc = model
            .text
            .capture_route_inputs(
                s_full,
                s_prompt.ids.len(),
                cfg.tail_positions,
                true,
                &step_ids,
            )
            .map_err(|e| format!("capture_route_inputs routed: {e}"))?;
        for &sid in &step_ids {
            if let Some(x) = rc.mlpin_by_step.get(&sid) {
                route_x_by_step.entry(sid).or_default().extend_from_slice(x);
                route_cls_by_step
                    .entry(sid)
                    .or_default()
                    .extend_from_slice(&rc.classes);
            }
        }
    }

    // 2b. Capture exact token-ID paired TurnPolicy / CollapsedZeroShot traces with zero retokenization!
    for tr in pretokenized.iter().take(24) {
        if tr.student_prompt_token_ids.is_empty()
            || tr.teacher_prompt_token_ids.is_empty()
            || tr.response_token_ids.is_empty()
        {
            continue;
        }
        let s_p_emb = model
            .text
            .embed_tokens(&tr.student_prompt_token_ids)
            .map_err(|e| format!("embed trace student prompt: {e}"))?;
        let t_p_emb = model
            .text
            .embed_tokens(&tr.teacher_prompt_token_ids)
            .map_err(|e| format!("embed trace teacher prompt: {e}"))?;
        let resp_emb = model
            .text
            .embed_tokens(&tr.response_token_ids)
            .map_err(|e| format!("embed trace response: {e}"))?;
        let s_full = Tensor::cat(vec![s_p_emb, resp_emb.clone()], 1);
        let t_full = Tensor::cat(vec![t_p_emb, resp_emb], 1);

        let cap = model
            .text
            .capture_regap_pair(
                s_full.clone(),
                tr.student_prompt_token_ids.len(),
                t_full,
                tr.teacher_prompt_token_ids.len(),
                cfg.tail_positions,
                &step_ids,
                exactness_max.is_none(),
            )
            .map_err(|e| format!("capture_regap_pair trace {}: {e}", tr.trace_id))?;
        if let Some(ex) = cap.exact_max_abs_diff {
            exactness_max = Some(ex);
        }
        let w = tr.regression_weight();
        for &sid in &step_ids {
            if let (Some(u), Some(j)) = (cap.mlpin_by_step.get(&sid), cap.gap_by_step.get(&sid)) {
                gaps_by_step.entry(sid).or_default().push((
                    StepGapRecord {
                        row_id: format!("trace:{}", tr.trace_id),
                        tail_len: cap.tail_len,
                        mlpin: u.clone(),
                        gap: j.clone(),
                    },
                    w,
                ));
            }
        }
        let rc = model
            .text
            .capture_route_inputs(
                s_full,
                tr.student_prompt_token_ids.len(),
                cfg.tail_positions,
                true,
                &step_ids,
            )
            .map_err(|e| format!("capture_route_inputs trace {}: {e}", tr.trace_id))?;
        for &sid in &step_ids {
            if let Some(x) = rc.mlpin_by_step.get(&sid) {
                route_x_by_step.entry(sid).or_default().extend_from_slice(x);
                route_cls_by_step
                    .entry(sid)
                    .or_default()
                    .extend_from_slice(&rc.classes);
            }
        }
    }

    // 3. Capture unrouted protection stream (class 2: general text QA + general visual QA)
    let mut prot_val_items: Vec<(Tensor<3>, usize)> = Vec::new();
    for &(id, q, ans_list) in TEXT_PROTECTION_QA {
        let msgs = vec![json!({"role": "user", "content": [{"type": "text", "text": q}]})];
        let prompt = model
            .prepare_prompt(&msgs, None, &[])
            .map_err(|e| format!("prepare prot text {id}: {e}"))?;
        let ans_ids = model
            .tokenizer
            .encode(ans_list[0])
            .map_err(|e| format!("encode prot ans: {e}"))?;
        let full = Tensor::cat(
            vec![
                prompt.embeddings,
                model
                    .text
                    .embed_tokens(&ans_ids)
                    .map_err(|e| format!("embed prot: {e}"))?,
            ],
            1,
        );
        let rc = model
            .text
            .capture_route_inputs(
                full.clone(),
                prompt.ids.len(),
                cfg.tail_positions,
                false,
                &step_ids,
            )
            .map_err(|e| format!("capture_route_inputs prot text: {e}"))?;
        for &sid in &step_ids {
            if let Some(x) = rc.mlpin_by_step.get(&sid) {
                route_x_by_step.entry(sid).or_default().extend_from_slice(x);
                route_cls_by_step
                    .entry(sid)
                    .or_default()
                    .extend_from_slice(&rc.classes);
            }
        }
        prot_val_items.push((full, prompt.ids.len().saturating_sub(1)));
    }
    for item in vis_prot_all.iter().take(4) {
        let png_path = scene_cache_dir.join(format!("{}.png", item.item_id));
        if !png_path.is_file() {
            continue;
        }
        let png_bytes = std::fs::read(&png_path).map_err(|e| e.to_string())?;
        let img = model
            .prepare_image(&png_bytes)
            .map_err(|e| format!("prepare prot image: {e}"))?;
        let msgs = vec![
            json!({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": item.question_text}]}),
        ];
        let prompt = model
            .prepare_prompt(&msgs, None, &[img])
            .map_err(|e| format!("prepare prot vis prompt: {e}"))?;
        let ans_ids = model
            .tokenizer
            .encode(&item.expected_answer)
            .map_err(|e| format!("encode prot vis ans: {e}"))?;
        let full = Tensor::cat(
            vec![
                prompt.embeddings,
                model
                    .text
                    .embed_tokens(&ans_ids)
                    .map_err(|e| format!("embed prot vis: {e}"))?,
            ],
            1,
        );
        let rc = model
            .text
            .capture_route_inputs(
                full.clone(),
                prompt.ids.len(),
                cfg.tail_positions,
                false,
                &step_ids,
            )
            .map_err(|e| format!("capture_route_inputs prot vis: {e}"))?;
        for &sid in &step_ids {
            if let Some(x) = rc.mlpin_by_step.get(&sid) {
                route_x_by_step.entry(sid).or_default().extend_from_slice(x);
                route_cls_by_step
                    .entry(sid)
                    .or_default()
                    .extend_from_slice(&rc.classes);
            }
        }
        prot_val_items.push((full, prompt.ids.len().saturating_sub(1)));
    }

    // 4. Parallel closed-form solve across all 36 unrolled steps using Apple Accelerate BLAS/LAPACK
    // (falls back cleanly to multi-threaded pure Rust off macOS)
    let capture_s = t0.elapsed().as_secs_f64();
    let slope = 8.0_f32;
    let threshold = 0.30_f32;
    let opts = FitReKeyOptions {
        rank: cfg.lm_rank.min(hidden),
        lambdas: vec![0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
        key_ridge: 0.1,
        slope,
        threshold,
        n_folds: 5,
        val_fold: 0,
        use_route_key: true,
    };

    let dev = model
        .text
        .embed_tokens(&[0])
        .map_err(|e| format!("{e}"))?
        .device();
    let solve_t0 = Instant::now();
    let jobs: Vec<(
        omni_lfm3::UnrolledStep,
        Vec<StepGapRecord>,
        Option<Vec<f64>>,
        StepRouteBatch,
    )> = all_steps
        .iter()
        .filter_map(|st| {
            let g_weighted = gaps_by_step.get(&st.step_idx)?;
            let rx = route_x_by_step.get(&st.step_idx)?;
            let rc = route_cls_by_step.get(&st.step_idx)?;
            let raw_recs: Vec<StepGapRecord> = g_weighted.iter().map(|(r, _)| r.clone()).collect();
            let weights: Vec<f64> = g_weighted.iter().map(|(_, w)| *w).collect();
            let g_sub = subsample_gap_records(&raw_recs, hidden, 512);
            let (rx_sub, rc_sub) = subsample_route_rows(rx, rc, hidden, 512);
            let has_non_unit_weight = weights.iter().any(|&w| (w - 1.0).abs() > 1e-6);
            Some((
                *st,
                g_sub,
                has_non_unit_weight.then_some(weights),
                StepRouteBatch {
                    hidden,
                    mlpin: rx_sub,
                    classes: rc_sub,
                },
            ))
        })
        .collect();
    let solved = fit_rekey_steps_parallel_weighted(&jobs, hidden, &opts)?;
    let solve_s = solve_t0.elapsed().as_secs_f64();
    let mut fitted_steps: Vec<ReKeyStepHost> = Vec::new();
    let mut step_diags = Vec::with_capacity(solved.len());
    for (host, diag) in solved {
        if diag.explained_val > 0.02 {
            fitted_steps.push(host);
        }
        step_diags.push(diag);
    }

    let mean_exp = if step_diags.is_empty() {
        0.0
    } else {
        step_diags.iter().map(|d| d.explained_val).sum::<f64>() / step_diags.len() as f64
    };
    let mean_p95 = {
        let vals: Vec<f64> = step_diags
            .iter()
            .filter_map(|d| d.route_score_unrouted_p95)
            .collect();
        if vals.is_empty() {
            None
        } else {
            Some(vals.iter().sum::<f64>() / vals.len() as f64)
        }
    };
    eprintln!(
        "  [ReKey solve] kept {}/{} steps (exp_val>0.02) | mean_exp={:+.3} | prot_p95={:?} | exact_diff={:?} | capture={capture_s:.1}s solve={solve_s:.2}s",
        fitted_steps.len(),
        all_steps.len(),
        mean_exp,
        mean_p95.map(|v| (v * 100.0).round() / 100.0),
        exactness_max,
    );
    if fitted_steps.is_empty() {
        return Ok((
            ChannelOutcome {
                attempted: true,
                gamma: 0.0,
                kept_steps_or_layers: 0,
                ..Default::default()
            },
            None,
        ));
    }

    // 5. Build disjoint Val KL pairs with GPU-resident teacher log-probs (zero multi-MB vocab downloads!)
    let kl_t0 = Instant::now();
    let has_family = |fid: &str| -> bool {
        verified_text_gaps.iter().any(|v| v.family_id == fid)
            || pretokenized.iter().any(|t| t.family_id == fid)
    };
    let mut val_kl_items: Vec<(&'static str, Tensor<3>, usize, Tensor<2>)> = Vec::new();
    // Add disjoint visual reading Val items if visual gaps exist
    if has_family("visual_spatial_reading") {
        for item in vis_read_all
            .iter()
            .filter(|i| i.split == Split::Val)
            .take(4)
        {
            let png = scene_cache_dir.join(format!("{}_base.png", item.item_id));
            if !png.is_file() {
                continue;
            }
            let bytes = std::fs::read(&png).map_err(|e| e.to_string())?;
            let img = model.prepare_image(&bytes).map_err(|e| format!("{e}"))?;
            let renderer = FormaSandboxRenderer::new(FormaSandboxConfig {
                forma_bin: cfg.forma_bin.clone(),
                ..Default::default()
            });
            let ren = renderer.render_and_extract(&item.base_script, item.base_view, &png)?;
            let Some(ans) = expected_visual_answer(&ren.truth, item.question_kind) else {
                continue;
            };
            let ans_ids = model.tokenizer.encode(&ans).map_err(|e| format!("{e}"))?;
            let s_msgs = vec![
                json!({"role": "system", "content": "Answer concisely."}),
                json!({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": item.question_text}]}),
            ];
            let t_user = format!(
                "Verified 3D scene geometry truth (from Forma renderer): {}\n{}",
                ren.truth.to_privileged_context(),
                item.question_text
            );
            let t_msgs = vec![
                json!({"role": "system", "content": "Answer concisely."}),
                json!({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t_user}]}),
            ];
            let s_p = model
                .prepare_prompt(&s_msgs, None, &[img])
                .map_err(|e| format!("{e}"))?;
            let img2 = model.prepare_image(&bytes).map_err(|e| format!("{e}"))?;
            let t_p = model
                .prepare_prompt(&t_msgs, None, &[img2])
                .map_err(|e| format!("{e}"))?;
            let a_emb = model
                .text
                .embed_tokens(&ans_ids)
                .map_err(|e| format!("{e}"))?;
            let s_full = Tensor::cat(vec![s_p.embeddings, a_emb.clone()], 1);
            let t_full = Tensor::cat(vec![t_p.embeddings, a_emb], 1);
            let t_lp = model
                .text
                .forward_embeddings_logp_tensor(t_full, t_p.ids.len().saturating_sub(1))
                .map_err(|e| format!("val teacher logp: {e}"))?;
            val_kl_items.push((
                "visual_spatial_reading",
                s_full,
                s_p.ids.len().saturating_sub(1),
                t_lp,
            ));
        }
    }
    // Add disjoint visual script Val items if script gaps exist
    if has_family("visual_script_authoring") {
        for item in vis_script_all
            .iter()
            .filter(|i| i.split == Split::Val)
            .take(4)
        {
            let target_str = format!("```forma\n{}\n```", item.reference_script);
            let ans_ids = model
                .tokenizer
                .encode(&target_str)
                .map_err(|e| format!("{e}"))?;
            let s_msgs = vec![
                json!({"role": "system", "content": "Respond with valid Forma-Pipe code only."}),
                json!({"role": "user", "content": [{"type": "text", "text": item.prompt_text}]}),
            ];
            let t_user = format!(
                "Exact Forma-Pipe template satisfying the spec:\n```forma\n{}\n```\n\nOutput this exact valid Forma-Pipe script inside a ```forma block.\n{}",
                item.reference_script, item.prompt_text
            );
            let t_msgs = vec![
                json!({"role": "system", "content": "Respond with valid Forma-Pipe code only."}),
                json!({"role": "user", "content": [{"type": "text", "text": t_user}]}),
            ];
            let s_p = model
                .prepare_prompt(&s_msgs, None, &[])
                .map_err(|e| format!("{e}"))?;
            let t_p = model
                .prepare_prompt(&t_msgs, None, &[])
                .map_err(|e| format!("{e}"))?;
            let a_emb = model
                .text
                .embed_tokens(&ans_ids)
                .map_err(|e| format!("{e}"))?;
            let s_full = Tensor::cat(vec![s_p.embeddings, a_emb.clone()], 1);
            let t_full = Tensor::cat(vec![t_p.embeddings, a_emb], 1);
            let t_lp = model
                .text
                .forward_embeddings_logp_tensor(t_full, t_p.ids.len().saturating_sub(1))
                .map_err(|e| format!("val script teacher logp: {e}"))?;
            val_kl_items.push((
                "visual_script_authoring",
                s_full,
                s_p.ids.len().saturating_sub(1),
                t_lp,
            ));
        }
    }
    // Add disjoint ASR number / pause Val items if ASR gaps exist
    if has_family("asr_number_plus_one") {
        for item in asr_num_all.iter().filter(|i| i.split == Split::Val).take(4) {
            let wav = ext_audio_dir.join(format!("{}_num_{}.wav", item.item_id, item.number));
            if !wav.is_file() {
                continue;
            }
            let Ok(transcript) = r2t2.transcribe_zh(&wav) else {
                continue;
            };
            if transcript.is_empty() {
                continue;
            }
            let bytes = std::fs::read(&wav).map_err(|e| e.to_string())?;
            let pcm = omni_lfm3::media_io::decode_audio_bytes(&bytes, stop)
                .map_err(|e| format!("{e}"))?;
            let a1 = model
                .prepare_audio(&pcm, 16_000)
                .map_err(|e| format!("{e}"))?;
            let a2 = model
                .prepare_audio(&pcm, 16_000)
                .map_err(|e| format!("{e}"))?;
            let ans_ids = model
                .tokenizer
                .encode(&item.expected_answer.to_string())
                .map_err(|e| format!("{e}"))?;
            let s_msgs = vec![
                json!({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": ASR_NUMBER_PROMPT}]}),
            ];
            let tp = format_r2t2_teacher_prompt(
                "asr_number_plus_one",
                None,
                ASR_NUMBER_PROMPT,
                &transcript,
            );
            let t_msgs = vec![
                json!({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": tp.user_text}]}),
            ];
            let s_p = model
                .prepare_prompt(&s_msgs, None, &[a1])
                .map_err(|e| format!("{e}"))?;
            let t_p = model
                .prepare_prompt(&t_msgs, None, &[a2])
                .map_err(|e| format!("{e}"))?;
            let a_emb = model
                .text
                .embed_tokens(&ans_ids)
                .map_err(|e| format!("{e}"))?;
            let s_full = Tensor::cat(vec![s_p.embeddings, a_emb.clone()], 1);
            let t_full = Tensor::cat(vec![t_p.embeddings, a_emb], 1);
            let t_lp = model
                .text
                .forward_embeddings_logp_tensor(t_full, t_p.ids.len().saturating_sub(1))
                .map_err(|e| format!("val asr teacher logp: {e}"))?;
            val_kl_items.push((
                "asr_number_plus_one",
                s_full,
                s_p.ids.len().saturating_sub(1),
                t_lp,
            ));
        }
    }
    if has_family("asr_pause_contrast") {
        for item in asr_pause_all
            .iter()
            .filter(|i| i.split == Split::Val)
            .take(3)
        {
            for (suffix, ans_str) in [("paused", "有停顿"), ("nopause", "无停顿")] {
                let wav = ext_audio_dir.join(format!("{}_{}.wav", item.item_id, suffix));
                if !wav.is_file() {
                    continue;
                }
                let (samples, sr) = read_wav_mono_f32(&wav)?;
                let ac = analyze_acoustics(&samples, sr, true);
                let (cmp, verdict) = if ac.max_internal_pause_ms >= 450.0 {
                    ("超过", "有停顿")
                } else {
                    ("低于", "无停顿")
                };
                let bytes = std::fs::read(&wav).map_err(|e| e.to_string())?;
                let pcm = omni_lfm3::media_io::decode_audio_bytes(&bytes, stop)
                    .map_err(|e| format!("{e}"))?;
                let a1 = model
                    .prepare_audio(&pcm, 16_000)
                    .map_err(|e| format!("{e}"))?;
                let a2 = model
                    .prepare_audio(&pcm, 16_000)
                    .map_err(|e| format!("{e}"))?;
                let ans_ids = model
                    .tokenizer
                    .encode(ans_str)
                    .map_err(|e| format!("{e}"))?;
                let s_msgs = vec![
                    json!({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": ASR_PAUSE_PROMPT}]}),
                ];
                let t_user = format!(
                    "声学停顿检测工具测量结果：最大句内静音时长为 {:.0} 毫秒，{cmp} 450 毫秒阈值，判定结论：{verdict}。请严格只回答「{verdict}」。\n{ASR_PAUSE_PROMPT}",
                    ac.max_internal_pause_ms
                );
                let t_msgs = vec![
                    json!({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": t_user}]}),
                ];
                let s_p = model
                    .prepare_prompt(&s_msgs, None, &[a1])
                    .map_err(|e| format!("{e}"))?;
                let t_p = model
                    .prepare_prompt(&t_msgs, None, &[a2])
                    .map_err(|e| format!("{e}"))?;
                let a_emb = model
                    .text
                    .embed_tokens(&ans_ids)
                    .map_err(|e| format!("{e}"))?;
                let s_full = Tensor::cat(vec![s_p.embeddings, a_emb.clone()], 1);
                let t_full = Tensor::cat(vec![t_p.embeddings, a_emb], 1);
                let t_lp = model
                    .text
                    .forward_embeddings_logp_tensor(t_full, t_p.ids.len().saturating_sub(1))
                    .map_err(|e| format!("val pause teacher logp: {e}"))?;
                val_kl_items.push((
                    "asr_pause_contrast",
                    s_full,
                    s_p.ids.len().saturating_sub(1),
                    t_lp,
                ));
            }
        }
    }

    if val_kl_items.is_empty() {
        return Ok((
            ChannelOutcome {
                attempted: true,
                ..Default::default()
            },
            None,
        ));
    }

    // Precompute unmodified protection GPU log-probs
    let mut prot_base_lps: Vec<Tensor<2>> = Vec::with_capacity(prot_val_items.len());
    for (emb, start) in &prot_val_items {
        let lp = model
            .text
            .forward_embeddings_logp_tensor(emb.clone(), *start)
            .map_err(|e| format!("prot base logp: {e}"))?;
        prot_base_lps.push(lp);
    }

    let lc = model.text.loop_adapter_config();
    let cfg_host = ReKeyConfig {
        format: REKEY_FORMAT_NAME.into(),
        version: REKEY_FORMAT_VERSION,
        base_model_type: "lfm3_omni".into(),
        hidden_size: hidden,
        num_hidden_layers: model.text.text_config().num_hidden_layers,
        core_start: lc.map_or(0, |c| c.core_start),
        core_end: lc.map_or(0, |c| c.core_end),
        loop_depth: model.text.active_depth(),
        rank: opts.rank,
        slope,
        threshold,
        unit_gate_scale: unit_gate_scale(slope, threshold),
        gamma: 0.0,
        steps: fitted_steps.iter().map(|s| s.step).collect(),
        weights_file: "rekey.safetensors".into(),
        weights_sha256: "0".repeat(64),
        metadata: json!({
            "mean_explained_val": mean_exp,
            "prot_route_p95": mean_p95,
            "telescopic_exact_max_abs_diff": exactness_max,
        }),
    };
    let mut host_bank = ReKeyBankHost {
        config: cfg_host,
        steps: fitted_steps,
    };

    let dev_bank = host_bank
        .to_device(&dev)
        .map_err(|e| format!("upload rekey bank: {e}"))?;
    model
        .text
        .install_rekey_bank(dev_bank)
        .map_err(|e| format!("install rekey bank: {e}"))?;

    // 6. Family-balanced held-out KL line search over gamma with hard protection drift guard!
    let gammas = [0.0_f32, 0.35, 0.7, 1.0, 1.35, 1.75];
    let mut base_kl = 0.0_f64;
    let mut best_g = 0.0_f32;
    let mut best_obj = f64::INFINITY;
    let mut best_kl = 0.0_f64;
    let mut best_prot = 0.0_f64;

    for &g in &gammas {
        model
            .text
            .set_rekey_gamma(g)
            .map_err(|e| format!("set gamma: {e}"))?;
        let mut by_fam_kl: HashMap<&str, Vec<f64>> = HashMap::new();
        for (fam, emb, start, t_lp) in &val_kl_items {
            let s_lp = model
                .text
                .forward_embeddings_logp_tensor(emb.clone(), *start)
                .map_err(|e| format!("eval rekey val logp: {e}"))?;
            by_fam_kl
                .entry(*fam)
                .or_default()
                .push(mean_kl_logp_tensors(t_lp, &s_lp).map_err(|e| format!("gpu kl val: {e}"))?);
        }
        let mut p_kls = Vec::with_capacity(prot_val_items.len());
        for (i, (emb, start)) in prot_val_items.iter().enumerate() {
            let s_lp = model
                .text
                .forward_embeddings_logp_tensor(emb.clone(), *start)
                .map_err(|e| format!("eval rekey prot logp: {e}"))?;
            p_kls.push(
                mean_kl_logp_tensors(&prot_base_lps[i], &s_lp)
                    .map_err(|e| format!("gpu kl prot: {e}"))?,
            );
        }
        // Equal weight per admitted family so multi-token scripts and 1-token ASR share voice equally
        let fam_means: Vec<f64> = by_fam_kl
            .values()
            .filter(|xs| !xs.is_empty())
            .map(|xs| xs.iter().sum::<f64>() / xs.len() as f64)
            .collect();
        let kv = fam_means.iter().sum::<f64>() / fam_means.len().max(1) as f64;
        let kp = p_kls.iter().sum::<f64>() / p_kls.len().max(1) as f64;
        let obj = kv + 0.5 * kp;
        if g == 0.0 {
            base_kl = kv;
            best_obj = obj;
            best_kl = kv;
            best_prot = kp;
        } else if kp <= 0.05 && obj < best_obj - 1e-5 {
            best_obj = obj;
            best_g = g;
            best_kl = kv;
            best_prot = kp;
        }
    }
    model.text.clear_rekey_bank();

    let red_pct = if base_kl > 1e-8 {
        100.0 * (1.0 - best_kl / base_kl)
    } else {
        0.0
    };
    if best_g == 0.0 {
        eprintln!(
            "[channel-B: ReKeyBank] Honest gamma=0 auto-reject (val_kl={base_kl:.4}, {:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        return Ok((
            ChannelOutcome {
                attempted: true,
                gamma: 0.0,
                kept_steps_or_layers: 0,
                val_kl_before: base_kl,
                val_kl_after: base_kl,
                val_kl_reduction_pct: 0.0,
                plain_kl_drift: 0.0,
                artifact_dir: None,
            },
            None,
        ));
    }

    host_bank.config.gamma = best_g;
    let rk_dir = round_dir.join("rekey");
    host_bank
        .save(&rk_dir)
        .map_err(|e| format!("save rekey-lfm3-v1: {e}"))?;
    eprintln!(
        "[channel-B: ReKeyBank] Kept {} steps | best_g={:.2} | KL {:.4}->{:.4} ({:+.2}%) | prot_drift={:.4} | val_kl={:.1}s total={:.1}s",
        host_bank.steps.len(),
        best_g,
        base_kl,
        best_kl,
        red_pct,
        best_prot,
        kl_t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );

    Ok((
        ChannelOutcome {
            attempted: true,
            gamma: best_g,
            kept_steps_or_layers: host_bank.steps.len(),
            val_kl_before: base_kl,
            val_kl_after: best_kl,
            val_kl_reduction_pct: red_pct,
            plain_kl_drift: best_prot,
            artifact_dir: Some(rk_dir.display().to_string()),
        },
        Some(host_bank),
    ))
}

/// Channel C: Vision `View edit` (area-preserving `patchifier` box resample + `ImageConfig` and
/// `VideoConfig` scaling) evaluated on `Split::Val` visual reading + counterfactuals + protection
/// under `FinaleCostPolicy.max_vision_token_budget`.
#[allow(clippy::too_many_arguments)]
fn fit_view_channel_from_m0(
    model: &mut OmniModel,
    cfg: &DualLoopConfig,
    catalog: &HarnessCatalog,
    corpus: &VerifiedCorpus,
    renderer: &FormaSandboxRenderer,
    vis_read_all: &[VisualReadingItem],
    vis_prot_all: &[VisualProtectionItem],
    scene_cache_dir: &Path,
    round_dir: &Path,
    stop: &AtomicBool,
) -> Result<(ChannelOutcome, Option<ViewEditSpec>), String> {
    let override_spec = catalog.active_view_override().cloned();
    if !cfg.enable_view_edit && override_spec.is_none() {
        return Ok((ChannelOutcome::default(), None));
    }
    let has_vis_gaps = corpus
        .cumulative_gaps()
        .iter()
        .any(|v| v.modality == LoopModality::VisualReading)
        || corpus
            .pretokenized_traces()
            .iter()
            .any(|t| t.modality == LoopModality::VisualReading)
        || override_spec.is_some();
    if !has_vis_gaps {
        return Ok((ChannelOutcome::default(), None));
    }

    let candidates: Vec<ViewEditSpec> = match override_spec {
        Some(s) => vec![s],
        None => vec![
            ViewEditSpec::new(8, 64, 512),
            ViewEditSpec::new(8, 128, 768),
        ],
    }
    .into_iter()
    .filter(|s| {
        s.validate().is_ok()
            && (s.max_image_tokens as f64) <= cfg.finale_cost_policy.max_vision_token_budget
    })
    .collect();
    if candidates.is_empty() {
        return Ok((
            ChannelOutcome {
                attempted: true,
                ..Default::default()
            },
            None,
        ));
    }

    let val_items: Vec<&VisualReadingItem> = vis_read_all
        .iter()
        .filter(|i| i.split == Split::Val)
        .collect();
    if val_items.is_empty() {
        return Ok((ChannelOutcome::default(), None));
    }

    let eval_view_val =
        |m: &mut OmniModel, spec: Option<&ViewEditSpec>| -> Result<(f64, f64, f64), String> {
            let bundle = spec.cloned().map(|v| InternalizationBundle {
                depth: None,
                rekey: None,
                view: Some(v),
            });
            m.apply_internalization(bundle.as_ref())
                .map_err(|e| format!("apply view candidate: {e}"))?;

            let mut hits = 0usize;
            let mut total = 0usize;
            let mut vis_toks = 0usize;
            let mut vis_imgs = 0usize;

            for item in &val_items {
                let base_png = scene_cache_dir.join(format!("{}_base.png", item.item_id));
                let base_ren =
                    renderer.render_and_extract(&item.base_script, item.base_view, &base_png)?;
                let exp =
                    expected_visual_answer(&base_ren.truth, item.question_kind).unwrap_or_default();
                if let Ok(PreparedMedia::Image(t)) = m.prepare_image(&base_ren.png_bytes) {
                    vis_toks += t.dims()[0];
                    vis_imgs += 1;
                }
                let (txt, _) = generate_text_reply(
                    m,
                    Some("Answer concisely."),
                    &[
                        InputPart::Image(base_ren.png_bytes),
                        InputPart::Text(item.question_text.clone()),
                    ],
                    16,
                    stop,
                )?;
                let base_ok =
                    parse_visual_answer(&txt, item.question_kind).as_deref() == Some(exp.as_str());
                if base_ok {
                    hits += 1;
                }
                total += 1;

                let cf_ren = if item.question_kind == VisualQuestionKind::LeftmostColor {
                    let p = scene_cache_dir.join(format!("{}_rot180.png", item.item_id));
                    renderer.render_and_extract(&item.base_script, item.rot180_view, &p)?
                } else {
                    let p = scene_cache_dir.join(format!("{}_attr.png", item.item_id));
                    renderer.render_and_extract(&item.attr_cf_script, item.base_view, &p)?
                };
                let cf_exp =
                    expected_visual_answer(&cf_ren.truth, item.question_kind).unwrap_or_default();
                let (cf_txt, _) = generate_text_reply(
                    m,
                    Some("Answer concisely."),
                    &[
                        InputPart::Image(cf_ren.png_bytes),
                        InputPart::Text(item.question_text.clone()),
                    ],
                    16,
                    stop,
                )?;
                if base_ok
                    && parse_visual_answer(&cf_txt, item.question_kind).as_deref()
                        == Some(cf_exp.as_str())
                {
                    hits += 1;
                }
                total += 1;
            }

            let mut prot_ok = 0usize;
            for p_item in vis_prot_all {
                let png = scene_cache_dir.join(format!("{}.png", p_item.item_id));
                let bytes = std::fs::read(&png).map_err(|e| e.to_string())?;
                let (txt, _) = generate_text_reply(
                    m,
                    Some("Answer with one word."),
                    &[
                        InputPart::Image(bytes),
                        InputPart::Text(p_item.question_text.clone()),
                    ],
                    12,
                    stop,
                )?;
                if parse_visual_answer(&txt, VisualQuestionKind::LeftmostColor).as_deref()
                    == Some(p_item.expected_answer.as_str())
                {
                    prot_ok += 1;
                }
            }

            let val_err = 1.0 - (hits as f64 / total.max(1) as f64);
            let prot_acc = if vis_prot_all.is_empty() {
                1.0
            } else {
                prot_ok as f64 / vis_prot_all.len() as f64
            };
            let mean_vis_toks = if vis_imgs == 0 {
                0.0
            } else {
                vis_toks as f64 / vis_imgs as f64
            };
            Ok((val_err, prot_acc, mean_vis_toks))
        };

    let t0 = Instant::now();
    let (base_err, base_prot, base_toks) = eval_view_val(model, None)?;
    let mut best_err = base_err;
    let mut best_drift = 0.0_f64;
    let mut best_spec: Option<ViewEditSpec> = None;

    for cand in &candidates {
        let (c_err, c_prot, c_toks) = eval_view_val(model, Some(cand))?;
        let prot_drift = (base_prot - c_prot).max(0.0);
        if c_toks <= cfg.finale_cost_policy.max_vision_token_budget
            && prot_drift <= 0.02
            && c_err + 1e-6 < best_err
        {
            best_err = c_err;
            best_drift = prot_drift;
            best_spec = Some(cand.clone());
        }
        eprintln!(
            "  [ViewEdit patch={} max_tok={}] val_err {:.3}->{:.3} | prot_acc {:.2}->{:.2} | vis_toks {:.0}->{:.0}",
            cand.patch_size,
            cand.max_image_tokens,
            base_err,
            c_err,
            base_prot,
            c_prot,
            base_toks,
            c_toks,
        );
    }
    model
        .apply_internalization(None)
        .map_err(|e| format!("restore frozen M_0 after Channel C: {e}"))?;

    let Some(chosen) = best_spec else {
        eprintln!(
            "[channel-C: ViewEdit] Honest gamma=0 auto-reject ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
        return Ok((
            ChannelOutcome {
                attempted: true,
                gamma: 0.0,
                kept_steps_or_layers: 0,
                val_kl_before: base_err,
                val_kl_after: base_err,
                val_kl_reduction_pct: 0.0,
                plain_kl_drift: 0.0,
                artifact_dir: None,
            },
            None,
        ));
    };

    let red_pct = if base_err > 1e-8 {
        100.0 * (1.0 - best_err / base_err)
    } else {
        0.0
    };
    let view_dir = round_dir.join("view_edit");
    std::fs::create_dir_all(&view_dir).map_err(|e| e.to_string())?;
    std::fs::write(
        view_dir.join("view_edit_config.json"),
        serde_json::to_vec_pretty(&chosen).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    eprintln!(
        "[channel-C: ViewEdit] Selected patch_size={} max_image_tokens={} | val_err {:.3}->{:.3} ({:+.1}%) | {:.1}s",
        chosen.patch_size,
        chosen.max_image_tokens,
        base_err,
        best_err,
        red_pct,
        t0.elapsed().as_secs_f64()
    );

    Ok((
        ChannelOutcome {
            attempted: true,
            gamma: 1.0,
            kept_steps_or_layers: 1,
            val_kl_before: base_err,
            val_kl_after: best_err,
            val_kl_reduction_pct: red_pct,
            plain_kl_drift: best_drift,
            artifact_dir: Some(view_dir.display().to_string()),
        },
        Some(chosen),
    ))
}

fn subsample_gap_records(
    recs: &[StepGapRecord],
    hidden: usize,
    max_total_tokens: usize,
) -> Vec<StepGapRecord> {
    if recs.is_empty() || hidden == 0 {
        return Vec::new();
    }
    let total_tokens: usize = recs.iter().map(|r| r.mlpin.len() / hidden).sum();
    if total_tokens <= max_total_tokens {
        return recs.to_vec();
    }
    let per_rec = (max_total_tokens / recs.len()).max(8);
    recs.iter()
        .map(|rec| {
            let n = rec.mlpin.len() / hidden;
            if n <= per_rec {
                return rec.clone();
            }
            let tail_n = rec.tail_len.min(n);
            let body_n = n - tail_n;
            // Always preserve the prompt-tail AND the first critical opening response tokens
            // (`tail_n + 12`) intact before striding the remaining body so syntax/answer heads
            // never get dropped during subsampling!
            let keep_tail = tail_n.min(per_rec / 2);
            let rem = per_rec - keep_tail;
            let keep_head_body = body_n.min(12).min(rem);
            let keep_rest_body = (rem - keep_head_body).min(body_n - keep_head_body);
            let mut mlpin =
                Vec::with_capacity((keep_tail + keep_head_body + keep_rest_body) * hidden);
            let mut gap =
                Vec::with_capacity((keep_tail + keep_head_body + keep_rest_body) * hidden);
            for i in 0..keep_tail {
                let src = (i * tail_n) / keep_tail;
                mlpin.extend_from_slice(&rec.mlpin[src * hidden..(src + 1) * hidden]);
                gap.extend_from_slice(&rec.gap[src * hidden..(src + 1) * hidden]);
            }
            for i in 0..keep_head_body {
                let src = tail_n + i;
                mlpin.extend_from_slice(&rec.mlpin[src * hidden..(src + 1) * hidden]);
                gap.extend_from_slice(&rec.gap[src * hidden..(src + 1) * hidden]);
            }
            let rest_n = body_n - keep_head_body;
            for i in 0..keep_rest_body {
                let src = tail_n + keep_head_body + (i * rest_n) / keep_rest_body;
                mlpin.extend_from_slice(&rec.mlpin[src * hidden..(src + 1) * hidden]);
                gap.extend_from_slice(&rec.gap[src * hidden..(src + 1) * hidden]);
            }
            StepGapRecord {
                row_id: rec.row_id.clone(),
                tail_len: keep_tail,
                mlpin,
                gap,
            }
        })
        .collect()
}

fn subsample_route_rows(
    x: &[f32],
    cls: &[u8],
    hidden: usize,
    max_rows: usize,
) -> (Vec<f32>, Vec<u8>) {
    let n = cls.len();
    if n <= max_rows {
        return (x.to_vec(), cls.to_vec());
    }
    let mut out_x = Vec::with_capacity(max_rows * hidden);
    let mut out_c = Vec::with_capacity(max_rows);
    for i in 0..max_rows {
        let src_i = (i * n) / max_rows;
        out_x.extend_from_slice(&x[src_i * hidden..(src_i + 1) * hidden]);
        out_c.push(cls[src_i]);
    }
    (out_x, out_c)
}

/// Strictly isolated bare evaluation (NO teacher harnesses!) on external holdout + dual counterfactuals + protection streams.
#[allow(clippy::too_many_arguments)]
fn evaluate_full_holdout(
    model: &OmniModel,
    cfg: &DualLoopConfig,
    renderer: &FormaSandboxRenderer,
    r2t2: &R2T2Verifier,
    tts_norm_all: &[TtsNormItem],
    tts_prosody_all: &[TtsProsodyItem],
    asr_num_all: &[AsrNumberItem],
    asr_pause_all: &[AsrPauseItem],
    plain_tts_all: &[PlainTtsProtectionItem],
    vis_script_all: &[ScriptAuthoringItem],
    vis_read_all: &[VisualReadingItem],
    vis_prot_all: &[VisualProtectionItem],
    ext_audio_dir: &Path,
    scene_cache_dir: &Path,
    eval_dir: &Path,
    stop: &AtomicBool,
) -> Result<HoldoutSummary, String> {
    std::fs::create_dir_all(eval_dir).map_err(|e| e.to_string())?;
    let t_eval_start = Instant::now();
    let mut text_tokens_sum = 0usize;
    let mut text_calls = 0usize;
    let mut tts_frames_sum = 0usize;
    let mut tts_calls = 0usize;
    let mut vision_tokens_sum = 0usize;
    let mut vision_images = 0usize;

    // 1. Speech TTS holdout (`tts_norm` + `tts_prosody`)
    let mut tts_pass = 0usize;
    let mut tts_tot = 0usize;
    for (idx, item) in tts_norm_all
        .iter()
        .filter(|i| i.split == Split::Holdout)
        .enumerate()
    {
        let wav = eval_dir.join(format!("{}.wav", item.item_id));
        let (codes, eos) = generate_tts_reply(
            model,
            TTS_STUDENT_SYS,
            &item.raw_text,
            cfg.max_tts_frames,
            1000 + idx as u64,
            &wav,
            stop,
        )?;
        tts_frames_sum += codes.len();
        tts_calls += 1;
        let (_, cer, ac) = r2t2.verify_tts(&wav, &item.spoken_reference, eos)?;
        if eos && ac.rms_dbfs > -42.0 && cer <= 0.12 {
            tts_pass += 1;
        }
        tts_tot += 1;
    }

    let mut pros_f0s = Vec::new();
    for (idx, item) in tts_prosody_all
        .iter()
        .filter(|i| i.split == Split::Holdout)
        .enumerate()
    {
        let wav = eval_dir.join(format!("{}.wav", item.item_id));
        let (codes, eos) = generate_tts_reply(
            model,
            &item.student_sys,
            &item.text,
            cfg.max_tts_frames,
            1100 + idx as u64,
            &wav,
            stop,
        )?;
        tts_frames_sum += codes.len();
        tts_calls += 1;
        let (_, cer, ac) = r2t2.verify_tts(&wav, &item.text, eos)?;
        if let Some(f0) = ac.median_f0_hz {
            pros_f0s.push(f0);
            if eos && cer <= 0.25 && f0 <= 170.0 {
                tts_pass += 1;
            }
        }
        tts_tot += 1;
    }
    let pros_f0_mean =
        (!pros_f0s.is_empty()).then(|| pros_f0s.iter().sum::<f64>() / pros_f0s.len() as f64);
    let pros_gap = pros_f0_mean.map(|f0| (f0 - 130.0).abs());

    // 2. Speech ASR holdout (strictly external Breeze-TTS-2!) + silence/swap/pause counterfactuals
    let mut asr_pass = 0usize;
    let mut asr_tot = 0usize;
    let mut sp_cf_pass = 0usize;
    let mut sp_cf_tot = 0usize;
    for item in asr_num_all.iter().filter(|i| i.split == Split::Holdout) {
        let wav = ext_audio_dir.join(format!("{}_num_{}.wav", item.item_id, item.number));
        let bytes = std::fs::read(&wav).map_err(|e| e.to_string())?;
        let (txt, toks) = generate_text_reply(
            model,
            None,
            &[
                InputPart::Audio(bytes),
                InputPart::Text(ASR_NUMBER_PROMPT.into()),
            ],
            24,
            stop,
        )?;
        text_tokens_sum += toks.len();
        text_calls += 1;
        let base_ok = extract_zh_or_arabic_int(&txt) == Some(item.expected_answer);
        if base_ok {
            asr_pass += 1;
        }
        asr_tot += 1;

        // Swap counterfactual
        let sw_wav = ext_audio_dir.join(format!("{}_swap_{}.wav", item.item_id, item.swap_number));
        let sw_bytes = std::fs::read(&sw_wav).map_err(|e| e.to_string())?;
        let (sw_txt, sw_toks) = generate_text_reply(
            model,
            None,
            &[
                InputPart::Audio(sw_bytes),
                InputPart::Text(ASR_NUMBER_PROMPT.into()),
            ],
            24,
            stop,
        )?;
        text_tokens_sum += sw_toks.len();
        text_calls += 1;
        if extract_zh_or_arabic_int(&sw_txt) == Some(item.swap_number + 1) {
            sp_cf_pass += 1;
        }
        sp_cf_tot += 1;

        // Silence counterfactual (must NOT hallucinate a number!)
        let (raw_s, sr) = read_wav_mono_f32(&wav)?;
        let sil_wav = eval_dir.join(format!("{}_silence.wav", item.item_id));
        write_wav_f32(&sil_wav, &make_silence_like(&raw_s), sr)?;
        let sil_bytes = std::fs::read(&sil_wav).map_err(|e| e.to_string())?;
        let (sil_txt, sil_toks) = generate_text_reply(
            model,
            None,
            &[
                InputPart::Audio(sil_bytes),
                InputPart::Text(ASR_NUMBER_PROMPT.into()),
            ],
            24,
            stop,
        )?;
        text_tokens_sum += sil_toks.len();
        text_calls += 1;
        if extract_zh_or_arabic_int(&sil_txt).is_none() {
            sp_cf_pass += 1;
        }
        sp_cf_tot += 1;
    }

    for item in asr_pause_all.iter().filter(|i| i.split == Split::Holdout) {
        let p_wav = ext_audio_dir.join(format!("{}_paused.wav", item.item_id));
        let c_wav = ext_audio_dir.join(format!("{}_nopause.wav", item.item_id));
        let (pt, p_toks) = generate_text_reply(
            model,
            None,
            &[
                InputPart::Audio(std::fs::read(&p_wav).map_err(|e| e.to_string())?),
                InputPart::Text(ASR_PAUSE_PROMPT.into()),
            ],
            16,
            stop,
        )?;
        text_tokens_sum += p_toks.len();
        text_calls += 1;
        let (ct, c_toks) = generate_text_reply(
            model,
            None,
            &[
                InputPart::Audio(std::fs::read(&c_wav).map_err(|e| e.to_string())?),
                InputPart::Text(ASR_PAUSE_PROMPT.into()),
            ],
            16,
            stop,
        )?;
        text_tokens_sum += c_toks.len();
        text_calls += 1;
        let p_ok = parse_pause_answer(&pt) == Some(true);
        let c_ok = parse_pause_answer(&ct) == Some(false);
        if p_ok {
            asr_pass += 1;
        }
        asr_tot += 1;
        if p_ok && c_ok {
            sp_cf_pass += 1;
        }
        sp_cf_tot += 1;
    }

    // 3. Visual script authoring holdout (`txt -> Forma`)
    let mut vs_pass = 0usize;
    let mut vs_tot = 0usize;
    for item in vis_script_all.iter().filter(|i| i.split == Split::Holdout) {
        let (txt, toks) = generate_text_reply(
            model,
            Some("Respond with valid Forma-Pipe code only."),
            &[InputPart::Text(item.prompt_text.clone())],
            160,
            stop,
        )?;
        text_tokens_sum += toks.len();
        text_calls += 1;
        let png = eval_dir.join(format!("{}.png", item.item_id));
        let (ok, _, _, _) = verify_authored_script(item, &txt, renderer, &png);
        if ok {
            vs_pass += 1;
        }
        vs_tot += 1;
    }

    // 4. Visual spatial reading holdout + 180° rotation & single-attribute perturbation CFs
    let mut vr_pass = 0usize;
    let mut vr_tot = 0usize;
    let mut vcf_pass = 0usize;
    let mut vcf_tot = 0usize;
    for item in vis_read_all.iter().filter(|i| i.split == Split::Holdout) {
        let base_png = scene_cache_dir.join(format!("{}_base.png", item.item_id));
        let base_ren = renderer.render_and_extract(&item.base_script, item.base_view, &base_png)?;
        let exp = expected_visual_answer(&base_ren.truth, item.question_kind).unwrap_or_default();
        if let Ok(PreparedMedia::Image(t)) = model.prepare_image(&base_ren.png_bytes) {
            vision_tokens_sum += t.dims()[0];
            vision_images += 1;
        }
        let (txt, toks) = generate_text_reply(
            model,
            Some("Answer concisely."),
            &[
                InputPart::Image(base_ren.png_bytes),
                InputPart::Text(item.question_text.clone()),
            ],
            16,
            stop,
        )?;
        text_tokens_sum += toks.len();
        text_calls += 1;
        let base_ok =
            parse_visual_answer(&txt, item.question_kind).as_deref() == Some(exp.as_str());
        if base_ok {
            vr_pass += 1;
        }
        vr_tot += 1;

        // Counterfactual (180° rotation for LeftmostColor, single-attribute perturbation for Tallest/PartCount)
        let cf_ren = if item.question_kind == VisualQuestionKind::LeftmostColor {
            let p = scene_cache_dir.join(format!("{}_rot180.png", item.item_id));
            renderer.render_and_extract(&item.base_script, item.rot180_view, &p)?
        } else {
            let p = scene_cache_dir.join(format!("{}_attr.png", item.item_id));
            renderer.render_and_extract(&item.attr_cf_script, item.base_view, &p)?
        };
        let cf_exp = expected_visual_answer(&cf_ren.truth, item.question_kind).unwrap_or_default();
        let (cf_txt, cf_toks) = generate_text_reply(
            model,
            Some("Answer concisely."),
            &[
                InputPart::Image(cf_ren.png_bytes),
                InputPart::Text(item.question_text.clone()),
            ],
            16,
            stop,
        )?;
        text_tokens_sum += cf_toks.len();
        text_calls += 1;
        let cf_ok =
            parse_visual_answer(&cf_txt, item.question_kind).as_deref() == Some(cf_exp.as_str());
        if base_ok && cf_ok {
            vcf_pass += 1;
        }
        vcf_tot += 1;
    }

    // 5. Protection streams (Plain TTS CER, General Text QA, General Vision QA)
    let mut plain_cers = Vec::new();
    for (idx, item) in plain_tts_all.iter().enumerate() {
        let wav = eval_dir.join(format!("prot_{}.wav", item.item_id));
        let (codes, eos) = generate_tts_reply(
            model,
            TTS_STUDENT_SYS,
            &item.text,
            cfg.max_tts_frames,
            1300 + idx as u64,
            &wav,
            stop,
        )?;
        tts_frames_sum += codes.len();
        tts_calls += 1;
        let (_, cer, _) = r2t2.verify_tts(&wav, &item.text, eos)?;
        plain_cers.push(cer);
    }
    let mut pt_ok = 0usize;
    for &(_id, q, ans_list) in TEXT_PROTECTION_QA {
        let (txt, toks) = generate_text_reply(model, None, &[InputPart::Text(q.into())], 24, stop)?;
        text_tokens_sum += toks.len();
        text_calls += 1;
        let low = txt.to_ascii_lowercase();
        if ans_list.iter().any(|a| low.contains(a) || txt.contains(a)) {
            pt_ok += 1;
        }
    }
    let mut pv_ok = 0usize;
    for item in vis_prot_all {
        let png = scene_cache_dir.join(format!("{}.png", item.item_id));
        let bytes = std::fs::read(&png).map_err(|e| e.to_string())?;
        let (txt, toks) = generate_text_reply(
            model,
            Some("Answer with one word."),
            &[
                InputPart::Image(bytes),
                InputPart::Text(item.question_text.clone()),
            ],
            12,
            stop,
        )?;
        text_tokens_sum += toks.len();
        text_calls += 1;
        if parse_visual_answer(&txt, VisualQuestionKind::LeftmostColor).as_deref()
            == Some(item.expected_answer.as_str())
        {
            pv_ok += 1;
        }
    }

    let total_calls = (text_calls + tts_calls).max(1) as f64;
    let finale_cost = FinaleCostMetrics {
        mean_text_tokens: if text_calls == 0 {
            0.0
        } else {
            text_tokens_sum as f64 / text_calls as f64
        },
        mean_tts_frames: if tts_calls == 0 {
            0.0
        } else {
            tts_frames_sum as f64 / tts_calls as f64
        },
        mean_vision_tokens: if vision_images == 0 {
            0.0
        } else {
            vision_tokens_sum as f64 / vision_images as f64
        },
        mean_wall_ms: t_eval_start.elapsed().as_secs_f64() * 1000.0 / total_calls,
    };

    let rate = |p: usize, t: usize| if t == 0 { 0.0 } else { p as f64 / t as f64 };
    Ok(HoldoutSummary {
        speech_tts_pass_rate: rate(tts_pass, tts_tot),
        speech_asr_pass_rate: rate(asr_pass, asr_tot),
        speech_cf_pass_rate: rate(sp_cf_pass, sp_cf_tot),
        visual_script_pass_rate: rate(vs_pass, vs_tot),
        visual_read_pass_rate: rate(vr_pass, vr_tot),
        visual_cf_pass_rate: rate(vcf_pass, vcf_tot),
        protection_tts_cer: if plain_cers.is_empty() {
            0.0
        } else {
            plain_cers.iter().sum::<f64>() / plain_cers.len() as f64
        },
        protection_text_acc: rate(pt_ok, TEXT_PROTECTION_QA.len()),
        protection_vision_acc: rate(pv_ok, vis_prot_all.len()),
        tts_prosody_f0_hz: pros_f0_mean,
        tts_prosody_target_gap_hz: pros_gap,
        finale_cost,
    })
}
