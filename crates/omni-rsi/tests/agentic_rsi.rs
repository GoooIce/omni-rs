//! Device-free end-to-end integration test for ADR-0016 pure-Rust agentic RSI enhancements:
//! - Loopback `RolloutGateway` + POSIX `LocalReconciler` multi-turn repair capture (`TurnPolicy` + `CollapsedZeroShot`)
//! - `InputsFingerprint` invalidation + `LeakGuard::admit_round` -> sealed `VerifiedCorpus` & `QuarantinedCorpus`
//! - Score-Centered positive advantage weighting in closed-form `fit_rekey_steps_parallel_weighted`
//! - Budget-tracked `Proposer` outer loop (`SandboxedAgentProposer`) evolving `ViewEditSpec`
//! - 3-channel `export_promoted_artifacts` enforcing mandatory post-write `verify_safetensors_byte_check`

#![cfg(all(feature = "native", unix))]

use omni_lfm3::{
    DepthInplacePatch, DepthLayerPatch, SampledRollout, TokenLogprob, UnrolledStage, UnrolledStep,
    ViewEditSpec, generate::EndReason,
};
use omni_rsi::dual_loop::{
    admission::{InputsFingerprint, LeakGuard, ProtectedItem, TraceProjectionMode},
    engine::export_promoted_artifacts,
    gateway::{
        GatewayChatOutput, GatewayChatRequest, GatewayConfig, GatewayMode, LocalReconciler,
        LoopModelPort, RolloutGateway, RolloutTaskSpec,
    },
    harness::HarnessCatalog,
    planner::{
        ChannelOutcome, DualLoopLedger, FinaleCostMetrics, FinaleCostPolicy, HoldoutSummary,
        LoopModality, PairedDiagnosticOutcome, RoundSnapshot,
    },
    proposer::{
        CandidateEvaluator, ProposerLoopConfig, ProposerValBatch, SandboxedAgentProposer,
        ValPairScore, run_proposer_loop,
    },
    solver::{FitReKeyOptions, StepGapRecord, StepRouteBatch, fit_rekey_steps_parallel_weighted},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

struct DeterministicRepairLoopModel;

impl LoopModelPort for DeterministicRepairLoopModel {
    fn model_name(&self) -> &str {
        "fake-looplfm3-2b"
    }

    fn infer_chat(
        &mut self,
        req: &GatewayChatRequest,
        _stop: &AtomicBool,
    ) -> Result<GatewayChatOutput, String> {
        // Strictly monotonic token-ID encoding per message so `ids_startswith` holds across turns.
        let mut prompt_ids = Vec::new();
        for m in &req.messages {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            let content = m.get("content").and_then(Value::as_str).unwrap_or("");
            match (role, content) {
                ("user", "task_prompt") => prompt_ids.extend_from_slice(&[11, 12]),
                ("assistant", "draft_missing_z0") => prompt_ids.extend_from_slice(&[21, 22]),
                ("user", "compiler_err:z0_required") => prompt_ids.extend_from_slice(&[31, 32]),
                _ => prompt_ids.push(90),
            }
        }
        let win = req.rollout_id.ends_with("_g0") || req.rollout_id.ends_with("_g1");
        let (reply, out_ids) = if !win {
            ("unrecoverable_syntax".to_string(), vec![71u32, 72])
        } else if req.call_seq == 0 {
            ("draft_missing_z0".to_string(), vec![21u32, 22])
        } else {
            (
                "```forma\nleft_blue = box(0.85, 0.85, 2.20, at=(-1.30, 0.0, 0.0), z0=0.0)\n```"
                    .to_string(),
                vec![41u32, 42, 43],
            )
        };
        let logps = vec![-0.12_f32; out_ids.len()];
        let support = out_ids
            .iter()
            .map(|&t| {
                vec![
                    TokenLogprob {
                        token_id: t,
                        logprob: -0.12,
                    },
                    TokenLogprob {
                        token_id: t + 1,
                        logprob: -2.40,
                    },
                ]
            })
            .collect();
        Ok(GatewayChatOutput {
            assistant_text: reply,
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

struct StubValEvaluator;

impl CandidateEvaluator for StubValEvaluator {
    fn evaluate_candidate(
        &mut self,
        _current_catalog: &HarnessCatalog,
        candidate: &omni_rsi::dual_loop::harness::DeclarativeHarnessEntry,
        _stop: &AtomicBool,
    ) -> Result<ProposerValBatch, String> {
        let gain = if candidate.view_override.is_some() {
            0.80
        } else {
            0.0
        };
        let scores = (0..8)
            .map(|i| ValPairScore {
                family_id: "visual_spatial_reading".into(),
                cluster_id: format!("val_c{i}"),
                baseline_score: 0.15,
                candidate_score: 0.15 + gain,
            })
            .collect();
        Ok(ProposerValBatch {
            scores,
            baseline_cost: FinaleCostMetrics {
                mean_text_tokens: 10.0,
                mean_tts_frames: 40.0,
                mean_vision_tokens: 256.0,
                mean_wall_ms: 15.0,
            },
            candidate_cost: FinaleCostMetrics {
                mean_text_tokens: 10.5,
                mean_tts_frames: 40.0,
                mean_vision_tokens: 512.0,
                mean_wall_ms: 18.0,
            },
            protection_ok: true,
        })
    }
}

fn write_synthetic_base_checkpoint(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "vision_config": {
                "in_channels": 3,
                "temporal_patch_size": 2,
                "patch_size": 16,
                "spatial_merge_size": 2
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("processor_config.json"),
        serde_json::to_vec_pretty(&json!({
            "image_processor": {
                "patch_size": 16,
                "merge_size": 2,
                "size": { "shortest_edge": 65536, "longest_edge": 1048576 }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("video_preprocessor_config.json"),
        serde_json::to_vec_pretty(&json!({
            "patch_size": 16,
            "merge_size": 2,
            "size": { "shortest_edge": 4096, "longest_edge": 25165824 }
        }))
        .unwrap(),
    )
    .unwrap();

    // DepthDecoder layer 0: hidden=8, inter=16; Vision patchifier: [16, 3*2*16*16=1536] + untouched sentinel tensor.
    let dd_h = 8usize;
    let dd_inter = 16usize;
    let vis_h = 16usize;
    let vis_cols = 3 * 2 * 16 * 16;

    let to_f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    };

    let w1_b = to_f32_bytes(&vec![0.125_f32; dd_inter * dd_h]);
    let w3_b = to_f32_bytes(&vec![-0.25_f32; dd_inter * dd_h]);
    let w2_b = to_f32_bytes(&vec![0.05_f32; dd_h * dd_inter]);
    let patch_vals: Vec<f32> = (0..(vis_h * vis_cols))
        .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
        .collect();
    let patch_b = to_f32_bytes(&patch_vals);
    let sentinel_b = to_f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let write_f32_safetensors = |tensors: &[(&str, &[usize], &[u8])], out: &Path| {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for &(name, shape, bytes) in tensors {
            let start = body.len();
            body.extend_from_slice(bytes);
            let end = body.len();
            header.insert(
                name.to_string(),
                json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + body.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&body);
        fs::write(out, file_bytes).unwrap();
    };
    write_f32_safetensors(
        &[
            (
                "model.depth_decoder.model.layers.0.feed_forward.w1.weight",
                &[dd_inter, dd_h],
                &w1_b,
            ),
            (
                "model.depth_decoder.model.layers.0.feed_forward.w3.weight",
                &[dd_inter, dd_h],
                &w3_b,
            ),
            (
                "model.depth_decoder.model.layers.0.feed_forward.w2.weight",
                &[dd_h, dd_inter],
                &w2_b,
            ),
            (
                "model.vision_tower.patchifier.weight",
                &[vis_h, vis_cols],
                &patch_b,
            ),
            (
                "model.text_backbone.untouched_sentinel.weight",
                &[2, 3],
                &sentinel_b,
            ),
        ],
        &dir.join("model.safetensors"),
    );
}

#[test]
fn end_to_end_gateway_admission_weighted_rekey_proposer_and_3channel_export() {
    let tmp = tempfile::tempdir().unwrap();
    let base_ckpt = tmp.path().join("base_lfm3");
    let state_dir = tmp.path().join("state");
    write_synthetic_base_checkpoint(&base_ckpt);

    // 1. Runtime InputsFingerprint + resumable DualLoopLedger check
    let fp = InputsFingerprint::compute(
        &base_ckpt,
        None,
        &[("vs_fit_01", "hash1")],
        &json!({"loop_depth": 2}),
    )
    .unwrap();
    let mut ledger = DualLoopLedger::load_or_create_checked(
        &state_dir,
        base_ckpt.display().to_string(),
        None,
        2,
        &[
            ("visual_script_authoring", LoopModality::VisualScript),
            ("visual_spatial_reading", LoopModality::VisualReading),
        ],
        Some(&fp.digest),
        false,
    )
    .unwrap();

    // 2. Real loopback TCP `RolloutGateway` + POSIX `LocalReconciler` spawning Python stdlib episodes
    let py_agent = r#"
import json, os, urllib.request
base = os.environ["OPENAI_BASE_URL"]
def chat(msgs):
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps({"messages": msgs, "max_tokens": 32}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"]

m = [{"role": "user", "content": "task_prompt"}]
a1 = chat(m)
if "draft_missing_z0" in a1:
    m.append({"role": "assistant", "content": a1})
    m.append({"role": "user", "content": "compiler_err:z0_required"})
    chat(m)
"#;

    let mut tasks = Vec::new();
    for t_idx in 0..8 {
        let task_id = format!("vs_fit_{t_idx:02}");
        for g in 0..4 {
            tasks.push(RolloutTaskSpec {
                rollout_id: format!("{task_id}_g{g}"),
                task_id: task_id.clone(),
                cluster_id: format!("cluster_{t_idx:02}"),
                family_id: "visual_script_authoring".into(),
                modality: LoopModality::VisualScript,
                harness_id: "forma_script_repair_checklist".into(),
                mode: GatewayMode::Train,
                input: json!({"task_id": task_id}),
                teacher_prefix_token_ids: vec![99, 100],
            });
        }
    }

    let reconciler = LocalReconciler {
        program: PathBuf::from("python3"),
        args: vec!["-c".into(), py_agent.into()],
        env_map: BTreeMap::from([("TASK_ID".into(), "input.task_id".into())]),
        pool_size: 4,
        max_spawns_per_minute: 200,
        grace: Duration::from_secs(1),
        timeout: Duration::from_secs(10),
        evaluator: Arc::new(|_task, triplets| {
            let ok = triplets.last().is_some_and(|t| {
                t.assistant_text.contains("```forma") && t.assistant_text.contains("z0=0.0")
            });
            (if ok { 1.0 } else { 0.0 }, ok, ok)
        }),
    };

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let stop = AtomicBool::new(false);
    let mut fake_model = DeterministicRepairLoopModel;
    let mut gateway = RolloutGateway::new(GatewayConfig::default());
    let batch = rt
        .block_on(gateway.serve_group(1, &mut fake_model, &reconciler, &tasks, true, &stop))
        .unwrap();

    // 8 tasks * 2 winning rollouts = 16 multi-turn clean merges -> 16 TurnPolicy*2 + 16 CollapsedZeroShot = 48 traces;
    // 8 tasks * 2 losing rollouts = 16 quarantined negative-advantage Score-Centered rollouts!
    assert_eq!(batch.prefix_merges_clean, 16);
    assert!(batch.mismatches.is_empty());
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
            .any(|t| t.projection == TraceProjectionMode::CollapsedZeroShot)
    );
    assert_eq!(batch.quarantined.len(), 16);

    // 3. LeakGuard::admit_round mints sealed VerifiedCorpus + exports quarantined_sc_rollouts.jsonl
    let guard = LeakGuard::new(
        &[ProtectedItem {
            item_id: "vs_hold_99".into(),
            split_label: "Holdout".into(),
            sensitive_texts: vec!["forbidden holdout secret cylinder spec".into()],
            media_sha256s: vec![],
        }],
        &[],
    );
    let (verified_corpus, quarantined_corpus, lobo) = guard
        .admit_round(
            &mut ledger,
            1,
            &[],
            &batch.projected_traces,
            &batch.quarantined,
            42,
        )
        .unwrap();
    assert!(!verified_corpus.pretokenized_traces().is_empty());
    assert!(quarantined_corpus.families.is_empty());
    let q_jsonl = state_dir.join("quarantined_sc_rollouts.jsonl");
    let q_count = quarantined_corpus.append_jsonl(&q_jsonl).unwrap();
    assert_eq!(q_count, 16);
    assert!(q_jsonl.is_file());

    // 4. Weighted closed-form ReKey fit consumes Score-Centered positive advantage weights
    let hidden = 8usize;
    let step = UnrolledStep {
        step_idx: 0,
        stage: UnrolledStage::Core,
        layer_idx: 6,
        pass_idx: 1,
        core_offset: 0,
    };
    let mut gap_recs = Vec::new();
    let mut weights = Vec::new();
    let mut route_x = Vec::new();
    let mut route_cls = Vec::new();
    for (i, tr) in verified_corpus
        .pretokenized_traces()
        .iter()
        .take(12)
        .enumerate()
    {
        let mut x = vec![0.0_f32; hidden];
        x[i % hidden] = 1.0;
        x[(i + 1) % hidden] = 0.5;
        let gap: Vec<f32> = x.iter().map(|v| v * 0.4).collect();
        route_x.extend_from_slice(&x);
        route_cls.push(1u8);
        gap_recs.push(StepGapRecord {
            row_id: tr.trace_id.clone(),
            tail_len: 1,
            mlpin: x,
            gap,
        });
        weights.push(tr.regression_weight());
    }
    for j in 0..8 {
        let mut px = vec![-0.3_f32; hidden];
        px[j % hidden] = -1.0;
        route_x.extend_from_slice(&px);
        route_cls.push(2u8);
    }
    let solved = fit_rekey_steps_parallel_weighted(
        &[(
            step,
            gap_recs,
            Some(weights),
            StepRouteBatch {
                hidden,
                mlpin: route_x,
                classes: route_cls,
            },
        )],
        hidden,
        &FitReKeyOptions {
            rank: 4,
            lambdas: vec![0.1, 1.0, 10.0],
            key_ridge: 0.1,
            slope: 8.0,
            threshold: 0.3,
            n_folds: 3,
            val_fold: 0,
            use_route_key: true,
        },
    )
    .unwrap();
    assert_eq!(solved.len(), 1);

    // 5. Sandboxed outer Proposer evolves ViewEditSpec(8, 64, 512) and persists cost_budget.json
    let agent_sh = r#"
cat > "$PROPOSER_CANDIDATE_OUT" <<'EOF'
{
  "harness_id": "forma_scene_truth_patch8",
  "kind": "deterministic_truth",
  "target_families": ["visual_spatial_reading"],
  "condition": "enable patch_size=8 ViewEdit",
  "context_prefix": "Verified 3D scene geometry truth: ",
  "context_suffix": "",
  "view_override": {"patch_size": 8, "min_image_tokens": 64, "max_image_tokens": 512},
  "ops": ["forma_truth"]
}
EOF
"#;
    let mut prop_driver = SandboxedAgentProposer {
        program: PathBuf::from("/bin/sh"),
        args: vec!["-c".into(), agent_sh.into()],
        grace: Duration::from_secs(1),
        timeout: Duration::from_secs(5),
        estimated_tokens_per_call: 96,
    };
    let mut prop_eval = StubValEvaluator;
    let mut prop_cfg = ProposerLoopConfig::default_for_state(state_dir.clone());
    prop_cfg.max_iters = 1;
    let fit_fail = vec![PairedDiagnosticOutcome {
        item_id: "vr_fit_01".into(),
        family_id: "visual_spatial_reading".into(),
        modality: LoopModality::VisualReading,
        harness_id: "forma_scene_truth_z".into(),
        student_passed: false,
        teacher_passed: true,
        student_score: 0.0,
        teacher_score: 1.0,
        counterfactual_passed: true,
        payload: json!({"student_user_text": "Leftmost color?", "student_reply": "red"}),
    }];
    let (evolved_cat, prop_rep) = run_proposer_loop(
        &prop_cfg,
        &HarnessCatalog::default_builtin(),
        &fit_fail,
        &guard,
        &mut prop_driver,
        &mut prop_eval,
        &stop,
    )
    .unwrap();
    assert_eq!(prop_rep.accepted_count, 1);
    let view_spec = evolved_cat.active_view_override().unwrap().clone();
    assert_eq!(view_spec, ViewEditSpec::new(8, 64, 512));

    // 6. Save 3-channel round artifacts, verify FinaleCostPolicy promotion, and run export_promoted_artifacts + byte_check!
    let round_dir = state_dir.join("rounds/round_001");
    let dp_dir = round_dir.join("depth_patch");
    let patch = DepthInplacePatch {
        hidden_size: 8,
        intermediate_size: 16,
        num_layers: 1,
        layers: vec![DepthLayerPatch {
            layer_idx: 0,
            gamma: 1.0,
            neuron_indices: vec![2, 5],
            w1_rows: vec![0.42_f32; 2 * 8],
            w3_rows: vec![-0.33_f32; 2 * 8],
            w2_cols: vec![0.11_f32; 8 * 2],
        }],
        metadata: json!({}),
    };
    patch.save(&dp_dir).unwrap();

    let view_dir = round_dir.join("view_edit");
    fs::create_dir_all(&view_dir).unwrap();
    fs::write(
        view_dir.join("view_edit_config.json"),
        serde_json::to_vec_pretty(&view_spec).unwrap(),
    )
    .unwrap();

    let base_holdout = HoldoutSummary {
        visual_script_pass_rate: 0.25,
        visual_read_pass_rate: 0.25,
        visual_cf_pass_rate: 0.25,
        protection_text_acc: 1.0,
        protection_vision_acc: 1.0,
        finale_cost: FinaleCostMetrics {
            mean_text_tokens: 20.0,
            mean_tts_frames: 45.0,
            mean_vision_tokens: 256.0,
            mean_wall_ms: 30.0,
        },
        ..Default::default()
    };
    let cand_holdout = HoldoutSummary {
        visual_script_pass_rate: 0.75,
        visual_read_pass_rate: 0.75,
        visual_cf_pass_rate: 0.75,
        protection_text_acc: 1.0,
        protection_vision_acc: 1.0,
        finale_cost: FinaleCostMetrics {
            mean_text_tokens: 21.0,
            mean_tts_frames: 45.0,
            mean_vision_tokens: 512.0,
            mean_wall_ms: 34.0,
        },
        ..Default::default()
    };
    let depth_out = ChannelOutcome {
        attempted: true,
        gamma: 1.0,
        kept_steps_or_layers: 1,
        val_kl_reduction_pct: 25.0,
        artifact_dir: Some(dp_dir.display().to_string()),
        ..Default::default()
    };
    let view_out = ChannelOutcome {
        attempted: true,
        gamma: 1.0,
        kept_steps_or_layers: 1,
        val_kl_reduction_pct: 40.0,
        artifact_dir: Some(view_dir.display().to_string()),
        ..Default::default()
    };
    let (promoted, reason) = DualLoopLedger::decide_promotion_with_policy(
        &base_holdout,
        &cand_holdout,
        &depth_out,
        &ChannelOutcome::default(),
        &view_out,
        &FinaleCostPolicy::default(),
    );
    assert!(promoted, "promotion failed: {reason}");

    ledger.active_round = Some(1);
    ledger.rounds.push(RoundSnapshot {
        round: 1,
        timestamp_unix: 1,
        promoted,
        promotion_reason: reason,
        admitted_verified_gaps: verified_corpus.admitted_this_round(),
        cumulative_replay_size: ledger.verified_replay.len(),
        quarantined_families: vec![],
        controlled_replay_added: 0,
        depth_channel: depth_out,
        rekey_channel: ChannelOutcome::default(),
        view_channel: view_out,
        lobo_verdict: Some(lobo),
        baseline_holdout: base_holdout,
        candidate_holdout: cand_holdout,
    });
    ledger.save(&state_dir).unwrap();

    let export_dir = tmp.path().join("exported_bundle");
    let receipt_json = export_promoted_artifacts(&state_dir, None, &export_dir).unwrap();
    assert_eq!(receipt_json["promoted"], true);
    assert_eq!(receipt_json["view_edit"]["patch_size"], 8);
    assert_eq!(receipt_json["byte_check"]["tensors_total"], 5);
    assert_eq!(receipt_json["byte_check"]["tensors_touched"], 4);
    let flat_diff = receipt_json["byte_check"]["flat_patch_response_change"]
        .as_f64()
        .unwrap();
    assert!(flat_diff < 1e-4, "flat_patch_response_change={flat_diff}");
    assert!(
        export_dir
            .join("standalone_checkpoint/basersi_edit.json")
            .is_file()
    );
    assert!(
        export_dir
            .join("standalone_checkpoint/model.safetensors")
            .is_file()
    );
}
