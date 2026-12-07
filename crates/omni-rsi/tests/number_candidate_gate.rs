#![cfg(unix)]

use omni_lfm3::{LoopCdRef, LoopRuntimeOptions};
use omni_rsi::{
    number_candidate_gate::{
        CandidateArtifact, CandidatePrecision, GateOptions, evaluate_development_with,
        evaluation_code_sha256, evaluation_code_source_names, fingerprint_candidate,
        preregister_candidate, recheck_candidate_report, verify_candidate_registration,
    },
    number_v3_evaluation::TextEnd,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

fn canonical_tempdir() -> tempfile::TempDir {
    tempfile::tempdir_in(fs::canonicalize(std::env::temp_dir()).unwrap()).unwrap()
}

fn tagged_hex(tag: &str) -> String {
    format!("{:x}", Sha256::digest(tag.as_bytes()))
}

fn source_group(prefix: &str, idx: usize) -> Value {
    json!({
        "speaker_sha256": tagged_hex(&format!("{prefix}-spk-{idx}")),
        "session_sha256": tagged_hex(&format!("{prefix}-ses-{idx}")),
        "recording_sha256": tagged_hex(&format!("{prefix}-rec-{idx}")),
        "family_sha256": tagged_hex(&format!("{prefix}-fam-{idx}")),
    })
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn write_wav_16k(path: &Path, amp: i16, n_samples: usize) {
    let mut writer = hound::WavWriter::create(
        path,
        hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    for i in 0..n_samples {
        let sample = match i % 4 {
            1 => amp,
            2 => -amp,
            _ => 0,
        };
        writer.write_sample(sample).unwrap();
    }
    writer.finalize().unwrap();
}

fn write_lfm3_model(dir: &Path, weights_payload: &[u8]) {
    let codec = dir.join("audio_tokenizer");
    fs::create_dir_all(&codec).unwrap();
    let config = json!({
        "model_type": "lfm3_omni",
        "num_codebooks": 12,
        "codebook_size": 2017,
        "audio_eos_code": 2016,
        "image_token_id": 100,
        "audio_token_id": 101,
        "video_token_id": 102,
        "audio_out_token_id": 103,
        "audio_start_token_id": 104,
        "mixed_start_token_id": 105,
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 6,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "norm_eps": 1e-5,
            "conv_L_cache": 3,
            "conv_bias": false,
            "layer_types": ["conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"],
            "sliding_window": 32,
            "use_sandwich_norm": false,
            "tie_word_embeddings": true,
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
            }
        }
    });
    write_json(&dir.join("config.json"), &config);
    write_json(
        &dir.join("generation_config.json"),
        &json!({"eos_token_id": [7, 8]}),
    );
    for name in [
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ] {
        fs::write(dir.join(name), b"{}").unwrap();
    }
    fs::write(dir.join("model.safetensors"), weights_payload).unwrap();
    write_json(
        &codec.join("config.json"),
        &json!({"n_q": 12, "fsq_levels": [8, 7, 6, 6], "sampling_rate": 24000}),
    );
    fs::write(codec.join("model.safetensors"), b"synthetic-codec-v1").unwrap();
}

fn write_loop_adapter(dir: &Path, weights_payload: &[u8]) {
    fs::create_dir_all(dir).unwrap();
    let weights_sha = format!("{:x}", Sha256::digest(weights_payload));
    fs::write(dir.join("adapter.safetensors"), weights_payload).unwrap();
    write_json(
        &dir.join("loop_config.json"),
        &json!({
            "format": "loop-lfm3-v1",
            "version": 1,
            "base_model_type": "lfm3_omni",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 6,
            "core_start": 1,
            "core_end": 5,
            "default_passes": 2,
            "max_trained_passes": 2,
            "entry_rank": 4,
            "mixer_rank": 4,
            "use_cross_pass_mixer": true,
            "per_pass_conditioning": true,
            "core_lora_rank": 4,
            "core_lora_alpha": 8.0,
            "coda_lora_rank": 4,
            "coda_lora_alpha": 8.0,
            "coda_lora_layers": 1,
            "lora_targets": "all_linear",
            "norm_eps": 1e-5,
            "default_cd_omega": 0.0,
            "default_cd_ref": "prev",
            "weights_file": "adapter.safetensors",
            "weights_sha256": weights_sha
        }),
    );
}

struct GateFixture {
    _root: tempfile::TempDir,
    data: PathBuf,
    base_model: PathBuf,
    evaluator: PathBuf,
    dev_answers_by_pcm: HashMap<String, u32>,
}

fn build_fixture(dev_count: usize, unique_groups: bool) -> GateFixture {
    let root = canonical_tempdir();
    let data = root.path().join("data");
    let base_model = root.path().join("base-model");
    let evaluator = root.path().join("evaluator.bin");
    fs::create_dir_all(data.join("train-media")).unwrap();
    fs::create_dir_all(data.join("dev-media")).unwrap();
    fs::create_dir_all(data.join("regression-inputs")).unwrap();
    fs::write(&evaluator, b"fake-evaluator-binary-v1").unwrap();
    write_lfm3_model(&base_model, b"base-weights-v1");
    fs::write(data.join("layout.v3"), b"omni-rsi-number-train-dev-v3\n").unwrap();

    // Train split: 2 distinct cases
    let mut train_records = Vec::new();
    let mut train_groups = Vec::new();
    for idx in 0..2 {
        let id = format!("train-{idx:02}");
        let wav_name = format!("{id}.wav");
        let wav_path = data.join("train-media").join(&wav_name);
        write_wav_16k(&wav_path, 500 + (idx as i16) * 200, 160);
        let sha = format!("{:x}", Sha256::digest(fs::read(&wav_path).unwrap()));
        let src = source_group("train", idx);
        let num = (idx as u32) + 1;
        train_groups.push(json!({"id": id, "source": src}));
        train_records.push(json!({
            "id": id,
            "audio_file": wav_name,
            "audio_sha256": sha,
            "spoken_number": num,
            "answer": num + 1,
            "source": src,
            "declaration": {
                "kind": "licensed-synthetic",
                "source": "unit-fixture",
                "license": "CC0-1.0"
            }
        }));
    }

    // Dev split
    let mut dev_records = Vec::new();
    let mut dev_groups = Vec::new();
    let mut dev_answers_by_pcm = HashMap::new();
    for idx in 0..dev_count {
        let id = format!("dev-{idx:02}");
        let wav_name = format!("{id}.wav");
        let wav_path = data.join("dev-media").join(&wav_name);
        let amp = 1000 + (idx as i16) * 300;
        write_wav_16k(&wav_path, amp, 160);
        let wav_bytes = fs::read(&wav_path).unwrap();
        let sha = format!("{:x}", Sha256::digest(&wav_bytes));
        let pcm = omni_lfm3::media_io::decode_wav(&wav_bytes, &AtomicBool::new(false)).unwrap();
        let mut h = Sha256::new();
        for s in &pcm {
            let v = if *s == 0.0 { 0.0_f32 } else { *s };
            h.update(v.to_le_bytes());
        }
        let pcm_sha = format!("{:x}", h.finalize());
        let num = (idx as u32 % 90) + 1;
        dev_answers_by_pcm.insert(pcm_sha, num + 1);
        let src = if unique_groups {
            source_group("dev", idx)
        } else {
            json!({
                "speaker_sha256": tagged_hex("dev-shared-speaker"),
                "session_sha256": tagged_hex(&format!("dev-ses-{idx}")),
                "recording_sha256": tagged_hex(&format!("dev-rec-{idx}")),
                "family_sha256": tagged_hex(&format!("dev-fam-{idx}")),
            })
        };
        dev_groups.push(json!({"id": id, "source": src}));
        dev_records.push(json!({
            "id": id,
            "audio_file": wav_name,
            "audio_sha256": sha,
            "spoken_number": num,
            "answer": num + 1,
            "source": src,
            "declaration": {
                "kind": "licensed-synthetic",
                "source": "unit-fixture",
                "license": "CC0-1.0"
            }
        }));
    }

    for (split, groups, records) in [
        ("train", train_groups, train_records),
        ("dev", dev_groups, dev_records),
    ] {
        write_json(
            &data.join(format!("{split}.groups.v3.json")),
            &json!({"version": 3, "partition": split, "records": groups}),
        );
        write_json(
            &data.join(format!("{split}.v3.json")),
            &json!({"version": 3, "partition": split, "rule": "number-plus-one-v1", "records": records}),
        );
    }

    // Public blind holdout metadata (v2) — no private holdout files exist!
    write_json(
        &data.join("holdout-public.json"),
        &json!({
            "version": 2,
            "content_sha256": tagged_hex("blind-commitment-v2"),
            "sources": [source_group("holdout", 0)]
        }),
    );

    // Regression plan + 5 input manifests
    let groups: Vec<_> = ["chinese", "english", "other_omni", "reading", "dialogue"]
        .into_iter()
        .map(|name| {
            let file = format!("{name}.json");
            let payload = if name == "chinese" {
                json!({
                    "version": 1,
                    "group": "chinese",
                    "scoring": "exact-trim-v1",
                    "normal_end": "registered-stop-token-v1",
                    "decode": "v3-greedy-v1",
                    "cases": [{"id": "zh-1", "prompt": "中国的首都是哪里？", "reference": "北京"}]
                })
            } else {
                json!({"version": 1, "group": name, "cases": []})
            };
            write_json(&data.join("regression-inputs").join(&file), &payload);
            json!({"name": name, "manifest_file": file})
        })
        .collect();
    write_json(
        &data.join("regression-plan.json"),
        &json!({"version": 1, "criterion": "no_degradation", "groups": groups}),
    );

    GateFixture {
        _root: root,
        data,
        base_model,
        evaluator,
        dev_answers_by_pcm,
    }
}

fn pcm_key(samples: &[f32]) -> String {
    let mut h = Sha256::new();
    for s in samples {
        let v = if *s == 0.0 { 0.0_f32 } else { *s };
        h.update(v.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

#[test]
fn evaluation_code_identity_excludes_legacy_burn_trainers_and_python_scripts() {
    let names = evaluation_code_source_names();
    for forbidden in [
        "speech_audio.rs",
        "speech_audio_checkpoint.rs",
        "speech_audio_round.rs",
        "speech_training.rs",
        "speech_checkpoint.rs",
        "number_audio_v3.rs",
        "audio_main.rs",
        "Cargo.toml",
    ] {
        assert!(
            !names.contains(&forbidden),
            "method-agnostic gate must not hash trainer file {forbidden}"
        );
    }
    assert!(
        names.iter().all(|name| name.ends_with(".rs")),
        "must never hash Python scripts"
    );
    assert_eq!(evaluation_code_sha256().len(), 64);
}

#[test]
fn candidate_artifacts_preregister_verify_and_detect_mutation_across_all_three_formats() {
    let fx = build_fixture(2, true);
    let stop = AtomicBool::new(false);

    // 1. StockBase + offline Python script mutation invariance
    let offline_py = fx._root.path().join("fit_offline.py");
    fs::write(&offline_py, b"print('v1')\n").unwrap();
    let stock_reg = fx._root.path().join("reg-stock");
    let stock_opts = GateOptions {
        data_root: &fx.data,
        base_model_dir: &fx.base_model,
        candidate: &CandidateArtifact::StockBase,
        evaluator_file: &fx.evaluator,
        backend: "ndarray",
        precision: CandidatePrecision::F32,
        r2t2: None,
        breeze: None,
    };
    let reg = preregister_candidate(&stock_opts, &stock_reg, &stop).unwrap();
    assert_eq!(reg.candidate().kind, "stock_base");
    assert_eq!(reg.status(), "insufficient_evidence");
    assert!(!reg.candidate_eligible());
    // Mutating offline Python script MUST NOT invalidate registration!
    fs::write(&offline_py, b"print('v2-modified')\n").unwrap();
    let verified = verify_candidate_registration(&stock_opts, &stock_reg, &stop).unwrap();
    assert_eq!(verified.protocol_sha256(), reg.protocol_sha256());
    // Refuses to overwrite existing registration directory.
    assert!(
        preregister_candidate(&stock_opts, &stock_reg, &stop)
            .err()
            .unwrap()
            .contains("already exists")
    );

    // 2. StandaloneWeights (e.g. BaseRSI in-place rewritten model.safetensors)
    let standalone_dir = fx._root.path().join("standalone-basersi");
    write_lfm3_model(&standalone_dir, b"basersi-rewritten-weights-v1");
    let standalone = CandidateArtifact::StandaloneWeights {
        model_dir: standalone_dir.clone(),
    };
    let standalone_opts = GateOptions {
        data_root: &fx.data,
        base_model_dir: &fx.base_model,
        candidate: &standalone,
        evaluator_file: &fx.evaluator,
        backend: "ndarray",
        precision: CandidatePrecision::F32,
        r2t2: None,
        breeze: None,
    };
    let standalone_reg = fx._root.path().join("reg-standalone");
    let sreg = preregister_candidate(&standalone_opts, &standalone_reg, &stop).unwrap();
    assert_eq!(sreg.candidate().kind, "standalone_weights");
    assert_ne!(sreg.candidate_sha256(), reg.candidate_sha256());
    verify_candidate_registration(&standalone_opts, &standalone_reg, &stop).unwrap();
    // Mutating standalone weights fails verification closed.
    fs::write(
        standalone_dir.join("model.safetensors"),
        b"basersi-rewritten-weights-v2",
    )
    .unwrap();
    assert!(
        verify_candidate_registration(&standalone_opts, &standalone_reg, &stop)
            .err()
            .unwrap()
            .contains("changed")
    );

    // 3. LoopAdapter (loop-lfm3-v1)
    let adapter_dir = fx._root.path().join("loop-adapter");
    write_loop_adapter(&adapter_dir, b"loop-adapter-weights-v1");
    let loop_cand = CandidateArtifact::LoopAdapter {
        adapter_dir: adapter_dir.clone(),
        runtime: Some(LoopRuntimeOptions {
            depth: 2,
            cd_omega: 0.0,
            cd_ref: LoopCdRef::Prev,
            anchor_only: false,
        }),
    };
    let loop_opts = GateOptions {
        data_root: &fx.data,
        base_model_dir: &fx.base_model,
        candidate: &loop_cand,
        evaluator_file: &fx.evaluator,
        backend: "ndarray",
        precision: CandidatePrecision::F16,
        r2t2: None,
        breeze: None,
    };
    let loop_reg = fx._root.path().join("reg-loop");
    let lreg = preregister_candidate(&loop_opts, &loop_reg, &stop).unwrap();
    assert_eq!(lreg.candidate().kind, "loop_lfm3_v1");
    assert_eq!(lreg.candidate().loop_runtime.as_ref().unwrap().depth, 2);
    verify_candidate_registration(&loop_opts, &loop_reg, &stop).unwrap();

    // Changing runtime depth changes candidate_sha256 and fails verification against frozen reg.
    let loop_depth3 = CandidateArtifact::LoopAdapter {
        adapter_dir: adapter_dir.clone(),
        runtime: Some(LoopRuntimeOptions {
            depth: 3,
            cd_omega: 0.0,
            cd_ref: LoopCdRef::Prev,
            anchor_only: false,
        }),
    };
    let id_d3 = fingerprint_candidate(
        &fx.base_model,
        &loop_depth3,
        "ndarray",
        CandidatePrecision::F16,
        &stop,
    )
    .unwrap();
    assert_ne!(id_d3.candidate_sha256, lreg.candidate_sha256());

    // Tampering adapter.safetensors fails SHA-256 check immediately.
    fs::write(adapter_dir.join("adapter.safetensors"), b"tampered-weights").unwrap();
    assert!(
        verify_candidate_registration(&loop_opts, &loop_reg, &stop)
            .err()
            .unwrap()
            .contains("SHA-256 mismatch")
    );

    // Symlink inside adapter directory fails closed.
    let link_adapter = fx._root.path().join("loop-adapter-symlink");
    write_loop_adapter(&link_adapter, b"loop-weights-link");
    std::os::unix::fs::symlink(
        link_adapter.join("adapter.safetensors"),
        link_adapter.join("extra.link"),
    )
    .unwrap();
    let link_cand = CandidateArtifact::LoopAdapter {
        adapter_dir: link_adapter,
        runtime: None,
    };
    assert!(
        fingerprint_candidate(
            &fx.base_model,
            &link_cand,
            "ndarray",
            CandidatePrecision::F32,
            &stop
        )
        .err()
        .unwrap()
        .contains("symlink")
    );
}

#[test]
fn injected_30_case_run_records_journal_recomputes_stats_and_stays_insufficient_evidence() {
    let fx = build_fixture(30, true);
    let stop = AtomicBool::new(false);
    let adapter_dir = fx._root.path().join("loop-adapter-30");
    write_loop_adapter(&adapter_dir, b"loop-weights-30");
    let cand = CandidateArtifact::LoopAdapter {
        adapter_dir,
        runtime: None,
    };
    let opts = GateOptions {
        data_root: &fx.data,
        base_model_dir: &fx.base_model,
        candidate: &cand,
        evaluator_file: &fx.evaluator,
        backend: "ndarray",
        precision: CandidatePrecision::F32,
        r2t2: None,
        breeze: None,
    };
    let reg_dir = fx._root.path().join("reg-30");
    let reg = preregister_candidate(&opts, &reg_dir, &stop).unwrap();
    let report_dir = fx._root.path().join("report-30");
    let answers = fx.dev_answers_by_pcm.clone();

    let report = evaluate_development_with(
        &opts,
        &reg_dir,
        &report_dir,
        &stop,
        |arm, _inst, pcm, emit| {
            let key = pcm_key(pcm);
            if let Some(&ans) = answers.get(&key) {
                if arm == "candidate" {
                    emit(&ans.to_string())?;
                } else {
                    emit("0")?;
                }
            } else {
                // Equal-length silence
                emit("无")?;
            }
            Ok(TextEnd::Stop(7))
        },
    )
    .unwrap();

    assert_eq!(report["execution"], "injected_unverified");
    assert_eq!(report["status"], "insufficient_evidence");
    assert_eq!(report["candidate_eligible"], false);
    assert_eq!(report["baseline"]["original_correct"], 0);
    assert_eq!(report["candidate_metrics"]["original_correct"], 30);
    assert_eq!(report["candidate_metrics"]["swapped_correct"], 30);
    assert_eq!(report["candidate_metrics"]["silence_numeric_responses"], 0);
    assert_eq!(report["gate_evaluation"]["enough_cases_30"], true);
    assert_eq!(report["gate_evaluation"]["independent_groups"], true);
    assert_eq!(report["gate_evaluation"]["gain_at_least_five_points"], true);
    assert_eq!(report["gate_evaluation"]["confidence_lower_positive"], true);
    assert_eq!(
        report["gate_evaluation"]["normal_end_no_degradation"]["all_conditions"],
        true
    );
    assert_eq!(report["gate_evaluation"]["numeric_gate_passed"], true);
    assert!(
        report["missing_evidence"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "real native lfm3-omni execution")
    );

    // Journal exists with 0600 permissions and passes independent recheck.
    let rechecked = recheck_candidate_report(&reg, &report_dir, &stop).unwrap();
    assert_eq!(rechecked["recheck"], "verified");
    assert_eq!(rechecked["candidate_eligible"], false);

    // Tampering report.json status or candidate_eligible must fail recheck closed.
    let report_path = report_dir.join("report.json");
    let original_bytes = fs::read(&report_path).unwrap();
    let mut forged: Value = serde_json::from_slice(&original_bytes).unwrap();
    forged["status"] = "passed".into();
    forged["candidate_eligible"] = true.into();
    fs::write(&report_path, serde_json::to_vec_pretty(&forged).unwrap()).unwrap();
    assert!(
        recheck_candidate_report(&reg, &report_dir, &stop)
            .unwrap_err()
            .contains("forged")
    );

    // Restoring report.json then tampering raw-observations.jsonl must fail SHA-256 check.
    fs::write(&report_path, &original_bytes).unwrap();
    let journal_path = report_dir.join("raw-observations.jsonl");
    let mut jbytes = fs::read(&journal_path).unwrap();
    jbytes.extend_from_slice(b"\n");
    fs::write(&journal_path, &jbytes).unwrap();
    assert!(
        recheck_candidate_report(&reg, &report_dir, &stop)
            .unwrap_err()
            .contains("SHA-256 mismatch")
    );
}

#[test]
fn failure_closed_on_invalid_stop_cancellation_non_independent_groups_and_normal_end_regression() {
    let stop = AtomicBool::new(false);

    // 1. Non-independent groups (shared speaker across 30 cases) -> interval_95 = null
    let fx_dep = build_fixture(30, false);
    let opts_dep = GateOptions {
        data_root: &fx_dep.data,
        base_model_dir: &fx_dep.base_model,
        candidate: &CandidateArtifact::StockBase,
        evaluator_file: &fx_dep.evaluator,
        backend: "ndarray",
        precision: CandidatePrecision::F32,
        r2t2: None,
        breeze: None,
    };
    let reg_dep = fx_dep._root.path().join("reg-dep");
    preregister_candidate(&opts_dep, &reg_dep, &stop).unwrap();
    let rep_dep = fx_dep._root.path().join("rep-dep");
    let answers_dep = fx_dep.dev_answers_by_pcm.clone();
    let r = evaluate_development_with(&opts_dep, &reg_dep, &rep_dep, &stop, |arm, _, pcm, emit| {
        if let Some(&ans) = answers_dep.get(&pcm_key(pcm)) {
            let answer_text = ans.to_string();
            emit(if arm == "candidate" {
                &answer_text
            } else {
                "0"
            })?;
            Ok(TextEnd::Stop(7))
        } else {
            // Simulate silence normal-end regression on candidate!
            emit("无")?;
            Ok(if arm == "candidate" {
                TextEnd::Limit
            } else {
                TextEnd::Stop(7)
            })
        }
    })
    .unwrap();
    assert_eq!(r["gate_evaluation"]["independent_groups"], false);
    assert!(r["paired_statistics"]["interval_95"].is_null());
    assert_eq!(
        r["gate_evaluation"]["normal_end_no_degradation"]["silence"],
        false
    );
    assert_eq!(r["gate_evaluation"]["numeric_gate_passed"], false);

    // 2. Invalid stop token fails closed and writes failure record without publishing report.json
    let fx2 = build_fixture(2, true);
    let opts2 = GateOptions {
        data_root: &fx2.data,
        base_model_dir: &fx2.base_model,
        candidate: &CandidateArtifact::StockBase,
        evaluator_file: &fx2.evaluator,
        backend: "ndarray",
        precision: CandidatePrecision::F32,
        r2t2: None,
        breeze: None,
    };
    let reg2 = fx2._root.path().join("reg-2");
    preregister_candidate(&opts2, &reg2, &stop).unwrap();
    let rep_bad_stop = fx2._root.path().join("rep-bad-stop");
    let err = evaluate_development_with(&opts2, &reg2, &rep_bad_stop, &stop, |_, _, _, emit| {
        emit("13")?;
        Ok(TextEnd::Stop(99))
    })
    .unwrap_err();
    assert!(err.contains("stop token"), "{err}");
    assert!(!rep_bad_stop.join("report.json").exists());
    let journal = fs::read_to_string(rep_bad_stop.join("raw-observations.jsonl")).unwrap();
    assert!(journal.contains("\"record\":\"failure\""));

    // 3. Cancellation mid-run preserves partial synced journal and refuses to publish report.json
    let rep_cancel = fx2._root.path().join("rep-cancel");
    let cancel_flag = AtomicBool::new(false);
    let mut seen = 0usize;
    let err =
        evaluate_development_with(&opts2, &reg2, &rep_cancel, &cancel_flag, |_, _, _, emit| {
            seen += 1;
            if seen == 1 {
                emit("13")?;
                Ok(TextEnd::Stop(7))
            } else {
                cancel_flag.store(true, Ordering::Release);
                Err("interrupted".into())
            }
        })
        .unwrap_err();
    assert!(err.contains("interrupted"), "{err}");
    assert!(!rep_cancel.join("report.json").exists());
    let jlines: Vec<Value> = fs::read_to_string(rep_cancel.join("raw-observations.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(jlines[0]["record"], "incomplete_attempt");
    assert_eq!(
        jlines
            .iter()
            .filter(|row| row["record"] == "observation")
            .count(),
        1
    );
    assert_eq!(jlines.last().unwrap()["record"], "failure");

    // 4. TextEnd::Cancelled logs the cancelled attempt and failure record without publishing report.json
    let rep_end_cancel = fx2._root.path().join("rep-end-cancel");
    let err = evaluate_development_with(
        &opts2,
        &reg2,
        &rep_end_cancel,
        &AtomicBool::new(false),
        |_, _, _, emit| {
            emit("1")?;
            Ok(TextEnd::Cancelled)
        },
    )
    .unwrap_err();
    assert!(err.contains("interrupted"), "{err}");
    assert!(!rep_end_cancel.join("report.json").exists());
    let cancel_journal = fs::read_to_string(rep_end_cancel.join("raw-observations.jsonl")).unwrap();
    assert!(cancel_journal.contains("\"kind\":\"cancelled\""));
    assert!(cancel_journal.contains("\"record\":\"failure\""));
}

#[test]
fn concurrent_preregistration_has_at_most_one_winner_and_never_touches_private_holdout() {
    use std::os::unix::fs::PermissionsExt;

    let fx = build_fixture(2, true);
    // Place an unreadable 0000 private holdout directory alongside data_root;
    // any attempt to open it during preregistration or dev evaluation would fail.
    let private_holdout = fx._root.path().join("private-holdout-do-not-open");
    fs::create_dir(&private_holdout).unwrap();
    fs::write(private_holdout.join("manifest.json"), b"secret").unwrap();
    fs::set_permissions(&private_holdout, fs::Permissions::from_mode(0o000)).unwrap();

    let reg_dir = fx._root.path().join("reg-race");
    let data = fx.data.clone();
    let base = fx.base_model.clone();
    let eval = fx.evaluator.clone();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));

    let results: Vec<Result<String, String>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..2 {
            let b = barrier.clone();
            let d = data.clone();
            let m = base.clone();
            let e = eval.clone();
            let r = reg_dir.clone();
            handles.push(scope.spawn(move || {
                let stop = AtomicBool::new(false);
                let opts = GateOptions {
                    data_root: &d,
                    base_model_dir: &m,
                    candidate: &CandidateArtifact::StockBase,
                    evaluator_file: &e,
                    backend: "ndarray",
                    precision: CandidatePrecision::F32,
                    r2t2: None,
                    breeze: None,
                };
                b.wait();
                preregister_candidate(&opts, &r, &stop).map(|reg| reg.protocol_sha256().to_owned())
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let winners: Vec<_> = results.iter().filter(|r| r.is_ok()).collect();
    assert_eq!(winners.len(), 1, "expected exactly 1 winner: {results:?}");

    // Winner's frozen protocol must remain intact and pass verification.
    let stop = AtomicBool::new(false);
    let opts = GateOptions {
        data_root: &fx.data,
        base_model_dir: &fx.base_model,
        candidate: &CandidateArtifact::StockBase,
        evaluator_file: &fx.evaluator,
        backend: "ndarray",
        precision: CandidatePrecision::F32,
        r2t2: None,
        breeze: None,
    };
    let verified = verify_candidate_registration(&opts, &reg_dir, &stop).unwrap();
    assert_eq!(verified.protocol_sha256(), winners[0].as_ref().unwrap());

    // Duplicate JSON key in report.json must be rejected by recheck_candidate_report.
    let rep_dir = fx._root.path().join("rep-dup-key");
    evaluate_development_with(&opts, &reg_dir, &rep_dir, &stop, |_, _, _, emit| {
        emit("0")?;
        Ok(TextEnd::Stop(7))
    })
    .unwrap();
    let rep_path = rep_dir.join("report.json");
    let raw = fs::read_to_string(&rep_path).unwrap();
    let dup = raw.replacen("\"version\": 2,", "\"version\": 2,\n  \"version\": 2,", 1);
    fs::write(&rep_path, dup).unwrap();
    assert!(recheck_candidate_report(&verified, &rep_dir, &stop).is_err());

    // Restore permissions so tempdir cleanup succeeds cleanly.
    fs::set_permissions(&private_holdout, fs::Permissions::from_mode(0o700)).unwrap();
}
