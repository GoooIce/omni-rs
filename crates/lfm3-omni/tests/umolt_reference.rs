use burn::tensor::{Device, TensorData};
use omni_lfm3::{
    Precision, ReKeyBankHost, ReKeyConfig, ReKeyStepHost, TextModel, UMoltRuntimeOptions,
    config::Config,
    rekey::{
        REKEY_FORMAT_NAME, REKEY_FORMAT_VERSION, UnrolledStage, UnrolledStep, unit_gate_scale,
    },
};
use omni_r2t2::weights::Weights;
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::PathBuf};

#[derive(Deserialize)]
struct UMoltExpected {
    prompt_ids: Vec<u32>,
    decode_ids: Vec<u32>,
    tail_receptive_field: usize,
    cases: BTreeMap<String, Vec<Vec<f32>>>,
}

fn umolt_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/umolt")
}

fn load_model() -> TextModel {
    let dir = umolt_fixture();
    let config = Config::load(&dir).unwrap();
    let weights = Weights::open_file(&dir.join("synthetic.bin")).unwrap();
    TextModel::from_weights(
        &weights,
        config.text_config,
        Precision::F32,
        &Device::flex(),
    )
    .unwrap()
}

fn max_abs_diff(actual: TensorData, expected: &[Vec<f32>]) -> f32 {
    let actual = actual.try_to_vec::<f32>().unwrap();
    let expected: Vec<_> = expected.iter().flatten().copied().collect();
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn umolt_stage1a_matches_pytorch_full_tail_skip_and_multiturn() {
    let dir = umolt_fixture();
    let expected: UMoltExpected =
        serde_json::from_slice(&fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let mut all_ids = expected.prompt_ids.clone();
    all_ids.extend_from_slice(&expected.decode_ids);

    // 1. Stock baseline parity
    let mut model = load_model();
    let mut c_stock = model.new_cache();
    let h_stock = model.forward(&all_ids, &mut c_stock).unwrap();
    let err_stock = max_abs_diff(model.logits(h_stock).into_data(), &expected.cases["stock"]);
    assert!(err_stock < 1.5e-4, "stock err={err_stock}");

    // 2. Install Stage-1a adapter (`mola_layers=[]`, `decoder_lora_rank=4`)
    model
        .install_umolt_adapter_from_dir(&dir.join("stage1a_adapter"), None)
        .unwrap();
    assert_eq!(model.umolt_adapter_config().unwrap().split_layer, 3);

    // 2a. alpha=0.0, use_decoder_lora=false restores exact stock
    model
        .set_umolt_runtime(UMoltRuntimeOptions {
            cross_alpha: Some(0.0),
            use_tail_skip: false,
            use_decoder_lora: false,
            use_encoder_lora: Some(false),
        })
        .unwrap();
    let mut c_a0 = model.new_cache();
    let h_a0 = model.forward(&all_ids, &mut c_a0).unwrap();
    let err_a0 = max_abs_diff(model.logits(h_a0).into_data(), &expected.cases["stock"]);
    assert!(err_a0 < 1.5e-4, "alpha=0 err={err_a0}");

    // 2b. alpha=0.5 soft blend matches PyTorch
    model
        .set_umolt_runtime(UMoltRuntimeOptions {
            cross_alpha: Some(0.5),
            use_tail_skip: false,
            use_decoder_lora: true,
            use_encoder_lora: None,
        })
        .unwrap();
    let mut c_a05 = model.new_cache();
    let h_a05 = model.forward(&all_ids, &mut c_a05).unwrap();
    let err_a05 = max_abs_diff(
        model.logits(h_a05).into_data(),
        &expected.cases["stage1a_alpha05"],
    );
    assert!(err_a05 < 1.5e-4, "alpha=0.5 err={err_a05}");

    // 2c. Full forward at alpha=1.0 matches PyTorch
    model
        .set_umolt_runtime(UMoltRuntimeOptions {
            cross_alpha: Some(1.0),
            use_tail_skip: true,
            use_decoder_lora: true,
            use_encoder_lora: None,
        })
        .unwrap();
    let mut c_full = model.new_cache();
    let h_full = model.forward(&all_ids, &mut c_full).unwrap();
    let err_full = max_abs_diff(
        model.logits(h_full).into_data(),
        &expected.cases["stage1a_full"],
    );
    assert!(err_full < 1.5e-4, "stage1a full err={err_full}");

    // 2d. Bounded tail-window prefill skip (`P=20 > tail_rf+1=6` -> skips 14 tokens) + 4 decode steps
    let mut c_skip = model.new_cache();
    let prompt_emb = model.embed_tokens(&expected.prompt_ids).unwrap();
    let h_pref = model
        .forward_embeddings_tail(prompt_emb, &mut c_skip, true)
        .unwrap();
    assert_eq!(h_pref.dims()[1], 1);
    let expected_skip = expected.prompt_ids.len() - 1 - expected.tail_receptive_field;
    assert_eq!(c_skip.decoder_skipped_tokens(), expected_skip);
    let last_idx = expected.prompt_ids.len() - 1;
    let err_pref = max_abs_diff(
        model.logits(h_pref).into_data(),
        &expected.cases["stage1a_full"][last_idx..last_idx + 1],
    );
    assert!(err_pref < 1.5e-4, "tail-skip prefill err={err_pref}");

    for (step, &tok) in expected.decode_ids.iter().enumerate() {
        let ht = model.forward(&[tok], &mut c_skip).unwrap();
        let pos = expected.prompt_ids.len() + step;
        let err_step = max_abs_diff(
            model.logits(ht).into_data(),
            &expected.cases["stage1a_full"][pos..pos + 1],
        );
        assert!(err_step < 1.5e-4, "decode step {step} err={err_step}");
    }

    // 2e. Multi-turn chunked prefill (long turn [0..14] skips, short turn [14..20] increments cleanly)
    let mut c_mt = model.new_cache();
    let turn1 = model.embed_tokens(&expected.prompt_ids[..14]).unwrap();
    let _ = model
        .forward_embeddings_tail(turn1, &mut c_mt, true)
        .unwrap();
    assert_eq!(
        c_mt.decoder_skipped_tokens(),
        14 - 1 - expected.tail_receptive_field
    );
    let skip_after_t1 = c_mt.decoder_skipped_tokens();
    let turn2 = model.embed_tokens(&expected.prompt_ids[14..]).unwrap();
    let h_t2 = model
        .forward_embeddings_tail(turn2, &mut c_mt, true)
        .unwrap();
    // Short turn2 (len=6 <= tail_rf+1) continues incrementally without clearing decoder_local
    assert_eq!(c_mt.decoder_skipped_tokens(), skip_after_t1);
    let [_, t2_n, t2_w] = h_t2.dims();
    let h_t2_last = h_t2.slice([0..1, t2_n - 1..t2_n, 0..t2_w]);
    let err_t2 = max_abs_diff(
        model.logits(h_t2_last).into_data(),
        &expected.cases["stage1a_full"][last_idx..last_idx + 1],
    );
    assert!(err_t2 < 1.5e-4, "multiturn err={err_t2}");

    // 2f. clear_umolt_adapter restores stock exactly
    model.clear_umolt_adapter();
    let mut c_after = model.new_cache();
    let h_after = model.forward(&all_ids, &mut c_after).unwrap();
    let err_after = max_abs_diff(model.logits(h_after).into_data(), &expected.cases["stock"]);
    assert!(err_after < 1.5e-4, "clear restore err={err_after}");
}

#[test]
fn umolt_stage1c_prompt_encoder_lora_matches_pytorch_and_ablation() {
    let dir = umolt_fixture();
    let expected: UMoltExpected =
        serde_json::from_slice(&fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let mut model = load_model();
    model
        .install_umolt_adapter_from_dir(&dir.join("stage1c_adapter"), None)
        .unwrap();
    assert!(model.umolt_adapter_config().unwrap().prompt_encoder_lora);

    let mut cache = model.new_cache();
    let prompt_emb = model.embed_tokens(&expected.prompt_ids).unwrap();
    let h_pref = model
        .forward_embeddings_tail(prompt_emb, &mut cache, true)
        .unwrap();
    assert_eq!(
        cache.decoder_skipped_tokens(),
        expected.prompt_ids.len() - 1 - expected.tail_receptive_field
    );

    let ref_steps = &expected.cases["stage1c_prefill_last_plus_decode"];
    let err_pref = max_abs_diff(model.logits(h_pref).into_data(), &ref_steps[0..1]);
    assert!(err_pref < 1.5e-4, "stage1c prefill err={err_pref}");

    for (step, &tok) in expected.decode_ids.iter().enumerate() {
        let ht = model.forward(&[tok], &mut cache).unwrap();
        let err_step = max_abs_diff(model.logits(ht).into_data(), &ref_steps[step + 1..step + 2]);
        assert!(
            err_step < 1.5e-4,
            "stage1c decode step {step} err={err_step}"
        );
    }

    // Disabling encoder_lora reproduces stage1a_full identically
    model
        .set_umolt_runtime(UMoltRuntimeOptions {
            cross_alpha: Some(1.0),
            use_tail_skip: true,
            use_decoder_lora: true,
            use_encoder_lora: Some(false),
        })
        .unwrap();
    let mut c_nolora = model.new_cache();
    let prompt_emb2 = model.embed_tokens(&expected.prompt_ids).unwrap();
    let h_nl = model
        .forward_embeddings_tail(prompt_emb2, &mut c_nolora, true)
        .unwrap();
    let last_idx = expected.prompt_ids.len() - 1;
    let err_nl = max_abs_diff(
        model.logits(h_nl).into_data(),
        &expected.cases["stage1a_full"][last_idx..last_idx + 1],
    );
    assert!(err_nl < 1.5e-4, "stage1c enc_lora=false err={err_nl}");
}

#[test]
fn umolt_always_encoder_lora_applies_to_prefill_and_decode_with_tail_skip() {
    let dir = umolt_fixture();
    let expected: UMoltExpected =
        serde_json::from_slice(&fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let mut all_ids = expected.prompt_ids.clone();
    all_ids.extend_from_slice(&expected.decode_ids);

    // Clone stage1c weights into a temp adapter with `always_encoder_lora: true`
    let tmp = tempfile::tempdir().unwrap();
    let ad = tmp.path().join("always_enc_adapter");
    fs::create_dir_all(&ad).unwrap();
    fs::copy(
        dir.join("stage1c_adapter/umolt_adapter.safetensors"),
        ad.join("umolt_adapter.safetensors"),
    )
    .unwrap();
    let mut cfg: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("stage1c_adapter/umolt_config.json")).unwrap())
            .unwrap();
    cfg["prompt_encoder_lora"] = serde_json::Value::Bool(false);
    cfg["always_encoder_lora"] = serde_json::Value::Bool(true);
    fs::write(
        ad.join("umolt_config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut model = load_model();
    model.install_umolt_adapter_from_dir(&ad, None).unwrap();
    let acfg = model.umolt_adapter_config().unwrap();
    assert!(acfg.always_encoder_lora);
    assert!(!acfg.prompt_encoder_lora);

    // 1. Single-call full forward vs chunked tail-skip prefill + autoregressive decode (zero seam!)
    let mut c_full = model.new_cache();
    let h_full = model.forward(&all_ids, &mut c_full).unwrap();
    let logits_full = model
        .logits(h_full)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let vocab = logits_full.len() / all_ids.len();
    let full_rows: Vec<Vec<f32>> = logits_full.chunks(vocab).map(|c| c.to_vec()).collect();

    let mut c_skip = model.new_cache();
    let prompt_emb = model.embed_tokens(&expected.prompt_ids).unwrap();
    let h_pref = model
        .forward_embeddings_tail(prompt_emb, &mut c_skip, true)
        .unwrap();
    assert_eq!(
        c_skip.decoder_skipped_tokens(),
        expected.prompt_ids.len() - 1 - expected.tail_receptive_field
    );
    let last_idx = expected.prompt_ids.len() - 1;
    let err_pref_seam = max_abs_diff(
        model.logits(h_pref.clone()).into_data(),
        &full_rows[last_idx..last_idx + 1],
    );
    assert!(
        err_pref_seam < 1.5e-4,
        "always_enc prefill seam err={err_pref_seam}"
    );

    // Prefill matches stage1c (same Encoder LoRA on prefill)
    let ref_1c = &expected.cases["stage1c_prefill_last_plus_decode"];
    let err_pref_1c = max_abs_diff(model.logits(h_pref).into_data(), &ref_1c[0..1]);
    assert!(
        err_pref_1c < 1.5e-4,
        "always_enc vs stage1c prefill err={err_pref_1c}"
    );

    // Decode steps match full forward (zero seam) and diverge from prompt-only stage1c
    let mut max_div_from_1c = 0.0_f32;
    for (step, &tok) in expected.decode_ids.iter().enumerate() {
        let ht = model.forward(&[tok], &mut c_skip).unwrap();
        let ldata = model.logits(ht).into_data();
        let pos = expected.prompt_ids.len() + step;
        let err_seam = max_abs_diff(ldata.clone(), &full_rows[pos..pos + 1]);
        assert!(
            err_seam < 1.5e-4,
            "always_enc decode step {step} seam err={err_seam}"
        );
        max_div_from_1c = max_div_from_1c.max(max_abs_diff(ldata, &ref_1c[step + 1..step + 2]));
    }
    assert!(
        max_div_from_1c > 1e-3,
        "always_enc decode must keep Encoder LoRA active (div={max_div_from_1c})"
    );

    // 2. Explicit `use_encoder_lora: Some(false)` restores stage1a_full identically
    model
        .set_umolt_runtime(UMoltRuntimeOptions {
            cross_alpha: Some(1.0),
            use_tail_skip: true,
            use_decoder_lora: true,
            use_encoder_lora: Some(false),
        })
        .unwrap();
    let mut c_off = model.new_cache();
    let prompt_emb2 = model.embed_tokens(&expected.prompt_ids).unwrap();
    let h_off = model
        .forward_embeddings_tail(prompt_emb2, &mut c_off, true)
        .unwrap();
    let err_off = max_abs_diff(
        model.logits(h_off).into_data(),
        &expected.cases["stage1a_full"][last_idx..last_idx + 1],
    );
    assert!(err_off < 1.5e-4, "always_enc off err={err_off}");
}

#[test]
fn umolt_rejects_tampered_sha_and_enforces_mutual_exclusion() {
    let dir = umolt_fixture();
    let tmp = tempfile::tempdir().unwrap();
    let bad = tmp.path().join("bad_adapter");
    fs::create_dir_all(&bad).unwrap();
    fs::copy(
        dir.join("stage1a_adapter/umolt_adapter.safetensors"),
        bad.join("umolt_adapter.safetensors"),
    )
    .unwrap();
    let mut cfg: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("stage1a_adapter/umolt_config.json")).unwrap())
            .unwrap();
    cfg["weights_sha256"] = serde_json::Value::String("0".repeat(64));
    fs::write(
        bad.join("umolt_config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut model = load_model();
    let err = model
        .install_umolt_adapter_from_dir(&bad, None)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("weights_sha256 mismatch"),
        "unexpected err: {err}"
    );

    // Installing ConvLoRA fails while u-lfm3 adapter is active
    model
        .install_umolt_adapter_from_dir(&dir.join("stage1a_adapter"), None)
        .unwrap();
    let zeros = vec![0.0_f32; 16 * 2];
    let conv_err = model.install_conv_lora(0, 2, &zeros, &zeros).unwrap_err();
    assert!(
        conv_err.to_string().contains("u-lfm3"),
        "unexpected err: {conv_err}"
    );
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore]
fn umolt_real_metal_parity_and_long_context_speedup() {
    use std::time::Instant;

    #[derive(Deserialize)]
    struct RealStep {
        top1: u32,
        top1_val: f32,
        sample16: Vec<f32>,
    }
    #[derive(Deserialize)]
    struct RealCase {
        skipped: usize,
        steps: Vec<RealStep>,
    }
    #[derive(Deserialize)]
    struct RealRef {
        prompt_ids: Vec<u32>,
        decode_ids: Vec<u32>,
        cases: BTreeMap<String, RealCase>,
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_dir =
        PathBuf::from(std::env::var("HOME").unwrap()).join("models/LiquidAI/LFM3-Omni-2B");
    let ref_path = root.join("artifacts/looplfm3/u_lfm3_real_parity_ref.json");
    let real_ref: RealRef = serde_json::from_slice(&fs::read(&ref_path).unwrap()).unwrap();
    let device = omni_r2t2::metal_device();

    // 1. Real LFM3-Omni-2B FP32 Metal parity against PyTorch FP32 for BOTH Stage-1a & Stage-1c
    for (label, adapter_rel) in [
        (
            "stage1a_clean",
            "artifacts/looplfm3/u_lfm3_r1_stage1a_clean",
        ),
        (
            "stage1c_prompt_lora",
            "artifacts/looplfm3/u_lfm3_r1_stage1c/final",
        ),
    ] {
        let mut model = TextModel::load(&model_dir, Precision::F32, &device).unwrap();
        model
            .install_umolt_adapter_from_dir(&root.join(adapter_rel), None)
            .unwrap();
        let mut cache = model.new_cache();
        let prompt_emb = model.embed_tokens(&real_ref.prompt_ids).unwrap();
        let h_pref = model
            .forward_embeddings_tail(prompt_emb, &mut cache, true)
            .unwrap();
        let case = &real_ref.cases[label];
        assert_eq!(cache.decoder_skipped_tokens(), case.skipped);

        let check_step = |step_idx: usize, h: burn::tensor::Tensor<3>| {
            let logits = model
                .logits(h)
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            let (top1, top1_val) = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, &v)| (i as u32, v))
                .unwrap();
            let exp = &case.steps[step_idx];
            let sample_err = logits[..16]
                .iter()
                .zip(&exp.sample16)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let top_err = (top1_val - exp.top1_val).abs();
            println!(
                "[real-fp32 {label} step={step_idx}] top1={top1} (exp={}) top_err={top_err:.6} sample16_err={sample_err:.6}",
                exp.top1
            );
            assert_eq!(top1, exp.top1, "{label} step {step_idx} argmax mismatch");
            assert!(
                sample_err < 5e-3 && top_err < 5e-3,
                "{label} step {step_idx} logit err too large: sample={sample_err} top={top_err}"
            );
        };
        check_step(0, h_pref);
        for (i, &tok) in real_ref.decode_ids.iter().enumerate() {
            let ht = model.forward(&[tok], &mut cache).unwrap();
            check_step(i + 1, ht);
        }
    }

    // 2. Real Metal FP16 long-context prefill TTFT + decode latency benchmark (Stage-1a merged LoRA)
    let mut model = TextModel::load(&model_dir, Precision::F16, &device).unwrap();
    let sync = |t: burn::tensor::Tensor<3>| {
        let [_, n, w] = t.dims();
        let _ = t
            .slice([0..1, n - 1..n, 0..1])
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        let _ = w;
    };

    let mut stock_ms = BTreeMap::new();
    for p_len in [512usize, 1024, 2048, 4096] {
        let ids: Vec<u32> = (0..p_len).map(|i| ((i * 7 + 41) % 8000) as u32).collect();
        let emb = model.embed_tokens(&ids).unwrap();
        // Warmup
        let mut cw = model.new_cache();
        sync(
            model
                .forward_embeddings_tail(emb.clone(), &mut cw, true)
                .unwrap(),
        );
        let mut runs = Vec::new();
        for _ in 0..3 {
            let mut c = model.new_cache();
            let t0 = Instant::now();
            let h = model
                .forward_embeddings_tail(emb.clone(), &mut c, true)
                .unwrap();
            sync(h);
            runs.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        runs.sort_by(|a, b| a.total_cmp(b));
        stock_ms.insert(p_len, runs[1]);
    }

    // Measure stock decode tok/s at P=2048 (3 warmup + 32 timed decode tokens)
    let ids_2k: Vec<u32> = (0..2048).map(|i| ((i * 7 + 41) % 8000) as u32).collect();
    let mut cs_dec = model.new_cache();
    let emb_2k = model.embed_tokens(&ids_2k).unwrap();
    sync(
        model
            .forward_embeddings_tail(emb_2k.clone(), &mut cs_dec, true)
            .unwrap(),
    );
    for i in 0..3u32 {
        sync(model.forward(&[50 + i], &mut cs_dec).unwrap());
    }
    let t0_sd = Instant::now();
    for i in 0..32u32 {
        sync(model.forward(&[100 + i], &mut cs_dec).unwrap());
    }
    let stock_dec_ms = t0_sd.elapsed().as_secs_f64() * 1000.0 / 32.0;

    model
        .install_umolt_adapter_from_dir(
            &root.join("artifacts/looplfm3/u_lfm3_r1_stage1a_clean"),
            None,
        )
        .unwrap();

    for p_len in [512usize, 1024, 2048, 4096] {
        let ids: Vec<u32> = (0..p_len).map(|i| ((i * 7 + 41) % 8000) as u32).collect();
        let emb = model.embed_tokens(&ids).unwrap();
        let mut cw = model.new_cache();
        sync(
            model
                .forward_embeddings_tail(emb.clone(), &mut cw, true)
                .unwrap(),
        );
        let mut runs = Vec::new();
        let mut skipped = 0usize;
        for _ in 0..3 {
            let mut c = model.new_cache();
            let t0 = Instant::now();
            let h = model
                .forward_embeddings_tail(emb.clone(), &mut c, true)
                .unwrap();
            sync(h);
            runs.push(t0.elapsed().as_secs_f64() * 1000.0);
            skipped = c.decoder_skipped_tokens();
        }
        runs.sort_by(|a, b| a.total_cmp(b));
        let u_ms = runs[1];
        let s_ms = stock_ms[&p_len];
        println!(
            "[metal-f16 prefill] P={p_len:4} | stock={s_ms:7.1}ms | u_r1={u_ms:7.1}ms | speedup={:.2}x | skipped={skipped}",
            s_ms / u_ms
        );
    }

    // Measure u_r1 decode tok/s at P=2048 (3 warmup + 32 timed decode tokens)
    let mut cu_dec = model.new_cache();
    sync(
        model
            .forward_embeddings_tail(emb_2k, &mut cu_dec, true)
            .unwrap(),
    );
    for i in 0..3u32 {
        sync(model.forward(&[50 + i], &mut cu_dec).unwrap());
    }
    let t0_ud = Instant::now();
    for i in 0..32u32 {
        sync(model.forward(&[100 + i], &mut cu_dec).unwrap());
    }
    let u_dec_ms = t0_ud.elapsed().as_secs_f64() * 1000.0 / 32.0;
    println!(
        "[metal-f16 decode @ P=2048] stock={stock_dec_ms:.2} ms/tok ({:.1} tok/s) | u_r1={u_dec_ms:.2} ms/tok ({:.1} tok/s)",
        1000.0 / stock_dec_ms,
        1000.0 / u_dec_ms
    );
}

fn make_umolt_rekey(model: &TextModel, step_indices: &[usize], gamma: f32) -> ReKeyBankHost {
    let cfg = model.text_config();
    let h = cfg.hidden_size;
    let rank = 2;
    let slope = 8.0_f32;
    let threshold = 0.25_f32;
    let ugs = unit_gate_scale(slope, threshold);
    let steps: Vec<UnrolledStep> = step_indices
        .iter()
        .map(|&l| UnrolledStep {
            step_idx: l,
            stage: UnrolledStage::Coda,
            layer_idx: l,
            pass_idx: 0,
            core_offset: -1,
        })
        .collect();
    let step_hosts: Vec<ReKeyStepHost> = steps
        .iter()
        .enumerate()
        .map(|(i, &step)| {
            let phase = (i as f32 + 1.0) * 0.07;
            ReKeyStepHost {
                step,
                up: (0..rank * h)
                    .map(|k| ((k as f32 * 0.13 + phase).sin()) * 0.06)
                    .collect(),
                down: (0..rank * h)
                    .map(|k| ((k as f32 * 0.17 + phase).cos()) * 0.06)
                    .collect(),
                bias: (0..h)
                    .map(|k| ((k as f32 * 0.11 + phase).sin()) * 0.03)
                    .collect(),
                k_const: vec![1.0 / (h as f32); h],
                k_route: (0..h)
                    .map(|k| if k % 2 == 0 { 0.35 } else { -0.1 })
                    .collect(),
                w_gate: (0..h)
                    .map(|k| if k % 2 == 0 { 0.45 } else { -0.15 })
                    .collect(),
            }
        })
        .collect();
    ReKeyBankHost {
        config: ReKeyConfig {
            format: REKEY_FORMAT_NAME.into(),
            version: REKEY_FORMAT_VERSION,
            base_model_type: "lfm3_omni".into(),
            hidden_size: h,
            num_hidden_layers: cfg.num_hidden_layers,
            core_start: 0,
            core_end: 0,
            loop_depth: 1,
            rank,
            slope,
            threshold,
            unit_gate_scale: ugs,
            gamma,
            steps,
            weights_file: "rekey.safetensors".into(),
            weights_sha256: "0".repeat(64),
            metadata: serde_json::json!({"test": "umolt_rekey"}),
        },
        steps: step_hosts,
    }
}

#[test]
fn umolt_rekey_composition_tail_skip_and_telescopic_regap() {
    let dir = umolt_fixture();
    let expected: UMoltExpected =
        serde_json::from_slice(&fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let mut model = load_model();
    model
        .install_umolt_adapter_from_dir(&dir.join("stage1a_adapter"), None)
        .unwrap();

    // Base U-LFM3 logits without ReKeyBank
    let base_logits = {
        let mut c = model.new_cache();
        let emb = model.embed_tokens(&expected.prompt_ids).unwrap();
        let h = model.forward_embeddings_tail(emb, &mut c, true).unwrap();
        model.logits(h).into_data().try_to_vec::<f32>().unwrap()
    };

    // 1. Test both Decoder-only (L3..5, ADR-0015 target) and Full (L0..5) ReKeyBank
    for scope_steps in [&[3usize, 4, 5][..], &[0usize, 1, 2, 3, 4, 5][..]] {
        let tmp = tempfile::tempdir().unwrap();
        let host = make_umolt_rekey(&model, scope_steps, 1.0);
        host.save(tmp.path()).unwrap();
        model.install_rekey_bank_from_dir(tmp.path()).unwrap();

        // gamma=0.0 matches base U-LFM3 bit-identically (< 1e-6)
        model.set_rekey_gamma(0.0).unwrap();
        let zero_logits = {
            let mut c = model.new_cache();
            let emb = model.embed_tokens(&expected.prompt_ids).unwrap();
            let h = model.forward_embeddings_tail(emb, &mut c, true).unwrap();
            model.logits(h).into_data().try_to_vec::<f32>().unwrap()
        };
        let zero_diff = base_logits
            .iter()
            .zip(&zero_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(zero_diff < 1e-6, "gamma=0 drifted: {zero_diff}");

        // gamma=1.0 changes logits and preserves exact tail-window skip parity (< 1e-4)
        model.set_rekey_gamma(1.0).unwrap();
        let mut c_skip = model.new_cache();
        let emb_p = model.embed_tokens(&expected.prompt_ids).unwrap();
        let h_skip_p = model
            .forward_embeddings_tail(emb_p.clone(), &mut c_skip, true)
            .unwrap();
        assert!(
            c_skip.decoder_skipped_tokens() > 0,
            "expected tail skip on synthetic P > tail_receptive_field"
        );
        let skip_pref_logits = model
            .logits(h_skip_p)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let delta_vs_base = base_logits
            .iter()
            .zip(&skip_pref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(delta_vs_base > 1e-4, "rekey had no effect on U-LFM3 logits");

        let mut c_full = model.new_cache();
        let h_full_all = model
            .forward_embeddings_tail(emb_p, &mut c_full, false)
            .unwrap();
        let [_, p_len, w] = h_full_all.dims();
        let h_full_p = h_full_all.slice([0..1, p_len - 1..p_len, 0..w]);
        let full_pref_logits = model
            .logits(h_full_p)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let pref_skip_diff = full_pref_logits
            .iter()
            .zip(&skip_pref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            pref_skip_diff < 1e-4,
            "tail-skip prefill parity failed with rekey ({scope_steps:?}): {pref_skip_diff}"
        );

        for &tok in &expected.decode_ids {
            let hs = model.forward(&[tok], &mut c_skip).unwrap();
            let hf = model.forward(&[tok], &mut c_full).unwrap();
            let ls = model.logits(hs).into_data().try_to_vec::<f32>().unwrap();
            let lf = model.logits(hf).into_data().try_to_vec::<f32>().unwrap();
            let dec_diff = ls
                .iter()
                .zip(&lf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                dec_diff < 1e-4,
                "tail-skip decode parity failed with rekey ({scope_steps:?}): {dec_diff}"
            );
        }

        model.clear_rekey_bank();
    }

    // 2. Fail closed on mismatched loop_depth=2 ReKeyBank while U-LFM3 is active
    let bad_dir = tempfile::tempdir().unwrap();
    let mut bad_host = make_umolt_rekey(&model, &[3, 4, 5], 1.0);
    bad_host.config.loop_depth = 2;
    bad_host.save(bad_dir.path()).unwrap();
    assert!(model.install_rekey_bank_from_dir(bad_dir.path()).is_err());

    // 3. Exact telescopic ReGap capture on U-LFM3 for BOTH Decoder-only (L3..5) and Full (L0..5)
    let student_ids = [1u32, 2, 3, 4, 5, 6, 7];
    let teacher_ids = [9u32, 8, 2, 3, 4, 5, 6, 7];
    let s_emb = model.embed_tokens(&student_ids).unwrap();
    let t_emb = model.embed_tokens(&teacher_ids).unwrap();

    for scope_steps in [&[3usize, 4, 5][..], &[0usize, 1, 2, 3, 4, 5][..]] {
        let cap = model
            .capture_regap_pair(s_emb.clone(), 4, t_emb.clone(), 5, 2, scope_steps, true)
            .unwrap();
        assert_eq!(cap.stream_len, 5);
        assert_eq!(cap.tail_len, 2);
        assert_eq!(cap.mlpin_by_step.len(), scope_steps.len());
        assert_eq!(cap.gap_by_step.len(), scope_steps.len());
        let max_diff = cap.exact_max_abs_diff.unwrap();
        assert!(
            max_diff < 1e-4,
            "U-LFM3 telescopic ReGap exactness failed ({scope_steps:?}): max_diff={max_diff}"
        );

        let route = model
            .capture_route_inputs(s_emb.clone(), 4, 2, true, scope_steps)
            .unwrap();
        assert_eq!(route.total_tokens, 7);
        assert_eq!(route.classes, vec![0, 0, 1, 1, 1, 1, 1]);
        assert_eq!(route.mlpin_by_step.len(), scope_steps.len());
    }
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore]
fn umolt_rekey_real_metal_parity_and_speed() {
    use std::time::Instant;

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_dir =
        PathBuf::from(std::env::var("HOME").unwrap()).join("models/LiquidAI/LFM3-Omni-2B");
    let u_dir = root.join("artifacts/looplfm3/u_lfm3_r1_stage1a_clean");
    let rk_dir = root.join("artifacts/looplfm3/basersi_u_lfm3_82/rekey_H3_privileged_decoder_12");
    let device = omni_r2t2::metal_device();

    // 1. Real LFM3-Omni-2B FP32 Metal: exact 802-token tail-window skip with 12-step ReKeyBank active
    let mut model = TextModel::load(&model_dir, Precision::F32, &device).unwrap();
    model.install_umolt_adapter_from_dir(&u_dir, None).unwrap();
    model.install_rekey_bank_from_dir(&rk_dir).unwrap();
    assert_eq!(model.rekey_bank().unwrap().block_count(), 12);

    let prompt_ids: Vec<u32> = (0..920).map(|i| ((i * 13 + 37) % 8000) as u32).collect();
    let decode_ids = [281u32, 469, 281];
    let emb = model.embed_tokens(&prompt_ids).unwrap();

    let mut c_full = model.new_cache();
    let h_full_all = model
        .forward_embeddings_tail(emb.clone(), &mut c_full, false)
        .unwrap();
    let [_, p_len, w] = h_full_all.dims();
    let h_full_p = h_full_all.slice([0..1, p_len - 1..p_len, 0..w]);

    let mut c_skip = model.new_cache();
    let h_skip_p = model
        .forward_embeddings_tail(emb, &mut c_skip, true)
        .unwrap();
    assert_eq!(c_skip.decoder_skipped_tokens(), 118);

    let check_pair = |tag: &str, hf: burn::tensor::Tensor<3>, hs: burn::tensor::Tensor<3>| {
        let lf = model
            .logits(hf)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        let ls = model
            .logits(hs)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        let diff = lf
            .iter()
            .zip(&ls)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let top_f = lf
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let top_s = ls
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        println!(
            "[real-fp32 umolt+rekey12 {tag}] top_full={top_f} top_skip={top_s} max_logit_diff={diff:.6}"
        );
        assert_eq!(top_f, top_s, "{tag} argmax mismatch");
        assert!(diff < 2e-3, "{tag} tail-skip diff too large: {diff}");
    };
    check_pair("prefill_P920", h_full_p, h_skip_p);
    for (i, &tok) in decode_ids.iter().enumerate() {
        let hf = model.forward(&[tok], &mut c_full).unwrap();
        let hs = model.forward(&[tok], &mut c_skip).unwrap();
        check_pair(&format!("decode_{i}"), hf, hs);
    }
    drop(model);

    // 2. Real LFM3-Omni-2B Metal FP16 speed: u_r1 vs u_r1 + 12-step ReKeyBank (rank=48)
    let mut model = TextModel::load(&model_dir, Precision::F16, &device).unwrap();
    model.install_umolt_adapter_from_dir(&u_dir, None).unwrap();
    let sync = |t: burn::tensor::Tensor<3>| {
        let [_, n, _] = t.dims();
        let _ = t
            .slice([0..1, n - 1..n, 0..1])
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
    };

    let bench_prefill = |m: &TextModel, p_len: usize| -> (f64, usize) {
        let ids: Vec<u32> = (0..p_len).map(|i| ((i * 7 + 41) % 8000) as u32).collect();
        let emb = m.embed_tokens(&ids).unwrap();
        let mut cw = m.new_cache();
        sync(
            m.forward_embeddings_tail(emb.clone(), &mut cw, true)
                .unwrap(),
        );
        let mut runs = Vec::new();
        let mut skipped = 0usize;
        for _ in 0..3 {
            let mut c = m.new_cache();
            let t0 = Instant::now();
            let h = m
                .forward_embeddings_tail(emb.clone(), &mut c, true)
                .unwrap();
            sync(h);
            runs.push(t0.elapsed().as_secs_f64() * 1000.0);
            skipped = c.decoder_skipped_tokens();
        }
        runs.sort_by(|a, b| a.total_cmp(b));
        (runs[1], skipped)
    };

    let bench_decode_2k = |m: &TextModel| -> f64 {
        let ids: Vec<u32> = (0..2048).map(|i| ((i * 7 + 41) % 8000) as u32).collect();
        let emb = m.embed_tokens(&ids).unwrap();
        let mut c = m.new_cache();
        sync(m.forward_embeddings_tail(emb, &mut c, true).unwrap());
        for i in 0..3u32 {
            sync(m.forward(&[50 + i], &mut c).unwrap());
        }
        let t0 = Instant::now();
        for i in 0..32u32 {
            sync(m.forward(&[100 + i], &mut c).unwrap());
        }
        t0.elapsed().as_secs_f64() * 1000.0 / 32.0
    };

    let mut base_ms = BTreeMap::new();
    for p_len in [512usize, 1024, 2048, 4096] {
        let (ms, _) = bench_prefill(&model, p_len);
        base_ms.insert(p_len, ms);
    }
    let base_dec = bench_decode_2k(&model);

    model.install_rekey_bank_from_dir(&rk_dir).unwrap();
    for p_len in [512usize, 1024, 2048, 4096] {
        let (rk_ms, skipped) = bench_prefill(&model, p_len);
        let b_ms = base_ms[&p_len];
        println!(
            "[metal-f16 prefill umolt+rekey12] P={p_len:4} | u_r1={b_ms:6.1}ms | +rekey12={rk_ms:6.1}ms | delta={:+.1}ms ({:+.1}%) | skipped={skipped}",
            rk_ms - b_ms,
            100.0 * (rk_ms - b_ms) / b_ms
        );
    }
    let rk_dec = bench_decode_2k(&model);
    println!(
        "[metal-f16 decode @ P=2048] u_r1={base_dec:.2} ms/tok ({:.1} tok/s) | +rekey12={rk_dec:.2} ms/tok ({:.1} tok/s) | delta={:+.2} ms/tok",
        1000.0 / base_dec,
        1000.0 / rk_dec,
        rk_dec - base_dec
    );
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore]
fn umolt_e4_always_enc_real_metal_parity_and_speed() {
    use std::time::Instant;

    #[derive(Deserialize)]
    struct RealStep {
        top1: u32,
        top1_val: f32,
        sample16: Vec<f32>,
    }
    #[derive(Deserialize)]
    struct RealCase {
        skipped: usize,
        steps: Vec<RealStep>,
    }
    #[derive(Deserialize)]
    struct RealRef {
        prompt_ids: Vec<u32>,
        decode_ids: Vec<u32>,
        cases: BTreeMap<String, RealCase>,
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_dir =
        PathBuf::from(std::env::var("HOME").unwrap()).join("models/LiquidAI/LFM3-Omni-2B");
    let ref_path = root.join("artifacts/looplfm3/u_lfm3_real_parity_ref.json");
    let real_ref: RealRef = serde_json::from_slice(&fs::read(&ref_path).unwrap()).unwrap();
    let e4_dir = root.join("artifacts/looplfm3/u_lfm3_exp_e4_joint_enc/final");
    let device = omni_r2t2::metal_device();

    // 1. Real LFM3-Omni-2B FP32 Metal parity against PyTorch FP32 for E4 (always_encoder_lora r=16 + dec r=32)
    {
        let mut model = TextModel::load(&model_dir, Precision::F32, &device).unwrap();
        model.install_umolt_adapter_from_dir(&e4_dir, None).unwrap();
        assert!(model.umolt_adapter_config().unwrap().always_encoder_lora);

        let mut cache = model.new_cache();
        let prompt_emb = model.embed_tokens(&real_ref.prompt_ids).unwrap();
        let h_pref = model
            .forward_embeddings_tail(prompt_emb, &mut cache, true)
            .unwrap();
        let case = &real_ref.cases["e4_always_enc"];
        assert_eq!(cache.decoder_skipped_tokens(), case.skipped);

        let check_step = |step_idx: usize, h: burn::tensor::Tensor<3>| {
            let logits = model
                .logits(h)
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            let (top1, top1_val) = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, &v)| (i as u32, v))
                .unwrap();
            let exp = &case.steps[step_idx];
            let sample_err = logits[..16]
                .iter()
                .zip(&exp.sample16)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let top_err = (top1_val - exp.top1_val).abs();
            println!(
                "[real-fp32 e4_always_enc step={step_idx}] top1={top1} (exp={}) top_err={top_err:.6} sample16_err={sample_err:.6}",
                exp.top1
            );
            assert_eq!(top1, exp.top1, "e4 step {step_idx} argmax mismatch");
            assert!(
                sample_err < 5e-3 && top_err < 5e-3,
                "e4 step {step_idx} logit err too large: sample={sample_err} top={top_err}"
            );
        };
        check_step(0, h_pref);
        for (i, &tok) in real_ref.decode_ids.iter().enumerate() {
            let ht = model.forward(&[tok], &mut cache).unwrap();
            check_step(i + 1, ht);
        }
    }

    // 2. Real Metal FP16 Prefill (P=512..4096) + Decode (@P=2048) throughput: Stock vs E4 merged LoRA
    let mut model = TextModel::load(&model_dir, Precision::F16, &device).unwrap();
    let sync = |t: burn::tensor::Tensor<3>| {
        let [_, n, _] = t.dims();
        let _ = t
            .slice([0..1, n - 1..n, 0..1])
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
    };
    let bench_prefill = |m: &TextModel, p_len: usize| -> (f64, usize) {
        let ids: Vec<u32> = (0..p_len).map(|i| ((i * 7 + 41) % 8000) as u32).collect();
        let emb = m.embed_tokens(&ids).unwrap();
        let mut cw = m.new_cache();
        sync(
            m.forward_embeddings_tail(emb.clone(), &mut cw, true)
                .unwrap(),
        );
        let mut runs = Vec::new();
        let mut skipped = 0usize;
        for _ in 0..3 {
            let mut c = m.new_cache();
            let t0 = Instant::now();
            sync(
                m.forward_embeddings_tail(emb.clone(), &mut c, true)
                    .unwrap(),
            );
            runs.push(t0.elapsed().as_secs_f64() * 1000.0);
            skipped = c.decoder_skipped_tokens();
        }
        runs.sort_by(|a, b| a.total_cmp(b));
        (runs[1], skipped)
    };
    let bench_decode_2k = |m: &TextModel| -> f64 {
        let ids: Vec<u32> = (0..2048).map(|i| ((i * 7 + 41) % 8000) as u32).collect();
        let emb = m.embed_tokens(&ids).unwrap();
        let mut c = m.new_cache();
        sync(m.forward_embeddings_tail(emb, &mut c, true).unwrap());
        for i in 0..3u32 {
            sync(m.forward(&[50 + i], &mut c).unwrap());
        }
        let t0 = Instant::now();
        for i in 0..32u32 {
            sync(m.forward(&[100 + i], &mut c).unwrap());
        }
        t0.elapsed().as_secs_f64() * 1000.0 / 32.0
    };

    let mut stock_ms = BTreeMap::new();
    for p_len in [512usize, 1024, 2048, 4096] {
        stock_ms.insert(p_len, bench_prefill(&model, p_len).0);
    }
    let stock_dec = bench_decode_2k(&model);

    model.install_umolt_adapter_from_dir(&e4_dir, None).unwrap();
    for p_len in [512usize, 1024, 2048, 4096] {
        let (e4_ms, skipped) = bench_prefill(&model, p_len);
        let s_ms = stock_ms[&p_len];
        println!(
            "[metal-f16 prefill E4] P={p_len:4} | stock={s_ms:6.1}ms | E4={e4_ms:6.1}ms | speedup={:.2}x | skipped={skipped}",
            s_ms / e4_ms
        );
    }
    let e4_dec = bench_decode_2k(&model);
    println!(
        "[metal-f16 decode @ P=2048] stock={stock_dec:.2} ms/tok ({:.1} tok/s) | E4={e4_dec:.2} ms/tok ({:.1} tok/s) | ratio={:.2}x",
        1000.0 / stock_dec,
        1000.0 / e4_dec,
        stock_dec / e4_dec
    );
}
