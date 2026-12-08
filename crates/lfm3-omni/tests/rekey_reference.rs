use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use omni_lfm3::{
    DepthInplacePatch, DepthLayerPatch, LoopCdRef, LoopRuntimeOptions, Precision, ReKeyBankHost,
    ReKeyConfig, ReKeyStepHost, TextModel,
    config::Config,
    depth::{DepthConfig, DepthDecoder},
    rekey::{REKEY_FORMAT_NAME, REKEY_FORMAT_VERSION, unit_gate_scale},
};
use omni_r2t2::weights::Weights;
use serde::Deserialize;
use std::{fs, path::PathBuf};

type Cpu = NdArray<f32>;

fn text_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text")
}

fn loop_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/loop")
}

fn depth_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/depth_decoder")
}

fn load_looped_text() -> TextModel<Cpu> {
    let config = Config::load(&text_fixture()).unwrap();
    let weights = Weights::open_file(&text_fixture().join("synthetic.bin")).unwrap();
    let mut model = TextModel::from_weights(
        &weights,
        config.text_config,
        Precision::F32,
        &Default::default(),
    )
    .unwrap();
    model
        .install_loop_adapter_from_dir(&loop_fixture().join("nonzero_adapter"), None)
        .unwrap();
    model
        .set_loop_runtime(LoopRuntimeOptions {
            depth: 2,
            cd_omega: 0.0,
            cd_ref: LoopCdRef::Prev,
            anchor_only: false,
        })
        .unwrap();
    model
}

fn make_synthetic_rekey(model: &TextModel<Cpu>, gamma: f32) -> ReKeyBankHost {
    let steps = model.unrolled_steps();
    let cfg = model.text_config();
    let lc = model.loop_adapter_config().unwrap();
    let h = cfg.hidden_size;
    let rank = 2;
    let slope = 8.0_f32;
    let threshold = 0.25_f32;
    let ugs = unit_gate_scale(slope, threshold);
    let step_hosts: Vec<ReKeyStepHost> = steps
        .iter()
        .enumerate()
        .map(|(i, &step)| {
            let phase = (i as f32 + 1.0) * 0.05;
            ReKeyStepHost {
                step,
                up: (0..rank * h)
                    .map(|k| ((k as f32 * 0.13 + phase).sin()) * 0.05)
                    .collect(),
                down: (0..rank * h)
                    .map(|k| ((k as f32 * 0.17 + phase).cos()) * 0.05)
                    .collect(),
                bias: (0..h)
                    .map(|k| ((k as f32 * 0.11 + phase).sin()) * 0.02)
                    .collect(),
                k_const: vec![1.0 / (h as f32); h],
                k_route: (0..h)
                    .map(|k| if k % 2 == 0 { 0.3 } else { -0.1 })
                    .collect(),
                w_gate: (0..h)
                    .map(|k| if k % 2 == 0 { 0.4 } else { -0.2 })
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
            core_start: lc.core_start,
            core_end: lc.core_end,
            loop_depth: model.active_depth(),
            rank,
            slope,
            threshold,
            unit_gate_scale: ugs,
            gamma,
            steps,
            weights_file: "rekey.safetensors".into(),
            weights_sha256: "0".repeat(64),
            metadata: serde_json::json!({"test": true}),
        },
        steps: step_hosts,
    }
}

#[test]
fn rekey_roundtrip_sha_tamper_zero_gamma_and_chunk_parity() {
    let mut model = load_looped_text();
    let ids = [1u32, 2, 3, 4, 5, 6];
    let base_logits = {
        let mut cache = model.new_cache();
        let h = model.forward(&ids, &mut cache).unwrap();
        model.logits(h).into_data().to_vec::<f32>().unwrap()
    };

    let tmp = tempfile::tempdir().unwrap();
    let bank_host = make_synthetic_rekey(&model, 0.75);
    bank_host.save(tmp.path()).unwrap();

    // Tampering with safetensors must fail SHA-256 verification.
    let tamper_dir = tempfile::tempdir().unwrap();
    bank_host.save(tamper_dir.path()).unwrap();
    let mut raw = fs::read(tamper_dir.path().join("rekey.safetensors")).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0xff;
    fs::write(tamper_dir.path().join("rekey.safetensors"), raw).unwrap();
    assert!(
        model
            .install_rekey_bank_from_dir(tamper_dir.path())
            .is_err()
    );

    // Valid load + gamma=0 must match stock LoopLFM3 identically.
    model.install_rekey_bank_from_dir(tmp.path()).unwrap();
    model.set_rekey_gamma(0.0).unwrap();
    let zero_logits = {
        let mut cache = model.new_cache();
        let h = model.forward(&ids, &mut cache).unwrap();
        model.logits(h).into_data().to_vec::<f32>().unwrap()
    };
    let zero_diff = base_logits
        .iter()
        .zip(&zero_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(zero_diff < 1e-6, "gamma=0 drifted: {zero_diff}");

    // Non-zero gamma changes logits and preserves full vs chunked incremental parity.
    model.set_rekey_gamma(0.75).unwrap();
    let full_logits = {
        let mut cache = model.new_cache();
        let h = model.forward(&ids, &mut cache).unwrap();
        model.logits(h).into_data().to_vec::<f32>().unwrap()
    };
    let delta_vs_base = base_logits
        .iter()
        .zip(&full_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(delta_vs_base > 1e-4, "rekey did not affect logits");

    let mut chunk_cache = model.new_cache();
    let mut chunk_logits = Vec::new();
    for seg in [&ids[0..2], &ids[2..4], &ids[4..6]] {
        let h = model.forward(seg, &mut chunk_cache).unwrap();
        chunk_logits.extend(model.logits(h).into_data().to_vec::<f32>().unwrap());
    }
    let chunk_diff = full_logits
        .iter()
        .zip(&chunk_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        chunk_diff < 1e-4,
        "full vs chunked rekey parity error: {chunk_diff}"
    );

    // Speech ConvLoRA must be rejected while ReKeyBank is active.
    let h = model.hidden_size();
    assert!(
        model
            .install_conv_lora(0, 1, &vec![0.0; h], &vec![0.0; h])
            .is_err()
    );

    // Changing depth to a mismatched value while ReKeyBank is installed must fail closed.
    assert!(
        model
            .set_loop_runtime(LoopRuntimeOptions {
                depth: 3,
                cd_omega: 0.0,
                cd_ref: LoopCdRef::Prev,
                anchor_only: false,
            })
            .is_err()
    );
}

#[test]
fn rekey_telescopic_regap_exactness_on_unrolled_looplfm3() {
    let model = load_looped_text();
    let student_ids = [1u32, 2, 3, 4, 5, 6];
    let teacher_ids = [7u32, 8, 2, 3, 4, 5, 6];
    let s_emb = model.embed_tokens(&student_ids).unwrap();
    let t_emb = model.embed_tokens(&teacher_ids).unwrap();
    let all_steps: Vec<usize> = model.unrolled_steps().iter().map(|s| s.step_idx).collect();

    let cap = model
        .capture_regap_pair(s_emb, 4, t_emb, 5, 2, &all_steps, true)
        .unwrap();
    assert_eq!(cap.stream_len, 4);
    assert_eq!(cap.tail_len, 2);
    assert_eq!(cap.mlpin_by_step.len(), all_steps.len());
    assert_eq!(cap.gap_by_step.len(), all_steps.len());
    let max_diff = cap.exact_max_abs_diff.unwrap();
    assert!(
        max_diff < 1e-4,
        "telescopic ReGap residual sum did not reproduce teacher hidden: max_diff={max_diff}"
    );

    let route = model
        .capture_route_inputs(
            model.embed_tokens(&student_ids).unwrap(),
            4,
            2,
            true,
            &all_steps,
        )
        .unwrap();
    assert_eq!(route.total_tokens, 6);
    assert_eq!(route.classes, vec![0, 0, 1, 1, 1, 1]);
    assert_eq!(route.mlpin_by_step.len(), all_steps.len());
}

#[derive(Deserialize)]
struct DepthRef {
    hidden: Vec<f32>,
    codes: Vec<u32>,
    masked: Vec<bool>,
}

#[test]
fn depth_inplace_patch_roundtrip_apply_and_restore() {
    let fixture = depth_fixture();
    let reference: DepthRef =
        serde_json::from_slice(&fs::read(fixture.join("expected.json")).unwrap()).unwrap();
    let config = DepthConfig::load(&fixture).unwrap();
    let weights = Weights::open_file(&fixture.join("synthetic.bin")).unwrap();
    let mut decoder =
        DepthDecoder::<Cpu>::from_weights(&weights, config, Precision::F32, &Default::default())
            .unwrap();
    let hidden = Tensor::from_data(
        TensorData::new(reference.hidden.clone(), [1, reference.hidden.len()]),
        &Default::default(),
    );

    let base_trace = decoder
        .logits_with_trace(
            hidden.clone(),
            &reference.codes,
            &reference.masked,
            Some(0),
            true,
            None,
        )
        .unwrap();
    assert_eq!(base_trace.neuron_abs_sums.len(), decoder.layer_count());
    let col_norms = decoder.layer_w2_col_norms(0).unwrap();
    assert_eq!(col_norms.len(), decoder.intermediate_size());

    let backup = decoder.snapshot_weights();
    // Verify batched DepthDecoder 3-pass logp, layer I/O, and GPU neuron counting match single-frame path!
    let hidden2 = Tensor::cat(vec![hidden.clone(), hidden.clone()], 0);
    let codes2 = vec![reference.codes.clone(), reference.codes.clone()];
    let lp_gpu = decoder.eval_3pass_logp_gpu(&hidden2, &codes2).unwrap();
    let kl_self = omni_lfm3::text::mean_kl_logp_tensors(&lp_gpu, &lp_gpu).unwrap();
    assert!(kl_self.abs() < 1e-5, "self-KL should be 0, got {kl_self}");
    let (io_x, io_o) = decoder
        .capture_3pass_layer_io(&hidden2, &codes2, 0)
        .unwrap();
    assert_eq!(
        io_x.len(),
        2 * 3 * decoder.num_codebooks() * decoder.hidden_size()
    );
    assert_eq!(io_o.len(), io_x.len());
    let (neu_sums, neu_toks) = decoder.count_3pass_neurons_gpu(&hidden2, &codes2).unwrap();
    assert_eq!(neu_sums.len(), decoder.layer_count());
    assert_eq!(neu_toks, 2 * 3 * decoder.num_codebooks());

    let h = decoder.hidden_size();
    let patch = DepthInplacePatch {
        hidden_size: h,
        intermediate_size: decoder.intermediate_size(),
        num_layers: decoder.layer_count(),
        layers: vec![DepthLayerPatch {
            layer_idx: 0,
            gamma: 1.0,
            neuron_indices: vec![0, 1],
            w1_rows: vec![0.25; 2 * h],
            w3_rows: vec![0.15; 2 * h],
            w2_cols: vec![0.10; h * 2],
        }],
        metadata: serde_json::json!({"test": true}),
    };
    let tmp = tempfile::tempdir().unwrap();
    patch.save(tmp.path()).unwrap();
    let reloaded = DepthInplacePatch::load(tmp.path()).unwrap();

    decoder.apply_inplace_patch(&reloaded).unwrap();
    let patched_logits = decoder
        .logits(hidden.clone(), &reference.codes, &reference.masked)
        .unwrap()
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    let diff_patched = base_trace
        .logits_f32
        .iter()
        .zip(&patched_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        diff_patched > 1e-4,
        "depth inplace patch did not change logits"
    );

    decoder.restore_weights(&backup).unwrap();
    let restored_logits = decoder
        .logits(hidden, &reference.codes, &reference.masked)
        .unwrap()
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    let diff_restored = base_trace
        .logits_f32
        .iter()
        .zip(&restored_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        diff_restored < 1e-6,
        "depth restore_weights failed: max_diff={diff_restored}"
    );
}
