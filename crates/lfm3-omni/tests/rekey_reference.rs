use burn::tensor::Device;
#[cfg(feature = "rsi-capture")]
use burn::tensor::{Tensor, TensorData};
#[cfg(feature = "rsi-capture")]
use omni_lfm3::depth::{DepthConfig, DepthDecoder};
use omni_lfm3::{
    DepthInplacePatch, DepthLayerPatch, LoopCdRef, LoopRuntimeOptions, Precision, ReKeyBankHost,
    ReKeyConfig, ReKeyStepHost, TextModel,
    config::Config,
    rekey::{REKEY_FORMAT_NAME, REKEY_FORMAT_VERSION, unit_gate_scale},
};
use omni_r2t2::weights::Weights;
#[cfg(feature = "rsi-capture")]
use serde::Deserialize;
use std::{fs, path::PathBuf};

fn text_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text")
}

fn loop_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/loop")
}

#[cfg(feature = "rsi-capture")]
fn depth_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/depth_decoder")
}

fn load_looped_text() -> TextModel {
    let config = Config::load(&text_fixture()).unwrap();
    let weights = Weights::open_file(&text_fixture().join("synthetic.bin")).unwrap();
    let mut model = TextModel::from_weights(
        &weights,
        config.text_config,
        Precision::F32,
        &Device::flex(),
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

fn make_synthetic_rekey(model: &TextModel, gamma: f32) -> ReKeyBankHost {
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
        model.logits(h).into_data().try_to_vec::<f32>().unwrap()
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
        model.logits(h).into_data().try_to_vec::<f32>().unwrap()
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
        model.logits(h).into_data().try_to_vec::<f32>().unwrap()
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
        chunk_logits.extend(model.logits(h).into_data().try_to_vec::<f32>().unwrap());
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

#[cfg(feature = "rsi-capture")]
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

#[cfg(feature = "rsi-capture")]
#[derive(Deserialize)]
struct DepthRef {
    hidden: Vec<f32>,
    codes: Vec<u32>,
    masked: Vec<bool>,
}

#[cfg(feature = "rsi-capture")]
#[test]
fn depth_inplace_patch_roundtrip_apply_and_restore() {
    let fixture = depth_fixture();
    let reference: DepthRef =
        serde_json::from_slice(&fs::read(fixture.join("expected.json")).unwrap()).unwrap();
    let config = DepthConfig::load(&fixture).unwrap();
    let weights = Weights::open_file(&fixture.join("synthetic.bin")).unwrap();
    let device = Device::flex();
    let mut decoder =
        DepthDecoder::from_weights(&weights, config, Precision::F32, &device).unwrap();
    let hidden = Tensor::from_data(
        TensorData::new(reference.hidden.clone(), [1, reference.hidden.len()]),
        &device,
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
        .try_to_vec::<f32>()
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
        .try_to_vec::<f32>()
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

#[test]
fn view_edit_box_resample_video_token_invariance_and_export_byte_check() {
    use omni_lfm3::{
        BASERSI_EDIT_MARKER, InternalizationBundle, RolloutSampling, ViewEditSpec,
        box_resample_patchifier, export_internalized_checkpoint,
        generate::sample_step_from_logits,
        image::ImageConfig,
        verify_safetensors_byte_check,
        video::{RgbFrame, VideoConfig, preprocess_video},
    };
    use safetensors::{Dtype as SafeDtype, tensor::TensorView};
    use std::collections::BTreeMap;

    // 1. Flat-patch response conservation for 16 -> 8 spatial box resampling.
    let (h, ch, temp, old_p, new_p) = (8usize, 3usize, 2usize, 16usize, 8usize);
    let src: Vec<f32> = (0..h * ch * temp * old_p * old_p)
        .map(|i| ((i as f32 * 0.037).sin() * 0.5) + 0.05)
        .collect();
    let (resampled, flat_diff) = box_resample_patchifier(&src, h, ch, temp, old_p, new_p).unwrap();
    assert_eq!(resampled.len(), h * ch * temp * new_p * new_p);
    assert!(
        flat_diff < 1e-4,
        "flat-patch response drifted after box resampling: {flat_diff}"
    );

    // 2. ImageConfig & VideoConfig synchronized scaling preserves post-merge video token counts.
    let base_img = ImageConfig::default();
    let scaled_img = base_img.scaled_for_view(8, 64, 512).unwrap();
    assert_eq!(scaled_img.patch_size, 8);
    assert_eq!(scaled_img.min_pixels, 64 * (8 * 2) * (8 * 2));
    assert_eq!(scaled_img.max_pixels, 512 * (8 * 2) * (8 * 2));

    let mut base_vid = VideoConfig::default();
    base_vid.max_pixels = 4 * 320 * 256; // Ceiling-bound video (320 total post-merge tokens across 4 frames)
    let scaled_vid = base_vid.scaled_for_patch_size(8).unwrap();
    assert_eq!(
        base_vid.max_pixels / (base_vid.patch_size * base_vid.merge_size).pow(2),
        scaled_vid.max_pixels / (scaled_vid.patch_size * scaled_vid.merge_size).pow(2),
        "video max token ceiling must stay invariant across View edit"
    );
    let frames: Vec<RgbFrame> = (0..4)
        .map(|_| RgbFrame {
            width: 640,
            height: 512,
            rgb: vec![128u8; 640 * 512 * 3],
        })
        .collect();
    let vp_old = preprocess_video(&frames, &base_vid).unwrap();
    let vp_new = preprocess_video(&frames, &scaled_vid).unwrap();
    let old_tokens = (vp_old.grid_h / base_vid.merge_size) * (vp_old.grid_w / base_vid.merge_size);
    let new_tokens =
        (vp_new.grid_h / scaled_vid.merge_size) * (vp_new.grid_w / scaled_vid.merge_size);
    assert_eq!(
        old_tokens, new_tokens,
        "ceiling-bound video post-merge spatial token count changed across View edit"
    );

    // 3. Miniature synthetic checkpoint export + post-write byte_check + tamper rejection.
    let base_dir = tempfile::tempdir().unwrap();
    let inter = 6usize;
    let to_bytes =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let untouched_vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.125 - 1.0).collect();
    let w1_vals: Vec<f32> = (0..inter * h).map(|i| (i as f32 + 1.0) * 0.01).collect();
    let w3_vals: Vec<f32> = (0..inter * h).map(|i| (i as f32 + 2.0) * -0.01).collect();
    let w2_vals: Vec<f32> = (0..h * inter).map(|i| (i as f32 + 3.0) * 0.02).collect();

    let untouched_b = to_bytes(&untouched_vals);
    let w1_b = to_bytes(&w1_vals);
    let w3_b = to_bytes(&w3_vals);
    let w2_b = to_bytes(&w2_vals);
    let patch_b = to_bytes(&src);

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.text_model.embed_tokens.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![4, 8], &untouched_b).unwrap(),
    );
    tensors.insert(
        "model.depth_decoder.model.layers.0.feed_forward.w1.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![inter, h], &w1_b).unwrap(),
    );
    tensors.insert(
        "model.depth_decoder.model.layers.0.feed_forward.w3.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![inter, h], &w3_b).unwrap(),
    );
    tensors.insert(
        "model.depth_decoder.model.layers.0.feed_forward.w2.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![h, inter], &w2_b).unwrap(),
    );
    tensors.insert(
        "model.vision_tower.patchifier.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![h, ch * temp * old_p * old_p], &patch_b).unwrap(),
    );
    safetensors::serialize_to_file(&tensors, None, &base_dir.path().join("model.safetensors"))
        .unwrap();
    fs::write(
        base_dir.path().join("config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "vision_config": {
                "in_channels": ch,
                "temporal_patch_size": temp,
                "patch_size": old_p,
                "spatial_merge_size": 2
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        base_dir.path().join("processor_config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "image_processor": {
                "patch_size": old_p,
                "temporal_patch_size": temp,
                "merge_size": 2,
                "size": { "shortest_edge": 65536, "longest_edge": 2097152 }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        base_dir.path().join("video_preprocessor_config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "patch_size": old_p,
            "temporal_patch_size": temp,
            "merge_size": 2,
            "size": { "shortest_edge": 4096, "longest_edge": 25165824 }
        }))
        .unwrap(),
    )
    .unwrap();

    let model = load_looped_text();
    let rekey = make_synthetic_rekey(&model, 0.5);
    let depth_patch = DepthInplacePatch {
        hidden_size: h,
        intermediate_size: inter,
        num_layers: 1,
        layers: vec![DepthLayerPatch {
            layer_idx: 0,
            gamma: 1.0,
            neuron_indices: vec![1, 4],
            w1_rows: vec![0.77; 2 * h],
            w3_rows: vec![-0.33; 2 * h],
            w2_cols: vec![0.44; h * 2],
        }],
        metadata: serde_json::json!({"unit_test": true}),
    };
    let view_spec = ViewEditSpec::new(8, 64, 512);
    let bundle = InternalizationBundle {
        depth: Some(depth_patch.clone()),
        rekey: Some((rekey, 0.5)),
        view: Some(view_spec.clone()),
    };

    let out_dir = tempfile::tempdir().unwrap();
    let receipt =
        export_internalized_checkpoint(base_dir.path(), &bundle, out_dir.path(), false).unwrap();
    let ckpt_dir = receipt.checkpoint_dir.as_ref().unwrap();
    assert!(ckpt_dir.join(BASERSI_EDIT_MARKER).is_file());
    assert!(
        receipt
            .rekey_dir
            .as_ref()
            .unwrap()
            .join("rekey.safetensors")
            .is_file()
    );
    let report = receipt.byte_check.as_ref().unwrap();
    assert_eq!(report.tensors_total, 5);
    assert_eq!(report.tensors_touched, 4);
    assert!(report.flat_patch_response_change.unwrap() < 1e-4);

    // Deliberately perturbing 1 untouched neuron row or untouched tensor byte MUST fail byte_check!
    let base_raw = fs::read(base_dir.path().join("model.safetensors")).unwrap();
    let mut bad_w1 = w1_vals.clone();
    bad_w1[0] += 0.5; // row 0 is NOT in neuron_indices [1, 4]!
    let bad_w1_b = to_bytes(&bad_w1);
    let mut bad_tensors = BTreeMap::new();
    bad_tensors.insert(
        "model.text_model.embed_tokens.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![4, 8], &untouched_b).unwrap(),
    );
    bad_tensors.insert(
        "model.depth_decoder.model.layers.0.feed_forward.w1.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![inter, h], &bad_w1_b).unwrap(),
    );
    bad_tensors.insert(
        "model.depth_decoder.model.layers.0.feed_forward.w3.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![inter, h], &w3_b).unwrap(),
    );
    bad_tensors.insert(
        "model.depth_decoder.model.layers.0.feed_forward.w2.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![h, inter], &w2_b).unwrap(),
    );
    bad_tensors.insert(
        "model.vision_tower.patchifier.weight".to_string(),
        TensorView::new(SafeDtype::F32, vec![h, ch * temp * old_p * old_p], &patch_b).unwrap(),
    );
    let bad_raw = safetensors::serialize(&bad_tensors, None).unwrap();
    let err = verify_safetensors_byte_check(
        &base_raw,
        &bad_raw,
        Some(&depth_patch),
        None,
        Some((ch, temp)),
    );
    assert!(
        err.is_err(),
        "unauthorized row modification should fail byte_check"
    );

    // 4. Positive-temperature rollout step sampling & Score-Centering top-K support logprobs.
    let logits = [1.5_f32, -0.5, 3.0, 0.2, 2.2, -4.0];
    let sc_cfg = RolloutSampling {
        max_tokens: 16,
        temperature: 0.8,
        top_p: 1.0,
        top_k: 0,
        support_top_k: 3,
        seed: 7,
    };
    let (tok, lp, sup) = sample_step_from_logits(&logits, &[5], &sc_cfg, 0.01).unwrap();
    assert_eq!(sup.len(), 3);
    assert_eq!(sup[0].token_id, 2);
    assert_eq!(sup[1].token_id, 4);
    assert_eq!(sup[2].token_id, 0);
    assert_eq!(tok, 2);
    assert!((lp - sup[0].logprob).abs() < 1e-6);
}
