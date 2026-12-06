use burn::{backend::NdArray, tensor::TensorData};
use omni_lfm3::{LoopCdRef, LoopRuntimeOptions, Precision, TextModel, config::Config};
use omni_r2t2::weights::Weights;
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::PathBuf};

type Cpu = NdArray<f32>;

#[derive(Deserialize)]
struct LoopCase {
    depth: usize,
    cd_omega: f32,
    cd_ref: LoopCdRef,
    anchor_only: bool,
    logits: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct LoopExpected {
    input_ids: Vec<u32>,
    cases: BTreeMap<String, LoopCase>,
}

fn text_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text")
}

fn loop_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/loop")
}

fn load_model() -> TextModel<Cpu> {
    let config = Config::load(&text_fixture()).unwrap();
    let weights = Weights::open_file(&text_fixture().join("synthetic.bin")).unwrap();
    TextModel::from_weights(
        &weights,
        config.text_config,
        Precision::F32,
        &Default::default(),
    )
    .unwrap()
}

fn max_abs_diff(actual: TensorData, expected: &[Vec<f32>]) -> f32 {
    let actual = actual.to_vec::<f32>().unwrap();
    let expected: Vec<_> = expected.iter().flatten().copied().collect();
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn loop_zero_init_matches_stock_base_across_depths() {
    let expected: LoopExpected =
        serde_json::from_slice(&fs::read(loop_fixture().join("expected.json")).unwrap()).unwrap();
    let stock = &expected.cases["t1_stock"].logits;

    let mut model = load_model();
    model
        .install_loop_adapter_from_dir(&loop_fixture().join("zero_adapter"), None)
        .unwrap();

    for depth in [1, 2, 3, 4] {
        model
            .set_loop_runtime(LoopRuntimeOptions {
                depth,
                cd_omega: 0.0,
                cd_ref: LoopCdRef::Prev,
                anchor_only: false,
            })
            .unwrap();
        let mut cache = model.new_cache();
        let hidden = model.forward(&expected.input_ids, &mut cache).unwrap();
        let err = max_abs_diff(model.logits(hidden).into_data(), stock);
        assert!(
            err < 1e-4,
            "zero-init depth={depth} drifted from stock: max_err={err}"
        );
    }
}

#[test]
fn loop_nonzero_matches_pytorch_reference_full_and_chunked() {
    let expected: LoopExpected =
        serde_json::from_slice(&fs::read(loop_fixture().join("expected.json")).unwrap()).unwrap();
    let mut model = load_model();
    model
        .install_loop_adapter_from_dir(&loop_fixture().join("nonzero_adapter"), None)
        .unwrap();

    for (name, case) in &expected.cases {
        model
            .set_loop_runtime(LoopRuntimeOptions {
                depth: case.depth,
                cd_omega: case.cd_omega,
                cd_ref: case.cd_ref,
                anchor_only: case.anchor_only,
            })
            .unwrap();

        let mut full_cache = model.new_cache();
        let hidden = model.forward(&expected.input_ids, &mut full_cache).unwrap();
        let full_err = max_abs_diff(model.logits(hidden).into_data(), &case.logits);
        assert!(
            full_err < 1.5e-4,
            "case {name} full-sequence logit error vs PyTorch: {full_err}"
        );

        let mut chunk_cache = model.new_cache();
        for (start, end) in [(0, 3), (3, 5), (5, 8)] {
            let hidden = model
                .forward(&expected.input_ids[start..end], &mut chunk_cache)
                .unwrap();
            let chunk_err =
                max_abs_diff(model.logits(hidden).into_data(), &case.logits[start..end]);
            assert!(
                chunk_err < 1.5e-4,
                "case {name} chunk {start}..{end} logit error vs PyTorch: {chunk_err}"
            );
        }
    }

    // Confirm non-zero adapter genuinely alters T=2 vs T=1 and full vs anchor_only.
    let stock = &expected.cases["t1_stock"].logits;
    let t2_full = &expected.cases["t2_full"].logits;
    let t2_anchor = &expected.cases["t2_anchor_only"].logits;
    let delta_t2_stock = stock
        .iter()
        .flatten()
        .zip(t2_full.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let delta_t2_anchor = t2_anchor
        .iter()
        .flatten()
        .zip(t2_full.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        delta_t2_stock > 1e-2,
        "expected nonzero adapter delta: {delta_t2_stock}"
    );
    assert!(
        delta_t2_anchor > 1e-3,
        "expected cross-pass state delta vs anchor_only: {delta_t2_anchor}"
    );
}

#[test]
fn loop_adapter_validation_cache_invalidation_and_speech_mutual_exclusion() {
    let expected: LoopExpected =
        serde_json::from_slice(&fs::read(loop_fixture().join("expected.json")).unwrap()).unwrap();
    let stock_logits = &expected.cases["t1_stock"].logits;

    let mut model = load_model();
    let mut linear_cache = model.new_cache();

    // Reject corrupted weights SHA-256 without disturbing the live model.
    let tmp = tempfile::tempdir().unwrap();
    let bad_dir = tmp.path().join("bad_sha");
    fs::create_dir_all(&bad_dir).unwrap();
    let src_dir = loop_fixture().join("nonzero_adapter");
    let mut cfg: serde_json::Value =
        serde_json::from_slice(&fs::read(src_dir.join("loop_config.json")).unwrap()).unwrap();
    cfg["weights_sha256"] = serde_json::json!("0".repeat(64));
    fs::write(
        bad_dir.join("loop_config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    fs::copy(src_dir.join("adapter.bin"), bad_dir.join("adapter.bin")).unwrap();
    assert!(model.install_loop_adapter_from_dir(&bad_dir, None).is_err());
    // Live model remains usable with its prior linear cache.
    assert!(model.forward(&[1, 2], &mut linear_cache).is_ok());

    // Reject invalid runtime options.
    assert!(
        model
            .install_loop_adapter_from_dir(
                &src_dir,
                Some(LoopRuntimeOptions {
                    depth: 0,
                    cd_omega: 0.0,
                    cd_ref: LoopCdRef::Prev,
                    anchor_only: false,
                }),
            )
            .is_err()
    );
    assert!(
        model
            .install_loop_adapter_from_dir(
                &src_dir,
                Some(LoopRuntimeOptions {
                    depth: 2,
                    cd_omega: f32::NAN,
                    cd_ref: LoopCdRef::Prev,
                    anchor_only: false,
                }),
            )
            .is_err()
    );

    // Install valid loop adapter -> invalidates prior linear cache and blocks ConvLoRA.
    model.install_loop_adapter_from_dir(&src_dir, None).unwrap();
    assert!(model.forward(&[1], &mut linear_cache).is_err());
    assert!(
        model
            .install_conv_lora(2, 2, &[0.0; 32], &[0.0; 32])
            .is_err()
    );

    // Changing runtime depth invalidates previous looped cache.
    let mut loop_cache = model.new_cache();
    assert!(model.forward(&[1, 4], &mut loop_cache).is_ok());
    model
        .set_loop_runtime(LoopRuntimeOptions {
            depth: 3,
            cd_omega: 0.0,
            cd_ref: LoopCdRef::Prev,
            anchor_only: false,
        })
        .unwrap();
    assert!(model.forward(&[7], &mut loop_cache).is_err());

    // Clearing restores exact stock logits and allows ConvLoRA again.
    model.clear_loop_adapter();
    assert!(model.forward(&[7], &mut loop_cache).is_err());
    let mut restored = model.new_cache();
    let hidden = model.forward(&expected.input_ids, &mut restored).unwrap();
    let err = max_abs_diff(model.logits(hidden).into_data(), stock_logits);
    assert!(err < 1e-4, "restored base mismatch: {err}");

    // Reject a non-finite tensor even when its SHA-256 matches the manifest.
    let nan_dir = tmp.path().join("nan_tensor");
    fs::create_dir_all(&nan_dir).unwrap();
    let mut raw_bytes = fs::read(src_dir.join("adapter.bin")).unwrap();
    let header_len = u64::from_le_bytes(raw_bytes[..8].try_into().unwrap()) as usize;
    let payload_start = 8 + header_len;
    raw_bytes[payload_start..payload_start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let nan_sha = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(&raw_bytes))
    };
    let mut nan_cfg: serde_json::Value =
        serde_json::from_slice(&fs::read(src_dir.join("loop_config.json")).unwrap()).unwrap();
    nan_cfg["weights_sha256"] = serde_json::json!(nan_sha);
    fs::write(
        nan_dir.join("loop_config.json"),
        serde_json::to_vec(&nan_cfg).unwrap(),
    )
    .unwrap();
    fs::write(nan_dir.join("adapter.bin"), &raw_bytes).unwrap();
    assert!(model.install_loop_adapter_from_dir(&nan_dir, None).is_err());

    // Installing ConvLoRA blocks loop adapter until cleared.
    model
        .install_conv_lora(2, 2, &[0.0; 32], &[0.0; 32])
        .unwrap();
    assert!(model.install_loop_adapter_from_dir(&src_dir, None).is_err());
    model.clear_conv_lora(2).unwrap();
    assert!(model.install_loop_adapter_from_dir(&src_dir, None).is_ok());
}

fn merge_safetensors_bytes(a: &[u8], b: &[u8]) -> Vec<u8> {
    fn parse(raw: &[u8]) -> (serde_json::Map<String, serde_json::Value>, &[u8]) {
        let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let hdr: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&raw[8..8 + hlen]).unwrap();
        (hdr, &raw[8 + hlen..])
    }
    let (ha, pa) = parse(a);
    let (hb, pb) = parse(b);
    let mut out_hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (hdr, data) in [(ha, pa), (hb, pb)] {
        for (k, v) in hdr {
            if k == "__metadata__" {
                continue;
            }
            let offs = v["data_offsets"].as_array().unwrap();
            let s = offs[0].as_u64().unwrap() as usize;
            let e = offs[1].as_u64().unwrap() as usize;
            let new_s = payload.len();
            payload.extend_from_slice(&data[s..e]);
            let new_e = payload.len();
            let mut entry = v.clone();
            entry["data_offsets"] = serde_json::json!([new_s, new_e]);
            out_hdr.insert(k, entry);
        }
    }
    let hdr_bytes = serde_json::to_vec(&out_hdr).unwrap();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    out
}

#[test]
fn bundled_single_weight_loop_auto_loads_and_matches_external() {
    let expected: LoopExpected =
        serde_json::from_slice(&fs::read(loop_fixture().join("expected.json")).unwrap()).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let bundled = tmp.path().join("bundled_loop");
    fs::create_dir_all(&bundled).unwrap();

    fs::copy(
        text_fixture().join("config.json"),
        bundled.join("config.json"),
    )
    .unwrap();
    let base_bytes = fs::read(text_fixture().join("synthetic.bin")).unwrap();
    let adapter_dir = loop_fixture().join("nonzero_adapter");
    let adapter_bytes = fs::read(adapter_dir.join("adapter.bin")).unwrap();
    let merged = merge_safetensors_bytes(&base_bytes, &adapter_bytes);
    fs::write(bundled.join("model.safetensors"), &merged).unwrap();

    let sha = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(&merged))
    };
    let mut cfg: serde_json::Value =
        serde_json::from_slice(&fs::read(adapter_dir.join("loop_config.json")).unwrap()).unwrap();
    cfg["weights_file"] = serde_json::json!("model.safetensors");
    cfg["weights_sha256"] = serde_json::json!(sha);
    fs::write(
        bundled.join("loop_config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut model = TextModel::<Cpu>::load(&bundled, Precision::F32, &Default::default()).unwrap();
    assert_eq!(model.loop_runtime().unwrap().depth, 2);

    let mut cache = model.new_cache();
    let hidden = model.forward(&expected.input_ids, &mut cache).unwrap();
    let err_t2 = max_abs_diff(
        model.logits(hidden).into_data(),
        &expected.cases["t2_full"].logits,
    );
    assert!(err_t2 < 1.5e-4, "bundled T=2 logit mismatch: {err_t2}");

    model
        .set_loop_runtime(LoopRuntimeOptions {
            depth: 1,
            cd_omega: 0.0,
            cd_ref: LoopCdRef::Prev,
            anchor_only: false,
        })
        .unwrap();
    let mut cache_t1 = model.new_cache();
    let hidden_t1 = model.forward(&expected.input_ids, &mut cache_t1).unwrap();
    let err_t1 = max_abs_diff(
        model.logits(hidden_t1).into_data(),
        &expected.cases["t1_stock"].logits,
    );
    assert!(err_t1 < 1e-4, "bundled T=1 override mismatch: {err_t1}");
}
