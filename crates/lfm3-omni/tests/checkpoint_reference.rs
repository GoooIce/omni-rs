use burn::tensor::Device;
use omni_lfm3::{Precision, TextModel, config::Config};
use omni_r2t2::weights::Weights;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text")
}

fn load_hybrid_model(
    precision: Precision,
    device: &Device,
    max_position_embeddings: usize,
) -> TextModel {
    let dir = fixture_dir();
    let mut config = Config::load(&dir).expect("load synthetic text config");
    config.text_config.max_position_embeddings = max_position_embeddings;
    let weights = Weights::open_file(&dir.join("synthetic.bin")).expect("open synthetic.bin");
    TextModel::from_weights(&weights, config.text_config, precision, device)
        .expect("build synthetic hybrid TextModel")
}

fn logits_vec(model: &TextModel, hidden: burn::tensor::Tensor<3>) -> Vec<f32> {
    model
        .logits(hidden)
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .expect("read logits")
}

fn assert_logits_close(actual: &[f32], expected: &[f32], max_tol: f32, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    let max_err = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        actual.iter().all(|v| v.is_finite()) && max_err <= max_tol,
        "{context}: max_err={max_err} > {max_tol}"
    );
}

fn run_checkpoint_isolation_e2e(device: &Device, precision: Precision, tol: f32) {
    // Synthetic hybrid model has all 3 layer types:
    // ["conv" (kernel=7), "full_attention" (PagedAttention, page=16), "conv", "sliding_attention" (window=3)].
    let model = load_hybrid_model(precision, device, 128);
    let vocab = model.vocab_size() as u32;

    // Prefix crosses 16-token PagedAttention page boundary, ShortConv(7), and WindowedAttention(3).
    let prefix: Vec<u32> = (0..20).map(|i| ((i * 5 + 1) as u32) % vocab).collect();
    // Suffix A (18 tokens -> total 38) forces cross-page write & atlas page growth (2 -> 4 pages).
    let suffix_a: Vec<u32> = (0..18).map(|i| ((i * 3 + 7) as u32) % vocab).collect();
    // Suffix B (19 tokens -> total 39) takes an unrelated branch & also triggers atlas growth.
    let suffix_b: Vec<u32> = (0..19).map(|i| ((i * 11 + 2) as u32) % vocab).collect();

    // Path 1A: fresh cache -> prefix + suffix_a (chunked <=24 tokens to respect Metal cap).
    let mut ref_cache_a = model.new_cache();
    let _ = model.forward(&prefix, &mut ref_cache_a).unwrap();
    let ref_a_head = logits_vec(
        &model,
        model.forward(&suffix_a[..15], &mut ref_cache_a).unwrap(),
    );
    let ref_a_tail = logits_vec(
        &model,
        model.forward(&suffix_a[15..], &mut ref_cache_a).unwrap(),
    );

    // Path 1B: fresh cache -> prefix + suffix_b.
    let mut ref_cache_b = model.new_cache();
    let _ = model.forward(&prefix, &mut ref_cache_b).unwrap();
    let ref_b_head = logits_vec(
        &model,
        model.forward(&suffix_b[..16], &mut ref_cache_b).unwrap(),
    );
    let ref_b_tail = logits_vec(
        &model,
        model.forward(&suffix_b[16..], &mut ref_cache_b).unwrap(),
    );

    // Path 2: single cache with snapshot/restore across branches and repeated restores.
    let mut cache = model.new_cache();
    let empty_snap = cache.snapshot().unwrap();
    assert!(empty_snap.is_empty());
    assert_eq!(empty_snap.len(), 0);

    let _ = model.forward(&prefix, &mut cache).unwrap();
    assert_eq!(cache.len(), prefix.len());
    let snap = cache.snapshot().unwrap();
    assert_eq!(snap.len(), prefix.len());
    assert!(!snap.is_empty());

    // Continue with suffix_a directly on the live cache (triggers cross-page write + growth).
    let live_a_head = logits_vec(&model, model.forward(&suffix_a[..15], &mut cache).unwrap());
    let live_a_tail = logits_vec(&model, model.forward(&suffix_a[15..], &mut cache).unwrap());
    assert_logits_close(&live_a_head, &ref_a_head, tol, "live suffix_a head");
    assert_logits_close(&live_a_tail, &ref_a_tail, tol, "live suffix_a tail");

    // Restore #1 -> branch B (cross-page write + growth on restored state).
    cache.restore_from(&snap).unwrap();
    assert_eq!(cache.len(), prefix.len());
    let restored_b_head = logits_vec(&model, model.forward(&suffix_b[..16], &mut cache).unwrap());
    let restored_b_tail = logits_vec(&model, model.forward(&suffix_b[16..], &mut cache).unwrap());
    assert_logits_close(
        &restored_b_head,
        &ref_b_head,
        tol,
        "restore #1 suffix_b head",
    );
    assert_logits_close(
        &restored_b_tail,
        &ref_b_tail,
        tol,
        "restore #1 suffix_b tail",
    );

    // Restore #2 -> branch A again (proves snapshot stayed zero-polluted after growth & branch B).
    cache.restore_from(&snap).unwrap();
    assert_eq!(cache.len(), prefix.len());
    let restored_a_head = logits_vec(&model, model.forward(&suffix_a[..15], &mut cache).unwrap());
    let restored_a_tail = logits_vec(&model, model.forward(&suffix_a[15..], &mut cache).unwrap());
    assert_logits_close(
        &restored_a_head,
        &ref_a_head,
        tol,
        "restore #2 suffix_a head",
    );
    assert_logits_close(
        &restored_a_tail,
        &ref_a_tail,
        tol,
        "restore #2 suffix_a tail",
    );
    // Bitwise identity between live suffix_a and second-restore suffix_a.
    assert_eq!(live_a_head, restored_a_head);
    assert_eq!(live_a_tail, restored_a_tail);

    // Restore #3 -> empty snapshot, then replay prefix + suffix_a from scratch.
    cache.restore_from(&empty_snap).unwrap();
    assert!(cache.is_empty());
    let _ = model.forward(&prefix, &mut cache).unwrap();
    let replayed_a_head = logits_vec(&model, model.forward(&suffix_a[..15], &mut cache).unwrap());
    let replayed_a_tail = logits_vec(&model, model.forward(&suffix_a[15..], &mut cache).unwrap());
    assert_logits_close(
        &replayed_a_head,
        &ref_a_head,
        tol,
        "empty restore replay head",
    );
    assert_logits_close(
        &replayed_a_tail,
        &ref_a_tail,
        tol,
        "empty restore replay tail",
    );
}

#[test]
fn hybrid_text_cache_checkpoint_restores_across_pages_cpu() {
    run_checkpoint_isolation_e2e(&Device::flex(), Precision::F32, 1e-5);
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
fn hybrid_text_cache_checkpoint_restores_across_pages_metal() {
    let device = omni_r2t2::metal_device();
    run_checkpoint_isolation_e2e(&device, Precision::F32, 3e-5);
    run_checkpoint_isolation_e2e(&device, Precision::F16, 2e-3);
}

#[test]
fn text_cache_restore_rejects_mismatched_model_id() {
    let cpu = Device::flex();
    let model_a = load_hybrid_model(Precision::F32, &cpu, 64);
    let model_b = load_hybrid_model(Precision::F32, &cpu, 64);

    let mut cache_a = model_a.new_cache();
    let _ = model_a.forward(&[1, 2, 3, 4], &mut cache_a).unwrap();
    let snap_a = cache_a.snapshot().unwrap();

    let mut cache_b = model_b.new_cache();
    let err = cache_b
        .restore_from(&snap_a)
        .expect_err("snapshot from a different TextModel instance must be rejected");
    assert!(
        err.to_string().contains("different model"),
        "unexpected error message: {err}"
    );
}
