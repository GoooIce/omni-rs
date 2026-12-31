//! Interface-level tests for TextBackbone duplex hot paths:
//! 1. ShortConv fused Metal FP16 kernel for n in 1..=4 (including duplex 160 ms n=2 and ctx < n).
//! 2. Internal safe prefill chunking on Metal (`METAL_SAFE_PREFILL_CHUNK = 24`) for n > 24 up to 4096.
//! 3. O(1) COW `TextCache::snapshot()` / `restore_from()` dual-branch write isolation.
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use omni_lfm3::{
    LoopCdRef, LoopRuntimeOptions, Precision, TextModel,
    config::{Config, RopeConfig, TextConfig},
    text::METAL_SAFE_PREFILL_CHUNK,
};
use omni_r2t2::{
    Result,
    weights::{WeightSource, Weights},
};
use std::{collections::HashMap, path::PathBuf};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text")
}

fn loop_fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/loop")
}

fn load_fixture_model(device: &Device, precision: Precision, max_pos: usize) -> TextModel {
    let mut config = Config::load(&fixture_dir()).expect("load synthetic text config");
    config.text_config.max_position_embeddings = max_pos;
    let weights = Weights::open_file(&fixture_dir().join("synthetic.bin")).expect("open weights");
    TextModel::from_weights(&weights, config.text_config, precision, device).unwrap()
}

/// Deterministic in-memory `WeightSource` for production-aligned shapes (`hidden_size = 256`,
/// `head_dim = 64`, `conv_cache_length = 3` so `ctx = 2 < n` for `n = 3, 4`).
struct DeterministicWeights;

impl DeterministicWeights {
    fn hash_name(name: &str) -> u64 {
        let mut h = 0xcbf29ce484222325_u64;
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    fn values(name: &str, start: usize, count: usize) -> Vec<f32> {
        let seed = Self::hash_name(name);
        let is_norm = name.contains("norm");
        let scale = if is_norm { 0.15_f32 } else { 0.04_f32 };
        let base = if is_norm { 1.0_f32 } else { 0.0_f32 };
        (start..start + count)
            .map(|i| {
                let x = seed
                    .wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15))
                    .rotate_left(17);
                let u = ((x & 0xffff) as f32) / 32768.0 - 1.0;
                base + u * scale
            })
            .collect()
    }
}

impl WeightSource for DeterministicWeights {
    fn contains(&self, _name: &str) -> bool {
        true
    }

    fn tensor<const D: usize>(
        &self,
        name: &str,
        shape: [usize; D],
        precision: Precision,
        device: &Device,
    ) -> Result<Tensor<D>> {
        let count: usize = shape.iter().product();
        let data = TensorData::new(Self::values(name, 0, count), shape);
        let t = Tensor::<D>::from_data(data, device);
        Ok(match precision {
            Precision::F16 => t.cast(FloatDType::F16),
            Precision::F32 => t.cast(FloatDType::F32),
        })
    }

    fn rows(
        &self,
        name: &str,
        shape: [usize; 2],
        start: usize,
        end: usize,
        precision: Precision,
        device: &Device,
    ) -> Result<Tensor<2>> {
        let cols = shape[1];
        let count = (end - start) * cols;
        let data = TensorData::new(Self::values(name, start * cols, count), [end - start, cols]);
        let t = Tensor::<2>::from_data(data, device);
        Ok(match precision {
            Precision::F16 => t.cast(FloatDType::F16),
            Precision::F32 => t.cast(FloatDType::F32),
        })
    }
}

fn prod_aligned_config(max_pos: usize) -> TextConfig {
    let mut rope_parameters = HashMap::new();
    rope_parameters.insert(
        "full_attention".to_string(),
        RopeConfig {
            rope_type: "default".to_string(),
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 0.5,
        },
    );
    rope_parameters.insert(
        "sliding_attention".to_string(),
        RopeConfig {
            rope_type: "default".to_string(),
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
        },
    );
    TextConfig {
        vocab_size: 64,
        hidden_size: 256,
        intermediate_size: 512,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        max_position_embeddings: max_pos,
        norm_eps: 1e-5,
        conv_bias: false,
        conv_cache_length: 3, // ctx = 2, so n = 3, 4 exercise n > ctx!
        sliding_window: 16,
        use_sandwich_norm: true,
        tie_word_embeddings: true,
        layer_types: vec![
            "conv".to_string(),
            "full_attention".to_string(),
            "conv".to_string(),
            "sliding_attention".to_string(),
        ],
        rope_parameters,
    }
}

fn to_f32_vec(t: Tensor<3>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "non-finite logit value detected"
    );
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn token_stream(len: usize, vocab: usize, seed: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 7 + seed * 13 + 3) % vocab) as u32)
        .collect()
}

fn run_step_schedule_logits(model: &TextModel, tokens: &[u32], steps: &[usize]) -> Vec<f32> {
    let mut cache = model.new_cache();
    let mut out = Vec::with_capacity(tokens.len() * model.vocab_size());
    let mut pos = 0;
    for &step in steps {
        let end = (pos + step).min(tokens.len());
        if pos >= end {
            break;
        }
        let hidden = model.forward(&tokens[pos..end], &mut cache).unwrap();
        out.extend(to_f32_vec(model.logits(hidden)));
        pos = end;
    }
    assert_eq!(pos, tokens.len());
    assert_eq!(cache.len(), tokens.len());
    out
}

fn verify_step_and_prefill_parity(
    cpu_model: &TextModel,
    target_model: &TextModel,
    tol: f32,
    label: &str,
) -> f32 {
    let vocab = cpu_model.vocab_size();
    let mut worst_err = 0.0_f32;

    // 1. Single-call prefill for every required sequence length n in {1, 2, 3, 4, 24, 25, 64}
    //    (covers ShortConv n=1..=4 from initial state=None AND internal Metal prefill chunking n > 24).
    for &n in &[1usize, 2, 3, 4, 24, 25, 64] {
        let tokens = token_stream(n, vocab, n + 1);
        let mut cpu_cache = cpu_model.new_cache();
        let cpu_emb = cpu_model.embed_tokens(&tokens).unwrap();
        let cpu_logits = to_f32_vec(
            cpu_model.logits(
                cpu_model
                    .prefill_embeddings(cpu_emb, &mut cpu_cache)
                    .unwrap(),
            ),
        );

        let mut tgt_cache = target_model.new_cache();
        let tgt_emb = target_model.embed_tokens(&tokens).unwrap();
        let tgt_logits = to_f32_vec(
            target_model.logits(
                target_model
                    .prefill_embeddings(tgt_emb, &mut tgt_cache)
                    .unwrap(),
            ),
        );
        assert_eq!(tgt_cache.len(), n);
        let err = max_abs_diff(&tgt_logits, &cpu_logits);
        let (worst_idx, _) = tgt_logits
            .iter()
            .zip(&cpu_logits)
            .enumerate()
            .max_by(|a, b| (a.1.0 - a.1.1).abs().total_cmp(&(b.1.0 - b.1.1).abs()))
            .unwrap();
        let worst_tok = worst_idx / vocab;
        let max_mag = cpu_logits.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        worst_err = worst_err.max(err);
        assert!(
            err < tol,
            "{label} single-call prefill n={n}: max_abs_diff={err} >= {tol} at tok={worst_tok} (max_mag={max_mag})"
        );
    }

    // 2. Continuous mixed stepping across n = 1, 2, 3, 4, 24, 25, 64 (and back to 2, 1)
    //    compared against single-call CPU reference (exercises stateful ShortConv n=1..=4
    //    plus repeated chunked prefill on a non-empty cache).
    let schedule = [2usize, 2, 1, 3, 4, 24, 2, 25, 1, 4, 64, 2, 1];
    let total: usize = schedule.iter().sum();
    let tokens = token_stream(total, vocab, 42);

    let mut cpu_full_cache = cpu_model.new_cache();
    let cpu_full =
        to_f32_vec(cpu_model.logits(cpu_model.forward(&tokens, &mut cpu_full_cache).unwrap()));

    let tgt_stepped = run_step_schedule_logits(target_model, &tokens, &schedule);
    let err = max_abs_diff(&tgt_stepped, &cpu_full);
    worst_err = worst_err.max(err);
    assert!(
        err < tol,
        "{label} continuous mixed stepping (total={total}): max_abs_diff={err} >= {tol}"
    );

    // 3. Verify external 24-token chunking produces equivalent logits to internal single-call prefill.
    let mut chunk_schedule = Vec::new();
    let mut rem = total;
    while rem > 0 {
        let s = rem.min(METAL_SAFE_PREFILL_CHUNK);
        chunk_schedule.push(s);
        rem -= s;
    }
    let tgt_ext_chunked = run_step_schedule_logits(target_model, &tokens, &chunk_schedule);
    let mut tgt_single_cache = target_model.new_cache();
    let tgt_single = to_f32_vec(
        target_model.logits(
            target_model
                .forward(&tokens, &mut tgt_single_cache)
                .unwrap(),
        ),
    );
    let internal_vs_external = max_abs_diff(&tgt_single, &tgt_ext_chunked);
    assert!(
        internal_vs_external <= tol,
        "{label} internal vs external 24-tok chunking drift: {internal_vs_external} > {tol}"
    );

    worst_err
}

fn verify_cow_dual_branch_isolation(
    cpu_model: &TextModel,
    target_model: &TextModel,
    tol: f32,
    check_metal_cow_invariants: bool,
    label: &str,
) {
    let vocab = cpu_model.vocab_size();

    // Test both partial tail page (prefix = 20 = 16 + 4) and exact page boundary (prefix = 32 = 2 * 16).
    for &(prefix_len, expect_tail_copy) in &[(20usize, true), (32usize, false)] {
        let _ = (check_metal_cow_invariants, expect_tail_copy);
        let prefix = token_stream(prefix_len, vocab, 100 + prefix_len);
        // Branch A: duplex n=2 steps + n=25 chunked prefill + n=1 decode
        let branch_a_steps: &[&[u32]] = &[
            &token_stream(2, vocab, 201),
            &token_stream(25, vocab, 202),
            &token_stream(1, vocab, 203),
        ];
        // Branch B: completely distinct token stream with n=3, n=18, n=2
        let branch_b_steps: &[&[u32]] = &[
            &token_stream(3, vocab, 301),
            &token_stream(18, vocab, 302),
            &token_stream(2, vocab, 303),
        ];
        // Live branch C: diverges immediately after snapshot to ensure live writes never pollute snapshot.
        let branch_c_tokens = token_stream(30, vocab, 401);

        // Build ground-truth CPU reference logits for branch A and branch B independently.
        let run_fresh_cpu = |steps: &[&[u32]]| -> Vec<f32> {
            let mut c = cpu_model.new_cache();
            let _ = cpu_model.forward(&prefix, &mut c).unwrap();
            let mut logits = Vec::new();
            for &chunk in steps {
                let h = cpu_model.forward(chunk, &mut c).unwrap();
                logits.extend(to_f32_vec(cpu_model.logits(h)));
            }
            logits
        };
        let exp_a = run_fresh_cpu(branch_a_steps);
        let exp_b = run_fresh_cpu(branch_b_steps);

        // Prefill prefix on target model and capture O(1) COW snapshot.
        let mut live = target_model.new_cache();
        let _ = target_model.forward(&prefix, &mut live).unwrap();
        let snap = live.snapshot().unwrap();
        assert_eq!(snap.len(), prefix_len);

        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if check_metal_cow_invariants {
            assert!(
                snap.paged_shared_layer_count() >= 1,
                "{label} prefix={prefix_len}: expected shared paged layers after snapshot"
            );
            assert_eq!(
                snap.paged_cow_page_copies(),
                0,
                "{label} prefix={prefix_len}: snapshot must perform 0 GPU page copies"
            );
        }

        // Restore into two independent caches BEFORE mutating `live`.
        let mut cache_a = target_model.new_cache();
        let mut cache_b = target_model.new_cache();
        cache_a.restore_from(&snap).unwrap();
        cache_b.restore_from(&snap).unwrap();
        assert_eq!(cache_a.len(), prefix_len);
        assert_eq!(cache_b.len(), prefix_len);

        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if check_metal_cow_invariants {
            assert_eq!(
                snap.paged_cow_page_copies(),
                0,
                "{label} prefix={prefix_len}: restore_from must perform 0 GPU page copies"
            );
        }

        // Mutate `live` first (diverging immediately).
        let _ = target_model.forward(&branch_c_tokens, &mut live).unwrap();

        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if check_metal_cow_invariants {
            let paged_layers = snap.paged_shared_layer_count() as u64;
            let expected_copies = if expect_tail_copy { paged_layers } else { 0 };
            assert_eq!(
                live.paged_cow_page_copies(),
                expected_copies,
                "{label} prefix={prefix_len}: unexpected COW copy count after first divergent write"
            );
        }

        // Interleave branch A and branch B writes to maximize aliasing exposure.
        let mut logits_a = Vec::new();
        let mut logits_b = Vec::new();
        for i in 0..branch_a_steps.len() {
            let ha = target_model
                .forward(branch_a_steps[i], &mut cache_a)
                .unwrap();
            let hb = target_model
                .forward(branch_b_steps[i], &mut cache_b)
                .unwrap();
            logits_a.extend(to_f32_vec(target_model.logits(ha)));
            logits_b.extend(to_f32_vec(target_model.logits(hb)));
        }

        // Reuse `snap` a 3rd time into `live` (releasing live's diverged pages) and replay branch A.
        live.restore_from(&snap).unwrap();
        let mut logits_a_replay = Vec::new();
        for &chunk in branch_a_steps {
            let h = target_model.forward(chunk, &mut live).unwrap();
            logits_a_replay.extend(to_f32_vec(target_model.logits(h)));
        }

        let err_a = max_abs_diff(&logits_a, &exp_a);
        let err_b = max_abs_diff(&logits_b, &exp_b);
        let err_replay = max_abs_diff(&logits_a_replay, &logits_a);
        assert!(
            err_a < tol,
            "{label} prefix={prefix_len} branch A drifted: {err_a} >= {tol}"
        );
        assert!(
            err_b < tol,
            "{label} prefix={prefix_len} branch B drifted: {err_b} >= {tol}"
        );
        assert_eq!(
            err_replay, 0.0,
            "{label} prefix={prefix_len} 3rd restore replay was not bit-identical to branch A"
        );
    }
}

#[test]
fn text_hotpath_step_prefill_and_cow_isolation_cpu() {
    let cpu = Device::flex();
    let fixture_model = load_fixture_model(&cpu, Precision::F32, 4096);
    verify_step_and_prefill_parity(&fixture_model, &fixture_model, 1e-5, "cpu-fixture");
    verify_cow_dual_branch_isolation(&fixture_model, &fixture_model, 1e-5, false, "cpu-fixture");

    let prod_cfg = prod_aligned_config(4096);
    let prod_model =
        TextModel::from_weights(&DeterministicWeights, prod_cfg, Precision::F32, &cpu).unwrap();
    verify_step_and_prefill_parity(&prod_model, &prod_model, 1e-5, "cpu-prod-aligned");
    verify_cow_dual_branch_isolation(&prod_model, &prod_model, 1e-5, false, "cpu-prod-aligned");
}

#[test]
fn text_hotpath_loop_adapter_prefill_over_24_cpu() {
    let cpu = Device::flex();
    let mut model = load_fixture_model(&cpu, Precision::F32, 128);
    model
        .install_loop_adapter_from_dir(
            &loop_fixture_dir().join("nonzero_adapter"),
            Some(LoopRuntimeOptions {
                depth: 2,
                cd_omega: 0.35,
                cd_ref: LoopCdRef::Prev,
                anchor_only: false,
            }),
        )
        .unwrap();

    let tokens = token_stream(64, model.vocab_size(), 77);
    let mut full_cache = model.new_cache();
    let full = to_f32_vec(model.logits(model.forward(&tokens, &mut full_cache).unwrap()));

    let mut chunk_cache = model.new_cache();
    let mut chunked = Vec::new();
    for chunk in tokens.chunks(METAL_SAFE_PREFILL_CHUNK) {
        let h = model.forward(chunk, &mut chunk_cache).unwrap();
        chunked.extend(to_f32_vec(model.logits(h)));
    }
    let err = max_abs_diff(&full, &chunked);
    assert!(err < 1e-4, "looped CPU full vs chunked drift: {err}");
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
fn text_hotpath_metal_fixture_parity_and_cow_isolation() {
    let cpu = Device::flex();
    let metal = omni_r2t2::metal_device();

    // 1. Official synthetic text fixture (conv_L_cache = 7, ctx = 6):
    //    - Metal F32 vs CPU F32 (< 1e-4)
    //    - Metal F16 vs CPU F32 (< 2e-3 across 4 layers & 64 tokens; ShortConv n=1..=4 is < 4e-4)
    let cpu_fixture_f32 = load_fixture_model(&cpu, Precision::F32, 4096);
    let metal_fixture_f32 = load_fixture_model(&metal, Precision::F32, 4096);
    let metal_fixture_f16 = load_fixture_model(&metal, Precision::F16, 4096);

    let err_fix_f32 = verify_step_and_prefill_parity(
        &cpu_fixture_f32,
        &metal_fixture_f32,
        1e-4,
        "metal-f32-vs-cpu-f32-fixture",
    );
    let err_fix_f16_vs_f32 = verify_step_and_prefill_parity(
        &cpu_fixture_f32,
        &metal_fixture_f16,
        2e-3,
        "metal-f16-vs-cpu-f32-fixture",
    );
    eprintln!(
        "fixture parity: metal_f32_vs_cpu_f32={err_fix_f32:.6}, metal_f16_vs_cpu_f32={err_fix_f16_vs_f32:.6}"
    );
    verify_cow_dual_branch_isolation(
        &cpu_fixture_f32,
        &metal_fixture_f32,
        1e-4,
        true,
        "metal-f32-fixture",
    );
    verify_cow_dual_branch_isolation(
        &cpu_fixture_f32,
        &metal_fixture_f16,
        2e-3,
        true,
        "metal-f16-fixture",
    );

    // 2. LoopLFM3 + LoopCD-Hidden single-call prefill n = 64 (> 24) on Metal F32 & F16 vs CPU F32.
    let mut cpu_loop_f32 = load_fixture_model(&cpu, Precision::F32, 128);
    let mut metal_loop_f32 = load_fixture_model(&metal, Precision::F32, 128);
    let mut metal_loop_f16 = load_fixture_model(&metal, Precision::F16, 128);
    let opts = Some(LoopRuntimeOptions {
        depth: 2,
        cd_omega: 0.35,
        cd_ref: LoopCdRef::Prev,
        anchor_only: false,
    });
    for m in [&mut cpu_loop_f32, &mut metal_loop_f32, &mut metal_loop_f16] {
        m.install_loop_adapter_from_dir(&loop_fixture_dir().join("nonzero_adapter"), opts)
            .unwrap();
    }
    let loop_tokens = token_stream(64, cpu_loop_f32.vocab_size(), 88);
    let cpu_loop_logits = to_f32_vec(
        cpu_loop_f32.logits(
            cpu_loop_f32
                .forward(&loop_tokens, &mut cpu_loop_f32.new_cache())
                .unwrap(),
        ),
    );
    let metal_loop_f32_logits = to_f32_vec(
        metal_loop_f32.logits(
            metal_loop_f32
                .forward(&loop_tokens, &mut metal_loop_f32.new_cache())
                .unwrap(),
        ),
    );
    let metal_loop_f16_logits = to_f32_vec(
        metal_loop_f16.logits(
            metal_loop_f16
                .forward(&loop_tokens, &mut metal_loop_f16.new_cache())
                .unwrap(),
        ),
    );
    let mut ext_cache = metal_loop_f16.new_cache();
    let mut metal_loop_f16_ext = Vec::new();
    for chunk in loop_tokens.chunks(METAL_SAFE_PREFILL_CHUNK) {
        let h = metal_loop_f16.forward(chunk, &mut ext_cache).unwrap();
        metal_loop_f16_ext.extend(to_f32_vec(metal_loop_f16.logits(h)));
    }
    let loop_f32_err = max_abs_diff(&metal_loop_f32_logits, &cpu_loop_logits);
    let loop_f16_err = max_abs_diff(&metal_loop_f16_logits, &cpu_loop_logits);
    let loop_chunk_err = max_abs_diff(&metal_loop_f16_logits, &metal_loop_f16_ext);
    eprintln!(
        "loop-cd n=64 parity: metal_f32={loop_f32_err:.6}, metal_f16={loop_f16_err:.6}, internal_vs_ext_chunk={loop_chunk_err:.6}"
    );
    assert!(
        loop_f32_err < 1e-4,
        "LoopLFM3+LoopCD-Hidden Metal F32 n=64 drift: {loop_f32_err}"
    );
    assert!(
        loop_f16_err < 1e-2,
        "LoopLFM3+LoopCD-Hidden Metal F16 n=64 drift: {loop_f16_err}"
    );
    assert_eq!(
        loop_chunk_err, 0.0,
        "LoopLFM3+LoopCD-Hidden internal vs external chunking must be bit-identical"
    );
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
fn text_hotpath_metal_prod_aligned_shortconv_and_long_prefill() {
    let cpu = Device::flex();
    let metal = omni_r2t2::metal_device();

    // Production-aligned model (hidden=256, head_dim=64, conv_L_cache=3 -> ctx=2 < n for n=3,4)
    // hits every fused Metal F16 kernel AND exercises the 32 KiB Metal shared-memory prefill cap.
    let prod_cfg = prod_aligned_config(4096);
    let cpu_prod_f32 = TextModel::from_weights(
        &DeterministicWeights,
        prod_cfg.clone(),
        Precision::F32,
        &cpu,
    )
    .unwrap();
    let metal_prod_f32 = TextModel::from_weights(
        &DeterministicWeights,
        prod_cfg.clone(),
        Precision::F32,
        &metal,
    )
    .unwrap();
    let metal_prod_f16 =
        TextModel::from_weights(&DeterministicWeights, prod_cfg, Precision::F16, &metal).unwrap();

    let err_prod_f32 = verify_step_and_prefill_parity(
        &cpu_prod_f32,
        &metal_prod_f32,
        1e-4,
        "metal-f32-vs-cpu-f32-prod-aligned",
    );
    let err_prod_f16_vs_f32 = verify_step_and_prefill_parity(
        &cpu_prod_f32,
        &metal_prod_f16,
        1.5e-2,
        "metal-f16-vs-cpu-f32-prod-aligned",
    );
    // Verify Metal FP16 n=2,3,4 fused ShortConv steps match Metal FP16 n=1 decode within < 1e-3.
    let short_tokens = token_stream(12, metal_prod_f16.vocab_size(), 555);
    let metal_n1 = run_step_schedule_logits(&metal_prod_f16, &short_tokens, &[1; 12]);
    let metal_n234 = run_step_schedule_logits(&metal_prod_f16, &short_tokens, &[2, 3, 4, 2, 1]);
    let short_step_drift = max_abs_diff(&metal_n234, &metal_n1);
    assert!(
        short_step_drift < 1e-3,
        "Metal F16 n=2,3,4 vs n=1 stepping drift: {short_step_drift}"
    );
    eprintln!(
        "prod-aligned parity (hidden=256, head_dim=64, ctx=2): metal_f32_vs_cpu_f32={err_prod_f32:.6}, metal_f16_vs_cpu_f32={err_prod_f16_vs_f32:.6}, metal_f16_n234_vs_n1={short_step_drift:.6}"
    );
    verify_cow_dual_branch_isolation(
        &cpu_prod_f32,
        &metal_prod_f16,
        1.5e-2,
        true,
        "metal-f16-prod-aligned",
    );

    // Single-call long prefill (n = 512 on head_dim = 64 Metal F16) must succeed without
    // hitting Apple Metal's 32 KiB threadgroup shared-memory panic.
    let long_tokens = token_stream(512, metal_prod_f16.vocab_size(), 999);
    let mut long_cache = metal_prod_f16.new_cache();
    let long_emb = metal_prod_f16.embed_tokens(&long_tokens).unwrap();
    let long_hidden = metal_prod_f16
        .prefill_embeddings(long_emb, &mut long_cache)
        .unwrap();
    assert_eq!(long_hidden.dims(), [1, 512, 256]);
    assert_eq!(long_cache.len(), 512);
    let last_logits =
        to_f32_vec(metal_prod_f16.logits(long_hidden.slice([0..1, 511..512, 0..256])));
    assert!(last_logits.iter().all(|v| v.is_finite()));
}
