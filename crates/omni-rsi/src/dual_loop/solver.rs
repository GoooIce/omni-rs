//! Pure-Rust `f64` closed-form BaseRSI solver and statistical precheck primitives.
//!
//! Zero extra third-party linear algebra dependencies:
//! - One-sided paired sign-flip test (`20,000` flips) + Holm-Bonferroni adjustment.
//! - Orthogonal mean-direction projection `P = I - mu_hat mu_hat^T` (`P * x_mean == 0`).
//! - Exact Cholesky ridge regression (automatically selecting dual Woodbury `N x N` when
//!   `N < H` and primal `H x H` when `N >= H`).
//! - Exact dual Gram Jacobi eigendecomposition (small `N`) or randomized SVD + Jacobi
//!   eigendecomposition (large `N`) for top-`r` low-rank compression.
//! - 3-class routing hyperplane (`0 = context`, `1 = routed`, `2 = protection`) with high-slope
//!   SiLU gate and protection-stream p95 diagnostics.
//! - Exact `DepthDecoder` dormant-neuron selector & zero-FLOP SwiGLU folding.

use burn::tensor::{Device, Tensor, TensorData};
use omni_lfm3::{DepthLayerPatch, ReKeyStepHost, UnrolledStep, rekey::unit_gate_scale};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

// ---------------------------------------------------------------------------
// Statistics: One-sided paired sign-flip test, Holm adjustment, KL divergence
// ---------------------------------------------------------------------------

/// One-sided paired sign-flip p-value testing `H1: mean(deltas) > 0`.
pub fn paired_sign_flip_p(deltas: &[f64], n_flips: usize, seed: u64) -> f64 {
    if deltas.is_empty() || n_flips == 0 {
        return 1.0;
    }
    let n = deltas.len() as f64;
    let obs = deltas.iter().sum::<f64>() / n;
    if !obs.is_finite() || obs <= 0.0 {
        return 1.0;
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut ge = 0usize;
    let thresh = obs - 1e-12;
    for _ in 0..n_flips {
        let mut sum = 0.0_f64;
        for &d in deltas {
            let sign = if rng.random::<bool>() { 1.0 } else { -1.0 };
            sum += sign * d;
        }
        if sum / n >= thresh {
            ge += 1;
        }
    }
    (ge as f64 + 1.0) / (n_flips as f64 + 1.0)
}

/// Holm-Bonferroni step-down multiple-comparison adjustment.
pub fn holm_adjust(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));
    let mut adj = vec![1.0_f64; m];
    let mut running = 0.0_f64;
    for (rank, &idx) in order.iter().enumerate() {
        let val = (p_values[idx] * (m - rank) as f64).min(1.0);
        running = running.max(val);
        adj[idx] = running;
    }
    adj
}

/// One-sided paired sign-flip p-value aggregated by independent source clusters (`(cluster_id, delta)`),
/// preventing correlated counterfactual/multi-question items on the same rendered scene or audio
/// asset from inflating statistical significance.
pub fn cluster_paired_sign_flip_p(
    cluster_items: &[(String, f64)],
    n_flips: usize,
    seed: u64,
) -> f64 {
    if cluster_items.is_empty() || n_flips == 0 {
        return 1.0;
    }
    let mut by_cluster: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
    for (cid, delta) in cluster_items {
        if !delta.is_finite() {
            return 1.0;
        }
        let entry = by_cluster.entry(cid.as_str()).or_insert((0.0, 0));
        entry.0 += *delta;
        entry.1 += 1;
    }
    let cluster_means: Vec<f64> = by_cluster
        .values()
        .map(|&(sum, cnt)| sum / (cnt.max(1) as f64))
        .collect();
    paired_sign_flip_p(&cluster_means, n_flips, seed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GeneralizationLabel {
    /// Improvement remains significant across held-out peer families (`p_gen <= alpha`).
    General,
    /// Significant pooled or on its originating family without peer regression, routed locally.
    FamilySpecific,
    /// Fails statistical precheck or regresses peer families.
    Unproven,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct LoboVerdict {
    pub p_macro: f64,
    pub p_gen: f64,
    pub worst_left_out_family: Option<String>,
    pub label: GeneralizationLabel,
    pub family_means: BTreeMap<String, f64>,
}

/// Leave-One-Family-Out (`LOBO`) cluster sign-flip generalization test across `family -> [(cluster_id, delta)]`.
pub fn lobo_generalization_test(
    family_clusters: &BTreeMap<String, Vec<(String, f64)>>,
    n_flips: usize,
    seed: u64,
    alpha: f64,
) -> LoboVerdict {
    let active: Vec<(&String, Vec<f64>)> = family_clusters
        .iter()
        .filter_map(|(fid, rows)| {
            if rows.is_empty() {
                return None;
            }
            let mut by_c: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
            for (cid, d) in rows {
                if !d.is_finite() {
                    return None;
                }
                let e = by_c.entry(cid.as_str()).or_insert((0.0, 0));
                e.0 += *d;
                e.1 += 1;
            }
            let means: Vec<f64> = by_c.values().map(|&(s, c)| s / (c.max(1) as f64)).collect();
            (!means.is_empty()).then_some((fid, means))
        })
        .collect();

    if active.is_empty() || n_flips == 0 {
        return LoboVerdict {
            p_macro: 1.0,
            p_gen: 1.0,
            worst_left_out_family: None,
            label: GeneralizationLabel::Unproven,
            family_means: BTreeMap::new(),
        };
    }

    let k = active.len();
    let mut family_means = BTreeMap::new();
    let mut obs_by_fam = Vec::with_capacity(k);
    for (fid, c_means) in &active {
        let m = c_means.iter().sum::<f64>() / (c_means.len() as f64);
        family_means.insert((*fid).clone(), m);
        obs_by_fam.push(m);
    }

    let obs_macro = obs_by_fam.iter().sum::<f64>() / (k as f64);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut ge_macro = 0usize;
    let mut ge_lobo = vec![0usize; k];
    let mut le_neg = vec![0usize; k];
    let tol = 1e-12;

    for _ in 0..n_flips {
        let mut flipped_fam = Vec::with_capacity(k);
        for (_, c_means) in &active {
            let mut s = 0.0_f64;
            for &cm in c_means {
                let sign = if rng.random::<bool>() { 1.0 } else { -1.0 };
                s += sign * cm;
            }
            flipped_fam.push(s / (c_means.len() as f64));
        }
        let flip_total: f64 = flipped_fam.iter().sum();
        if flip_total / (k as f64) >= obs_macro - tol {
            ge_macro += 1;
        }
        if k >= 2 {
            let obs_total: f64 = obs_by_fam.iter().sum();
            let denom = (k - 1) as f64;
            for j in 0..k {
                let flip_other = (flip_total - flipped_fam[j]) / denom;
                let obs_other = (obs_total - obs_by_fam[j]) / denom;
                if flip_other >= obs_other - tol {
                    ge_lobo[j] += 1;
                }
            }
        }
        for j in 0..k {
            if flipped_fam[j] <= obs_by_fam[j] + tol {
                le_neg[j] += 1;
            }
        }
    }

    let p_macro = if obs_macro > 0.0 {
        (ge_macro as f64 + 1.0) / (n_flips as f64 + 1.0)
    } else {
        1.0
    };

    let (p_gen, worst_left_out_family) = if k >= 2 {
        let obs_total: f64 = obs_by_fam.iter().sum();
        let mut worst_p = -1.0_f64;
        let mut worst_who = None;
        for j in 0..k {
            let obs_other = (obs_total - obs_by_fam[j]) / ((k - 1) as f64);
            let p_j = if obs_other > 0.0 {
                (ge_lobo[j] as f64 + 1.0) / (n_flips as f64 + 1.0)
            } else {
                1.0
            };
            if p_j > worst_p {
                worst_p = p_j;
                worst_who = Some(active[j].0.clone());
            }
        }
        (worst_p.max(0.0), worst_who)
    } else {
        (1.0, None)
    };

    let any_family_regressed = (0..k).any(|j| {
        let p_neg = (le_neg[j] as f64 + 1.0) / (n_flips as f64 + 1.0);
        obs_by_fam[j] < -1e-6 && p_neg <= alpha
    });

    let single_family_sig = (0..k).any(|j| {
        paired_sign_flip_p(
            &active[j].1,
            n_flips,
            seed.wrapping_add((j as u64 + 1) * 131),
        ) <= alpha
    });

    let label = if any_family_regressed {
        GeneralizationLabel::Unproven
    } else if k >= 2 && p_macro <= alpha && p_gen <= alpha {
        GeneralizationLabel::General
    } else if p_macro <= alpha || single_family_sig {
        GeneralizationLabel::FamilySpecific
    } else {
        GeneralizationLabel::Unproven
    };

    LoboVerdict {
        p_macro,
        p_gen,
        worst_left_out_family,
        label,
        family_means,
    }
}

/// Numerically stable row-wise log-softmax on `[rows, vocab]`.
pub fn log_softmax_rows(logits: &[f32], rows: usize, vocab: usize) -> Vec<f32> {
    assert_eq!(logits.len(), rows * vocab);
    let mut out = vec![0.0_f32; logits.len()];
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f64;
        for &v in row {
            sum_exp += (f64::from(v) - f64::from(max_v)).exp();
        }
        let log_z = f64::from(max_v) + sum_exp.ln();
        let dst = &mut out[r * vocab..(r + 1) * vocab];
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            *d = (f64::from(v) - log_z) as f32;
        }
    }
    out
}

/// Mean KL(teacher || student) over `rows` categorical distributions in log-prob space.
pub fn mean_kl_from_logps(
    teacher_logp: &[f32],
    student_logp: &[f32],
    rows: usize,
    vocab: usize,
) -> f64 {
    if rows == 0 || vocab == 0 {
        return 0.0;
    }
    assert_eq!(teacher_logp.len(), rows * vocab);
    assert_eq!(student_logp.len(), rows * vocab);
    let mut total = 0.0_f64;
    for r in 0..rows {
        let t_row = &teacher_logp[r * vocab..(r + 1) * vocab];
        let s_row = &student_logp[r * vocab..(r + 1) * vocab];
        let mut kl = 0.0_f64;
        for (&lt, &ls) in t_row.iter().zip(s_row.iter()) {
            let pt = f64::from(lt).exp();
            kl += pt * (f64::from(lt) - f64::from(ls));
        }
        total += kl.max(0.0);
    }
    total / (rows as f64)
}

/// Deterministic fold membership (FNV-1a 32-bit hash modulo `n_folds`).
pub fn row_in_fold(row_id: &str, fold: usize, n_folds: usize) -> bool {
    let mut h: u32 = 2166136261;
    for b in row_id.as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(16777619);
    }
    (h as usize % n_folds.max(1)) == (fold % n_folds.max(1))
}

/// Quantile `q in [0, 1]` via linear interpolation.
pub fn percentile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

// ---------------------------------------------------------------------------
// Dense f64 linear algebra primitives (cache-friendly ikj matmul, Cholesky, QR, Jacobi)
// ---------------------------------------------------------------------------

/// `C = A [m, k] * B [k, n]` in row-major `f64` using ikj loop order for SIMD vectorization.
pub fn matmul_ab(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
    c
}

/// `C = A^T [m, k]^T * B [m, n] = [k, n]`.
pub fn matmul_at_b(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), m * n);
    let mut c = vec![0.0_f64; k * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let b_row = &b[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let c_row = &mut c[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
    c
}

/// `C = A [m, k] * B^T [n, k]^T = [m, n]`.
pub fn matmul_a_bt(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut sum = 0.0_f64;
            for p in 0..k {
                sum += a_row[p] * b_row[p];
            }
            c_row[j] = sum;
        }
    }
    c
}

/// Matrix multiplication backend for closed-form `ReKey` solving.
///
/// Large multiplications can be offloaded to Burn's active backend (Metal/WGPU GPU in
/// `omni-rsi`, `NdArray` on CPU) while small systems and SPD Cholesky / Jacobi eigensolves
/// remain in `f64` on CPU for numerical conditioning.
pub trait MatmulAccel {
    /// `C = A [m, k] * B [k, n]`
    fn ab(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64>;
    /// `C = A^T [m, k]^T * B [m, n] = [k, n]`
    fn at_b(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64>;
    /// `C = A [m, k] * B^T [n, k]^T = [m, n]`
    fn a_bt(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64>;
}

/// Pure CPU `f64` matrix multiplication accelerator.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuMatmul;

impl MatmulAccel for CpuMatmul {
    fn ab(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        matmul_ab(a, b, m, k, n)
    }

    fn at_b(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        matmul_at_b(a, b, m, k, n)
    }

    fn a_bt(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        matmul_a_bt(a, b, m, k, n)
    }
}

/// System-accelerated `f64` BLAS/LAPACK bindings on macOS (`Accelerate.framework` / Apple AMX).
/// Zero third-party crate dependencies; non-macOS platforms fall back cleanly to pure Rust.
#[cfg(target_os = "macos")]
mod accelerate_linalg {
    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;
    const CBLAS_TRANS: i32 = 112;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_dgemm(
            order: i32,
            transa: i32,
            transb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f64,
            a: *const f64,
            lda: i32,
            b: *const f64,
            ldb: i32,
            beta: f64,
            c: *mut f64,
            ldc: i32,
        );
        fn dpotrf_(uplo: *const i8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);
        fn dpotrs_(
            uplo: *const i8,
            n: *const i32,
            nrhs: *const i32,
            a: *const f64,
            lda: *const i32,
            b: *mut f64,
            ldb: *const i32,
            info: *mut i32,
        );
        fn dsyevd_(
            jobz: *const i8,
            uplo: *const i8,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            w: *mut f64,
            work: *mut f64,
            lwork: *const i32,
            iwork: *mut i32,
            liwork: *const i32,
            info: *mut i32,
        );
    }

    pub fn dgemm_ab(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        debug_assert_eq!(a.len(), m * k);
        debug_assert_eq!(b.len(), k * n);
        let mut c = vec![0.0_f64; m * n];
        if m == 0 || k == 0 || n == 0 {
            return c;
        }
        unsafe {
            cblas_dgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                n as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
        c
    }

    pub fn dgemm_at_b(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        debug_assert_eq!(a.len(), m * k);
        debug_assert_eq!(b.len(), m * n);
        let mut c = vec![0.0_f64; k * n];
        if m == 0 || k == 0 || n == 0 {
            return c;
        }
        unsafe {
            cblas_dgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                k as i32,
                n as i32,
                m as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                n as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
        c
    }

    pub fn dgemm_a_bt(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        debug_assert_eq!(a.len(), m * k);
        debug_assert_eq!(b.len(), n * k);
        let mut c = vec![0.0_f64; m * n];
        if m == 0 || k == 0 || n == 0 {
            return c;
        }
        unsafe {
            cblas_dgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                k as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
        c
    }

    pub fn cholesky_solve_multi_lapack(
        a: &[f64],
        b: &[f64],
        n: usize,
        nrhs: usize,
    ) -> Result<Vec<f64>, String> {
        debug_assert_eq!(a.len(), n * n);
        debug_assert_eq!(b.len(), n * nrhs);
        if n == 0 || nrhs == 0 {
            return Ok(vec![0.0_f64; n * nrhs]);
        }
        // Symmetric A has identical row-major and col-major memory layout.
        let mut a_col = a.to_vec();
        // Pack B [n, nrhs] row-major -> col-major [n, nrhs]
        let mut b_col = vec![0.0_f64; n * nrhs];
        for r in 0..n {
            let row = &b[r * nrhs..(r + 1) * nrhs];
            for c in 0..nrhs {
                b_col[c * n + r] = row[c];
            }
        }
        let uplo = b'L' as i8;
        let n_i = n as i32;
        let nrhs_i = nrhs as i32;
        let mut info: i32 = 0;
        unsafe {
            dpotrf_(&uplo, &n_i, a_col.as_mut_ptr(), &n_i, &mut info);
        }
        if info != 0 {
            return Err(format!("LAPACK dpotrf failed (info={info})"));
        }
        unsafe {
            dpotrs_(
                &uplo,
                &n_i,
                &nrhs_i,
                a_col.as_ptr(),
                &n_i,
                b_col.as_mut_ptr(),
                &n_i,
                &mut info,
            );
        }
        if info != 0 {
            return Err(format!("LAPACK dpotrs failed (info={info})"));
        }
        let mut out = vec![0.0_f64; n * nrhs];
        for r in 0..n {
            let dst = &mut out[r * nrhs..(r + 1) * nrhs];
            for c in 0..nrhs {
                dst[c] = b_col[c * n + r];
            }
        }
        Ok(out)
    }

    pub fn symmetric_eigh_lapack(sym: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
        debug_assert_eq!(sym.len(), n * n);
        if n <= 1 {
            let evals = if n == 1 { vec![sym[0]] } else { Vec::new() };
            let evecs = if n == 1 { vec![1.0] } else { Vec::new() };
            return Some((evals, evecs));
        }
        let mut a_col = sym.to_vec();
        let mut w = vec![0.0_f64; n];
        let jobz = b'V' as i8;
        let uplo = b'L' as i8;
        let n_i = n as i32;
        let mut info: i32 = 0;
        let mut work_query = 0.0_f64;
        let mut iwork_query: i32 = 0;
        let neg_one: i32 = -1;
        unsafe {
            dsyevd_(
                &jobz,
                &uplo,
                &n_i,
                a_col.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                &mut work_query,
                &neg_one,
                &mut iwork_query,
                &neg_one,
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }
        let lwork = (work_query.ceil() as usize).max(1 + 6 * n + 2 * n * n);
        let liwork = (iwork_query.max(0) as usize).max(3 + 5 * n);
        let mut work = vec![0.0_f64; lwork];
        let mut iwork = vec![0_i32; liwork];
        let lwork_i = lwork as i32;
        let liwork_i = liwork as i32;
        unsafe {
            dsyevd_(
                &jobz,
                &uplo,
                &n_i,
                a_col.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork_i,
                iwork.as_mut_ptr(),
                &liwork_i,
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }
        // dsyevd returns eigenvalues ascending and eigenvectors in columns of col-major a_col;
        // reverse into descending order and pack into row-major [n, n].
        let mut evals = Vec::with_capacity(n);
        let mut evecs = vec![0.0_f64; n * n];
        for new_c in 0..n {
            let old_c = n - 1 - new_c;
            evals.push(w[old_c]);
            let col_off = old_c * n;
            for r in 0..n {
                evecs[r * n + new_c] = a_col[col_off + r];
            }
        }
        Some((evals, evecs))
    }
}

/// Fast CPU `f64` matrix multiplication accelerator: uses Apple Accelerate (`cblas_dgemm` / AMX)
/// on macOS (zero GPU copy overhead, FP64 precision) and falls back to pure-Rust `CpuMatmul` elsewhere.
#[derive(Clone, Copy, Debug, Default)]
pub struct FastCpuMatmul;

impl MatmulAccel for FastCpuMatmul {
    fn ab(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        #[cfg(target_os = "macos")]
        {
            if m.saturating_mul(k).saturating_mul(n) >= 4_096 {
                return accelerate_linalg::dgemm_ab(a, b, m, k, n);
            }
        }
        matmul_ab(a, b, m, k, n)
    }

    fn at_b(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        #[cfg(target_os = "macos")]
        {
            if m.saturating_mul(k).saturating_mul(n) >= 4_096 {
                return accelerate_linalg::dgemm_at_b(a, b, m, k, n);
            }
        }
        matmul_at_b(a, b, m, k, n)
    }

    fn a_bt(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        #[cfg(target_os = "macos")]
        {
            if m.saturating_mul(k).saturating_mul(n) >= 4_096 {
                return accelerate_linalg::dgemm_a_bt(a, b, m, k, n);
            }
        }
        matmul_a_bt(a, b, m, k, n)
    }
}

/// Burn tensor matrix multiplication accelerator (runs FP32 GEMM on Metal/WGPU GPU when active).
/// Falls back to CPU `f64` below `GPU_MATMUL_FLOP_THRESHOLD` to avoid dispatch overhead on tiny matrices.
pub struct BurnMatmul<'a> {
    device: &'a Device,
}

const GPU_MATMUL_FLOP_THRESHOLD: usize = 262_144;

impl<'a> BurnMatmul<'a> {
    pub fn new(device: &'a Device) -> Self {
        Self { device }
    }

    fn to_tensor(&self, data: &[f64], rows: usize, cols: usize) -> Tensor<2> {
        let f32s: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        Tensor::<2>::from_data(TensorData::new(f32s, [rows, cols]), self.device)
    }

    fn from_tensor(t: Tensor<2>) -> Vec<f64> {
        t.into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("BurnMatmul f32 readback")
            .into_iter()
            .map(f64::from)
            .collect()
    }
}

impl MatmulAccel for BurnMatmul<'_> {
    fn ab(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        if m == 0
            || k == 0
            || n == 0
            || m.saturating_mul(k).saturating_mul(n) < GPU_MATMUL_FLOP_THRESHOLD
        {
            return matmul_ab(a, b, m, k, n);
        }
        let ta = self.to_tensor(a, m, k);
        let tb = self.to_tensor(b, k, n);
        Self::from_tensor(ta.matmul(tb))
    }

    fn at_b(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        if m == 0
            || k == 0
            || n == 0
            || m.saturating_mul(k).saturating_mul(n) < GPU_MATMUL_FLOP_THRESHOLD
        {
            return matmul_at_b(a, b, m, k, n);
        }
        let ta = self.to_tensor(a, m, k);
        let tb = self.to_tensor(b, m, n);
        Self::from_tensor(ta.transpose().matmul(tb))
    }

    fn a_bt(&self, a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        if m == 0
            || k == 0
            || n == 0
            || m.saturating_mul(k).saturating_mul(n) < GPU_MATMUL_FLOP_THRESHOLD
        {
            return matmul_a_bt(a, b, m, k, n);
        }
        let ta = self.to_tensor(a, m, k);
        let tb = self.to_tensor(b, n, k);
        Self::from_tensor(ta.matmul(tb.transpose()))
    }
}

/// In-place Cholesky factorization `A = L L^T` for symmetric positive-definite `n x n` matrix.
/// Returns lower-triangular `L` (row-major `[n, n]`).
pub fn cholesky_decompose(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    debug_assert_eq!(a.len(), n * n);
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            let li = &l[i * n..i * n + j];
            let lj = &l[j * n..j * n + j];
            for k in 0..j {
                sum -= li[k] * lj[k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(format!(
                        "Cholesky matrix not positive definite at pivot {i} (val={sum:.3e})"
                    ));
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve `A X = B` for SPD `A [n, n]` and RHS `B [n, nrhs]`, returning `X [n, nrhs]`.
pub fn cholesky_solve_multi(
    a: &[f64],
    b: &[f64],
    n: usize,
    nrhs: usize,
) -> Result<Vec<f64>, String> {
    #[cfg(target_os = "macos")]
    {
        if n >= 16 {
            if let Ok(sol) = accelerate_linalg::cholesky_solve_multi_lapack(a, b, n, nrhs) {
                return Ok(sol);
            }
        }
    }
    cholesky_solve_multi_rust(a, b, n, nrhs)
}

/// Pure-Rust SPD Cholesky solver (always available on every platform).
pub fn cholesky_solve_multi_rust(
    a: &[f64],
    b: &[f64],
    n: usize,
    nrhs: usize,
) -> Result<Vec<f64>, String> {
    let l = cholesky_decompose(a, n)?;
    let mut x = b.to_vec();
    // Forward substitution: L Y = B
    for i in 0..n {
        let diag = l[i * n + i];
        for k in 0..i {
            let lik = l[i * n + k];
            if lik == 0.0 {
                continue;
            }
            let (left, right) = x.split_at_mut(i * nrhs);
            let yk = &left[k * nrhs..(k + 1) * nrhs];
            let yi = &mut right[..nrhs];
            for c in 0..nrhs {
                yi[c] -= lik * yk[c];
            }
        }
        let inv_diag = 1.0 / diag;
        let yi = &mut x[i * nrhs..(i + 1) * nrhs];
        for v in yi {
            *v *= inv_diag;
        }
    }
    // Backward substitution: L^T X = Y (row-contiguous inner loop over nrhs for SIMD)
    for i in (0..n).rev() {
        let diag = l[i * n + i];
        let inv_diag = 1.0 / diag;
        let (left, right) = x.split_at_mut((i + 1) * nrhs);
        let xi = &mut left[i * nrhs..(i + 1) * nrhs];
        for k in (i + 1)..n {
            let lki = l[k * n + i];
            if lki == 0.0 {
                continue;
            }
            let xk = &right[(k - (i + 1)) * nrhs..(k - i) * nrhs];
            for c in 0..nrhs {
                xi[c] -= lki * xk[c];
            }
        }
        for v in xi {
            *v *= inv_diag;
        }
    }
    Ok(x)
}

/// Exact ridge solve `B = (X^T X / N + alpha * I)^{-1} (X^T Y / N)`.
/// Automatically uses exact Woodbury `N x N` dual solve when `N < H`, else primal `H x H`.
pub fn solve_ridge_multi(
    x: &[f64],
    y: &[f64],
    n: usize,
    h: usize,
    out_dim: usize,
    alpha: f64,
) -> Result<Vec<f64>, String> {
    let alpha = alpha.max(1e-12);
    if n < h {
        // Dual Woodbury: (X^T X / N + alpha I)^{-1} (X^T Y / N) = X^T (X X^T + N*alpha I)^{-1} Y
        let mut g = matmul_a_bt(x, x, n, h, n);
        let shift = (n as f64) * alpha;
        for i in 0..n {
            g[i * n + i] += shift;
        }
        let z = cholesky_solve_multi(&g, y, n, out_dim)?;
        Ok(matmul_at_b(x, &z, n, h, out_dim))
    } else {
        let inv_n = 1.0 / (n as f64);
        let mut gram = matmul_at_b(x, x, n, h, h);
        for v in &mut gram {
            *v *= inv_n;
        }
        for i in 0..h {
            gram[i * h + i] += alpha;
        }
        let mut cross = matmul_at_b(x, y, n, h, out_dim);
        for v in &mut cross {
            *v *= inv_n;
        }
        cholesky_solve_multi(&gram, &cross, h, out_dim)
    }
}

/// Exact weighted ridge solve `w = (X^T W X + alpha * I)^{-1} (X^T W y)` where `weights[i] >= 0`.
pub fn solve_weighted_ridge_vec(
    x: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    h: usize,
    key_ridge: f64,
) -> Result<Vec<f64>, String> {
    solve_weighted_ridge_vec_with(x, y, weights, n, h, key_ridge, &CpuMatmul)
}

/// Exact weighted ridge solve with pluggable matrix-multiplication backend.
pub fn solve_weighted_ridge_vec_with<A: MatmulAccel + ?Sized>(
    x: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    h: usize,
    key_ridge: f64,
    accel: &A,
) -> Result<Vec<f64>, String> {
    // Form weighted rows Xs_i = sqrt(w_i) * X_i, ys_i = sqrt(w_i) * y_i
    let mut xs = vec![0.0_f64; n * h];
    let mut ys = vec![0.0_f64; n];
    let mut trace = 0.0_f64;
    for i in 0..n {
        let sw = weights[i].max(0.0).sqrt();
        ys[i] = sw * y[i];
        let src = &x[i * h..(i + 1) * h];
        let dst = &mut xs[i * h..(i + 1) * h];
        for j in 0..h {
            let v = sw * src[j];
            dst[j] = v;
            trace += v * v;
        }
    }
    let diag_mean = (trace / (h as f64)).max(1e-8);
    let alpha = (key_ridge * diag_mean).max(1e-12);
    if n < h {
        let mut g = accel.a_bt(&xs, &xs, n, h, n);
        for i in 0..n {
            g[i * n + i] += alpha;
        }
        let z = cholesky_solve_multi(&g, &ys, n, 1)?;
        Ok(accel.at_b(&xs, &z, n, h, 1))
    } else {
        let mut gram = accel.at_b(&xs, &xs, n, h, h);
        for i in 0..h {
            gram[i * h + i] += alpha;
        }
        let rhs = accel.at_b(&xs, &ys, n, h, 1);
        cholesky_solve_multi(&gram, &rhs, h, 1)
    }
}

/// Modified Gram-Schmidt with re-orthogonalization producing orthonormal columns `[m, k_eff]`.
fn orthonormalize_columns(mat: &[f64], m: usize, k: usize) -> (Vec<f64>, usize) {
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for col in 0..k {
        let mut v: Vec<f64> = (0..m).map(|r| mat[r * k + col]).collect();
        // Two passes of MGS for numerical stability.
        for _ in 0..2 {
            for q in &q_cols {
                let mut dot = 0.0_f64;
                for r in 0..m {
                    dot += q[r] * v[r];
                }
                for r in 0..m {
                    v[r] -= dot * q[r];
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for x in &mut v {
                *x *= inv;
            }
            q_cols.push(v);
        }
    }
    let k_eff = q_cols.len();
    let mut out = vec![0.0_f64; m * k_eff];
    for (c, col) in q_cols.iter().enumerate() {
        for r in 0..m {
            out[r * k_eff + c] = col[r];
        }
    }
    (out, k_eff)
}

/// Exact symmetric eigendecomposition via cyclic Jacobi rotations on `n x n` matrix.
/// Returns `(eigenvalues_desc, eigenvectors_cols [n, n])` where column `j` is eigenvector `j`.
pub fn symmetric_jacobi_eigh(sym: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    debug_assert_eq!(sym.len(), n * n);
    let mut a = sym.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        let evals = if n == 1 { vec![a[0]] } else { Vec::new() };
        return (evals, v);
    }

    let max_sweeps = 64;
    for _sweep in 0..max_sweeps {
        let mut off_norm = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let aij = a[i * n + j];
                off_norm += aij * aij;
            }
        }
        if off_norm.sqrt() < 1e-12 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    a[r * n + p] = new_rp;
                    a[p * n + r] = new_rp;
                    a[r * n + q] = new_rq;
                    a[q * n + r] = new_rq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let evals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let mut evecs = vec![0.0_f64; n * n];
    for (new_c, &old_c) in order.iter().enumerate() {
        for r in 0..n {
            evecs[r * n + new_c] = v[r * n + old_c];
        }
    }
    (evals, evecs)
}

/// Fast symmetric eigendecomposition: uses Apple Accelerate LAPACK `dsyevd_` on macOS
/// and falls back cleanly to exact pure-Rust cyclic Jacobi elsewhere.
pub fn symmetric_eigh_fast(sym: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    #[cfg(target_os = "macos")]
    {
        if n >= 8 {
            if let Some(res) = accelerate_linalg::symmetric_eigh_lapack(sym, n) {
                return res;
            }
        }
    }
    symmetric_jacobi_eigh(sym, n)
}

/// Top-`rank` right singular vectors `V [h, rank]` of `fitted [n, h]`.
///
/// Uses exact dual Gram eigensolve when `n <= exact_limit && n <= h` (`512` with Accelerate
/// `dsyevd_`, `96` with pure-Rust Jacobi), and Halko-Martinsson-Tropp randomized SVD otherwise.
pub fn top_r_right_singular_vectors(fitted: &[f64], n: usize, h: usize, rank: usize) -> Vec<f64> {
    top_r_right_singular_vectors_with(fitted, n, h, rank, &CpuMatmul)
}

/// Top-`rank` right singular vectors with pluggable matrix-multiplication backend.
pub fn top_r_right_singular_vectors_with<A: MatmulAccel + ?Sized>(
    fitted: &[f64],
    n: usize,
    h: usize,
    rank: usize,
    accel: &A,
) -> Vec<f64> {
    let r_eff = rank.min(n).min(h);
    let mut out = vec![0.0_f64; h * rank];
    if r_eff == 0 {
        return out;
    }

    let exact_limit = if cfg!(target_os = "macos") { 512 } else { 96 };
    let v_raw_cols = if n <= exact_limit && n <= h {
        // Exact dual Gram G = fitted * fitted^T [n, n]
        let g = accel.a_bt(fitted, fitted, n, h, n);
        let (evals, u_all) = symmetric_eigh_fast(&g, n);
        // Extract top r_eff columns of U and project V = F^T U / sqrt(eval)
        let mut u_top = vec![0.0_f64; n * r_eff];
        for r in 0..n {
            for c in 0..r_eff {
                u_top[r * r_eff + c] = u_all[r * n + c];
            }
        }
        let mut v_raw = accel.at_b(fitted, &u_top, n, h, r_eff);
        for c in 0..r_eff {
            let scale = evals[c].max(1e-12).sqrt();
            let inv = 1.0 / scale;
            for r in 0..h {
                v_raw[r * r_eff + c] *= inv;
            }
        }
        let (v_orth, k_eff) = orthonormalize_columns(&v_raw, h, r_eff);
        (v_orth, k_eff)
    } else {
        // Randomized SVD with oversampling q and 3 power iterations
        let q = (rank + 16).min(n).min(h);
        let mut rng = StdRng::seed_from_u64(0xBADC_0FFE_5EED_0001);
        let mut omega = vec![0.0_f64; h * q];
        for v in &mut omega {
            // Box-Muller approximate normal via sum of uniforms (fast, deterministic, zero-dep)
            let s: f64 = (0..6).map(|_| rng.random::<f64>() - 0.5).sum();
            *v = s;
        }
        let y0 = accel.ab(fitted, &omega, n, h, q);
        let (mut q_mat, mut q_eff) = orthonormalize_columns(&y0, n, q);
        if q_eff == 0 {
            return out;
        }
        for _ in 0..3 {
            let z = accel.at_b(fitted, &q_mat, n, h, q_eff);
            let (z_orth, z_eff) = orthonormalize_columns(&z, h, q_eff);
            if z_eff == 0 {
                break;
            }
            let y = accel.ab(fitted, &z_orth, n, h, z_eff);
            let (q_next, qn_eff) = orthonormalize_columns(&y, n, z_eff);
            if qn_eff == 0 {
                break;
            }
            q_mat = q_next;
            q_eff = qn_eff;
        }
        // B_small = Q^T * fitted [q_eff, h]
        let b_small = accel.at_b(&q_mat, fitted, n, q_eff, h);
        // G_q = B_small * B_small^T [q_eff, q_eff]
        let g_q = accel.a_bt(&b_small, &b_small, q_eff, h, q_eff);
        let (evals, u_q) = symmetric_eigh_fast(&g_q, q_eff);
        let take = r_eff.min(q_eff);
        let mut u_top = vec![0.0_f64; q_eff * take];
        for r in 0..q_eff {
            for c in 0..take {
                u_top[r * take + c] = u_q[r * q_eff + c];
            }
        }
        let mut v_raw = accel.at_b(&b_small, &u_top, q_eff, h, take);
        for c in 0..take {
            let inv = 1.0 / evals[c].max(1e-12).sqrt();
            for r in 0..h {
                v_raw[r * take + c] *= inv;
            }
        }
        orthonormalize_columns(&v_raw, h, take)
    };

    let (v_orth, k_eff) = v_raw_cols;
    for r in 0..h {
        for c in 0..k_eff.min(rank) {
            out[r * rank + c] = v_orth[r * k_eff + c];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Core BaseRSI Closed-Form Step Fitter & DepthDecoder Dormant Neuron Folder
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FitReKeyOptions {
    pub rank: usize,
    pub lambdas: Vec<f64>,
    pub key_ridge: f64,
    pub slope: f32,
    pub threshold: f32,
    pub n_folds: usize,
    pub val_fold: usize,
    pub use_route_key: bool,
}

impl Default for FitReKeyOptions {
    fn default() -> Self {
        Self {
            rank: 32,
            lambdas: vec![0.03, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
            key_ridge: 0.1,
            slope: 8.0,
            threshold: 0.25,
            n_folds: 5,
            val_fold: 0,
            use_route_key: true,
        }
    }
}

/// One record's `(mlpin, gap)` matrices at a single unrolled step or depth layer.
#[derive(Clone, Debug)]
pub struct StepGapRecord {
    pub row_id: String,
    pub tail_len: usize,
    /// Flattened `[tokens, hidden]` MLP input (`ffn_norm` output).
    pub mlpin: Vec<f32>,
    /// Flattened `[tokens, hidden]` target residual gap (`h_T - h_hyb_out`).
    pub gap: Vec<f32>,
}

/// Route-key training samples at a single step or depth layer.
#[derive(Clone, Debug)]
pub struct StepRouteBatch {
    pub hidden: usize,
    /// Flattened `[total_tokens, hidden]`.
    pub mlpin: Vec<f32>,
    /// Class per token (`0 = context`, `1 = routed_stream`, `2 = unrouted_protection`).
    pub classes: Vec<u8>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StepFitDiagnostics {
    pub step_idx: usize,
    pub best_lambda: f64,
    pub explained_val: f64,
    pub route_score_routed: f64,
    pub route_score_ctx: f64,
    pub route_score_unrouted_mean: Option<f64>,
    pub route_score_unrouted_p95: Option<f64>,
}

/// Closed-form BaseRSI step fit matching `basersi_lfm3.py::fit_rekey_bank` algebraically.
pub fn fit_rekey_step(
    step: UnrolledStep,
    hidden: usize,
    gap_records: &[StepGapRecord],
    route_batch: &StepRouteBatch,
    opts: &FitReKeyOptions,
) -> Result<(ReKeyStepHost, StepFitDiagnostics), String> {
    fit_rekey_step_with(step, hidden, gap_records, route_batch, opts, &CpuMatmul)
}

/// Closed-form BaseRSI step fit with pluggable matrix-multiplication backend (`BurnMatmul` on GPU
/// or `CpuMatmul` on CPU) and B-free Dual Woodbury (`N < H`) that never materializes `[H, H]`.
pub fn fit_rekey_step_with<A: MatmulAccel + ?Sized>(
    step: UnrolledStep,
    hidden: usize,
    gap_records: &[StepGapRecord],
    route_batch: &StepRouteBatch,
    opts: &FitReKeyOptions,
    accel: &A,
) -> Result<(ReKeyStepHost, StepFitDiagnostics), String> {
    fit_rekey_step_weighted_with(step, hidden, gap_records, None, route_batch, opts, accel)
}

/// Closed-form BaseRSI step fit supporting optional non-negative per-record weights
/// (e.g., Score-Centered positive rollout advantages `A_i = R_i - mean(R) > 0`).
/// When `record_weights` is `None` or uniform, reduces identically to unweighted Dual Woodbury / Primal Cholesky.
pub fn fit_rekey_step_weighted_with<A: MatmulAccel + ?Sized>(
    step: UnrolledStep,
    hidden: usize,
    gap_records: &[StepGapRecord],
    record_weights: Option<&[f64]>,
    route_batch: &StepRouteBatch,
    opts: &FitReKeyOptions,
    accel: &A,
) -> Result<(ReKeyStepHost, StepFitDiagnostics), String> {
    if gap_records.is_empty() {
        return Err("fit_rekey_step requires at least one gap record".into());
    }
    if let Some(ws) = record_weights {
        if ws.len() != gap_records.len() || ws.iter().any(|&w| !w.is_finite() || w < 0.0) {
            return Err(
                "record_weights must match gap_records length and be finite non-negative".into(),
            );
        }
    }
    let rank = opts.rank.min(hidden).max(1);

    // 1. Deterministic 5-fold record split
    let mut is_val_rec: Vec<bool> = gap_records
        .iter()
        .map(|r| row_in_fold(&r.row_id, opts.val_fold, opts.n_folds))
        .collect();
    if !is_val_rec.iter().any(|&v| v) {
        if let Some(last) = is_val_rec.last_mut() {
            *last = true;
        }
    }
    if is_val_rec.iter().all(|&v| v) && is_val_rec.len() > 1 {
        for v in &mut is_val_rec[..gap_records.len() - 1] {
            *v = false;
        }
    }

    let mut x_tr = Vec::<f64>::new();
    let mut y_tr = Vec::<f64>::new();
    let mut w_tr_raw = Vec::<f64>::new();
    let mut tail_tr = Vec::<bool>::new();
    let mut x_va = Vec::<f64>::new();
    let mut y_va = Vec::<f64>::new();

    for (rec_idx, rec) in gap_records.iter().enumerate() {
        let tokens = rec.mlpin.len() / hidden;
        if rec.mlpin.len() != tokens * hidden || rec.gap.len() != tokens * hidden {
            return Err(format!("step {} gap record length mismatch", step.step_idx));
        }
        let rec_w = record_weights.map_or(1.0, |ws| ws[rec_idx]).max(1e-6);
        let is_va = is_val_rec[rec_idx];
        for t in 0..tokens {
            let slice_x = &rec.mlpin[t * hidden..(t + 1) * hidden];
            let slice_y = &rec.gap[t * hidden..(t + 1) * hidden];
            if is_va && gap_records.len() > 1 {
                x_va.extend(slice_x.iter().map(|&v| f64::from(v)));
                y_va.extend(slice_y.iter().map(|&v| f64::from(v)));
            } else {
                x_tr.extend(slice_x.iter().map(|&v| f64::from(v)));
                y_tr.extend(slice_y.iter().map(|&v| f64::from(v)));
                w_tr_raw.push(rec_w);
                tail_tr.push(t < rec.tail_len);
            }
        }
    }
    if x_va.is_empty() {
        x_va = x_tr.clone();
        y_va = y_tr.clone();
    }
    let n_tr = x_tr.len() / hidden;
    let n_va = x_va.len() / hidden;
    if n_tr == 0 || n_va == 0 {
        return Err("empty train or val gap tokens".into());
    }

    let has_custom_weights = record_weights.is_some();
    let w_sum: f64 = w_tr_raw.iter().sum::<f64>().max(1e-12);
    let w_norm: Vec<f64> = if has_custom_weights {
        w_tr_raw
            .iter()
            .map(|&w| w * (n_tr as f64) / w_sum)
            .collect()
    } else {
        vec![1.0_f64; n_tr]
    };

    // 2. Input mean direction `x_dir` and non-tail target `bias`
    let mut x_mean = vec![0.0_f64; hidden];
    for i in 0..n_tr {
        let wi = w_norm[i];
        let row = &x_tr[i * hidden..(i + 1) * hidden];
        for j in 0..hidden {
            x_mean[j] += wi * row[j];
        }
    }
    for v in &mut x_mean {
        *v /= n_tr as f64;
    }
    let mean_norm = x_mean.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-8);
    let x_dir: Vec<f64> = x_mean.iter().map(|v| v / mean_norm).collect();

    let non_tail_cnt = tail_tr.iter().filter(|&&t| !t).count();
    let mut bias = vec![0.0_f64; hidden];
    let use_all = non_tail_cnt == 0;
    let mut bias_w_sum = 0.0_f64;
    for i in 0..n_tr {
        if use_all || !tail_tr[i] {
            let wi = w_norm[i];
            bias_w_sum += wi;
            let row = &y_tr[i * hidden..(i + 1) * hidden];
            for j in 0..hidden {
                bias[j] += wi * row[j];
            }
        }
    }
    let denom = bias_w_sum.max(1e-12);
    for v in &mut bias {
        *v /= denom;
    }

    // Purely linear orthogonal projection P(z) = (z - x_mean) - ((z - x_mean)·x_dir) x_dir
    // Note: P(x_mean) == 0 identically, so P(z) == z - (z·x_dir) x_dir!
    let project_x = |raw: &[f64], rows: usize| -> Vec<f64> {
        let mut out = vec![0.0_f64; rows * hidden];
        for i in 0..rows {
            let src = &raw[i * hidden..(i + 1) * hidden];
            let mut dot = 0.0_f64;
            for j in 0..hidden {
                dot += (src[j] - x_mean[j]) * x_dir[j];
            }
            let dst = &mut out[i * hidden..(i + 1) * hidden];
            for j in 0..hidden {
                dst[j] = (src[j] - x_mean[j]) - dot * x_dir[j];
            }
        }
        out
    };
    let center_y = |raw: &[f64], rows: usize| -> Vec<f64> {
        let mut out = vec![0.0_f64; rows * hidden];
        for i in 0..rows {
            let src = &raw[i * hidden..(i + 1) * hidden];
            let dst = &mut out[i * hidden..(i + 1) * hidden];
            for j in 0..hidden {
                dst[j] = src[j] - bias[j];
            }
        }
        out
    };

    let mut xc = project_x(&x_tr, n_tr);
    let mut yc = center_y(&y_tr, n_tr);
    if has_custom_weights {
        for i in 0..n_tr {
            let sw = w_norm[i].sqrt();
            for j in 0..hidden {
                xc[i * hidden + j] *= sw;
                yc[i * hidden + j] *= sw;
            }
        }
    }
    let xvc = project_x(&x_va, n_va);
    let yvc = center_y(&y_va, n_va);

    let diag_mean = {
        let trace: f64 = xc.iter().map(|v| v * v).sum();
        (trace / ((n_tr * hidden) as f64)).max(1e-8)
    };
    let total_va = y_va.iter().map(|v| v * v).sum::<f64>().max(1e-8);

    // 3. Ridge grid search + top-r SVD compression
    // Precompute Gram matrices ONCE across all lambdas; when n_tr < hidden, use exact B-free Dual
    // Woodbury (`G0 = Xc Xc^T`, `Z = (G0 + N*alpha I)^-1 Yc`, `fitted = G0 Z`, `BV = Xc^T (Z V)`),
    // which is algebraically identical to forming B [H, H] while avoiding all O(N H^2) products.
    let mut best: Option<(f64, f64, Vec<f64>, Vec<f64>)> = None;
    let lambdas = if opts.lambdas.is_empty() {
        vec![1.0]
    } else {
        opts.lambdas.clone()
    };
    if n_tr < hidden {
        let g0 = accel.a_bt(&xc, &xc, n_tr, hidden, n_tr); // [n_tr, n_tr]
        for &lam in &lambdas {
            let alpha = (lam * diag_mean).max(1e-12);
            let mut g_alpha = g0.clone();
            let shift = (n_tr as f64) * alpha;
            for i in 0..n_tr {
                g_alpha[i * n_tr + i] += shift;
            }
            let z = cholesky_solve_multi(&g_alpha, &yc, n_tr, hidden)?; // [n_tr, H]
            let fitted = accel.ab(&g0, &z, n_tr, n_tr, hidden); // [n_tr, H] = Xc * B
            let v_mat = top_r_right_singular_vectors_with(&fitted, n_tr, hidden, rank, accel); // [H, r]
            let zv = accel.ab(&z, &v_mat, n_tr, hidden, rank); // [n_tr, r]
            let bv = accel.at_b(&xc, &zv, n_tr, hidden, rank); // [H, r] = B * V
            let proj_va = accel.ab(&xvc, &bv, n_va, hidden, rank); // [n_va, r]
            let pred_va = accel.a_bt(&proj_va, &v_mat, n_va, rank, hidden); // [n_va, H]
            let resid_sq: f64 = yvc
                .iter()
                .zip(&pred_va)
                .map(|(a, b)| {
                    let d = a - b;
                    d * d
                })
                .sum();
            let explained = 1.0 - resid_sq / total_va;
            if best.as_ref().is_none_or(|b| explained > b.0) {
                best = Some((explained, lam, bv, v_mat));
            }
        }
    } else {
        let inv_n = 1.0 / (n_tr as f64);
        let mut gram0 = accel.at_b(&xc, &xc, n_tr, hidden, hidden);
        for v in &mut gram0 {
            *v *= inv_n;
        }
        let mut cross = accel.at_b(&xc, &yc, n_tr, hidden, hidden);
        for v in &mut cross {
            *v *= inv_n;
        }
        for &lam in &lambdas {
            let alpha = (lam * diag_mean).max(1e-12);
            let mut gram = gram0.clone();
            for i in 0..hidden {
                gram[i * hidden + i] += alpha;
            }
            let b_mat = cholesky_solve_multi(&gram, &cross, hidden, hidden)?;
            let fitted = accel.ab(&xc, &b_mat, n_tr, hidden, hidden);
            let v_mat = top_r_right_singular_vectors_with(&fitted, n_tr, hidden, rank, accel); // [H, r]
            let bv = accel.ab(&b_mat, &v_mat, hidden, hidden, rank); // [H, r]
            let proj_va = accel.ab(&xvc, &bv, n_va, hidden, rank); // [n_va, r]
            let pred_va = accel.a_bt(&proj_va, &v_mat, n_va, rank, hidden); // [n_va, H]
            let resid_sq: f64 = yvc
                .iter()
                .zip(&pred_va)
                .map(|(a, b)| {
                    let d = a - b;
                    d * d
                })
                .sum();
            let explained = 1.0 - resid_sq / total_va;
            if best.as_ref().is_none_or(|b| explained > b.0) {
                best = Some((explained, lam, bv, v_mat));
            }
        }
    }
    let (explained_val, best_lambda, bv, v_mat) = best.expect("at least one lambda");

    // 4. Rescale low-rank factors and fold P = I - x_dir x_dir^T linearly into `up`
    let tr_lat = accel.ab(&xc, &bv, n_tr, hidden, rank); // [n_tr, r]
    let mut scale = vec![1.0_f64; rank];
    for c in 0..rank {
        let mean_c = (0..n_tr).map(|i| tr_lat[i * rank + c]).sum::<f64>() / (n_tr as f64);
        let var_c = (0..n_tr)
            .map(|i| {
                let d = tr_lat[i * rank + c] - mean_c;
                d * d
            })
            .sum::<f64>()
            / ((n_tr.saturating_sub(1).max(1)) as f64);
        scale[c] = var_c.sqrt().max(1e-8);
    }
    let mut up_f64 = vec![0.0_f64; rank * hidden];
    let mut down_f32 = vec![0.0_f32; rank * hidden];
    for c in 0..rank {
        let inv_s = 1.0 / scale[c];
        let s = scale[c];
        for j in 0..hidden {
            up_f64[c * hidden + j] = bv[j * rank + c] * inv_s;
            down_f32[c * hidden + j] = (v_mat[j * rank + c] * s) as f32;
        }
    }
    // Fold linear orthogonal projection P into `up`: up_proj[c] = up[c] - (up[c] · x_dir) * x_dir
    let mut up_proj_f32 = vec![0.0_f32; rank * hidden];
    for c in 0..rank {
        let row = &up_f64[c * hidden..(c + 1) * hidden];
        let dot: f64 = row.iter().zip(&x_dir).map(|(a, b)| a * b).sum();
        let dst = &mut up_proj_f32[c * hidden..(c + 1) * hidden];
        for j in 0..hidden {
            dst[j] = (row[j] - dot * x_dir[j]) as f32;
        }
    }
    let bias_f32: Vec<f32> = bias.iter().map(|&v| v as f32).collect();

    // 5. Fit 3-class constant key `k_const` and routing key `k_route` -> `w_gate`
    let nk = route_batch.classes.len();
    if nk == 0 || route_batch.mlpin.len() != nk * hidden {
        return Err(format!(
            "step {} invalid route batch dimensions",
            step.step_idx
        ));
    }
    let xk: Vec<f64> = route_batch.mlpin.iter().map(|&v| f64::from(v)).collect();
    let present: Vec<u8> = [0u8, 1u8, 2u8]
        .into_iter()
        .filter(|&c| route_batch.classes.contains(&c))
        .collect();
    let has_unrouted = route_batch.classes.contains(&2u8);

    let mut w_const = vec![0.0_f64; nk];
    for &c in &present {
        let cnt = route_batch.classes.iter().filter(|&&x| x == c).count() as f64;
        let w = (1.0 / present.len() as f64) / cnt;
        for (i, &cls) in route_batch.classes.iter().enumerate() {
            if cls == c {
                w_const[i] = w;
            }
        }
    }
    let ones = vec![1.0_f64; nk];
    let k_const =
        solve_weighted_ridge_vec_with(&xk, &ones, &w_const, nk, hidden, opts.key_ridge, accel)?;

    let y_route: Vec<f64> = route_batch
        .classes
        .iter()
        .map(|&c| if c == 1 { 1.0 } else { 0.0 })
        .collect();
    let mut w_route = vec![0.0_f64; nk];
    if opts.use_route_key && has_unrouted {
        for &c in &present {
            let cnt = route_batch.classes.iter().filter(|&&x| x == c).count() as f64;
            let w = (1.0 / present.len() as f64) / cnt;
            for (i, &cls) in route_batch.classes.iter().enumerate() {
                if cls == c {
                    w_route[i] = w;
                }
            }
        }
    } else {
        let cnt1 = route_batch
            .classes
            .iter()
            .filter(|&&c| c == 1)
            .count()
            .max(1) as f64;
        let cnt0 = route_batch
            .classes
            .iter()
            .filter(|&&c| c != 1)
            .count()
            .max(1) as f64;
        for (i, &cls) in route_batch.classes.iter().enumerate() {
            w_route[i] = if cls == 1 { 0.5 / cnt1 } else { 0.5 / cnt0 };
        }
    }

    let mut xm_k = vec![0.0_f64; hidden];
    let mut ym_k = 0.0_f64;
    for i in 0..nk {
        let wi = w_route[i];
        ym_k += wi * y_route[i];
        let row = &xk[i * hidden..(i + 1) * hidden];
        for j in 0..hidden {
            xm_k[j] += wi * row[j];
        }
    }
    let mut xkc = vec![0.0_f64; nk * hidden];
    let mut ykc = vec![0.0_f64; nk];
    for i in 0..nk {
        ykc[i] = y_route[i] - ym_k;
        let src = &xk[i * hidden..(i + 1) * hidden];
        let dst = &mut xkc[i * hidden..(i + 1) * hidden];
        for j in 0..hidden {
            dst[j] = src[j] - xm_k[j];
        }
    }
    let w_r =
        solve_weighted_ridge_vec_with(&xkc, &ykc, &w_route, nk, hidden, opts.key_ridge, accel)?;
    let xm_dot_wr: f64 = xm_k.iter().zip(&w_r).map(|(a, b)| a * b).sum();
    let intercept = ym_k - xm_dot_wr;
    let k_route: Vec<f64> = w_r
        .iter()
        .zip(&k_const)
        .map(|(&wr, &kc)| wr + intercept * kc)
        .collect();
    let slope = f64::from(opts.slope);
    let threshold = f64::from(opts.threshold);
    let w_gate: Vec<f32> = k_route
        .iter()
        .zip(&k_const)
        .map(|(&kr, &kc)| (slope * (kr - threshold * kc)) as f32)
        .collect();

    // Diagnostics: separation of routed (1) vs context (0) vs protection (2) including p95
    let mut s_routed = Vec::new();
    let mut s_ctx = Vec::new();
    let mut s_unrouted = Vec::new();
    for i in 0..nk {
        let row = &xk[i * hidden..(i + 1) * hidden];
        let score: f64 = row.iter().zip(&k_route).map(|(a, b)| a * b).sum();
        match route_batch.classes[i] {
            1 => s_routed.push(score),
            0 => s_ctx.push(score),
            2 => s_unrouted.push(score),
            _ => {}
        }
    }
    let mean_of = |xs: &[f64]| -> f64 {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / xs.len() as f64
        }
    };
    let diag = StepFitDiagnostics {
        step_idx: step.step_idx,
        best_lambda,
        explained_val,
        route_score_routed: mean_of(&s_routed),
        route_score_ctx: mean_of(&s_ctx),
        route_score_unrouted_mean: (!s_unrouted.is_empty()).then(|| mean_of(&s_unrouted)),
        route_score_unrouted_p95: (!s_unrouted.is_empty()).then(|| percentile(&s_unrouted, 0.95)),
    };

    let host = ReKeyStepHost {
        step,
        up: up_proj_f32,
        down: down_f32,
        bias: bias_f32,
        k_const: k_const.into_iter().map(|v| v as f32).collect(),
        k_route: k_route.into_iter().map(|v| v as f32).collect(),
        w_gate,
    };
    Ok((host, diag))
}

/// Solve multiple independent unrolled `ReKey` steps in parallel across CPU cores using
/// `FastCpuMatmul` (Apple Accelerate BLAS/LAPACK on macOS, pure Rust elsewhere).
pub fn fit_rekey_steps_parallel(
    jobs: &[(UnrolledStep, Vec<StepGapRecord>, StepRouteBatch)],
    hidden: usize,
    opts: &FitReKeyOptions,
) -> Result<Vec<(ReKeyStepHost, StepFitDiagnostics)>, String> {
    let weighted_jobs: Vec<(
        UnrolledStep,
        Vec<StepGapRecord>,
        Option<Vec<f64>>,
        StepRouteBatch,
    )> = jobs
        .iter()
        .map(|(s, g, r)| (*s, g.clone(), None, r.clone()))
        .collect();
    fit_rekey_steps_parallel_weighted(&weighted_jobs, hidden, opts)
}

/// Solve multiple independent unrolled `ReKey` steps in parallel with optional Score-Centered
/// positive advantage weights per gap record.
pub fn fit_rekey_steps_parallel_weighted(
    jobs: &[(
        UnrolledStep,
        Vec<StepGapRecord>,
        Option<Vec<f64>>,
        StepRouteBatch,
    )],
    hidden: usize,
    opts: &FitReKeyOptions,
) -> Result<Vec<(ReKeyStepHost, StepFitDiagnostics)>, String> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 6)
        .min(jobs.len());
    if n_threads <= 1 {
        return jobs
            .iter()
            .map(|(st, g, w, r)| {
                fit_rekey_step_weighted_with(*st, hidden, g, w.as_deref(), r, opts, &FastCpuMatmul)
            })
            .collect();
    }
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<
        std::sync::Mutex<Option<Result<(ReKeyStepHost, StepFitDiagnostics), String>>>,
    > = (0..jobs.len())
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    let (st, ref g, ref w, ref r) = jobs[idx];
                    let res = fit_rekey_step_weighted_with(
                        st,
                        hidden,
                        g,
                        w.as_deref(),
                        r,
                        opts,
                        &FastCpuMatmul,
                    );
                    *results[idx].lock().unwrap() = Some(res);
                }
            });
        }
    });
    let mut out = Vec::with_capacity(jobs.len());
    for slot in results {
        let res = slot
            .into_inner()
            .unwrap()
            .ok_or_else(|| "missing parallel rekey worker result".to_string())?;
        out.push(res?);
    }
    Ok(out)
}

/// Select the `k = rank + 1` lowest write-cost SwiGLU neurons (`mean_abs_act * ||w2_col||_2`).
pub fn select_dormant_neurons(
    neuron_abs_sums: &[f64],
    token_count: usize,
    w2_col_norms: &[f32],
    k: usize,
) -> Result<Vec<usize>, String> {
    if neuron_abs_sums.len() != w2_col_norms.len() || k == 0 || k > neuron_abs_sums.len() {
        return Err("invalid dormant neuron selection inputs".into());
    }
    let denom = token_count.max(1) as f64;
    let mut scored: Vec<(usize, f64)> = neuron_abs_sums
        .iter()
        .zip(w2_col_norms.iter())
        .enumerate()
        .map(|(i, (&abs_s, &cn))| (i, (abs_s / denom) * f64::from(cn)))
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    Ok(scored.into_iter().take(k).map(|(i, _)| i).collect())
}

/// Algebraically fold a fitted `ReKeyStepHost` into `rank + 1` dormant SwiGLU neurons of a
/// `DepthDecoder` layer (`use_sandwich_norm = false`), yielding zero extra inference FLOPs.
pub fn fold_step_into_depth_patch(
    layer_idx: usize,
    neuron_indices: Vec<usize>,
    step_fit: &ReKeyStepHost,
    hidden: usize,
    rank: usize,
    slope: f32,
    threshold: f32,
    gamma: f32,
) -> Result<DepthLayerPatch, String> {
    let k = rank + 1;
    if neuron_indices.len() != k {
        return Err(format!(
            "expected {} dormant neurons (rank+1), got {}",
            k,
            neuron_indices.len()
        ));
    }
    let uniq: HashSet<usize> = neuron_indices.iter().copied().collect();
    if uniq.len() != k {
        return Err("duplicate dormant neuron index".into());
    }
    let ugs = unit_gate_scale(slope, threshold);
    let scale = f64::from(gamma) / f64::from(ugs);

    // w1_rows [k, hidden]: repeat w_gate
    let mut w1_rows = Vec::with_capacity(k * hidden);
    for _ in 0..k {
        w1_rows.extend_from_slice(&step_fit.w_gate);
    }

    // w3_rows [k, hidden]: row 0 = k_const, rows 1..k = up[0..rank]
    let mut w3_rows = Vec::with_capacity(k * hidden);
    w3_rows.extend_from_slice(&step_fit.k_const);
    w3_rows.extend_from_slice(&step_fit.up);

    // w2_cols [hidden, k]: col 0 = bias * scale, cols 1..k = down[0..rank] * scale
    let mut w2_cols = vec![0.0_f32; hidden * k];
    for row in 0..hidden {
        w2_cols[row * k] = (f64::from(step_fit.bias[row]) * scale) as f32;
        for c in 0..rank {
            w2_cols[row * k + 1 + c] = (f64::from(step_fit.down[c * hidden + row]) * scale) as f32;
        }
    }

    Ok(DepthLayerPatch {
        layer_idx,
        gamma,
        neuron_indices,
        w1_rows,
        w3_rows,
        w2_cols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_lfm3::UnrolledStage;

    #[test]
    fn sign_flip_and_holm_behave_as_expected() {
        let strong_pos = vec![0.4, 0.5, 0.35, 0.6, 0.45, 0.5, 0.55, 0.4, 0.48, 0.52];
        let p_pos = paired_sign_flip_p(&strong_pos, 20_000, 42);
        assert!(
            p_pos < 0.005,
            "expected tiny p for all-positive deltas, got {p_pos}"
        );

        let zero_deltas = vec![0.0; 10];
        assert_eq!(paired_sign_flip_p(&zero_deltas, 20_000, 42), 1.0);

        let neg = vec![-0.1, -0.2, 0.05, -0.3];
        assert_eq!(paired_sign_flip_p(&neg, 20_000, 42), 1.0);

        let adj = holm_adjust(&[0.01, 0.04, 0.03]);
        assert!((adj[0] - 0.03).abs() < 1e-12);
        assert!((adj[2] - 0.06).abs() < 1e-12);
        assert!((adj[1] - 0.06).abs() < 1e-12);
    }

    #[test]
    fn dual_woodbury_matches_primal_ridge_to_machine_precision() {
        let mut rng = StdRng::seed_from_u64(7);
        let n = 12;
        let h = 24;
        let out_dim = 6;
        let x: Vec<f64> = (0..n * h).map(|_| rng.random::<f64>() - 0.5).collect();
        let y: Vec<f64> = (0..n * out_dim)
            .map(|_| rng.random::<f64>() - 0.5)
            .collect();
        let alpha = 0.25;

        let dual = solve_ridge_multi(&x, &y, n, h, out_dim, alpha).unwrap();

        // Explicit primal solve for comparison
        let inv_n = 1.0 / (n as f64);
        let mut gram = matmul_at_b(&x, &x, n, h, h);
        for v in &mut gram {
            *v *= inv_n;
        }
        for i in 0..h {
            gram[i * h + i] += alpha;
        }
        let mut cross = matmul_at_b(&x, &y, n, h, out_dim);
        for v in &mut cross {
            *v *= inv_n;
        }
        let primal = cholesky_solve_multi(&gram, &cross, h, out_dim).unwrap();
        let max_err = dual
            .iter()
            .zip(&primal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-11, "Woodbury vs primal error: {max_err}");
    }

    #[test]
    fn closed_form_rekey_recovers_low_rank_gap_and_separates_protection_stream() {
        let mut rng = StdRng::seed_from_u64(123);
        let h = 16;
        let true_rank = 3;

        // Ground-truth linear map Y = bias + P(X) * A_true * B_true^T
        let mut a_true = vec![0.0_f64; h * true_rank];
        let mut b_true = vec![0.0_f64; h * true_rank];
        for v in &mut a_true {
            *v = rng.random::<f64>() - 0.5;
        }
        for v in &mut b_true {
            *v = rng.random::<f64>() - 0.5;
        }
        let bias_true: Vec<f64> = (0..h).map(|i| (i as f64) * 0.03 - 0.2).collect();

        // Create 15 routed records centered around +e0 (trigger stream)
        let mut gap_records = Vec::new();
        let mut route_mlpin = Vec::new();
        let mut route_classes = Vec::new();
        for rec_i in 0..15 {
            let tokens = 6;
            let mut mlpin = vec![0.0_f32; tokens * h];
            let mut gap = vec![0.0_f32; tokens * h];
            for t in 0..tokens {
                let mut x = vec![0.0_f64; h];
                x[2] = 2.0; // Shared non-zero RMSNorm mean coordinate across all classes
                if t < 2 {
                    // Context tokens live along +e1
                    x[1] = 2.5 + 0.1 * (rng.random::<f64>() - 0.5);
                } else {
                    // Routed trigger stream lives along +e0
                    x[0] = 2.5 + 0.1 * (rng.random::<f64>() - 0.5);
                }
                for j in 3..h {
                    x[j] = rng.random::<f64>() - 0.5;
                }
                let mut lat = vec![0.0_f64; true_rank];
                for c in 0..true_rank {
                    for j in 3..h {
                        lat[c] += x[j] * a_true[j * true_rank + c];
                    }
                }
                for j in 0..h {
                    let mut yv = bias_true[j];
                    for c in 0..true_rank {
                        yv += lat[c] * b_true[j * true_rank + c];
                    }
                    mlpin[t * h + j] = x[j] as f32;
                    gap[t * h + j] = yv as f32;
                }
                route_mlpin.extend_from_slice(&mlpin[t * h..(t + 1) * h]);
                route_classes.push(if t < 2 { 0u8 } else { 1u8 });
            }
            gap_records.push(StepGapRecord {
                row_id: format!("rec_{rec_i:02}"),
                tail_len: 2,
                mlpin,
                gap,
            });
        }
        // Add protection stream (class 2) separated along -e0 with shared RMSNorm coordinate
        for _ in 0..40 {
            let mut x = vec![0.0_f32; h];
            x[2] = 2.0;
            x[0] = -2.5 + 0.1 * (rng.random::<f32>() - 0.5);
            for j in 3..h {
                x[j] = rng.random::<f32>() - 0.5;
            }
            route_mlpin.extend_from_slice(&x);
            route_classes.push(2u8);
        }

        let route_batch = StepRouteBatch {
            hidden: h,
            mlpin: route_mlpin,
            classes: route_classes,
        };
        let step = UnrolledStep {
            step_idx: 0,
            stage: UnrolledStage::Prelude,
            layer_idx: 0,
            pass_idx: 0,
            core_offset: -1,
        };
        let opts = FitReKeyOptions {
            rank: 4,
            threshold: 0.50,
            ..Default::default()
        };
        let (host, diag) = fit_rekey_step(step, h, &gap_records, &route_batch, &opts).unwrap();
        assert!(
            diag.explained_val > 0.90,
            "expected high explained_val on clean low-rank gap, got {}",
            diag.explained_val
        );
        let p95 = diag.route_score_unrouted_p95.unwrap();
        assert!(
            p95 < 0.35,
            "protection stream p95 should stay well below threshold 0.50, got {p95}"
        );
        assert!(diag.route_score_routed > 0.70);

        // Verify SwiGLU folding reproduces exact ReKey edit algebraically!
        let neurons = vec![0, 1, 2, 3, 4];
        let gamma = 1.25_f32;
        let dp = fold_step_into_depth_patch(
            0,
            neurons,
            &host,
            h,
            opts.rank,
            opts.slope,
            opts.threshold,
            gamma,
        )
        .unwrap();
        let x_test = &gap_records[0].mlpin[2 * h..3 * h];
        // Direct ReKey formula
        let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
        let gp = dot(x_test, &host.w_gate);
        let g_act = (gp / (1.0 + (-gp).exp())) / unit_gate_scale(opts.slope, opts.threshold);
        let c_act = dot(x_test, &host.k_const);
        let mut expected_edit = vec![0.0_f32; h];
        for j in 0..h {
            expected_edit[j] = c_act * host.bias[j];
        }
        for c in 0..opts.rank {
            let uc = dot(x_test, &host.up[c * h..(c + 1) * h]);
            for j in 0..h {
                expected_edit[j] += uc * host.down[c * h + j];
            }
        }
        for v in &mut expected_edit {
            *v *= gamma * g_act;
        }
        // Folded SwiGLU formula on the k = rank + 1 neurons: w2 @ (silu(w1 @ x) * (w3 @ x))
        let k = opts.rank + 1;
        let mut mid = vec![0.0_f32; k];
        for r in 0..k {
            let g1 = dot(x_test, &dp.w1_rows[r * h..(r + 1) * h]);
            let s1 = g1 / (1.0 + (-g1).exp());
            let u3 = dot(x_test, &dp.w3_rows[r * h..(r + 1) * h]);
            mid[r] = s1 * u3;
        }
        let mut folded_edit = vec![0.0_f32; h];
        for j in 0..h {
            let mut s = 0.0_f32;
            for r in 0..k {
                s += dp.w2_cols[j * k + r] * mid[r];
            }
            folded_edit[j] = s;
        }
        let max_err = expected_edit
            .iter()
            .zip(&folded_edit)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "folded SwiGLU diverged from ReKey: {max_err}"
        );
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn b_free_dual_woodbury_and_burn_matmul_match_explicit_primal_fit() {
        let mut rng = StdRng::seed_from_u64(321);
        // Trigger B-free Dual Woodbury (`n_tr < h`) AND Burn GPU matmul threshold (`m*k*n >= 262_144`)
        let h = 128;
        let latent_in = 10;
        let true_rank = 4;
        // Input lives in a realistic 10-D subspace inside H=128 (so n_tr=48 < h=128 spans X!)
        let mut basis_in = vec![0.0_f64; latent_in * h];
        for v in &mut basis_in {
            *v = rng.random::<f64>() - 0.5;
        }
        let mut a_true = vec![0.0_f64; latent_in * true_rank];
        let mut b_true = vec![0.0_f64; h * true_rank];
        for v in &mut a_true {
            *v = rng.random::<f64>() - 0.5;
        }
        for v in &mut b_true {
            *v = rng.random::<f64>() - 0.5;
        }
        let mut gap_records = Vec::new();
        let mut route_mlpin = Vec::new();
        let mut route_classes = Vec::new();
        for rec_i in 0..10 {
            let tokens = 6;
            let mut mlpin = vec![0.0_f32; tokens * h];
            let mut gap = vec![0.0_f32; tokens * h];
            for t in 0..tokens {
                let z_in: Vec<f64> = (0..latent_in).map(|_| rng.random::<f64>() - 0.5).collect();
                let mut x = vec![0.0_f64; h];
                for li in 0..latent_in {
                    for j in 3..h {
                        x[j] += z_in[li] * basis_in[li * h + j];
                    }
                }
                x[2] = 2.0;
                if t < 2 {
                    x[1] = 2.5;
                } else {
                    x[0] = 2.5;
                }
                let mut lat = vec![0.0_f64; true_rank];
                for c in 0..true_rank {
                    for li in 0..latent_in {
                        lat[c] += z_in[li] * a_true[li * true_rank + c];
                    }
                }
                for j in 0..h {
                    let mut yv = 0.05;
                    for c in 0..true_rank {
                        yv += lat[c] * b_true[j * true_rank + c];
                    }
                    mlpin[t * h + j] = x[j] as f32;
                    gap[t * h + j] = yv as f32;
                }
                route_mlpin.extend_from_slice(&mlpin[t * h..(t + 1) * h]);
                route_classes.push(if t < 2 { 0u8 } else { 1u8 });
            }
            gap_records.push(StepGapRecord {
                row_id: format!("dual_{rec_i:02}"),
                tail_len: 2,
                mlpin,
                gap,
            });
        }
        for _ in 0..24 {
            let mut x = vec![0.0_f32; h];
            x[2] = 2.0;
            x[0] = -2.5;
            for j in 3..h {
                x[j] = rng.random::<f32>() - 0.5;
            }
            route_mlpin.extend_from_slice(&x);
            route_classes.push(2u8);
        }
        let route_batch = StepRouteBatch {
            hidden: h,
            mlpin: route_mlpin,
            classes: route_classes,
        };
        let step = UnrolledStep {
            step_idx: 7,
            stage: UnrolledStage::Core,
            layer_idx: 7,
            pass_idx: 0,
            core_offset: 1,
        };
        let opts = FitReKeyOptions {
            rank: 4,
            lambdas: vec![0.01, 0.1, 1.0],
            ..Default::default()
        };
        let (cpu_host, cpu_diag) =
            fit_rekey_step_with(step, h, &gap_records, &route_batch, &opts, &CpuMatmul).unwrap();
        let dev = Device::flex();
        let burn_accel = BurnMatmul::new(&dev);
        let (burn_host, burn_diag) =
            fit_rekey_step_with(step, h, &gap_records, &route_batch, &opts, &burn_accel).unwrap();

        assert!(
            (cpu_diag.explained_val - burn_diag.explained_val).abs() < 1e-3,
            "BurnMatmul explained_val {} vs CpuMatmul {}",
            burn_diag.explained_val,
            cpu_diag.explained_val
        );
        assert!(
            cpu_diag.explained_val > 0.85,
            "expected high explained_val on 10-D manifold, got {}",
            cpu_diag.explained_val
        );
        let max_gate_diff = cpu_host
            .w_gate
            .iter()
            .zip(&burn_host.w_gate)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_gate_diff < 1e-2,
            "BurnMatmul w_gate diverged from CpuMatmul by {max_gate_diff}"
        );

        // Verify FastCpuMatmul (macOS Accelerate BLAS/LAPACK or pure-Rust fallback) matches CpuMatmul to near machine precision
        let (fast_host, fast_diag) =
            fit_rekey_step_with(step, h, &gap_records, &route_batch, &opts, &FastCpuMatmul)
                .unwrap();
        assert!(
            (cpu_diag.explained_val - fast_diag.explained_val).abs() < 1e-9,
            "FastCpuMatmul explained_val {} vs CpuMatmul {}",
            fast_diag.explained_val,
            cpu_diag.explained_val
        );
        let max_fast_gate_diff = cpu_host
            .w_gate
            .iter()
            .zip(&fast_host.w_gate)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_fast_gate_diff < 1e-5,
            "FastCpuMatmul w_gate diverged from CpuMatmul by {max_fast_gate_diff}"
        );
    }
}
