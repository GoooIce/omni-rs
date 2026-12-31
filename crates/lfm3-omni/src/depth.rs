//! Bidirectional speech-code depth decoder.
#[cfg(feature = "rsi-capture")]
use crate::text::{SwiGluBackup, SwiGluHostBase};
use crate::{
    config::{Config, TextConfig},
    rekey::{DepthInplacePatch, DepthLayerPatch},
    sampling::AudioSampling,
    text::{Layer, RmsNorm, norm},
};
#[cfg(any(feature = "wgpu", feature = "metal", feature = "rsi-capture"))]
use burn::tensor::FloatDType;
use burn::tensor::{Device, Int, Tensor, TensorData, activation::log_softmax};
use omni_r2t2::{
    Error, Precision, Result,
    tensor::{self, Embedding, Linear},
    weights::{WeightSource, Weights},
};
use serde::Deserialize;
use std::{
    path::Path,
    sync::{Arc, RwLock},
};

#[derive(Clone, Debug, Deserialize)]
struct TextWidth {
    hidden_size: usize,
}
/// Depth decoder settings from an Omni checkpoint.
#[derive(Clone, Debug, Deserialize)]
pub struct DepthConfig {
    depth_config: TextConfig,
    text_config: TextWidth,
    num_codebooks: usize,
    codebook_size: usize,
}
impl DepthConfig {
    pub fn load(directory: &Path) -> Result<Self> {
        let config: Self = serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
        config.validate()?;
        Ok(config)
    }
    fn validate(&self) -> Result<()> {
        Config {
            model_type: "lfm3_omni".into(),
            text_config: self.depth_config.clone(),
        }
        .validate()?;
        if self.num_codebooks == 0
            || self.codebook_size == 0
            || self.text_config.hidden_size == 0
            || self.num_codebooks > self.depth_config.max_position_embeddings
            || !self
                .depth_config
                .layer_types
                .iter()
                .all(|kind| kind == "full_attention")
        {
            return Err(Error::Config(
                "invalid or unsupported LFM3 speech depth configuration".into(),
            ));
        }
        Ok(())
    }
}
struct Codebook {
    embedding: Embedding,
    norm: RmsNorm,
}
struct DepthInner {
    config: DepthConfig,
    precision: Precision,
    input: Linear,
    mask: Tensor<1>,
    layers: Vec<Layer>,
    final_norm: RmsNorm,
    codebooks: Vec<Codebook>,
}

/// Scores codebooks for one speech frame, given its preceding language state.
pub struct DepthDecoder {
    inner: Arc<RwLock<DepthInner>>,
}
/// Captured layer trace for `DepthDecoder` BaseRSI fitting & neuron activity counting.
#[cfg(feature = "rsi-capture")]
#[derive(Clone, Debug)]
pub struct DepthTraceResult {
    /// Logits `[num_codebooks, codebook_size]` in FP32.
    pub logits_f32: Vec<f32>,
    /// Captured `ffn_norm` input `[num_codebooks, dd_hidden]` for `capture_layer` (if requested).
    pub mlpin: Vec<f32>,
    /// Captured layer output `[num_codebooks, dd_hidden]` for `capture_layer` (if requested).
    pub layer_out: Vec<f32>,
    /// Per-layer SwiGLU neuron abs-activation sums `[dd_intermediate]` (if `count_neurons`).
    pub neuron_abs_sums: Vec<Vec<f64>>,
}

impl DepthDecoder {
    pub(crate) fn clone_handle(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }

    fn read_inner(&self) -> std::sync::RwLockReadGuard<'_, DepthInner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write_inner(&self) -> std::sync::RwLockWriteGuard<'_, DepthInner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    pub fn config(&self) -> DepthConfig {
        self.read_inner().config.clone()
    }
    pub fn layer_count(&self) -> usize {
        self.read_inner().layers.len()
    }
    pub fn hidden_size(&self) -> usize {
        self.read_inner().config.depth_config.hidden_size
    }
    pub fn intermediate_size(&self) -> usize {
        self.read_inner().config.depth_config.intermediate_size
    }
    pub fn num_codebooks(&self) -> usize {
        self.read_inner().config.num_codebooks
    }
    pub fn codebook_size(&self) -> usize {
        self.read_inner().config.codebook_size
    }
    pub(crate) fn text_hidden_size(&self) -> usize {
        self.read_inner().config.text_config.hidden_size
    }
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    pub(crate) fn mask_embedding(&self) -> Tensor<1> {
        self.read_inner().mask.clone()
    }
    /// Packs all `num_codebooks` depth embedding tables into `[num_codebooks, codebook_size, h]`
    /// once so GPU MaskGIT passes can gather unmasked codebook embeddings with zero CPU sync.
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    pub(crate) fn pack_codebook_embeddings(&self) -> Tensor<3> {
        let inner = self.read_inner();
        let n = inner.config.num_codebooks;
        let v = inner.config.codebook_size;
        let h = inner.config.depth_config.hidden_size;
        let tables: Vec<Tensor<3>> = inner
            .codebooks
            .iter()
            .map(|book| Tensor::cat(book.embedding.shards().to_vec(), 0).reshape([1, v, h]))
            .collect();
        Tensor::cat(tables, 0).reshape([n, v, h])
    }
    /// Hoists the per-frame `depth_linear` projection so it runs 1x per frame instead of 3x.
    pub(crate) fn project_hidden(&self, hidden: Tensor<2>) -> Result<Tensor<3>> {
        let inner = self.read_inner();
        let n = inner.config.num_codebooks;
        let h = inner.config.depth_config.hidden_size;
        if hidden.dims() != [1, inner.config.text_config.hidden_size] {
            return Err(Error::Inference("invalid speech depth hidden shape".into()));
        }
        Ok(inner
            .input
            .forward(hidden.cast(inner.precision.dtype()))
            .reshape([1, n, h]))
    }
    /// Runs all depth layers + final norm and projects ONLY `reveal_books` (e.g. 4/12),
    /// returning `[reveal_books.len(), codebook_size]` in F32.
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    pub(crate) fn forward_selected_logits(
        &self,
        mut x: Tensor<3>,
        reveal_books: &[usize],
    ) -> Tensor<2> {
        let inner = self.read_inner();
        let h = inner.config.depth_config.hidden_size;
        let dtype = tensor::dtype(&x);
        for layer in &inner.layers {
            x = layer.forward(x, &mut layer.new_state(), 0, false);
        }
        x = inner.final_norm.forward(x, dtype);
        let mut logits = Vec::with_capacity(reveal_books.len());
        for &book_idx in reveal_books {
            let book = &inner.codebooks[book_idx];
            let value = x
                .clone()
                .slice([0..1, book_idx..book_idx + 1, 0..h])
                .reshape([1, h]);
            logits.push(book.embedding.logits(book.norm.forward(value, dtype)));
        }
        Tensor::cat(logits, 0).cast(FloatDType::F32)
    }
    /// Portable CPU/Burn pass using hoisted `h_proj` and selective `reveal_books` projection.
    pub(crate) fn pass_logits_selected(
        &self,
        h_proj: &Tensor<3>,
        codes: &[u32],
        masked: &[bool],
        reveal_books: &[usize],
    ) -> Result<Tensor<2>> {
        let inner = self.read_inner();
        let n = inner.config.num_codebooks;
        let h = inner.config.depth_config.hidden_size;
        if codes.len() != n
            || masked.len() != n
            || codes
                .iter()
                .any(|code| *code as usize >= inner.config.codebook_size)
        {
            return Err(Error::Inference("invalid speech depth input".into()));
        }
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            values.push(if masked[i] {
                inner.mask.clone().reshape([1, h])
            } else {
                inner.codebooks[i].embedding.embed(&codes[i..i + 1])?
            });
        }
        let mut x = h_proj.clone() + Tensor::cat(values, 0).reshape([1, n, h]);
        let dtype = tensor::dtype(&x);
        for layer in &inner.layers {
            x = layer.forward(x, &mut layer.new_state(), 0, false);
        }
        x = inner.final_norm.forward(x, dtype);
        let mut logits = Vec::with_capacity(reveal_books.len());
        for &book_idx in reveal_books {
            let book = &inner.codebooks[book_idx];
            let value = x
                .clone()
                .slice([0..1, book_idx..book_idx + 1, 0..h])
                .reshape([1, h]);
            logits.push(book.embedding.logits(book.norm.forward(value, dtype)));
        }
        Ok(Tensor::cat(logits, 0))
    }
    #[cfg(feature = "rsi-capture")]
    pub fn snapshot_weights(&self) -> Vec<SwiGluBackup> {
        self.read_inner()
            .layers
            .iter()
            .map(Layer::snapshot_swiglu)
            .collect()
    }
    #[cfg(feature = "rsi-capture")]
    pub fn restore_weights(&mut self, backups: &[SwiGluBackup]) -> Result<()> {
        let mut inner = self.write_inner();
        if backups.len() != inner.layers.len() {
            return Err(Error::Config(
                "depth weight backup layer count mismatch".into(),
            ));
        }
        for (layer, b) in inner.layers.iter_mut().zip(backups.iter()) {
            layer.restore_swiglu(b);
        }
        Ok(())
    }
    #[cfg(feature = "rsi-capture")]
    pub fn layer_w2_col_norms(&self, layer: usize) -> Result<Vec<f32>> {
        self.read_inner()
            .layers
            .get(layer)
            .ok_or_else(|| Error::Config("depth layer index out of range".into()))?
            .w2_col_norms()
    }
    #[cfg(feature = "rsi-capture")]
    pub fn snapshot_layer_host_base(&self, layer: usize) -> Result<SwiGluHostBase> {
        self.read_inner()
            .layers
            .get(layer)
            .ok_or_else(|| Error::Config("depth layer index out of range".into()))?
            .snapshot_swiglu_host()
    }
    #[cfg(feature = "rsi-capture")]
    pub fn apply_layer_patch_from_base(
        &mut self,
        base: &SwiGluHostBase,
        lp: &DepthLayerPatch,
    ) -> Result<()> {
        let mut inner = self.write_inner();
        let layer = inner
            .layers
            .get_mut(lp.layer_idx)
            .ok_or_else(|| Error::Config("depth layer index out of range".into()))?;
        layer.apply_swiglu_inplace_from_base(
            base,
            &lp.neuron_indices,
            &lp.w1_rows,
            &lp.w3_rows,
            &lp.w2_cols,
        )
    }
    pub fn apply_layer_patch(&mut self, lp: &DepthLayerPatch) -> Result<()> {
        let mut inner = self.write_inner();
        let layer = inner
            .layers
            .get_mut(lp.layer_idx)
            .ok_or_else(|| Error::Config("depth layer index out of range".into()))?;
        layer.apply_swiglu_inplace(&lp.neuron_indices, &lp.w1_rows, &lp.w3_rows, &lp.w2_cols)
    }
    pub fn apply_inplace_patch(&mut self, patch: &DepthInplacePatch) -> Result<()> {
        patch.validate()?;
        if patch.hidden_size != self.hidden_size()
            || patch.intermediate_size != self.intermediate_size()
            || patch.num_layers != self.layer_count()
        {
            return Err(Error::Checkpoint(
                "depth inplace patch dimensions do not match loaded DepthDecoder".into(),
            ));
        }
        for lp in &patch.layers {
            self.apply_layer_patch(lp)?;
        }
        Ok(())
    }
    /// Run `DepthDecoder` on one frame while optionally capturing one layer's `(mlpin, output)`
    /// and/or counting SwiGLU neuron activity across all layers.
    #[cfg(feature = "rsi-capture")]
    pub fn logits_with_trace(
        &self,
        hidden: Tensor<2>,
        codes: &[u32],
        masked: &[bool],
        capture_layer: Option<usize>,
        count_neurons: bool,
        patch_layer0_delta: Option<Tensor<3>>,
    ) -> Result<DepthTraceResult> {
        let inner = self.read_inner();
        let c = &inner.config.depth_config;
        let n = inner.config.num_codebooks;
        let h = c.hidden_size;
        if hidden.dims() != [1, inner.config.text_config.hidden_size]
            || codes.len() != n
            || masked.len() != n
            || codes
                .iter()
                .any(|code| *code as usize >= inner.config.codebook_size)
        {
            return Err(Error::Inference("invalid speech depth input".into()));
        }
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            values.push(if masked[i] {
                inner.mask.clone().reshape([1, h])
            } else {
                inner.codebooks[i].embedding.embed(&codes[i..i + 1])?
            });
        }
        let mut x = inner
            .input
            .forward(hidden.cast(inner.precision.dtype()))
            .reshape([1, n, h])
            + Tensor::cat(values, 0).reshape([1, n, h]);
        let dtype = tensor::dtype(&x);
        let mut mlpin = Vec::new();
        let mut layer_out = Vec::new();
        let mut neuron_abs_sums = Vec::new();
        let mut delta0 = patch_layer0_delta;
        for (li, layer) in inner.layers.iter().enumerate() {
            let want_io = capture_layer == Some(li);
            let p_delta = if li == 0 { delta0.take() } else { None };
            let (next_x, cap) = layer.forward_with_depth_trace(
                x,
                &mut layer.new_state(),
                0,
                false,
                want_io,
                count_neurons,
                p_delta,
            )?;
            x = next_x;
            if let Some(cap) = cap {
                if want_io {
                    if let Some(m_t) = cap.mlpin {
                        mlpin = m_t
                            .into_data()
                            .try_to_vec::<f32>()
                            .map_err(|e| Error::Inference(format!("read depth mlpin: {e}")))?;
                    }
                    if let Some(o_t) = cap.output {
                        layer_out = o_t
                            .into_data()
                            .try_to_vec::<f32>()
                            .map_err(|e| Error::Inference(format!("read depth out: {e}")))?;
                    }
                }
                if count_neurons {
                    if let Some(s_t) = cap.neuron_abs_sum {
                        let raw = s_t.into_data().try_to_vec::<f32>().map_err(|e| {
                            Error::Inference(format!("read depth neuron sums: {e}"))
                        })?;
                        neuron_abs_sums.push(raw.into_iter().map(f64::from).collect());
                    }
                }
            }
        }
        x = inner.final_norm.forward(x, dtype);
        let mut logits = Vec::with_capacity(n);
        for (i, book) in inner.codebooks.iter().enumerate() {
            let value = x.clone().slice([0..1, i..i + 1, 0..h]).reshape([1, h]);
            logits.push(book.embedding.logits(book.norm.forward(value, dtype)));
        }
        let logits_f32 = Tensor::cat(logits, 0)
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read depth trace logits: {e}")))?;
        Ok(DepthTraceResult {
            logits_f32,
            mlpin,
            layer_out,
            neuron_abs_sums,
        })
    }

    /// Batched `DepthDecoder` forward over `F` frames simultaneously (`hidden: [F, text_hidden]`),
    /// computing `log_softmax` on GPU for codebooks `book_start..num_codebooks` and optionally
    /// returning GPU-resident layer I/O and neuron activity reductions (zero per-frame syncs).
    #[cfg(feature = "rsi-capture")]
    pub fn forward_batch_pass(
        &self,
        hidden: &Tensor<2>,
        codes: &[Vec<u32>],
        masked: &[bool],
        book_start: usize,
        capture_layer: Option<usize>,
        count_neurons: bool,
    ) -> Result<(
        Option<Tensor<2>>,
        Option<Tensor<3>>,
        Option<Tensor<3>>,
        Vec<Tensor<1>>,
    )> {
        let inner = self.read_inner();
        let c = &inner.config.depth_config;
        let n = inner.config.num_codebooks;
        let h = c.hidden_size;
        let [f, w] = hidden.dims();
        if f == 0
            || w != inner.config.text_config.hidden_size
            || codes.len() != f
            || masked.len() != n
        {
            return Err(Error::Inference(
                "invalid batched speech depth input".into(),
            ));
        }
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            values.push(if masked[i] {
                inner.mask.clone().reshape([1, 1, h]).repeat_dim(0, f)
            } else {
                let ids: Vec<u32> = codes.iter().map(|row| row[i]).collect();
                inner.codebooks[i].embedding.embed(&ids)?.reshape([f, 1, h])
            });
        }
        let mut x = inner
            .input
            .forward(hidden.clone().cast(inner.precision.dtype()))
            .reshape([f, n, h])
            + Tensor::cat(values, 1);
        let dtype = tensor::dtype(&x);
        let mut mlpin_t = None;
        let mut out_t = None;
        let mut neu_tensors = Vec::new();

        for (li, layer) in inner.layers.iter().enumerate() {
            let want_io = capture_layer == Some(li);
            let (next_x, cap) = layer.forward_with_depth_trace(
                x,
                &mut layer.new_state(),
                0,
                false,
                want_io,
                count_neurons,
                None,
            )?;
            x = next_x;
            if let Some(cap) = cap {
                if want_io {
                    mlpin_t = cap.mlpin;
                    out_t = cap.output;
                }
                if count_neurons {
                    if let Some(nt) = cap.neuron_abs_sum {
                        neu_tensors.push(nt);
                    }
                }
            }
        }
        let logp_opt = if book_start < n {
            x = inner.final_norm.forward(x, dtype);
            let mut lps = Vec::with_capacity(n - book_start);
            for (i, book) in inner.codebooks.iter().enumerate().skip(book_start) {
                let value = x.clone().slice([0..f, i..i + 1, 0..h]).reshape([f, h]);
                let book_logits = book.embedding.logits(book.norm.forward(value, dtype));
                lps.push(log_softmax(book_logits.cast(FloatDType::F32), 1));
            }
            Some(Tensor::cat(lps, 0))
        } else {
            None
        };
        Ok((logp_opt, mlpin_t, out_t, neu_tensors))
    }

    /// Run exact 3-pass MaskGIT `DepthDecoder` over a full batch of `F` frames (`[F, 2048]`) in
    /// only 3 GPU forward passes, returning stacked GPU FP32 log-probs `[F * 24, codebook_size]`.
    #[cfg(feature = "rsi-capture")]
    pub fn eval_3pass_logp_gpu(&self, hidden: &Tensor<2>, codes: &[Vec<u32>]) -> Result<Tensor<2>> {
        let n = self.num_codebooks();
        let masks: [Vec<bool>; 3] = [
            vec![true; n],
            (0..n).map(|i| i >= n / 3).collect(),
            (0..n).map(|i| i >= (2 * n) / 3).collect(),
        ];
        let starts = [0usize, n / 3, (2 * n) / 3];
        let mut parts = Vec::with_capacity(3);
        for p in 0..3 {
            let (lp, _, _, _) =
                self.forward_batch_pass(hidden, codes, &masks[p], starts[p], None, false)?;
            parts.push(lp.expect("book_start < num_codebooks"));
        }
        Ok(Tensor::cat(parts, 0))
    }

    /// Run exact 3-pass MaskGIT `DepthDecoder` over a batch `[F, 2048]` and read back
    /// `(mlpin, layer_out)` for `layer_idx` in ONE batched GPU-to-CPU copy (skipping logit heads!).
    #[cfg(feature = "rsi-capture")]
    pub fn capture_3pass_layer_io(
        &self,
        hidden: &Tensor<2>,
        codes: &[Vec<u32>],
        layer_idx: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = self.num_codebooks();
        let masks: [Vec<bool>; 3] = [
            vec![true; n],
            (0..n).map(|i| i >= n / 3).collect(),
            (0..n).map(|i| i >= (2 * n) / 3).collect(),
        ];
        let mut xs = Vec::with_capacity(3);
        let mut os = Vec::with_capacity(3);
        for p in 0..3 {
            // book_start = n skips computing unused 2048-way codebook logits during I/O capture!
            let (_, mx, mo, _) =
                self.forward_batch_pass(hidden, codes, &masks[p], n, Some(layer_idx), false)?;
            xs.push(mx.expect("captured mlpin"));
            os.push(mo.expect("captured layer_out"));
        }
        let all_x = Tensor::cat(xs, 0)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read batched depth mlpin: {e}")))?;
        let all_o = Tensor::cat(os, 0)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read batched depth out: {e}")))?;
        Ok((all_x, all_o))
    }

    /// Accumulate per-layer SwiGLU neuron abs-activation sums across 3 MaskGIT passes on GPU
    /// (skipping logit heads) and return `(per_layer_sums, token_count)`.
    #[cfg(feature = "rsi-capture")]
    pub fn count_3pass_neurons_gpu(
        &self,
        hidden: &Tensor<2>,
        codes: &[Vec<u32>],
    ) -> Result<(Vec<Vec<f64>>, usize)> {
        let n = self.num_codebooks();
        let layer_count = self.layer_count();
        let f = codes.len();
        let masks: [Vec<bool>; 3] = [
            vec![true; n],
            (0..n).map(|i| i >= n / 3).collect(),
            (0..n).map(|i| i >= (2 * n) / 3).collect(),
        ];
        let mut accum: Vec<Option<Tensor<1>>> = vec![None; layer_count];
        for p in 0..3 {
            let (_, _, _, neu) =
                self.forward_batch_pass(hidden, codes, &masks[p], n, None, true)?;
            for (li, t) in neu.into_iter().enumerate() {
                accum[li] = Some(match accum[li].take() {
                    Some(prev) => prev + t,
                    None => t,
                });
            }
        }
        let mut out = Vec::with_capacity(layer_count);
        for opt in accum {
            let raw = opt
                .expect("neuron sum tensor")
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read batched neuron sums: {e}")))?;
            out.push(raw.into_iter().map(f64::from).collect());
        }
        Ok((out, f * n * 3))
    }

    pub fn load(directory: &Path, precision: Precision, device: &Device) -> Result<Self> {
        let config = DepthConfig::load(directory)?;
        let weights = Weights::open(directory)?;
        Self::from_weights(&weights, config, precision, device)
    }
    pub fn from_weights(
        w: &impl WeightSource,
        config: DepthConfig,
        precision: Precision,
        device: &Device,
    ) -> Result<Self> {
        config.validate()?;
        let c = &config.depth_config;
        let h = c.hidden_size;
        let prefix = "model.depth_decoder";
        let input = Linear::load(
            w,
            &format!("{prefix}.depth_linear"),
            config.text_config.hidden_size,
            config.num_codebooks * h,
            true,
            precision,
            device,
        )?;
        let mask = w.tensor(&format!("{prefix}.mask_embedding"), [h], precision, device)?;
        let layers = (0..c.num_hidden_layers)
            .map(|i| Layer::load_named(w, &format!("{prefix}.model"), c, i, precision, device))
            .collect::<Result<Vec<_>>>()?;
        let final_norm = norm(
            w,
            &format!("{prefix}.model.embedding_norm"),
            h,
            c.norm_eps,
            device,
        )?;
        let codebooks = (0..config.num_codebooks)
            .map(|i| {
                let name = format!("{prefix}.depth_embeddings.{i}");
                Ok(Codebook {
                    embedding: Embedding::load(
                        w,
                        &format!("{name}.embedding.weight"),
                        config.codebook_size,
                        h,
                        precision,
                        device,
                    )?,
                    norm: norm(w, &format!("{name}.embedding_norm"), h, c.norm_eps, device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            inner: Arc::new(RwLock::new(DepthInner {
                config,
                precision,
                input,
                mask,
                layers,
                final_norm,
                codebooks,
            })),
        })
    }
    /// Logits `[num_codebooks, codebook_size]`. Masked slots use the learned mask embedding.
    pub fn logits(&self, hidden: Tensor<2>, codes: &[u32], masked: &[bool]) -> Result<Tensor<2>> {
        let h_proj = self.project_hidden(hidden)?;
        let all_books: Vec<usize> = (0..self.num_codebooks()).collect();
        self.pass_logits_selected(&h_proj, codes, masked, &all_books)
    }

    /// Sum masked codebook cross-entropies for one teacher-forced frame.
    ///
    /// The returned count lets callers combine multiple frames before dividing,
    /// matching the official loss when frames mask different numbers of books.
    pub fn masked_loss(
        &self,
        hidden: Tensor<2>,
        codes: &[u32],
        masked: &[bool],
    ) -> Result<(Tensor<1>, usize)> {
        let count = masked.iter().filter(|value| **value).count();
        if count == 0 {
            return Err(Error::Inference(
                "speech loss has no masked codebooks".into(),
            ));
        }
        let logits = self.logits(hidden, codes, masked)?;
        let device = logits.device();
        let n = codes.len();
        let targets = Tensor::<2, Int>::from_data(
            TensorData::new(codes.iter().map(|code| i64::from(*code)).collect(), [n, 1]),
            &device,
        );
        let mask = Tensor::<1>::from_data(
            TensorData::new(
                masked
                    .iter()
                    .map(|value| if *value { 1.0_f32 } else { 0.0 })
                    .collect(),
                [n],
            ),
            &device,
        );
        let selected = log_softmax(logits, 1).gather(1, targets).reshape([n]);
        Ok((-(selected * mask).sum(), count))
    }

    /// Reveal codebooks in the supplied order, using greedy selection on each pass.
    pub fn greedy_frame(
        &self,
        hidden: Tensor<2>,
        order: &[usize],
        schedule: &[usize],
    ) -> Result<Vec<u32>> {
        self.greedy_frame_with_history(hidden, order, schedule, &[], 1.0)
    }

    /// As above, applying the generation repetition penalty to prior frames.
    pub fn greedy_frame_with_history(
        &self,
        hidden: Tensor<2>,
        order: &[usize],
        schedule: &[usize],
        history: &[Vec<u32>],
        penalty: f32,
    ) -> Result<Vec<u32>> {
        self.sample_frame_with_history(
            hidden,
            order,
            schedule,
            history,
            AudioSampling {
                temperature: Some(0.0),
                top_k: None,
                repetition_penalty: penalty,
            },
            || 0.0,
        )
    }

    /// Reveal codebooks using official temperature/top-k sampling. A draw is
    /// requested for each selected codebook only when sampling is enabled.
    pub fn sample_frame_with_history(
        &self,
        hidden: Tensor<2>,
        order: &[usize],
        schedule: &[usize],
        history: &[Vec<u32>],
        sampling: AudioSampling,
        mut draw: impl FnMut() -> f64,
    ) -> Result<Vec<u32>> {
        sampling.validate()?;
        let count = self.num_codebooks();
        let vocab = self.codebook_size();
        let mut seen = vec![false; count];
        if order.len() != count
            || order
                .iter()
                .any(|&i| i >= count || std::mem::replace(&mut seen[i], true))
            || schedule.contains(&0)
            || schedule.iter().try_fold(0usize, |a, &b| a.checked_add(b)) != Some(count)
            || history
                .iter()
                .any(|frame| frame.len() != count || frame.iter().any(|&v| v as usize >= vocab))
        {
            return Err(Error::Inference(
                "invalid speech codebook reveal order or schedule".into(),
            ));
        }
        // Hoist depth_linear once per frame and project only the `take` codebooks revealed each pass.
        let h_proj = self.project_hidden(hidden)?;
        let mut codes = vec![0; count];
        let mut masked = vec![true; count];
        let mut offset = 0;
        for &take in schedule {
            let reveal_books = &order[offset..offset + take];
            let logits = self
                .pass_logits_selected(&h_proj, &codes, &masked, reveal_books)?
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("speech code logits: {e}")))?;
            for (slot, &book) in reveal_books.iter().enumerate() {
                let row = &logits[slot * vocab..(slot + 1) * vocab];
                let book_history: Vec<u32> = history.iter().map(|frame| frame[book]).collect();
                let value = if sampling.is_sampling() { draw() } else { 0.0 };
                codes[book] = sampling.sample_with_draw(row, &book_history, value)?;
            }
            for &book in reveal_books {
                masked[book] = false;
            }
            offset += take;
        }
        Ok(codes)
    }
}
