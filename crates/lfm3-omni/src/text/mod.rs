//! LFM3 hybrid convolution/attention language backbone.
mod adapters;
mod cache;
#[cfg(feature = "rsi-capture")]
mod capture;
mod layer;
mod ops;

pub use cache::{TextCache, TextCacheSnapshot};
#[cfg(feature = "rsi-capture")]
pub use capture::{SwiGluBackup, SwiGluHostBase, mean_kl_logp_tensors};
pub(crate) use layer::Layer;
pub(crate) use ops::{LayerState, RmsNorm, ShortConv, norm};

use crate::{
    config::{Config, TextConfig},
    loop_adapter::LoadedLoopAdapter,
    rekey::LoadedReKeyBank,
};
use burn::tensor::{Device, Tensor};
use cache::CacheStorage;
use layer::MergedLayerLinears;
use omni_r2t2::{
    Error, Precision, Result,
    tensor::{self, Embedding},
    weights::{WeightSource, Weights},
};
use std::{
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

pub(super) static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);
pub(super) const PREFIX: &str = "model.language_model";

/// Maximum sequence length processed in a single GPU dispatch so Apple Metal
/// attention kernels stay strictly within the 32 KiB threadgroup shared-memory limit.
pub const METAL_SAFE_PREFILL_CHUNK: usize = 24;

/// The official text backbone, also used to accept projected media embeddings.
pub struct TextModel {
    id: u64,
    config: TextConfig,
    embeddings: Embedding,
    layers: Vec<Layer>,
    final_norm: RmsNorm,
    loop_adapter: Option<LoadedLoopAdapter>,
    merged_core_passes: Vec<Vec<MergedLayerLinears>>,
    merged_coda: Vec<Option<MergedLayerLinears>>,
    rekey_bank: Option<LoadedReKeyBank>,
    device: Device,
}

impl TextModel {
    pub fn load(directory: &Path, precision: Precision, device: &Device) -> Result<Self> {
        let config = Config::load(directory)?;
        let weights = Weights::open(directory)?;
        let mut model =
            Self::from_weights(&weights, config.text_config.clone(), precision, device)?;
        if directory.join("loop_config.json").is_file() {
            let embedded = LoadedLoopAdapter::load_embedded(
                directory,
                &weights,
                &config.text_config,
                None,
                device,
            )?;
            model.install_loop_adapter(embedded)?;
        }
        Ok(model)
    }

    pub fn from_weights(
        w: &impl WeightSource,
        config: TextConfig,
        precision: Precision,
        device: &Device,
    ) -> Result<Self> {
        // Validate even if the config was supplied by the caller.
        let checked = Config {
            model_type: "lfm3_omni".into(),
            text_config: config,
        };
        checked.validate()?;
        let c = checked.text_config;
        let embeddings = Embedding::load(
            w,
            &format!("{PREFIX}.embed_tokens.weight"),
            c.vocab_size,
            c.hidden_size,
            precision,
            device,
        )?;
        let layers = (0..c.num_hidden_layers)
            .map(|i| Layer::load_named(w, PREFIX, &c, i, precision, device))
            .collect::<Result<Vec<_>>>()?;
        let final_norm = norm(
            w,
            &format!("{PREFIX}.embedding_norm"),
            c.hidden_size,
            c.norm_eps,
            device,
        )?;
        Ok(Self {
            id: NEXT_MODEL.fetch_add(1, Ordering::Relaxed),
            config: c,
            embeddings,
            layers,
            final_norm,
            loop_adapter: None,
            merged_core_passes: Vec::new(),
            merged_coda: Vec::new(),
            rekey_bank: None,
            device: device.clone(),
        })
    }

    pub fn new_cache(&self) -> TextCache {
        let storage = if let Some(adapter) = &self.loop_adapter {
            let cs = adapter.config.core_start;
            let ce = adapter.config.core_end;
            let depth = adapter.runtime.depth;
            let prelude = self.layers[..cs].iter().map(Layer::new_state).collect();
            let core_passes = (0..depth)
                .map(|_| self.layers[cs..ce].iter().map(Layer::new_state).collect())
                .collect();
            let coda = self.layers[ce..].iter().map(Layer::new_state).collect();
            CacheStorage::Looped {
                prelude,
                core_passes,
                coda,
            }
        } else {
            CacheStorage::Linear(self.layers.iter().map(Layer::new_state).collect())
        };
        TextCache {
            model_id: self.id,
            length: 0,
            storage,
        }
    }

    pub fn text_config(&self) -> &TextConfig {
        &self.config
    }

    pub fn embed_tokens(&self, ids: &[u32]) -> Result<Tensor<3>> {
        self.embeddings.forward(ids)
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    pub fn forward(&self, ids: &[u32], cache: &mut TextCache) -> Result<Tensor<3>> {
        self.forward_embeddings(self.embed_tokens(ids)?, cache)
    }

    fn should_chunk_prefill(&self, x: &Tensor<3>, n: usize) -> bool {
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        {
            n > METAL_SAFE_PREFILL_CHUNK && omni_kernel::device(&x.device()).is_some()
        }
        #[cfg(not(any(feature = "wgpu", feature = "metal")))]
        {
            let _ = (x, n);
            false
        }
    }

    fn forward_embeddings_chunk(
        &self,
        mut x: Tensor<3>,
        cache: &mut TextCache,
    ) -> Result<Tensor<3>> {
        let [_, n, _] = x.dims();
        if let Some(adapter) = &self.loop_adapter {
            return self.forward_looped(adapter, x, cache);
        }

        let CacheStorage::Linear(layers) = &mut cache.storage else {
            return Err(Error::Inference(
                "text cache layout does not match linear text model".into(),
            ));
        };
        let rk = self.rekey_bank.as_ref();
        for (idx, (layer, state)) in self.layers.iter().zip(layers.iter_mut()).enumerate() {
            let step_rk = rk.map(|b| (b, idx));
            x = layer.forward_with_adapters(
                x,
                state,
                cache.length,
                true,
                None,
                None,
                None,
                step_rk,
            );
        }
        cache.length += n;
        let dtype = tensor::dtype(&x);
        Ok(self.final_norm.forward(x, dtype))
    }

    pub fn forward_embeddings(&self, x: Tensor<3>, cache: &mut TextCache) -> Result<Tensor<3>> {
        let [batch, n, width] = x.dims();
        if cache.model_id != self.id {
            return Err(Error::Inference(
                "text cache belongs to a different model".into(),
            ));
        }
        if batch != 1 || n == 0 || width != self.config.hidden_size {
            return Err(Error::Inference("invalid text embedding shape".into()));
        }
        if n > self
            .config
            .max_position_embeddings
            .saturating_sub(cache.length)
        {
            return Err(Error::Inference("LFM3 context limit exceeded".into()));
        }
        if self.should_chunk_prefill(&x, n) {
            let mut chunks = Vec::with_capacity(n.div_ceil(METAL_SAFE_PREFILL_CHUNK));
            let mut pos = 0;
            while pos < n {
                let end = (pos + METAL_SAFE_PREFILL_CHUNK).min(n);
                let slice = x.clone().slice([0..1, pos..end, 0..width]);
                chunks.push(self.forward_embeddings_chunk(slice, cache)?);
                pos = end;
            }
            return Ok(Tensor::cat(chunks, 1));
        }
        self.forward_embeddings_chunk(x, cache)
    }

    /// Prefill arbitrary-length embeddings into `cache`, transparently slicing
    /// sequences longer than `METAL_SAFE_PREFILL_CHUNK` on GPU backends.
    pub fn prefill_embeddings(&self, x: Tensor<3>, cache: &mut TextCache) -> Result<Tensor<3>> {
        self.forward_embeddings(x, cache)
    }

    pub fn logits(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, n, width] = hidden.dims();
        let h2 = hidden.reshape([batch * n, width]);
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if batch * n <= 4 && h2.dtype() == burn::tensor::DType::F16 {
            let shards = self.embeddings.shards();
            let mut parts = Vec::with_capacity(shards.len());
            let mut all_gemv = true;
            for shard in shards {
                let wt = shard.clone().transpose();
                if let Some(p) = crate::metal_ops::try_linear_f16_gemv(&h2, &wt) {
                    parts.push(p);
                } else {
                    all_gemv = false;
                    break;
                }
            }
            if all_gemv {
                return Tensor::cat(parts, 1).reshape([batch, n, self.config.vocab_size]);
            }
        }
        self.embeddings
            .logits(h2)
            .reshape([batch, n, self.config.vocab_size])
    }
}

#[cfg(test)]
mod tests {
    use super::{layer::Operator, *};
    use burn::tensor::FloatDType;
    use std::path::PathBuf;

    fn synthetic_text_fixture() -> (Config, Weights) {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text");
        let config = Config::load(&dir).expect("load synthetic text config");
        let weights = Weights::open_file(&dir.join("synthetic.bin")).expect("open synthetic.bin");
        (config, weights)
    }

    fn verify_rope_4096_equivalence(device: &Device, precision: FloatDType, logit_tol: f32) {
        let (mut config, weights) = synthetic_text_fixture();
        config.text_config.max_position_embeddings = 4096;
        let model_precision = match precision {
            FloatDType::F16 => Precision::F16,
            _ => Precision::F32,
        };
        let model_4096 = TextModel::from_weights(
            &weights,
            config.text_config.clone(),
            model_precision,
            device,
        )
        .unwrap();

        // Verify Attention precomputed tables reach 4096 and match on-the-fly rope_tables bit-for-bit.
        let mut attn_checked = 0usize;
        for layer in &model_4096.layers {
            if let Operator::Attention(attn) = &layer.operator {
                attn_checked += 1;
                assert_eq!(attn.rope_cos.dims(), [4096, attn.head_dim]);
                assert_eq!(attn.rope_sin.dims(), [4096, attn.head_dim]);
                for (pos, n) in [
                    (0, 16),
                    (2040, 16),
                    (2048, 24),
                    (3072, 24),
                    (4088, 8),
                    (4096, 8),
                ] {
                    let (cos_a, sin_a) = attn.rope_slice(pos, n, device);
                    let (cos_ref4, sin_ref4) =
                        tensor::rope_tables(&attn.frequencies, pos, n, FloatDType::F32, device);
                    let cos_a_v = cos_a.into_data().try_to_vec::<f32>().unwrap();
                    let cos_r_v = cos_ref4
                        .reshape([n, attn.head_dim])
                        .into_data()
                        .try_to_vec::<f32>()
                        .unwrap();
                    let sin_a_v = sin_a.into_data().try_to_vec::<f32>().unwrap();
                    let sin_r_v = sin_ref4
                        .reshape([n, attn.head_dim])
                        .into_data()
                        .try_to_vec::<f32>()
                        .unwrap();
                    assert_eq!(cos_a_v, cos_r_v, "cos mismatch at pos={pos}, n={n}");
                    assert_eq!(sin_a_v, sin_r_v, "sin mismatch at pos={pos}, n={n}");
                }
            }
        }
        assert!(
            attn_checked >= 2,
            "expected full + sliding attention layers"
        );

        // Build a control model whose precomputed RoPE tables are truncated to the old 2048 cap,
        // forcing dynamic rope_tables fallback for pos >= 2048, and verify end-to-end logit parity.
        let mut model_2048_cap =
            TextModel::from_weights(&weights, config.text_config, model_precision, device).unwrap();
        for layer in &mut model_2048_cap.layers {
            if let Operator::Attention(attn) = &mut layer.operator {
                attn.rope_cos = attn.rope_cos.clone().slice([0..2048, 0..attn.head_dim]);
                attn.rope_sin = attn.rope_sin.clone().slice([0..2048, 0..attn.head_dim]);
            }
        }

        // Advance both caches past position 2048 in 24-token chunks (respecting Metal's 24-tok cap).
        let vocab = model_4096.vocab_size() as u32;
        let total = 2072usize;
        let tokens: Vec<u32> = (0..total).map(|i| ((i * 7 + 3) as u32) % vocab).collect();
        let mut cache_4096 = model_4096.new_cache();
        let mut cache_2048 = model_2048_cap.new_cache();

        let mut pos = 0;
        let mut last_4096 = Vec::new();
        let mut last_2048 = Vec::new();
        while pos < total {
            let end = (pos + 24).min(total);
            let h4 = model_4096
                .forward(&tokens[pos..end], &mut cache_4096)
                .unwrap();
            let h2 = model_2048_cap
                .forward(&tokens[pos..end], &mut cache_2048)
                .unwrap();
            if end >= 2048 {
                let l4 = model_4096
                    .logits(h4)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let l2 = model_2048_cap
                    .logits(h2)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let max_err = l4
                    .iter()
                    .zip(&l2)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    l4.iter().all(|x| x.is_finite()) && max_err <= logit_tol,
                    "RoPE >=2048 logit drift at {pos}..{end}: max_err={max_err}"
                );
                last_4096 = l4;
                last_2048 = l2;
            }
            pos = end;
        }
        assert_eq!(cache_4096.len(), total);
        assert!(!last_4096.is_empty() && last_4096.len() == last_2048.len());
    }

    #[test]
    fn rope_4096_table_matches_dynamic_fallback_cpu() {
        verify_rope_4096_equivalence(&Device::flex(), FloatDType::F32, 0.0);
    }

    #[test]
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn rope_4096_table_matches_dynamic_fallback_metal() {
        let device = omni_r2t2::metal_device();
        verify_rope_4096_equivalence(&device, FloatDType::F32, 1e-5);
        verify_rope_4096_equivalence(&device, FloatDType::F16, 1e-3);
    }
}
