//! External U-LFM3-Omni adapter (`u-lfm3-v1`) implementing the 12/12 Encoder-Decoder
//! Cross-Global split, 802-token bounded tail-window prefill skip, load-time merged Decoder LoRA,
//! and optional single-pass `R=1` Encoder FFN LoRA (prompt-only or always-on, load-time merged;
//! `docs/adr/0015-u-lfm3-omni-architecture.md`).
use crate::{
    config::TextConfig,
    text::{RmsNorm, concat_linear_outputs, fast_linear, norm},
};
use burn::tensor::{Device, Tensor};
use omni_r2t2::{
    Error, Precision, Result,
    tensor::{self, AttentionOptions, KvCache, Linear},
    weights::{WeightSource, Weights},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    path::{Component, Path},
};

pub const FORMAT_NAME: &str = "u-lfm3-v1";
pub const FORMAT_VERSION: u32 = 1;
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_WEIGHTS_BYTES: u64 = 512 * 1024 * 1024;

/// Inference-time controls for an installed `u-lfm3-v1` adapter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UMoltRuntimeOptions {
    /// Override Cross-Global blend weight (`None` uses manifest `cross_alpha`).
    pub cross_alpha: Option<f32>,
    /// Skip Decoder `L12..23` on prefix tokens earlier than `target_start - tail_receptive_field`.
    pub use_tail_skip: bool,
    /// Enable load-time merged Decoder LoRA overlays (`false` disables for stock ablations).
    pub use_decoder_lora: bool,
    /// Override Encoder FFN LoRA (`None` follows `config.always_encoder_lora` on all steps or
    /// `config.prompt_encoder_lora` on prefill).
    pub use_encoder_lora: Option<bool>,
}
impl Default for UMoltRuntimeOptions {
    fn default() -> Self {
        Self {
            cross_alpha: None,
            use_tail_skip: true,
            use_decoder_lora: true,
            use_encoder_lora: None,
        }
    }
}
impl UMoltRuntimeOptions {
    pub fn validate(&self) -> Result<()> {
        if let Some(a) = self.cross_alpha
            && (!a.is_finite() || !(0.0..=1.0).contains(&a))
        {
            return Err(Error::Config(
                "u-lfm3 cross_alpha must be finite and in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

/// Manifest stored in `umolt_config.json` alongside `umolt_adapter.safetensors`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct UMoltConfig {
    pub format: String,
    pub version: u32,
    pub base_model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub conv_cache_length: usize,
    pub sliding_window: usize,
    pub norm_eps: f64,
    pub split_layer: usize,
    #[serde(default)]
    pub mola_layers: Vec<usize>,
    pub cross_global_layers: Vec<usize>,
    #[serde(default)]
    pub cross_swa_layers: Vec<usize>,
    #[serde(default = "default_decoder_mode")]
    pub decoder_mode: String,
    #[serde(default = "default_one")]
    pub default_prefill_depth: usize,
    #[serde(default = "default_one")]
    pub default_text_decode_depth: usize,
    #[serde(default = "default_one")]
    pub default_audio_decode_depth: usize,
    #[serde(default = "default_one")]
    pub max_trained_depth: usize,
    #[serde(default = "default_cross_alpha")]
    pub cross_alpha: f32,
    #[serde(default)]
    pub decoder_lora_rank: usize,
    #[serde(default)]
    pub decoder_lora_alpha: f32,
    #[serde(default)]
    pub mola_causal_inclusive: bool,
    #[serde(default)]
    pub encoder_ffn_lora_rank: usize,
    #[serde(default)]
    pub encoder_ffn_lora_alpha: f32,
    #[serde(default)]
    pub prompt_encoder_lora: bool,
    #[serde(default)]
    pub always_encoder_lora: bool,
    #[serde(default = "default_weights_file")]
    pub weights_file: String,
    #[serde(default)]
    pub weights_sha256: String,
}

fn default_decoder_mode() -> String {
    "hybrid".into()
}
fn default_one() -> usize {
    1
}
fn default_cross_alpha() -> f32 {
    1.0
}
fn default_weights_file() -> String {
    "umolt_adapter.safetensors".into()
}

impl UMoltConfig {
    pub fn default_runtime(&self) -> UMoltRuntimeOptions {
        UMoltRuntimeOptions {
            cross_alpha: None,
            use_tail_skip: true,
            use_decoder_lora: true,
            use_encoder_lora: None,
        }
    }

    pub fn active_cross_layers(&self) -> Vec<usize> {
        let mut set: HashSet<usize> = self.cross_global_layers.iter().copied().collect();
        if self.decoder_mode == "strict_cross" {
            set.extend(self.cross_swa_layers.iter().copied());
        }
        let mut out: Vec<usize> = set.into_iter().collect();
        out.sort_unstable();
        out
    }

    pub fn tail_receptive_field(&self, text: &TextConfig) -> Result<usize> {
        let cross: HashSet<usize> = self.active_cross_layers().into_iter().collect();
        let mut past = 0usize;
        for l in self.split_layer..self.num_hidden_layers {
            match text.layer_types[l].as_str() {
                "conv" => past += self.conv_cache_length.saturating_sub(1),
                "sliding_attention" => {
                    if !cross.contains(&l) {
                        past += self.sliding_window.saturating_sub(1);
                    }
                }
                "full_attention" => {
                    if !cross.contains(&l) {
                        return Err(Error::Checkpoint(format!(
                            "u-lfm3: decoder full_attention layer L{l} missing from cross_global_layers"
                        )));
                    }
                }
                other => {
                    return Err(Error::Checkpoint(format!(
                        "u-lfm3: unsupported layer type {other} at L{l}"
                    )));
                }
            }
        }
        Ok(past)
    }

    pub fn validate(&self, text: &TextConfig) -> Result<()> {
        let invalid = |msg: &str| Error::Checkpoint(format!("u-lfm3 adapter: {msg}"));
        if self.format != FORMAT_NAME || self.version != FORMAT_VERSION {
            return Err(invalid("unsupported format or version"));
        }
        if self.base_model_type != "lfm3_omni" {
            return Err(invalid("unexpected base_model_type"));
        }
        if self.decoder_mode != "hybrid" && self.decoder_mode != "strict_cross" {
            return Err(invalid("decoder_mode must be 'hybrid' or 'strict_cross'"));
        }
        if self.hidden_size != text.hidden_size
            || self.intermediate_size != text.intermediate_size
            || self.num_hidden_layers != text.num_hidden_layers
            || self.num_attention_heads != text.num_attention_heads
            || self.num_key_value_heads != text.num_key_value_heads
            || self.head_dim != text.head_dim
            || self.conv_cache_length != text.conv_cache_length
            || self.sliding_window != text.sliding_window
        {
            return Err(invalid("dimensions do not match loaded LFM3 text backbone"));
        }
        if self.split_layer == 0 || self.split_layer >= self.num_hidden_layers {
            return Err(invalid("invalid split_layer"));
        }
        if !self.cross_alpha.is_finite() || !(0.0..=1.0).contains(&self.cross_alpha) {
            return Err(invalid("cross_alpha must be in [0, 1]"));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(invalid("invalid norm_eps"));
        }
        if self.decoder_lora_rank > self.hidden_size
            || self.encoder_ffn_lora_rank > self.hidden_size
            || !self.decoder_lora_alpha.is_finite()
            || !self.encoder_ffn_lora_alpha.is_finite()
        {
            return Err(invalid("invalid LoRA rank or alpha"));
        }
        for &l in &self.cross_global_layers {
            if l < self.split_layer || l >= self.num_hidden_layers {
                return Err(invalid("cross_global_layers must lie inside Decoder"));
            }
            if text.layer_types[l] != "full_attention" {
                return Err(invalid("cross_global_layers must target full_attention"));
            }
        }
        if self.decoder_mode == "strict_cross" {
            for &l in &self.cross_swa_layers {
                if l < self.split_layer || l >= self.num_hidden_layers {
                    return Err(invalid("cross_swa_layers must lie inside Decoder"));
                }
                if text.layer_types[l] != "sliding_attention" {
                    return Err(invalid("cross_swa_layers must target sliding_attention"));
                }
            }
        }
        let _ = self.tail_receptive_field(text)?;
        if !is_safe_filename(&self.weights_file) {
            return Err(invalid("invalid weights_file path"));
        }
        if !self.weights_sha256.is_empty()
            && (self.weights_sha256.len() != 64
                || !self
                    .weights_sha256
                    .bytes()
                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)))
        {
            return Err(invalid("invalid weights_sha256 digest"));
        }
        Ok(())
    }
}

fn is_safe_filename(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let path = Path::new(name);
    let mut components = path.components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn read_bounded_regular(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() || meta.len() > max_bytes {
        return Err(Error::Checkpoint(format!(
            "u-lfm3 adapter file missing, non-regular or oversized: {}",
            path.display()
        )));
    }
    Ok(fs::read(path)?)
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_finite_f32<const D: usize>(
    w: &impl WeightSource,
    name: &str,
    shape: [usize; D],
    device: &Device,
) -> Result<Tensor<D>> {
    let tensor = w.tensor(name, shape, Precision::F32, device)?;
    let values = tensor
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| Error::Checkpoint(format!("u-lfm3 tensor readback {name}: {e}")))?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Checkpoint(format!(
            "non-finite value in u-lfm3 tensor {name}"
        )));
    }
    Ok(tensor)
}

fn check_finite_linear(
    w: &impl WeightSource,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    precision: Precision,
    device: &Device,
) -> Result<Linear> {
    let name = format!("{prefix}.weight");
    let _ = load_finite_f32(w, &name, [out_dim, in_dim], device)?;
    Linear::load(w, prefix, in_dim, out_dim, false, precision, device)
}

/// FP32 LoRA delta (`scale * B @ A`) for load-time weight merging.
pub(crate) struct SimpleLoRA {
    a: Tensor<2>,
    b: Tensor<2>,
    scale: f32,
}
impl SimpleLoRA {
    fn load(
        w: &impl WeightSource,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
        device: &Device,
    ) -> Result<Self> {
        let a = load_finite_f32(w, &format!("{prefix}.lora_a"), [rank, in_dim], device)?;
        let b = load_finite_f32(w, &format!("{prefix}.lora_b"), [out_dim, rank], device)?;
        Ok(Self {
            a,
            b,
            scale: alpha / (rank as f32),
        })
    }

    pub(crate) fn merged_delta_out_in(&self) -> Tensor<2> {
        self.b.clone().matmul(self.a.clone()) * self.scale
    }
}

/// Optional per-layer LoRA overlays for Encoder FFN or Decoder linear projections.
#[derive(Default)]
pub(crate) struct LayerUMoltLoRA {
    pub(crate) q_proj: Option<SimpleLoRA>,
    pub(crate) o_proj: Option<SimpleLoRA>,
    pub(crate) conv_in: Option<SimpleLoRA>,
    pub(crate) conv_out: Option<SimpleLoRA>,
    pub(crate) w1: Option<SimpleLoRA>,
    pub(crate) w2: Option<SimpleLoRA>,
    pub(crate) w3: Option<SimpleLoRA>,
}

/// Cross-Attention KV overlay for Decoder Global (`L14/18/22`) and optional Cross-SWA layers.
pub(crate) struct CrossAttentionOverlay {
    cross_kv_norm: RmsNorm,
    cross_k_norm: RmsNorm,
    cross_kv_proj: Linear, // fused [cross_k_proj; cross_v_proj]: [hidden -> 2 * kv_width]
    kv_heads: usize,
    head_dim: usize,
    pub(crate) window: Option<usize>,
}
impl CrossAttentionOverlay {
    fn load(
        w: &impl WeightSource,
        layer_idx: usize,
        c: &TextConfig,
        window: Option<usize>,
        precision: Precision,
        device: &Device,
    ) -> Result<Self> {
        let pfx = format!("decoder.layers.{layer_idx}.cross");
        let h = c.hidden_size;
        let kv_w = c.num_key_value_heads * c.head_dim;
        let _ = load_finite_f32(w, &format!("{pfx}.cross_kv_norm.weight"), [h], device)?;
        let _ = load_finite_f32(
            w,
            &format!("{pfx}.cross_k_norm.weight"),
            [c.head_dim],
            device,
        )?;
        let cross_kv_norm = norm(w, &format!("{pfx}.cross_kv_norm"), h, c.norm_eps, device)?;
        let cross_k_norm = norm(
            w,
            &format!("{pfx}.cross_k_norm"),
            c.head_dim,
            c.norm_eps,
            device,
        )?;
        let k_proj = check_finite_linear(
            w,
            &format!("{pfx}.cross_k_proj"),
            h,
            kv_w,
            precision,
            device,
        )?;
        let v_proj = check_finite_linear(
            w,
            &format!("{pfx}.cross_v_proj"),
            h,
            kv_w,
            precision,
            device,
        )?;
        let cross_kv_proj = concat_linear_outputs(&[&k_proj, &v_proj]);
        Ok(Self {
            cross_kv_norm,
            cross_k_norm,
            cross_kv_proj,
            kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            window,
        })
    }

    /// Project Encoder cut-plane `z_enc: [B, M, H]` into pre-RoPE `(k_normed_bnhd, v_bhmd)`.
    pub(crate) fn project_kv_prenorm(&self, z_enc: Tensor<3>) -> (Tensor<4>, Tensor<4>) {
        let [b, m, _] = z_enc.dims();
        let dtype = tensor::dtype(&z_enc);
        let kv_w = self.kv_heads * self.head_dim;
        let normed = self.cross_kv_norm.forward(z_enc, dtype);
        let kv = fast_linear(&self.cross_kv_proj, normed);
        let k_raw = kv.clone().slice([0..b, 0..m, 0..kv_w]);
        let v_raw = kv.slice([0..b, 0..m, kv_w..2 * kv_w]);
        let k_normed = self
            .cross_k_norm
            .forward(k_raw.reshape([b, m, self.kv_heads, self.head_dim]), dtype);
        let v = v_raw
            .reshape([b, m, self.kv_heads, self.head_dim])
            .swap_dims(1, 2);
        (k_normed, v)
    }
}

/// Validated device-resident `u-lfm3-v1` adapter ready for `TextModel`.
pub struct LoadedUMoltAdapter {
    pub config: UMoltConfig,
    pub runtime: UMoltRuntimeOptions,
    pub tail_receptive_field: usize,
    pub(crate) cross_overlays: Vec<Option<CrossAttentionOverlay>>,
    pub(crate) encoder_ffn_loras: Vec<Option<LayerUMoltLoRA>>,
    pub(crate) decoder_loras: Vec<Option<LayerUMoltLoRA>>,
}

impl LoadedUMoltAdapter {
    pub fn load(
        directory: &Path,
        text: &TextConfig,
        precision: Precision,
        runtime_override: Option<UMoltRuntimeOptions>,
        device: &Device,
    ) -> Result<Self> {
        let cfg_bytes =
            read_bounded_regular(&directory.join("umolt_config.json"), MAX_CONFIG_BYTES)?;
        let config: UMoltConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| Error::Checkpoint(format!("parse umolt_config.json: {e}")))?;
        config.validate(text)?;
        let runtime = runtime_override.unwrap_or_else(|| config.default_runtime());
        runtime.validate()?;

        let weights_path = directory.join(&config.weights_file);
        let weight_bytes = read_bounded_regular(&weights_path, MAX_WEIGHTS_BYTES)?;
        if !config.weights_sha256.is_empty() {
            let got = sha256_hex(&weight_bytes);
            if got != config.weights_sha256 {
                return Err(Error::Checkpoint(format!(
                    "u-lfm3 weights_sha256 mismatch: expected {}, got {got}",
                    config.weights_sha256
                )));
            }
        }
        let weights = Weights::open_file(&weights_path)?;
        Self::from_weights(&weights, config, text, precision, runtime, device)
    }

    pub fn load_embedded(
        directory: &Path,
        weights: &impl WeightSource,
        text: &TextConfig,
        precision: Precision,
        runtime_override: Option<UMoltRuntimeOptions>,
        device: &Device,
    ) -> Result<Self> {
        let cfg_bytes =
            read_bounded_regular(&directory.join("umolt_config.json"), MAX_CONFIG_BYTES)?;
        let config: UMoltConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| Error::Checkpoint(format!("parse umolt_config.json: {e}")))?;
        config.validate(text)?;
        let runtime = runtime_override.unwrap_or_else(|| config.default_runtime());
        runtime.validate()?;
        Self::from_weights(weights, config, text, precision, runtime, device)
    }

    fn from_weights(
        w: &impl WeightSource,
        config: UMoltConfig,
        text: &TextConfig,
        precision: Precision,
        runtime: UMoltRuntimeOptions,
        device: &Device,
    ) -> Result<Self> {
        let tail_receptive_field = config.tail_receptive_field(text)?;
        let split = config.split_layer;
        let dec_len = config.num_hidden_layers - split;
        let cross_set: HashSet<usize> = config.active_cross_layers().into_iter().collect();

        let mut cross_overlays = Vec::with_capacity(dec_len);
        for d_idx in 0..dec_len {
            let l = split + d_idx;
            if cross_set.contains(&l) {
                let win =
                    (text.layer_types[l] == "sliding_attention").then_some(text.sliding_window);
                cross_overlays.push(Some(CrossAttentionOverlay::load(
                    w, l, text, win, precision, device,
                )?));
            } else {
                cross_overlays.push(None);
            }
        }

        let mut encoder_ffn_loras = Vec::with_capacity(split);
        if config.encoder_ffn_lora_rank > 0 {
            let r = config.encoder_ffn_lora_rank;
            let alpha = if config.encoder_ffn_lora_alpha > 0.0 {
                config.encoder_ffn_lora_alpha
            } else {
                (r * 2) as f32
            };
            let h = text.hidden_size;
            let m = text.intermediate_size;
            for l in 0..split {
                let pfx = format!("encoder.layers.{l}.feed_forward");
                encoder_ffn_loras.push(Some(LayerUMoltLoRA {
                    w1: Some(SimpleLoRA::load(
                        w,
                        &format!("{pfx}.w1"),
                        h,
                        m,
                        r,
                        alpha,
                        device,
                    )?),
                    w2: Some(SimpleLoRA::load(
                        w,
                        &format!("{pfx}.w2"),
                        m,
                        h,
                        r,
                        alpha,
                        device,
                    )?),
                    w3: Some(SimpleLoRA::load(
                        w,
                        &format!("{pfx}.w3"),
                        h,
                        m,
                        r,
                        alpha,
                        device,
                    )?),
                    ..Default::default()
                }));
            }
        } else {
            encoder_ffn_loras.resize_with(split, || None);
        }

        let mut decoder_loras = Vec::with_capacity(dec_len);
        if config.decoder_lora_rank > 0 {
            let r = config.decoder_lora_rank;
            let alpha = if config.decoder_lora_alpha > 0.0 {
                config.decoder_lora_alpha
            } else {
                (r * 2) as f32
            };
            let h = text.hidden_size;
            let m = text.intermediate_size;
            let q_w = text.num_attention_heads * text.head_dim;
            for d_idx in 0..dec_len {
                let l = split + d_idx;
                let base = format!("decoder.layers.{l}");
                let mut lmap = LayerUMoltLoRA {
                    w1: Some(SimpleLoRA::load(
                        w,
                        &format!("{base}.feed_forward.w1"),
                        h,
                        m,
                        r,
                        alpha,
                        device,
                    )?),
                    w2: Some(SimpleLoRA::load(
                        w,
                        &format!("{base}.feed_forward.w2"),
                        m,
                        h,
                        r,
                        alpha,
                        device,
                    )?),
                    w3: Some(SimpleLoRA::load(
                        w,
                        &format!("{base}.feed_forward.w3"),
                        h,
                        m,
                        r,
                        alpha,
                        device,
                    )?),
                    ..Default::default()
                };
                if text.layer_types[l] == "conv" {
                    lmap.conv_in = Some(SimpleLoRA::load(
                        w,
                        &format!("{base}.conv.in_proj"),
                        h,
                        3 * h,
                        r,
                        alpha,
                        device,
                    )?);
                    lmap.conv_out = Some(SimpleLoRA::load(
                        w,
                        &format!("{base}.conv.out_proj"),
                        h,
                        h,
                        r,
                        alpha,
                        device,
                    )?);
                } else {
                    lmap.q_proj = Some(SimpleLoRA::load(
                        w,
                        &format!("{base}.self_attn.q_proj"),
                        h,
                        q_w,
                        r,
                        alpha,
                        device,
                    )?);
                    lmap.o_proj = Some(SimpleLoRA::load(
                        w,
                        &format!("{base}.self_attn.o_proj"),
                        q_w,
                        h,
                        r,
                        alpha,
                        device,
                    )?);
                }
                decoder_loras.push(Some(lmap));
            }
        } else {
            decoder_loras.resize_with(dec_len, || None);
        }

        Ok(Self {
            config,
            runtime,
            tail_receptive_field,
            cross_overlays,
            encoder_ffn_loras,
            decoder_loras,
        })
    }

    pub(crate) fn effective_alpha(&self) -> f32 {
        self.runtime.cross_alpha.unwrap_or(self.config.cross_alpha)
    }
}

/// Paged Metal / dense fallback Cross-KV cache for `u-lfm3-v1` Decoder Cross-Global layers.
///
/// Unlike `DecodeCache` (which assumes `q_len == k_len`), `CrossPagedCache` separates writing
/// full-prompt Encoder Cross-KV (`0..P`) from querying only the bounded Decoder tail window
/// (`P-802..P`) during prefill, while using the zero-copy `omni_kernel::paged` Metal atlas
/// for O(1)-copy single-token decoding (`n <= 8`).
#[derive(Default)]
pub(crate) struct CrossPagedCache {
    dense: KvCache,
    len: usize,
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    store: Option<PagedCrossStore>,
}

impl CrossPagedCache {
    pub(crate) fn clear(&mut self) {
        self.dense.clear();
        self.len = 0;
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        {
            self.store = None;
        }
    }

    pub(crate) fn write_kv(&mut self, k: Tensor<4>, v: Tensor<4>, offset: usize, paged_ok: bool) {
        let m = k.dims()[2];
        assert!(offset <= self.len, "cannot skip uninitialized cross_kv");
        self.len = offset + m;
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if paged_ok
            && (self.store.is_some() || offset == 0)
            && omni_kernel::paged::supported(&k.device(), k.dtype())
        {
            self.store
                .get_or_insert_with(PagedCrossStore::default)
                .write(k, v, offset);
            return;
        }
        #[cfg(not(any(feature = "wgpu", feature = "metal")))]
        let _ = paged_ok;
        let _ = self.dense.append(k, v, offset);
    }

    pub(crate) fn attend_pure(
        &mut self,
        q: Tensor<4>,
        q_offset: usize,
        window: Option<usize>,
    ) -> Tensor<4> {
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if let Some(store) = &mut self.store
            && window.is_none()
        {
            return store.attend(q, q_offset, self.len);
        }
        let (k_all, v_all) = self
            .dense
            .snapshot()
            .expect("u-lfm3 dense cross_kv must be populated before attend");
        tensor::attention(
            q,
            k_all.clone(),
            v_all.clone(),
            AttentionOptions {
                causal: true,
                offset: q_offset,
                window,
                ..Default::default()
            },
        )
    }

    pub(crate) fn dense_snapshot(&self) -> Option<(&Tensor<4>, &Tensor<4>)> {
        self.dense.snapshot()
    }
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[derive(Default)]
struct PagedCrossStore {
    atlas: Option<Tensor<5>>,
    reader: Option<Tensor<3>>,
    pages: usize,
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
impl PagedCrossStore {
    const PAGE: usize = 16;

    fn write(&mut self, k: Tensor<4>, v: Tensor<4>, offset: usize) {
        let [b, kv, m, d] = k.dims();
        let len = offset + m;
        let needed = len.div_ceil(Self::PAGE);
        if needed > self.pages {
            let pages = needed.next_power_of_two();
            let mut next =
                Tensor::empty([b * pages, 2, Self::PAGE, kv, d], (&k.device(), k.dtype()));
            if let Some(previous) = self.atlas.take() {
                for i in 0..b {
                    next = next.slice_assign(
                        [
                            i * pages..i * pages + self.pages,
                            0..2,
                            0..Self::PAGE,
                            0..kv,
                            0..d,
                        ],
                        previous.clone().slice([
                            i * self.pages..(i + 1) * self.pages,
                            0..2,
                            0..Self::PAGE,
                            0..kv,
                            0..d,
                        ]),
                    );
                }
            }
            self.atlas = Some(next);
            self.pages = pages;
        }
        let atlas = self.atlas.take().unwrap();
        let pages = self.pages;
        let rows: Vec<u32> = (0..b)
            .flat_map(|i| {
                (offset..len).flat_map(move |p| {
                    [
                        p as u32,
                        (i * pages) as u32,
                        (i * pages * Self::PAGE + p) as u32,
                    ]
                })
            })
            .collect();
        // SAFETY: private atlas with explicit reader dependency and disjoint written slots.
        let atlas = unsafe {
            omni_kernel::paged::write(
                atlas,
                k.swap_dims(1, 2).reshape([b * m, kv, d]),
                v.swap_dims(1, 2).reshape([b * m, kv, d]),
                rows,
                Vec::new(),
                self.reader.take(),
            )
        };
        self.atlas = Some(atlas);
    }

    fn attend(&mut self, q: Tensor<4>, q_offset: usize, total_len: usize) -> Tensor<4> {
        let [b, heads, n, d] = q.dims();
        let atlas = self.atlas.as_ref().expect("cross atlas must be written");
        let [_, _, _, kv, _] = atlas.dims();
        let pages = self.pages;
        let output = if n <= 8 {
            let table: Vec<u32> = (0..b * pages).map(|v| v as u32).collect();
            let q_rows: Vec<u32> = (0..b)
                .flat_map(|i| {
                    (q_offset..q_offset + n).flat_map(move |p| {
                        [
                            p as u32,
                            (i * pages) as u32,
                            (i * pages * Self::PAGE + p) as u32,
                        ]
                    })
                })
                .collect();
            let queries = q.swap_dims(1, 2).reshape([b * n, heads, d]);
            // SAFETY: all causal positions `0..=q_offset+n-1` were written before attend.
            unsafe { omni_kernel::paged::attend(queries, atlas, q_rows, table) }
        } else {
            let needed = total_len.div_ceil(Self::PAGE);
            let histories = |which: usize| {
                Tensor::cat(
                    (0..b)
                        .map(|i| {
                            atlas
                                .clone()
                                .slice([
                                    i * pages..i * pages + needed,
                                    which..which + 1,
                                    0..Self::PAGE,
                                    0..kv,
                                    0..d,
                                ])
                                .reshape([1, needed * Self::PAGE, kv, d])
                                .slice([0..1, 0..total_len, 0..kv, 0..d])
                                .swap_dims(1, 2)
                        })
                        .collect(),
                    0,
                )
            };
            tensor::attention(
                q,
                histories(0),
                histories(1),
                AttentionOptions {
                    causal: true,
                    offset: q_offset,
                    window: None,
                    ..Default::default()
                },
            )
            .swap_dims(1, 2)
            .reshape([b * n, heads, d])
        };
        self.reader = Some(output.clone());
        output.reshape([b, n, heads, d]).swap_dims(1, 2)
    }
}
