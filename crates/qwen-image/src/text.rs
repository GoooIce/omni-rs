use crate::{Error, Precision, Progress, Result, check_cancel, config::TextConfig, ops::*};
use burn::tensor::{Device, FloatDType, Tensor, activation::silu};
use omni_r2t2::{loading::CancellableWeights, weights::WeightSource};
use omni_r2t2::{
    tensor::{Embedding, KvCache},
    weights::Weights,
};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};

pub const SYSTEM: &str = "Comprehend and analyze the provided prompt.";
/// Default Qwen3-VL stop tokens: `<|im_end|>` and `<|endoftext|>`.
pub const DEFAULT_EOS_TOKEN_IDS: [u32; 2] = [151645, 151643];
/// Practical local non-thinking cap so local prompt rewrites keep bounded latency.
pub const DEFAULT_LOCAL_MAX_NEW_TOKENS: usize = 768;

#[derive(Clone, Debug, PartialEq)]
pub struct GenerateOptions {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub max_new_tokens: usize,
    pub seed: u64,
    pub eos_token_ids: Vec<u32>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            max_new_tokens: DEFAULT_LOCAL_MAX_NEW_TOKENS,
            seed: 42,
            eos_token_ids: DEFAULT_EOS_TOKEN_IDS.to_vec(),
        }
    }
}

impl GenerateOptions {
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(Error::Config("采样温度须为非负有限数值".into()));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(Error::Config("top_p 须在 (0, 1] 范围内".into()));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(Error::Config("min_p 须在 [0, 1] 范围内".into()));
        }
        if !self.presence_penalty.is_finite() {
            return Err(Error::Config("presence_penalty 须为有限数值".into()));
        }
        if self.max_new_tokens == 0 || self.max_new_tokens > 16384 {
            return Err(Error::Config("max_new_tokens 须在 1–16384 范围内".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum FinishReason {
    Eos,
    Length,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct GenerationOutput {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub finish_reason: FinishReason,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub elapsed_seconds: f64,
}

/// Deterministic SplitMix64 PRNG for reproducible autoregressive sampling.
#[derive(Clone, Debug)]
pub struct SamplerRng {
    state: u64,
}

impl SamplerRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Sample one next token from raw vocabulary logits using additive `presence_penalty`
/// over unique generated tokens, followed by greedy argmax (`temperature == 0`) or
/// `top_k` → temperature softmax → `min_p` → `top_p` categorical draw.
pub fn sample_next_token(
    logits: &[f32],
    generated_history: &[u32],
    options: &GenerateOptions,
    rng: &mut SamplerRng,
) -> Result<u32> {
    options.validate()?;
    if logits.is_empty() || logits.len() > u32::MAX as usize {
        return Err(Error::Config("词汇表 logits 为空或长度非法".into()));
    }
    if logits.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
        return Err(Error::Config(
            "模型产生了非有限 logits（NaN 或 +Inf）".into(),
        ));
    }
    let mut scores = logits.to_vec();
    if options.presence_penalty != 0.0 {
        for token in generated_history.iter().copied().collect::<HashSet<_>>() {
            if let Some(score) = scores.get_mut(token as usize)
                && score.is_finite()
            {
                *score -= options.presence_penalty;
            }
        }
    }
    let mut candidates: Vec<(usize, f32)> = scores
        .into_iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
        .collect();
    if candidates.is_empty() {
        return Err(Error::Config("没有有限的候选 token logits".into()));
    }
    let order = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if options.temperature == 0.0 {
        return Ok(candidates.iter().min_by(|a, b| order(a, b)).unwrap().0 as u32);
    }
    let k = options.top_k as usize;
    if k > 0 && k < candidates.len() {
        let (_, threshold, _) = candidates.select_nth_unstable_by(k - 1, order);
        let threshold = *threshold;
        candidates.retain(|item| order(item, &threshold).is_le());
    }
    candidates.sort_unstable_by(order);
    let max_logit = candidates[0].1;
    let mut weights: Vec<f64> = candidates
        .iter()
        .map(|(_, score)| ((*score - max_logit) as f64 / options.temperature as f64).exp())
        .collect();
    if options.min_p > 0.0 {
        let floor = weights[0] * options.min_p as f64;
        let keep = weights
            .iter()
            .position(|&w| w < floor)
            .unwrap_or(weights.len())
            .max(1);
        weights.truncate(keep);
        candidates.truncate(keep);
    }
    let mut total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::Config("采样概率分布非有限".into()));
    }
    if options.top_p < 1.0 {
        let cutoff = total * options.top_p as f64;
        let mut sum = 0.0;
        for (index, &weight) in weights.iter().enumerate() {
            sum += weight;
            if sum >= cutoff {
                weights.truncate(index + 1);
                candidates.truncate(index + 1);
                total = sum;
                break;
            }
        }
    }
    let threshold = rng.next_f64() * total;
    let mut sum = 0.0;
    for ((token, _), &weight) in candidates.iter().zip(&weights) {
        sum += weight;
        if sum > threshold {
            return Ok(*token as u32);
        }
    }
    Ok(candidates.last().unwrap().0 as u32)
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ImageSpan {
    pub start: usize,
    pub end: usize,
    /// Spatial grid after the vision tower's 2×2 merger.
    pub height: usize,
    pub width: usize,
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct PromptLayout {
    pub tokens: Vec<u32>,
    pub positions: Vec<[f64; 3]>,
    pub images: Vec<ImageSpan>,
    pub drop_tokens: usize,
}
impl PromptLayout {
    /// Diffusion sees the sequence after the leading system message is dropped.
    pub fn condition_spans(&self) -> Vec<ImageSpan> {
        self.images
            .iter()
            .map(|s| ImageSpan {
                start: s.start - self.drop_tokens,
                end: s.end - self.drop_tokens,
                height: s.height,
                width: s.width,
            })
            .collect()
    }

    /// Next 1D M-RoPE position for autoregressive decode continuation (`max_pos + 1`).
    pub fn next_position(&self) -> usize {
        self.positions
            .iter()
            .flat_map(|pos| pos.iter())
            .map(|&v| v as usize + 1)
            .max()
            .unwrap_or(0)
    }
}

struct Layer {
    norm1: Norm,
    norm2: Norm,
    q_norm: Norm,
    k_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Layer {
    fn load(
        w: &impl WeightSource,
        name: &str,
        c: &TextConfig,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        let linear = |s: &str, i, o| Linear::load(w, &format!("{name}.{s}"), i, o, false, p, d);
        let norm = |s: &str, n| {
            Norm::load(
                w,
                &format!("{name}.{s}"),
                n,
                c.rms_norm_eps,
                false,
                false,
                d,
            )
        };
        let h = c.hidden_size;
        Ok(Self {
            norm1: norm("input_layernorm", h)?,
            norm2: norm("post_attention_layernorm", h)?,
            q_norm: norm("self_attn.q_norm", c.head_dim)?,
            k_norm: norm("self_attn.k_norm", c.head_dim)?,
            q: linear("self_attn.q_proj", h, c.num_attention_heads * c.head_dim)?,
            k: linear("self_attn.k_proj", h, c.num_key_value_heads * c.head_dim)?,
            v: linear("self_attn.v_proj", h, c.num_key_value_heads * c.head_dim)?,
            out: linear("self_attn.o_proj", c.num_attention_heads * c.head_dim, h)?,
            gate: linear("mlp.gate_proj", h, c.intermediate_size)?,
            up: linear("mlp.up_proj", h, c.intermediate_size)?,
            down: linear("mlp.down_proj", c.intermediate_size, h)?,
        })
    }
    fn forward_step(
        &self,
        x: Tensor<3>,
        rope: &Rotary,
        rope_start: usize,
        kv: Option<&mut KvCache>,
        c: &TextConfig,
        p: Precision,
        trace: &mut impl FnMut(&str, Tensor<3>) -> Result<()>,
    ) -> Result<Tensor<3>> {
        let [b, n, h] = x.dims();
        let y = self.norm1.forward(x.clone(), p);
        trace("norm1", y.clone())?;
        let q = self.q.forward(y.clone());
        let k = self.k.forward(y.clone());
        let v = self.v.forward(y);
        trace("q_proj", q.clone())?;
        trace("k_proj", k.clone())?;
        trace("v_proj", v.clone())?;
        let q = q.reshape([b, n, c.num_attention_heads, c.head_dim]);
        let k = k.reshape([b, n, c.num_key_value_heads, c.head_dim]);
        let v = v
            .reshape([b, n, c.num_key_value_heads, c.head_dim])
            .swap_dims(1, 2);
        let q = rope.apply(self.q_norm.forward(q, p).swap_dims(1, 2), rope_start);
        let k = rope.apply(self.k_norm.forward(k, p).swap_dims(1, 2), rope_start);
        let (k, v, offset) = match kv {
            Some(cache) => {
                let offset = cache.len();
                let (k, v) = cache.append(k, v, offset);
                (k, v, offset)
            }
            None => (k, v, 0),
        };
        let y = attention(q, k, v, true, offset)
            .swap_dims(1, 2)
            .reshape([b, n, h]);
        trace("attention", y.clone())?;
        let x = residual(x, self.out.forward(y), p);
        trace("post_attention", x.clone())?;
        let y = self.norm2.forward(x.clone(), p);
        trace("norm2", y.clone())?;
        let y = silu(self.gate.forward(y.clone())) * self.up.forward(y);
        Ok(residual(x, self.down.forward(y), p))
    }
}

pub struct TextEncoder {
    config: TextConfig,
    embeddings: Embedding,
    layers: Vec<Layer>,
    final_norm: Norm,
    lm_head: Option<Embedding>,
    root: Option<PathBuf>,
    image_token_id: u32,
    tokenizer: tokenizers::Tokenizer,
    drop_tokens: usize,
    p: Precision,
    device: Device,
}
impl TextEncoder {
    pub fn load(
        root: &Path,
        c: TextConfig,
        p: Precision,
        d: &Device,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
    ) -> Result<Self> {
        check_cancel(cancel)?;
        let weights = Weights::open(&root.join("text_encoder"))?;
        let tokenizer = tokenizers::Tokenizer::from_file(root.join("processor/tokenizer.json"))
            .map_err(|e| Error::Config(e.to_string()))?;
        let mut encoder =
            Self::from_weights(&weights, c, tokenizer, 151655, p, d, cancel, progress)?;
        encoder.root = Some(root.to_path_buf());
        Ok(encoder)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        weights: &impl WeightSource,
        c: TextConfig,
        tokenizer: tokenizers::Tokenizer,
        image_token_id: u32,
        p: Precision,
        d: &Device,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
    ) -> Result<Self> {
        check_cancel(cancel)?;
        let w = CancellableWeights::new(weights, cancel, |_: &str| {});
        let base = "model.language_model";
        let embeddings = Embedding::load_with(
            &w,
            &format!("{base}.embed_tokens.weight"),
            c.vocab_size,
            c.hidden_size,
            p,
            d,
            || check_cancel(cancel),
        )?;
        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            check_cancel(cancel)?;
            layers.push(Layer::load(&w, &format!("{base}.layers.{i}"), &c, p, d)?);
            d.sync().map_err(|e| Error::Config(e.to_string()))?;
            progress(Progress {
                stage: "load_text",
                current: i + 1,
                total: c.num_hidden_layers,
            });
        }
        let final_norm = Norm::load(
            &w,
            &format!("{base}.norm"),
            c.hidden_size,
            c.rms_norm_eps,
            false,
            false,
            d,
        )?;
        let system = format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n");
        let drop_tokens = tokenizer
            .encode(system, false)
            .map_err(|e| Error::Config(e.to_string()))?
            .len();
        Ok(Self {
            config: c,
            embeddings,
            layers,
            final_norm,
            lm_head: None,
            root: None,
            image_token_id,
            tokenizer,
            drop_tokens,
            p,
            device: d.clone(),
        })
    }

    pub fn has_lm_head(&self) -> bool {
        self.lm_head.is_some()
    }

    /// Lazily load `lm_head.weight` (`[vocab_size, hidden_size]`) from the
    /// model directory's `text_encoder` checkpoint. Idempotent once loaded.
    pub fn ensure_lm_head(&mut self, cancel: &AtomicBool) -> Result<()> {
        if self.lm_head.is_some() {
            return Ok(());
        }
        check_cancel(cancel)?;
        let root = self
            .root
            .as_ref()
            .ok_or_else(|| Error::Config("未关联模型目录，无法懒加载 lm_head".into()))?;
        let weights = Weights::open(&root.join("text_encoder"))?;
        self.load_lm_head_from_weights(&weights, cancel)
    }

    pub fn load_lm_head_from_weights(
        &mut self,
        weights: &impl WeightSource,
        cancel: &AtomicBool,
    ) -> Result<()> {
        if self.lm_head.is_some() {
            return Ok(());
        }
        check_cancel(cancel)?;
        let w = CancellableWeights::new(weights, cancel, |_: &str| {});
        let head = Embedding::load_with(
            &w,
            "lm_head.weight",
            self.config.vocab_size,
            self.config.hidden_size,
            self.p,
            &self.device,
            || check_cancel(cancel),
        )?;
        self.device
            .sync()
            .map_err(|e| Error::Config(e.to_string()))?;
        self.lm_head = Some(head);
        Ok(())
    }

    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    pub fn config(&self) -> &TextConfig {
        &self.config
    }

    pub fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        // An empty negative prompt is the official unconditional condition.
        // Positive-prompt validation belongs to Options, before model execution.
        let prompt = if prompt.is_empty() { " " } else { prompt };
        let text = format!(
            "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        );
        let ids = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| Error::Config(e.to_string()))?
            .get_ids()
            .to_vec();
        if ids.len() > 4096 {
            return Err(Error::Config(
                "描述过长：当前本地入口最多支持 4096 个文本 token".into(),
            ));
        }
        Ok(ids)
    }

    pub fn layout(&self, prompt: &str, grids: &[(usize, usize)]) -> Result<PromptLayout> {
        let prompt = if prompt.is_empty() { " " } else { prompt };
        if grids.is_empty() {
            let tokens = self.tokenize(prompt)?;
            let positions = (0..tokens.len()).map(|i| [i as f64; 3]).collect();
            return Ok(PromptLayout {
                tokens,
                positions,
                images: vec![],
                drop_tokens: self.drop_tokens,
            });
        }
        self.layout_with_system(SYSTEM, prompt, grids, 8192, self.drop_tokens)
    }

    /// Build a Qwen3-VL chat layout with an explicit system prompt and optional
    /// ordered reference image grids (`<image1>`..`<imageN>` before user text).
    pub fn layout_chat(
        &self,
        system: &str,
        user: &str,
        grids: &[(usize, usize)],
    ) -> Result<PromptLayout> {
        if user.trim().is_empty() {
            return Err(Error::Config("用户输入为空".into()));
        }
        self.layout_with_system(system, user, grids, 16384, 0)
    }

    fn layout_with_system(
        &self,
        system: &str,
        prompt: &str,
        grids: &[(usize, usize)],
        max_tokens: usize,
        drop_tokens: usize,
    ) -> Result<PromptLayout> {
        if grids.len() > crate::reference::MAX_REFERENCES
            || grids
                .iter()
                .any(|(h, w)| *h == 0 || *w == 0 || h * w > 4096)
        {
            return Err(Error::Config("参考图数量或视觉 token 数超出限制".into()));
        }
        // This raw template is checkpoint-specific; apply_chat_template differs.
        let mut prefix = String::new();
        for (i, (h, w)) in grids.iter().enumerate() {
            if i > 0 {
                prefix.push(' ');
            }
            prefix.push_str(&format!(
                "<image{}><|vision_start|>{}<|vision_end|>",
                i + 1,
                "<|image_pad|>".repeat(h * w)
            ));
        }
        let mut text = String::new();
        if !system.is_empty() {
            text.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
        }
        text.push_str(&format!(
            "<|im_start|>user\n{prefix}{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ));
        let tokens = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| Error::Config(e.to_string()))?
            .get_ids()
            .to_vec();
        if tokens.len() > max_tokens {
            return Err(Error::Config(format!(
                "图片与指令合计超过 {max_tokens} 个 token，请缩小参考图或缩短指令"
            )));
        }
        if grids.is_empty() {
            let positions = (0..tokens.len()).map(|i| [i as f64; 3]).collect();
            return Ok(PromptLayout {
                tokens,
                positions,
                images: vec![],
                drop_tokens,
            });
        }
        let mut images = Vec::new();
        let mut positions = Vec::with_capacity(tokens.len());
        let mut cursor = 0;
        let mut position = 0;
        while cursor < tokens.len() {
            if tokens[cursor] == self.image_token_id {
                let &(height, width) = grids
                    .get(images.len())
                    .ok_or_else(|| Error::Config("图片占位符不匹配".into()))?;
                let end = cursor + height * width;
                if end > tokens.len()
                    || tokens[cursor..end]
                        .iter()
                        .any(|id| *id != self.image_token_id)
                {
                    return Err(Error::Config("图片 token 数不匹配".into()));
                }
                for y in 0..height {
                    for x in 0..width {
                        positions.push([
                            position as f64,
                            (position + y) as f64,
                            (position + x) as f64,
                        ]);
                    }
                }
                images.push(ImageSpan {
                    start: cursor,
                    end,
                    height,
                    width,
                });
                position += height.max(width);
                cursor = end;
            } else {
                positions.push([position as f64; 3]);
                position += 1;
                cursor += 1;
            }
        }
        if images.len() != grids.len() {
            return Err(Error::Config("图片占位符数量不匹配".into()));
        }
        Ok(PromptLayout {
            tokens,
            positions,
            images,
            drop_tokens,
        })
    }

    /// The diffusion model consumes the last decoder output BEFORE final RMSNorm.
    pub fn encode(
        &self,
        prompt: &str,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
    ) -> Result<Tensor<3>> {
        self.encode_with_trace(prompt, cancel, progress, &mut |_, _| Ok(()))
    }

    pub fn encode_with_trace(
        &self,
        prompt: &str,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
        trace: &mut impl FnMut(&str, Tensor<3>) -> Result<()>,
    ) -> Result<Tensor<3>> {
        let layout = self.layout(prompt, &[])?;
        self.encode_multimodal(&layout, &[], cancel, progress, trace)
    }

    pub fn encode_multimodal(
        &self,
        layout: &PromptLayout,
        images: &[crate::vision::Features],
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
        trace: &mut impl FnMut(&str, Tensor<3>) -> Result<()>,
    ) -> Result<Tensor<3>> {
        let n = layout.tokens.len();
        let x = self.prefill_hidden(layout, images, None, cancel, progress, trace)?;
        Ok(x.slice([0..1, self.drop_tokens..n, 0..self.config.hidden_size]))
    }

    fn prefill_hidden(
        &self,
        layout: &PromptLayout,
        images: &[crate::vision::Features],
        mut caches: Option<&mut [KvCache]>,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
        trace: &mut impl FnMut(&str, Tensor<3>) -> Result<()>,
    ) -> Result<Tensor<3>> {
        let h = self.config.hidden_size;
        if images.len() != layout.images.len() {
            return Err(Error::Config("视觉特征与文本占位符不匹配".into()));
        }
        let mut x = self.embeddings.forward(&layout.tokens)?;
        // Burn 0.21's fusion codegen can misindex the outputs when this variable
        // length shard gather/cat is fused with the first RMS reduction. Flush
        // once here; all transformer blocks still use GPU fusion normally.
        self.device
            .sync()
            .map_err(|e| Error::Config(e.to_string()))?;
        for (span, image) in layout.images.iter().zip(images) {
            if image.embedding.dims() != [1, span.end - span.start, h] || image.deepstack.len() != 3
            {
                return Err(Error::Config("视觉特征形状不匹配".into()));
            }
            x = x.slice_assign([0..1, span.start..span.end, 0..h], image.embedding.clone());
        }
        trace("embedding", x.clone())?;
        let rope = Rotary::multimodal(
            &layout.positions,
            self.config.head_dim,
            self.config.rope_theta,
            self.p,
            &self.device,
        );
        for (i, layer) in self.layers.iter().enumerate() {
            check_cancel(cancel)?;
            let kv = caches.as_deref_mut().map(|slice| &mut slice[i]);
            x = layer.forward_step(x, &rope, 0, kv, &self.config, self.p, &mut |name, x| {
                if i == 0 { trace(name, x) } else { Ok(()) }
            })?;
            if [0, 1, 3, 11, 35].contains(&i) {
                trace(&format!("layer_{i}"), x.clone())?;
            }
            if i < 3 {
                for (span, image) in layout.images.iter().zip(images) {
                    let range = [0..1, span.start..span.end, 0..h];
                    let y = residual(
                        x.clone().slice(range.clone()),
                        image.deepstack[i].clone(),
                        self.p,
                    );
                    x = x.slice_assign(range, y);
                }
            }
            if (i + 1) % 4 == 0 || i + 1 == self.layers.len() {
                self.device
                    .sync()
                    .map_err(|e| Error::Config(e.to_string()))?;
                progress(Progress {
                    stage: "text",
                    current: i + 1,
                    total: self.layers.len(),
                });
            }
        }
        check_cancel(cancel)?;
        Ok(x)
    }

    fn last_logits(&self, hidden: Tensor<3>) -> Result<Vec<f32>> {
        let [_, n, h] = hidden.dims();
        let last = hidden.slice([0..1, n - 1..n, 0..h]).reshape([1, h]);
        let normed = self.final_norm.forward(last, self.p);
        let head = self
            .lm_head
            .as_ref()
            .ok_or_else(|| Error::Config("lm_head 尚未加载".into()))?;
        let logits = head.logits(normed);
        logits
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Config(format!("读取词表 logits 失败：{e:?}")))
    }

    /// Single-pass uncached forward returning the final RMSNorm + `lm_head`
    /// logits for the last prompt position (useful as an internal uncached
    /// full-prefill parity check for KV-cached decoding, distinct from an
    /// external PyTorch reference).
    pub fn prefill_last_logits(
        &mut self,
        layout: &PromptLayout,
        images: &[crate::vision::Features],
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        check_cancel(cancel)?;
        self.ensure_lm_head(cancel)?;
        let hidden = self.prefill_hidden(
            layout,
            images,
            None,
            cancel,
            &mut |_| {},
            &mut |_, _| Ok(()),
        )?;
        self.last_logits(hidden)
    }

    /// Bounded KV-cached autoregressive generation over a text or multimodal
    /// chat layout. Lazily loads `lm_head.weight` on first use.
    pub fn generate_multimodal(
        &mut self,
        layout: &PromptLayout,
        images: &[crate::vision::Features],
        options: &GenerateOptions,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
    ) -> Result<GenerationOutput> {
        self.generate_multimodal_with_logits(layout, images, options, cancel, progress, &mut |_| {})
    }

    fn generate_multimodal_with_logits(
        &mut self,
        layout: &PromptLayout,
        images: &[crate::vision::Features],
        options: &GenerateOptions,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
        on_step_logits: &mut impl FnMut(&[f32]),
    ) -> Result<GenerationOutput> {
        options.validate()?;
        check_cancel(cancel)?;
        self.ensure_lm_head(cancel)?;
        let total_start = Instant::now();
        let mut caches = vec![KvCache::default(); self.layers.len()];
        let prefill_start = Instant::now();
        let hidden = self.prefill_hidden(
            layout,
            images,
            Some(&mut caches),
            cancel,
            progress,
            &mut |_, _| Ok(()),
        )?;
        let mut logits = self.last_logits(hidden)?;
        let prefill_seconds = prefill_start.elapsed().as_secs_f64();

        let decode_steps = options.max_new_tokens.saturating_sub(1);
        let decode_rope = if decode_steps > 0 {
            let start_pos = layout.next_position();
            let positions: Vec<[f64; 3]> = (0..decode_steps)
                .map(|step| [(start_pos + step) as f64; 3])
                .collect();
            Some(Rotary::multimodal(
                &positions,
                self.config.head_dim,
                self.config.rope_theta,
                self.p,
                &self.device,
            ))
        } else {
            None
        };

        let decode_start = Instant::now();
        let mut rng = SamplerRng::new(options.seed);
        let mut generated = Vec::new();
        let mut finish_reason = FinishReason::Length;
        for step in 0..options.max_new_tokens {
            check_cancel(cancel)?;
            on_step_logits(&logits);
            let next_id = sample_next_token(&logits, &generated, options, &mut rng)?;
            if options.eos_token_ids.contains(&next_id) {
                finish_reason = FinishReason::Eos;
                break;
            }
            generated.push(next_id);
            progress(Progress {
                stage: "decode",
                current: generated.len(),
                total: options.max_new_tokens,
            });
            if generated.len() == options.max_new_tokens {
                break;
            }
            let mut x = self.embeddings.forward(&[next_id])?;
            self.device
                .sync()
                .map_err(|e| Error::Config(e.to_string()))?;
            let rope = decode_rope.as_ref().expect("precomputed decode rope");
            for (layer, cache) in self.layers.iter().zip(&mut caches) {
                check_cancel(cancel)?;
                x = layer.forward_step(
                    x,
                    rope,
                    step,
                    Some(cache),
                    &self.config,
                    self.p,
                    &mut |_, _| Ok(()),
                )?;
            }
            logits = self.last_logits(x)?;
        }
        let decode_seconds = decode_start.elapsed().as_secs_f64();
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| Error::Config(e.to_string()))?;
        Ok(GenerationOutput {
            text,
            generated_tokens: generated.len(),
            token_ids: generated,
            prompt_tokens: layout.tokens.len(),
            finish_reason,
            prefill_seconds,
            decode_seconds,
            elapsed_seconds: total_start.elapsed().as_secs_f64(),
        })
    }

    /// Pure-text chat completion using `Qwen-Image/text_encoder`, usable by
    /// both `t2i` prompt rewrite and TTS prompt enhancement.
    pub fn complete_text(
        &mut self,
        system: &str,
        user: &str,
        options: &GenerateOptions,
        cancel: &AtomicBool,
    ) -> Result<GenerationOutput> {
        let layout = self.layout_chat(system, user, &[])?;
        self.generate_multimodal(&layout, &[], options, cancel, &mut |_| {})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_enforces_greedy_presence_penalty_top_k_top_p_and_rejects_nonfinite() {
        let mut rng = SamplerRng::new(42);
        let greedy = GenerateOptions {
            temperature: 0.0,
            presence_penalty: 0.0,
            ..Default::default()
        };
        assert_eq!(
            sample_next_token(&[0.1, 2.5, 2.5, -1.0], &[], &greedy, &mut rng).unwrap(),
            1,
            "greedy tie-breaks by smallest token id"
        );

        // Presence penalty is additive (-penalty once per unique generated token),
        // regardless of sign or duplicate occurrences in history.
        let penalized = GenerateOptions {
            temperature: 0.0,
            presence_penalty: 1.5,
            ..Default::default()
        };
        // Token 0: 2.0 - 1.5 = 0.5; Token 1: 1.0 (unseen) -> token 1 wins.
        assert_eq!(
            sample_next_token(&[2.0, 1.0, 0.0], &[0, 0, 0], &penalized, &mut rng).unwrap(),
            1
        );
        // Negative logits also subtract additively: -0.5 - 1.5 = -2.0 < -1.0 -> token 1 wins.
        assert_eq!(
            sample_next_token(&[-0.5, -1.0], &[0], &penalized, &mut rng).unwrap(),
            1
        );

        // top_k = 1 always selects the top token even when temperature > 0.
        let top1 = GenerateOptions {
            temperature: 1.2,
            top_k: 1,
            top_p: 1.0,
            ..Default::default()
        };
        assert_eq!(
            sample_next_token(&[0.2, 5.0, 4.9], &[], &top1, &mut rng).unwrap(),
            1
        );

        // Deterministic seeded sampling reproduces the same sequence.
        let stochastic = GenerateOptions {
            temperature: 1.0,
            top_k: 3,
            top_p: 0.9,
            min_p: 0.05,
            presence_penalty: 0.0,
            ..Default::default()
        };
        let mut r1 = SamplerRng::new(1234);
        let mut r2 = SamplerRng::new(1234);
        let logits = [1.0, 1.1, 0.9, -10.0];
        let seq1: Vec<u32> = (0..16)
            .map(|_| sample_next_token(&logits, &[], &stochastic, &mut r1).unwrap())
            .collect();
        let seq2: Vec<u32> = (0..16)
            .map(|_| sample_next_token(&logits, &[], &stochastic, &mut r2).unwrap())
            .collect();
        assert_eq!(seq1, seq2);
        assert!(seq1.iter().all(|&id| id < 3));

        // Non-finite logits and invalid options fail explicitly.
        assert!(sample_next_token(&[], &[], &greedy, &mut rng).is_err());
        assert!(sample_next_token(&[1.0, f32::NAN], &[], &greedy, &mut rng).is_err());
        assert!(sample_next_token(&[f32::INFINITY, 1.0], &[], &greedy, &mut rng).is_err());
        assert!(
            GenerateOptions {
                temperature: -0.1,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            GenerateOptions {
                top_p: 0.0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            GenerateOptions {
                max_new_tokens: 0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }

    struct MemWeights {
        tensors: std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>,
    }

    impl MemWeights {
        fn new() -> Self {
            Self {
                tensors: std::collections::HashMap::new(),
            }
        }
        fn insert(&mut self, name: impl Into<String>, shape: Vec<usize>, values: Vec<f32>) {
            assert_eq!(shape.iter().product::<usize>(), values.len());
            self.tensors.insert(name.into(), (shape, values));
        }
    }

    impl WeightSource for MemWeights {
        fn contains(&self, name: &str) -> bool {
            self.tensors.contains_key(name)
        }
        fn tensor<const D: usize>(
            &self,
            name: &str,
            shape: [usize; D],
            precision: Precision,
            device: &Device,
        ) -> omni_r2t2::Result<Tensor<D>> {
            let (stored_shape, values) = self
                .tensors
                .get(name)
                .ok_or_else(|| omni_r2t2::Error::Checkpoint(format!("missing {name}")))?;
            if stored_shape.as_slice() != shape {
                return Err(omni_r2t2::Error::Checkpoint(format!(
                    "shape mismatch for {name}: expected {shape:?}, got {stored_shape:?}"
                )));
            }
            Ok(
                Tensor::<D>::from_data(
                    burn::tensor::TensorData::new(values.clone(), shape),
                    device,
                )
                .cast(precision.dtype()),
            )
        }
        fn rows(
            &self,
            name: &str,
            shape: [usize; 2],
            start: usize,
            end: usize,
            precision: Precision,
            device: &Device,
        ) -> omni_r2t2::Result<Tensor<2>> {
            let (stored_shape, values) = self
                .tensors
                .get(name)
                .ok_or_else(|| omni_r2t2::Error::Checkpoint(format!("missing {name}")))?;
            if stored_shape.as_slice() != shape || start >= end || end > shape[0] {
                return Err(omni_r2t2::Error::Checkpoint(format!("bad rows {name}")));
            }
            let slice = values[start * shape[1]..end * shape[1]].to_vec();
            Ok(Tensor::<2>::from_data(
                burn::tensor::TensorData::new(slice, [end - start, shape[1]]),
                device,
            )
            .cast(precision.dtype()))
        }
    }

    fn tiny_tokenizer() -> tokenizers::Tokenizer {
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 11, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 12, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 13, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 14, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 15, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "system": 1,
                    "user": 2,
                    "assistant": 3,
                    "hello": 4,
                    "world": 5,
                    "json": 6,
                    "ok": 7,
                    "<image1>": 8,
                    "<image2>": 9,
                    "\n": 10
                },
                "unk_token": "<unk>"
            }
        });
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap()
    }

    fn tiny_weights(c: &TextConfig, with_lm_head: bool) -> MemWeights {
        let mut w = MemWeights::new();
        let fill = |seed: u64, len: usize| -> Vec<f32> {
            let mut rng = SamplerRng::new(seed);
            (0..len)
                .map(|_| (rng.next_f64() as f32 - 0.5) * 0.4)
                .collect()
        };
        let base = "model.language_model";
        w.insert(
            format!("{base}.embed_tokens.weight"),
            vec![c.vocab_size, c.hidden_size],
            fill(1, c.vocab_size * c.hidden_size),
        );
        for i in 0..c.num_hidden_layers {
            let p = format!("{base}.layers.{i}");
            let s = (i as u64 + 1) * 100;
            w.insert(
                format!("{p}.input_layernorm.weight"),
                vec![c.hidden_size],
                vec![1.0; c.hidden_size],
            );
            w.insert(
                format!("{p}.post_attention_layernorm.weight"),
                vec![c.hidden_size],
                vec![1.0; c.hidden_size],
            );
            w.insert(
                format!("{p}.self_attn.q_norm.weight"),
                vec![c.head_dim],
                vec![1.0; c.head_dim],
            );
            w.insert(
                format!("{p}.self_attn.k_norm.weight"),
                vec![c.head_dim],
                vec![1.0; c.head_dim],
            );
            w.insert(
                format!("{p}.self_attn.q_proj.weight"),
                vec![c.num_attention_heads * c.head_dim, c.hidden_size],
                fill(s + 1, c.num_attention_heads * c.head_dim * c.hidden_size),
            );
            w.insert(
                format!("{p}.self_attn.k_proj.weight"),
                vec![c.num_key_value_heads * c.head_dim, c.hidden_size],
                fill(s + 2, c.num_key_value_heads * c.head_dim * c.hidden_size),
            );
            w.insert(
                format!("{p}.self_attn.v_proj.weight"),
                vec![c.num_key_value_heads * c.head_dim, c.hidden_size],
                fill(s + 3, c.num_key_value_heads * c.head_dim * c.hidden_size),
            );
            w.insert(
                format!("{p}.self_attn.o_proj.weight"),
                vec![c.hidden_size, c.num_attention_heads * c.head_dim],
                fill(s + 4, c.hidden_size * c.num_attention_heads * c.head_dim),
            );
            w.insert(
                format!("{p}.mlp.gate_proj.weight"),
                vec![c.intermediate_size, c.hidden_size],
                fill(s + 5, c.intermediate_size * c.hidden_size),
            );
            w.insert(
                format!("{p}.mlp.up_proj.weight"),
                vec![c.intermediate_size, c.hidden_size],
                fill(s + 6, c.intermediate_size * c.hidden_size),
            );
            w.insert(
                format!("{p}.mlp.down_proj.weight"),
                vec![c.hidden_size, c.intermediate_size],
                fill(s + 7, c.hidden_size * c.intermediate_size),
            );
        }
        w.insert(
            format!("{base}.norm.weight"),
            vec![c.hidden_size],
            vec![1.25; c.hidden_size],
        );
        if with_lm_head {
            w.insert(
                "lm_head.weight",
                vec![c.vocab_size, c.hidden_size],
                fill(999, c.vocab_size * c.hidden_size),
            );
        }
        w
    }

    fn tiny_config(vocab_size: usize) -> TextConfig {
        TextConfig {
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            vocab_size,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
        }
    }

    #[test]
    fn layout_chat_tracks_multimodal_positions_and_next_position() {
        let tok = tiny_tokenizer();
        let image_token_id = tok.token_to_id("<|image_pad|>").unwrap();
        let config = tiny_config(tok.get_vocab_size(true));
        let weights = tiny_weights(&config, false);
        let device = Device::flex();
        let cancel = AtomicBool::new(false);
        let encoder = TextEncoder::from_weights(
            &weights,
            config,
            tok,
            image_token_id,
            Precision::F32,
            &device,
            &cancel,
            &mut |_| {},
        )
        .unwrap();
        assert!(!encoder.has_lm_head());

        let text_layout = encoder.layout_chat("hello", "world", &[]).unwrap();
        assert!(text_layout.images.is_empty());
        assert_eq!(text_layout.next_position(), text_layout.tokens.len());

        let mm_layout = encoder.layout_chat("hello", "world", &[(2, 3)]).unwrap();
        assert_eq!(mm_layout.images.len(), 1);
        let span = &mm_layout.images[0];
        assert_eq!(span.end - span.start, 6);
        assert_eq!((span.height, span.width), (2, 3));
        // 6 image tokens occupy max(2, 3) = 3 M-RoPE positions instead of 6.
        assert_eq!(mm_layout.next_position(), mm_layout.tokens.len() - 3);
        let base_pos = mm_layout.positions[span.start][0];
        assert_eq!(
            mm_layout.positions[span.start],
            [base_pos, base_pos, base_pos]
        );
        assert_eq!(
            mm_layout.positions[span.start + 5],
            [base_pos, base_pos + 1.0, base_pos + 2.0]
        );
    }

    #[test]
    fn kv_cached_generation_matches_uncached_full_forward_for_text_and_multimodal() {
        let tok = tiny_tokenizer();
        let image_token_id = tok.token_to_id("<|image_pad|>").unwrap();
        let config = tiny_config(tok.get_vocab_size(true));
        let weights = tiny_weights(&config, true);
        let device = Device::flex();
        let cancel = AtomicBool::new(false);
        let mut encoder = TextEncoder::from_weights(
            &weights,
            config.clone(),
            tok,
            image_token_id,
            Precision::F32,
            &device,
            &cancel,
            &mut |_| {},
        )
        .unwrap();
        assert!(!encoder.has_lm_head());
        encoder
            .load_lm_head_from_weights(&weights, &cancel)
            .unwrap();
        assert!(encoder.has_lm_head());

        // Multimodal prompt with one 2×2 image grid + 3 DeepStack tensors.
        let layout = encoder.layout_chat("hello", "world", &[(2, 2)]).unwrap();
        let mut rng = SamplerRng::new(77);
        let mut make_feat = |len: usize| {
            let vals: Vec<f32> = (0..len)
                .map(|_| (rng.next_f64() as f32 - 0.5) * 0.3)
                .collect();
            Tensor::<3>::from_data(
                burn::tensor::TensorData::new(vals, [1, 4, config.hidden_size]),
                &device,
            )
        };
        let feature = crate::vision::Features {
            embedding: make_feat(4 * config.hidden_size),
            deepstack: vec![
                make_feat(4 * config.hidden_size),
                make_feat(4 * config.hidden_size),
                make_feat(4 * config.hidden_size),
            ],
            height: 2,
            width: 2,
        };
        let opts = GenerateOptions {
            temperature: 0.0,
            max_new_tokens: 4,
            eos_token_ids: vec![],
            ..Default::default()
        };
        let mut cached_step_logits: Vec<Vec<f32>> = Vec::new();
        let out = encoder
            .generate_multimodal_with_logits(
                &layout,
                std::slice::from_ref(&feature),
                &opts,
                &cancel,
                &mut |_| {},
                &mut |step_logits| cached_step_logits.push(step_logits.to_vec()),
            )
            .unwrap();
        assert_eq!(out.finish_reason, FinishReason::Length);
        assert_eq!(out.generated_tokens, 4);
        assert_eq!(out.token_ids.len(), 4);
        assert_eq!(cached_step_logits.len(), 4);

        // Uncached full-prefill parity check (internal KV-cache consistency
        // check, distinct from an external PyTorch reference): uncached
        // single-pass forward at each prefix length must produce identical
        // argmax token IDs and matching full logit vectors (max abs diff < 1e-4).
        let mut extended = layout.clone();
        let mut next_pos = layout.next_position();
        for (step, (&expected_id, cached_logits)) in
            out.token_ids.iter().zip(&cached_step_logits).enumerate()
        {
            let uncached_logits = encoder
                .prefill_last_logits(&extended, std::slice::from_ref(&feature), &cancel)
                .unwrap();
            assert_eq!(cached_logits.len(), uncached_logits.len());
            let max_abs_diff = cached_logits
                .iter()
                .zip(&uncached_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_diff < 1e-4,
                "step {step} KV-cached logits diverged from uncached full-prefill: max_abs_diff={max_abs_diff}"
            );
            let mut dummy_rng = SamplerRng::new(0);
            let uncached_id =
                sample_next_token(&uncached_logits, &[], &opts, &mut dummy_rng).unwrap();
            assert_eq!(expected_id, uncached_id);
            extended.tokens.push(expected_id);
            extended.positions.push([next_pos as f64; 3]);
            next_pos += 1;
        }
    }

    #[test]
    fn complete_text_honors_eos_max_new_tokens_and_cancellation() {
        let tok = tiny_tokenizer();
        let image_token_id = tok.token_to_id("<|image_pad|>").unwrap();
        let eos_id = tok.token_to_id("<|im_end|>").unwrap();
        let config = tiny_config(tok.get_vocab_size(true));
        let weights = tiny_weights(&config, true);
        let device = Device::flex();
        let cancel = AtomicBool::new(false);
        let mut encoder = TextEncoder::from_weights(
            &weights,
            config.clone(),
            tok,
            image_token_id,
            Precision::F32,
            &device,
            &cancel,
            &mut |_| {},
        )
        .unwrap();
        encoder
            .load_lm_head_from_weights(&weights, &cancel)
            .unwrap();

        // Cancellation before start must immediately return Error::Cancelled.
        let cancelled = AtomicBool::new(true);
        let opts = GenerateOptions {
            temperature: 0.0,
            max_new_tokens: 4,
            eos_token_ids: vec![eos_id],
            ..Default::default()
        };
        assert!(matches!(
            encoder.complete_text("hello", "world", &opts, &cancelled),
            Err(Error::Cancelled)
        ));

        // Probe first greedy token, then set it as EOS to verify immediate EOS termination.
        let probe = encoder
            .complete_text(
                "hello",
                "world",
                &GenerateOptions {
                    temperature: 0.0,
                    max_new_tokens: 2,
                    eos_token_ids: vec![],
                    ..Default::default()
                },
                &cancel,
            )
            .unwrap();
        assert_eq!(probe.token_ids.len(), 2);
        assert_eq!(probe.finish_reason, FinishReason::Length);

        let second_token = probe.token_ids[1];
        let eos_run = encoder
            .complete_text(
                "hello",
                "world",
                &GenerateOptions {
                    temperature: 0.0,
                    max_new_tokens: 8,
                    eos_token_ids: vec![second_token],
                    ..Default::default()
                },
                &cancel,
            )
            .unwrap();
        assert_eq!(eos_run.finish_reason, FinishReason::Eos);
        assert_eq!(eos_run.token_ids, vec![probe.token_ids[0]]);
        assert_eq!(eos_run.generated_tokens, 1);
    }
}
