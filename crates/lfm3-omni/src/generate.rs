//! Incremental greedy text generation over a request-owned conversation cache.
use crate::{TextCache, TextModel};
use burn::tensor::Tensor;
use omni_r2t2::{Error, Result};
use std::sync::atomic::{AtomicBool, Ordering};

pub struct GenerationOptions {
    pub max_tokens: usize,
    pub stop_tokens: Vec<u32>,
    pub suppress_tokens: Vec<u32>,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EndReason {
    Stop(u32),
    Limit,
    Cancelled,
}
pub struct GenerationResult {
    pub tokens: Vec<u32>,
    pub reason: EndReason,
}

/// Delivers every token to `on_token` as it is committed. Returning false or
/// setting `cancelled` stops with already-delivered tokens and cache preserved.
pub fn generate_greedy(
    model: &TextModel,
    prompt: Tensor<3>,
    cache: &mut TextCache,
    options: &GenerationOptions,
    cancelled: &AtomicBool,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<GenerationResult> {
    if options.max_tokens == 0
        || options
            .stop_tokens
            .iter()
            .chain(&options.suppress_tokens)
            .any(|id| *id as usize >= model.vocab_size())
    {
        return Err(Error::Inference(
            "invalid generation limit or token ID".into(),
        ));
    }
    let mut tokens = Vec::new();
    if cancelled.load(Ordering::Relaxed) {
        return Ok(GenerationResult {
            tokens,
            reason: EndReason::Cancelled,
        });
    }
    let mut hidden = model.forward_embeddings_tail(prompt, cache, true)?;
    for _ in 0..options.max_tokens {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(GenerationResult {
                tokens,
                reason: EndReason::Cancelled,
            });
        }
        let [_, n, width] = hidden.dims();
        let last_logits = model
            .logits(hidden.slice([0..1, n - 1..n, 0..width]))
            .reshape([1, model.vocab_size()]);
        let top_id = last_logits
            .clone()
            .argmax(1)
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .map_err(|e| Error::Inference(format!("read argmax: {e}")))?[0]
            as u32;
        let best = if !options.suppress_tokens.contains(&top_id) {
            top_id
        } else {
            let logits = last_logits
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read logits: {e}")))?;
            logits
                .iter()
                .enumerate()
                .filter(|(id, value)| {
                    value.is_finite() && !options.suppress_tokens.contains(&(*id as u32))
                })
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .ok_or_else(|| Error::Inference("no finite unsuppressed text logits".into()))?
                .0 as u32
        };
        hidden = model.forward(&[best], cache)?;
        tokens.push(best);
        if !on_token(best) || cancelled.load(Ordering::Relaxed) {
            return Ok(GenerationResult {
                tokens,
                reason: EndReason::Cancelled,
            });
        }
        if options.stop_tokens.contains(&best) {
            return Ok(GenerationResult {
                tokens,
                reason: EndReason::Stop(best),
            });
        }
    }
    Ok(GenerationResult {
        tokens,
        reason: EndReason::Limit,
    })
}

/// Requested output modality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    Auto,
    Text,
    Audio,
    Interleaved,
}
#[derive(Clone, Debug)]
pub struct OmniOptions {
    pub mode: OutputMode,
    pub max_slots: usize,
    pub seed: u64,
    /// Optional fixed permutation; otherwise a seeded permutation is drawn per frame.
    pub reveal_order: Option<Vec<usize>>,
    /// `None` uses the checkpoint setting; zero selects greedy speech codes.
    pub audio_temperature: Option<f32>,
    /// `None` uses the checkpoint setting; zero disables top-k filtering.
    pub audio_top_k: Option<usize>,
    pub audio_repetition_penalty: f32,
    pub audio_repetition_window: usize,
    /// Enable the checkpoint's `<think>` reasoning prefix when rendering prompts.
    pub enable_thinking: bool,
    /// When true, decode generated speech frames in one batched `codec.decode` pass at the end
    /// instead of running `codec.decode_stream` on every single audio frame (faster offline TTS).
    pub batch_codec_decode: bool,
}
impl Default for OmniOptions {
    fn default() -> Self {
        Self {
            mode: OutputMode::Auto,
            max_slots: 256,
            seed: 0,
            reveal_order: None,
            audio_temperature: None,
            audio_top_k: None,
            audio_repetition_penalty: 1.2,
            audio_repetition_window: 64,
            enable_thinking: false,
            batch_codec_decode: false,
        }
    }
}
impl OmniOptions {
    /// Resolve optional request settings against the checkpoint's speech defaults.
    pub fn effective_audio_sampling(
        &self,
        checkpoint: crate::sampling::AudioSampling,
    ) -> Result<crate::sampling::AudioSampling> {
        let settings = crate::sampling::AudioSampling {
            temperature: self.audio_temperature.or(checkpoint.temperature),
            top_k: self.audio_top_k.or(checkpoint.top_k),
            repetition_penalty: self.audio_repetition_penalty,
        };
        settings.validate()?;
        Ok(settings)
    }
}
/// Events arrive in generation order. PCM is mono at the reported sample rate.
pub enum OmniEvent {
    TextToken(u32),
    SpeechCodes(Vec<u32>),
    Pcm { samples: Vec<f32>, sample_rate: u32 },
}
pub struct OmniGenerationResult {
    pub tokens: Vec<u32>,
    pub audio_frames: Vec<Vec<u32>>,
    pub samples: Vec<f32>,
    pub reason: EndReason,
}

/// One token candidate and its temperature-scaled log-probability (`ln p(token)`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
}

/// Text rollout sampling & Score-Centering support-capture configuration.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RolloutSampling {
    pub max_tokens: usize,
    /// `0.0` runs deterministic argmax; `> 0.0` runs seeded categorical sampling.
    pub temperature: f32,
    /// Nucleus threshold in `(0.0, 1.0]`; `1.0` keeps the full support.
    pub top_p: f32,
    /// `0` keeps the full vocabulary; `> 0` restricts sampling to top-`k` tokens.
    pub top_k: usize,
    /// Top-`K` (`0..=128`) pre-truncation log-probability support recorded per token for Score-Centering.
    pub support_top_k: u8,
    pub seed: u64,
}

impl Default for RolloutSampling {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            support_top_k: 0,
            seed: 0,
        }
    }
}

impl RolloutSampling {
    pub fn validate(&self) -> Result<()> {
        if self.max_tokens == 0
            || !self.temperature.is_finite()
            || self.temperature < 0.0
            || !self.top_p.is_finite()
            || !(0.0 < self.top_p && self.top_p <= 1.0)
            || self.support_top_k > 128
        {
            return Err(Error::Config(
                "invalid rollout sampling configuration".into(),
            ));
        }
        Ok(())
    }
}

/// Exact token-level rollout record eliminating client retokenization drift.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SampledRollout {
    pub prompt_token_ids: Vec<u32>,
    pub output_token_ids: Vec<u32>,
    pub sampled_log_probs: Vec<f32>,
    pub top_k_support: Vec<Vec<TokenLogprob>>,
    pub vision_tokens: usize,
    pub audio_input_tokens: usize,
    pub reason: EndReason,
}

/// Draw one token from raw `[vocab]` logits while computing exact temperature-scaled `log_softmax`
/// and top-`support_top_k` support candidates (`draw in [0, 1)`).
pub fn sample_step_from_logits(
    logits: &[f32],
    suppress: &[u32],
    sampling: &RolloutSampling,
    draw: f64,
) -> Result<(u32, f32, Vec<TokenLogprob>)> {
    sampling.validate()?;
    if logits.is_empty() || !draw.is_finite() || !(0.0..1.0).contains(&draw) {
        return Err(Error::Inference(
            "invalid logits or uniform draw for rollout step".into(),
        ));
    }
    let scale = if sampling.temperature > 0.0 {
        f64::from(sampling.temperature)
    } else {
        1.0
    };
    let mut scaled = vec![f64::NEG_INFINITY; logits.len()];
    let mut max_s = f64::NEG_INFINITY;
    let mut best_id: Option<u32> = None;
    for (i, &v) in logits.iter().enumerate() {
        let id = i as u32;
        if !v.is_finite() || suppress.contains(&id) {
            continue;
        }
        let s = f64::from(v) / scale;
        if !s.is_finite() {
            return Err(Error::Inference(
                "temperature scaling overflowed text logits".into(),
            ));
        }
        scaled[i] = s;
        if s > max_s {
            max_s = s;
            best_id = Some(id);
        }
    }
    let best_id =
        best_id.ok_or_else(|| Error::Inference("no finite unsuppressed text logits".into()))?;
    let sum_exp: f64 = scaled
        .iter()
        .filter(|s| s.is_finite())
        .map(|&s| (s - max_s).exp())
        .sum();
    let log_z = max_s + sum_exp.ln();

    // Rank unsuppressed tokens descending by log-prob when needed for support_top_k, top_k, top_p, or sampling.
    let need_ranked = sampling.support_top_k > 0 || sampling.temperature > 0.0;
    if !need_ranked {
        let lp = (scaled[best_id as usize] - log_z) as f32;
        return Ok((best_id, lp, Vec::new()));
    }

    let mut ranked: Vec<(u32, f64)> = scaled
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| s.is_finite().then_some((i as u32, s - log_z)))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let sup_k = (sampling.support_top_k as usize).min(ranked.len());
    let support: Vec<TokenLogprob> = ranked[..sup_k]
        .iter()
        .map(|&(token_id, lp)| TokenLogprob {
            token_id,
            logprob: lp as f32,
        })
        .collect();

    if sampling.temperature == 0.0 {
        let (tok, lp) = ranked[0];
        return Ok((tok, lp as f32, support));
    }

    let k_cap = if sampling.top_k > 0 {
        sampling.top_k.min(ranked.len())
    } else {
        ranked.len()
    };
    let mut kept = &ranked[..k_cap];
    if sampling.top_p < 1.0 {
        let mut mass = 0.0_f64;
        let mut cut = 0usize;
        for &(_, lp) in kept {
            mass += lp.exp();
            cut += 1;
            if mass >= f64::from(sampling.top_p) {
                break;
            }
        }
        kept = &kept[..cut.max(1)];
    }

    let mut weights: Vec<f64> = kept.iter().map(|&(_, lp)| lp.exp()).collect();
    let w_sum: f64 = weights.iter().sum();
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err(Error::Inference(
            "invalid rollout sampling probability mass".into(),
        ));
    }
    for w in &mut weights {
        *w /= w_sum;
    }
    let mut cum = 0.0_f64;
    let mut chosen = kept[kept.len() - 1];
    for (&cand, &w) in kept.iter().zip(&weights) {
        cum += w;
        if draw < cum {
            chosen = cand;
            break;
        }
    }
    // Report the chosen token's sampling log-probability (after top_k / top_p renormalization if active).
    let chosen_lp = if k_cap == ranked.len() && sampling.top_p >= 1.0 {
        chosen.1 as f32
    } else {
        (chosen.1 - w_sum.ln()) as f32
    };
    Ok((chosen.0, chosen_lp, support))
}
