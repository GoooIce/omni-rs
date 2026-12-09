//! Burn autodiff and AdamW for a frozen LFM3 convolution LoRA.
//!
//! This module implements the optimizer; admission, checkpointing, and
//! evaluation are handled by the surrounding native speech pipeline.

use burn::{
    module::{Module, Param},
    optim::{AdamW, AdamWConfig, AdamWState, AdaptiveMomentumState, Optimizer},
    tensor::{Device, Int, Tensor, TensorData, activation::log_softmax},
};
use omni_lfm3::{TextModel, model::OmniModel, prepared::PreparedMedia};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

const SNAPSHOT_VERSION: u32 = 2;
const OPTIMIZER_MAGIC: &[u8; 8] = b"OMNIOPT2";

/// Canonical Burn 0.22 runtime dispatch backend identity for `device`.
pub fn backend_name(device: &Device) -> String {
    device.as_dispatch().backend_name()
}

/// The trainable weights use the same layout as the native inference adapter.
#[derive(Module, Debug)]
pub struct SpeechLora {
    a: Param<Tensor<2>>,
    b: Param<Tensor<2>>,
}

impl SpeechLora {
    pub fn weights(&self) -> (Tensor<2>, Tensor<2>) {
        (self.a.val(), self.b.val())
    }

    pub fn install(&self, model: &mut TextModel, layer: usize) -> Result<(), String> {
        let (a, b) = self.weights();
        model
            .install_conv_lora_tensors(layer, a, b)
            .map_err(|error| error.to_string())
    }
}

/// Owns the low-rank parameters and Burn optimizer state for a single run.
pub struct SpeechOptimizer {
    adapter: SpeechLora,
    optimizer: AdamW,
    state_a: Option<AdamWState<2>>,
    state_b: Option<AdamWState<2>>,
}

/// Portable Burn parameters and optimizer moments; the scheduler must bind this
/// to a validated data/model protocol before accepting it as a checkpoint.
#[derive(Clone, Serialize, Deserialize)]
pub struct SpeechOptimizerSnapshot {
    version: u32,
    width: usize,
    rank: usize,
    parameters: Vec<u8>,
    optimizer: Vec<u8>,
}

/// Separate losses preserve the existing smaller weight for the end frame.
pub struct SpeechLoss {
    pub content: Tensor<1>,
    pub end: Tensor<1>,
}

/// Score the same selected teacher-forced frames as the original training
/// protocol, using independent seeded Burn-compatible codebook masks.
pub fn speech_loss(
    model: &OmniModel,
    messages: &[serde_json::Value],
    frames: &[Vec<u32>],
    seed: u64,
) -> Result<SpeechLoss, String> {
    speech_loss_with_media(model, messages, &[], frames, seed)
}

/// Score output speech with the same ordered input media used at inference.
pub fn speech_loss_with_media(
    model: &OmniModel,
    messages: &[serde_json::Value],
    media: &[PreparedMedia],
    frames: &[Vec<u32>],
    seed: u64,
) -> Result<SpeechLoss, String> {
    let (books, _, _) = validate_speech_frames(model, frames)?;
    let states = model
        .teacher_forced_speech_states_with_media(messages, media, frames)
        .map_err(|error| error.to_string())?;
    let width = states.dims()[2];
    let n = frames.len() - 1;
    let mut selected = vec![0, n / 6, n / 3, n / 2, 2 * n / 3, 5 * n / 6, n - 1];
    selected.sort_unstable();
    selected.dedup();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut sum = None;
    let mut count = 0;
    for index in selected {
        let ratio = rng.random::<f32>();
        let mut masked: Vec<_> = (0..books).map(|_| rng.random::<f32>() < ratio).collect();
        if !masked.iter().any(|value| *value) {
            masked.fill(true);
        }
        let hidden = states
            .clone()
            .slice([0..1, index..index + 1, 0..width])
            .reshape([1, width]);
        let (loss, n_masked) = model
            .depth
            .masked_loss(hidden, &frames[index], &masked)
            .map_err(|error| error.to_string())?;
        sum = Some(match sum {
            Some(previous) => previous + loss,
            None => loss,
        });
        count += n_masked;
    }
    let content = sum.ok_or("no supervised speech frames")? / count as f32;
    let hidden = states.slice([0..1, n..n + 1, 0..width]).reshape([1, width]);
    let (end, end_count) = model
        .depth
        .masked_loss(hidden, &frames[n], &vec![true; books])
        .map_err(|error| error.to_string())?;
    Ok(SpeechLoss {
        content,
        end: end / end_count as f32,
    })
}

pub(crate) fn validate_speech_frames(
    model: &OmniModel,
    frames: &[Vec<u32>],
) -> Result<(usize, usize, u32), String> {
    let (books, vocabulary, end) = model.speech_code_format();
    if frames.len() < 5
        || frames.len() > 200
        || frames.iter().any(|frame| frame.len() != books)
        || frames
            .last()
            .is_none_or(|frame| frame.iter().any(|code| *code != end))
        || frames[..frames.len() - 1]
            .iter()
            .flatten()
            .any(|code| *code == end || *code as usize >= vocabulary)
    {
        return Err("invalid teacher-forced speech frames".into());
    }
    Ok((books, vocabulary, end))
}

/// Mean answer-token cross entropy. The caller includes the end-of-turn token.
pub fn text_loss_with_media(
    model: &OmniModel,
    messages: &[serde_json::Value],
    media: &[PreparedMedia],
    targets: &[u32],
) -> Result<Tensor<1>, String> {
    let logits = model
        .teacher_forced_text_logits(messages, media, targets)
        .map_err(|error| error.to_string())?;
    let [_, count, vocabulary] = logits.dims();
    let indices = Tensor::<2, Int>::from_data(
        TensorData::new(
            targets.iter().map(|id| i64::from(*id)).collect(),
            [count, 1],
        ),
        &logits.device(),
    );
    Ok(-log_softmax(logits.reshape([count, vocabulary]), 1)
        .gather(1, indices)
        .mean())
}

fn encode_f32_slice(out: &mut Vec<u8>, slice: &[f32]) {
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn decode_f32_vec(bytes: &[u8], count: usize) -> Result<Vec<f32>, String> {
    if bytes.len() != count * 4 {
        return Err("unexpected parameter byte length".into());
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(4) {
        let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !value.is_finite() {
            return Err("non-finite value in snapshot".into());
        }
        out.push(value);
    }
    Ok(out)
}

fn encode_adamw_state(
    state_a: Option<&AdamWState<2>>,
    state_b: Option<&AdamWState<2>>,
    size: usize,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    out.extend_from_slice(OPTIMIZER_MAGIC);
    match (state_a, state_b) {
        (None, None) => {
            out.push(0);
        }
        (Some(sa), Some(sb)) => {
            out.push(1);
            for state in [sa, sb] {
                let m1 = values(state.momentum.moment_1.clone())?;
                let m2 = values(state.momentum.moment_2.clone())?;
                if m1.len() != size || m2.len() != size {
                    return Err("invalid speech optimizer moment dimensions".into());
                }
                out.extend_from_slice(&(state.momentum.time as u64).to_le_bytes());
                encode_f32_slice(&mut out, &m1);
                encode_f32_slice(&mut out, &m2);
            }
        }
        _ => return Err("speech optimizer state does not match parameters".into()),
    }
    Ok(out)
}

fn decode_adamw_state(
    bytes: &[u8],
    rank: usize,
    width: usize,
    inner_device: &Device,
) -> Result<(Option<AdamWState<2>>, Option<AdamWState<2>>), String> {
    if bytes.len() < OPTIMIZER_MAGIC.len() + 1 || &bytes[..OPTIMIZER_MAGIC.len()] != OPTIMIZER_MAGIC
    {
        return Err("invalid speech optimizer state: missing v2 header".into());
    }
    let body = &bytes[OPTIMIZER_MAGIC.len()..];
    match body[0] {
        0 => {
            if body.len() != 1 {
                return Err("invalid speech optimizer state: trailing bytes".into());
            }
            Ok((None, None))
        }
        1 => {
            let size = width
                .checked_mul(rank)
                .ok_or("invalid speech optimizer snapshot")?;
            let per_param = 8usize
                .checked_add(
                    size.checked_mul(8)
                        .ok_or("invalid speech optimizer snapshot")?,
                )
                .ok_or("invalid speech optimizer snapshot")?;
            if body.len() != 1 + 2 * per_param {
                return Err("invalid speech optimizer state: wrong byte length".into());
            }
            let decode_one = |slice: &[u8], shape: [usize; 2]| -> Result<AdamWState<2>, String> {
                let time_u64 = u64::from_le_bytes(slice[..8].try_into().unwrap());
                let time =
                    usize::try_from(time_u64).map_err(|_| "invalid speech optimizer step count")?;
                if time == 0 {
                    return Err("invalid speech optimizer step count".into());
                }
                let mid = 8 + size * 4;
                let m1 = decode_f32_vec(&slice[8..mid], size)?;
                let m2 = decode_f32_vec(&slice[mid..], size)?;
                Ok(AdamWState::new(AdaptiveMomentumState {
                    time,
                    moment_1: Tensor::from_data(TensorData::new(m1, shape), inner_device),
                    moment_2: Tensor::from_data(TensorData::new(m2, shape), inner_device),
                    max_moment_2: None,
                }))
            };
            let rest = &body[1..];
            let sa = decode_one(&rest[..per_param], [rank, width])?;
            let sb = decode_one(&rest[per_param..], [width, rank])?;
            Ok((Some(sa), Some(sb)))
        }
        _ => Err("invalid speech optimizer state: unknown state tag".into()),
    }
}

impl SpeechOptimizer {
    pub fn new(width: usize, rank: usize, seed: u64, device: &Device) -> Result<Self, String> {
        if width == 0 || rank == 0 || rank > width || rank > 64 {
            return Err("invalid speech LoRA dimensions".into());
        }
        let size = width
            .checked_mul(rank)
            .ok_or("invalid speech LoRA dimensions")?;
        let mut rng = StdRng::seed_from_u64(seed);
        let limit = 1.0_f32 / (width as f32).sqrt();
        let a = (0..size).map(|_| rng.random_range(-limit..limit)).collect();
        Self::from_values(width, rank, a, vec![0.0; size], device)
    }

    pub fn from_values(
        width: usize,
        rank: usize,
        a: Vec<f32>,
        b: Vec<f32>,
        device: &Device,
    ) -> Result<Self, String> {
        if width == 0
            || rank == 0
            || rank > width
            || rank > 64
            || width.checked_mul(rank) != Some(a.len())
            || a.len() != b.len()
            || a.iter().chain(&b).any(|value| !value.is_finite())
        {
            return Err("invalid speech LoRA dimensions or values".into());
        }
        let make_param = |data: Vec<f32>, shape: [usize; 2]| {
            let tensor = Tensor::<2>::from_data(TensorData::new(data, shape), device);
            let tensor = if device.is_autodiff() {
                tensor.require_grad()
            } else {
                tensor
            };
            Param::from_tensor(tensor)
        };
        let adapter = SpeechLora {
            a: make_param(a, [rank, width]),
            b: make_param(b, [width, rank]),
        };
        let optimizer = AdamWConfig::new()
            .with_epsilon(1e-8)
            .with_weight_decay(0.0)
            .build();
        Ok(Self {
            adapter,
            optimizer,
            state_a: None,
            state_b: None,
        })
    }

    pub fn adapter(&self) -> &SpeechLora {
        &self.adapter
    }

    pub fn export(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (a, b) = self.adapter.weights();
        Ok((values(a)?, values(b)?))
    }

    pub fn snapshot(&self) -> Result<SpeechOptimizerSnapshot, String> {
        let (a, b) = self.adapter.weights();
        let [rank, width] = a.dims();
        let size = width
            .checked_mul(rank)
            .ok_or("invalid speech LoRA dimensions")?;
        let a_values = values(a)?;
        let b_values = values(b)?;
        if a_values.len() != size
            || b_values.len() != size
            || a_values
                .iter()
                .chain(&b_values)
                .any(|value| !value.is_finite())
        {
            return Err("invalid speech parameters".into());
        }
        let mut parameters = Vec::with_capacity(size * 8);
        encode_f32_slice(&mut parameters, &a_values);
        encode_f32_slice(&mut parameters, &b_values);
        let optimizer = encode_adamw_state(self.state_a.as_ref(), self.state_b.as_ref(), size)?;
        Ok(SpeechOptimizerSnapshot {
            version: SNAPSHOT_VERSION,
            width,
            rank,
            parameters,
            optimizer,
        })
    }

    pub fn restore(snapshot: SpeechOptimizerSnapshot, device: &Device) -> Result<Self, String> {
        let size = snapshot
            .width
            .checked_mul(snapshot.rank)
            .ok_or("invalid speech optimizer snapshot")?;
        if snapshot.version != SNAPSHOT_VERSION
            || snapshot.width == 0
            || snapshot.width > 65_536
            || snapshot.rank == 0
            || snapshot.rank > snapshot.width
            || snapshot.rank > 64
            || snapshot.parameters.len() > 128 * 1024 * 1024
            || snapshot.optimizer.len() > 256 * 1024 * 1024
        {
            return Err("invalid speech optimizer snapshot".into());
        }
        let expected_param_bytes = size
            .checked_mul(8)
            .ok_or("invalid speech optimizer snapshot")?;
        if snapshot.parameters.len() != expected_param_bytes {
            return Err("invalid speech parameters in snapshot".into());
        }
        let half = size * 4;
        let a = decode_f32_vec(&snapshot.parameters[..half], size)
            .map_err(|error| format!("invalid speech parameters in snapshot: {error}"))?;
        let b = decode_f32_vec(&snapshot.parameters[half..], size)
            .map_err(|error| format!("invalid speech parameters in snapshot: {error}"))?;
        let mut result = Self::from_values(snapshot.width, snapshot.rank, a, b, device)?;
        let inner_device = device.clone().without_autodiff();
        let (state_a, state_b) = decode_adamw_state(
            &snapshot.optimizer,
            snapshot.rank,
            snapshot.width,
            &inner_device,
        )?;
        result.state_a = state_a;
        result.state_b = state_b;
        Ok(result)
    }

    /// Apply one atomic AdamW step, clipping the combined parameter norm to 1.
    /// Invalid losses, missing gradients or nonfinite updates leave state intact.
    pub fn update(&mut self, loss: Tensor<1>, learning_rate: f64) -> Result<f64, String> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 || loss.dims() != [1] {
            return Err("invalid speech optimizer inputs".into());
        }
        let value = values(loss.clone())?;
        if value.iter().any(|value| !value.is_finite()) {
            return Err("non-finite speech loss".into());
        }
        let gradients =
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loss.backward())) {
                Ok(gradients) => gradients,
                Err(payload) => {
                    let message = payload
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("");
                    if message.contains("graph tape has already been consumed") {
                        return Err(
                        "missing speech LoRA A gradient: autodiff graph tape was already consumed"
                            .into(),
                    );
                    }
                    std::panic::resume_unwind(payload);
                }
            };
        let (a, b) = self.adapter.weights();
        let grad_a = a.grad(&gradients).ok_or("missing speech LoRA A gradient")?;
        let grad_b = b.grad(&gradients).ok_or("missing speech LoRA B gradient")?;
        let mut squared_norm = 0.0_f64;
        for value in values(grad_a.clone())?
            .into_iter()
            .chain(values(grad_b.clone())?)
        {
            if !value.is_finite() {
                return Err("non-finite speech gradient".into());
            }
            squared_norm += f64::from(value) * f64::from(value);
        }
        let norm = squared_norm.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Err("invalid or zero speech gradient".into());
        }
        let scale = (1.0 / (norm + 1e-6)).min(1.0);
        let (next_a_inner, next_state_a) = self.optimizer.step(
            learning_rate,
            a.inner(),
            grad_a.mul_scalar(scale),
            self.state_a.clone(),
        );
        let (next_b_inner, next_state_b) = self.optimizer.step(
            learning_rate,
            b.inner(),
            grad_b.mul_scalar(scale),
            self.state_b.clone(),
        );
        if values(next_a_inner.clone())?
            .into_iter()
            .chain(values(next_b_inner.clone())?)
            .any(|value| !value.is_finite())
        {
            return Err("speech optimizer produced non-finite parameters".into());
        }
        let next_a = Tensor::from_inner(next_a_inner).require_grad();
        let next_b = Tensor::from_inner(next_b_inner).require_grad();
        self.adapter = SpeechLora {
            a: Param::initialized(self.adapter.a.id, next_a),
            b: Param::initialized(self.adapter.b.id, next_b),
        };
        self.state_a = next_state_a;
        self.state_b = next_state_b;
        Ok(norm)
    }
}

fn values<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>, String> {
    tensor
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|error| error.to_string())
}
