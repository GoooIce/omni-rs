//! Hybrid Conv/Attention + SwiGLU layer aggregation and one-shot in-place patch application.
use super::{
    PREFIX,
    ops::{
        Attention, LayerState, RmsNorm, ShortConv, apply_linear_with_lora, concat_linear_outputs,
        fast_linear, merge_linear_with_lora, norm, swiglu_split,
    },
};
use crate::{config::TextConfig, loop_adapter::LayerLoopLoRA, rekey::LoadedReKeyBank};
use burn::tensor::{Device, FloatDType, Tensor, TensorData, activation::silu};
use omni_r2t2::{
    Error, Precision, Result,
    tensor::{self, DecodeCache, KvCache, Linear},
    weights::WeightSource,
};

pub(super) struct MergedLayerLinears {
    pub(super) op_in: Linear,
    pub(super) op_out: Linear,
    pub(super) w1_w3: Linear,
    pub(super) w2: Linear,
}

pub(super) enum Operator {
    Conv(ShortConv),
    Attention(Attention),
}

pub(crate) struct Layer {
    pub(super) operator: Operator,
    pub(super) operator_norm: RmsNorm,
    pub(super) post_operator_norm: Option<RmsNorm>,
    pub(super) ffn_norm: RmsNorm,
    pub(super) post_ffn_norm: Option<RmsNorm>,
    pub(super) w1: Linear,
    pub(super) w2: Linear,
    pub(super) w3: Linear,
    pub(super) fused_w1_w3: Option<Linear>,
}

impl Layer {
    pub(crate) fn load_named(
        w: &impl WeightSource,
        prefix: &str,
        c: &TextConfig,
        i: usize,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        let name = format!("{prefix}.layers.{i}");
        let h = c.hidden_size;
        let m = c.intermediate_size;
        let kind = c.layer_types[i].as_str();
        let operator = if kind == "conv" {
            Operator::Conv(ShortConv::load(w, &format!("{name}.conv"), c, p, d)?)
        } else {
            Operator::Attention(Attention::load(
                w,
                &format!("{name}.self_attn"),
                c,
                kind,
                p,
                d,
            )?)
        };
        let sandwich = |suffix: &str| -> Result<Option<RmsNorm>> {
            if c.use_sandwich_norm {
                Ok(Some(norm(
                    w,
                    &format!("{name}.{suffix}"),
                    h,
                    c.norm_eps,
                    d,
                )?))
            } else {
                Ok(None)
            }
        };
        let w1 = Linear::load(w, &format!("{name}.feed_forward.w1"), h, m, false, p, d)?;
        let w2 = Linear::load(w, &format!("{name}.feed_forward.w2"), m, h, false, p, d)?;
        let w3 = Linear::load(w, &format!("{name}.feed_forward.w3"), h, m, false, p, d)?;
        // Backbone layers keep a fused [w1; w3] projection (DepthDecoder patches w1/w2/w3 in-place).
        let fused_w1_w3 = (prefix == PREFIX).then(|| concat_linear_outputs(&[&w1, &w3]));
        Ok(Self {
            operator,
            operator_norm: norm(w, &format!("{name}.operator_norm"), h, c.norm_eps, d)?,
            post_operator_norm: sandwich("post_operator_norm")?,
            ffn_norm: norm(w, &format!("{name}.ffn_norm"), h, c.norm_eps, d)?,
            post_ffn_norm: sandwich("post_ffn_norm")?,
            w1,
            w2,
            w3,
            fused_w1_w3,
        })
    }

    pub(super) fn build_merged_linears(
        &self,
        lora: &LayerLoopLoRA,
        pass_ctx: Option<(usize, usize)>,
    ) -> MergedLayerLinears {
        let (op_in, op_out) = match &self.operator {
            Operator::Conv(conv) => (
                merge_linear_with_lora(&conv.input, lora.conv_in.as_ref(), pass_ctx),
                merge_linear_with_lora(&conv.output, lora.conv_out.as_ref(), pass_ctx),
            ),
            Operator::Attention(attn) => {
                let q_m = merge_linear_with_lora(&attn.q, lora.q_proj.as_ref(), pass_ctx);
                let k_m = merge_linear_with_lora(&attn.k, lora.k_proj.as_ref(), pass_ctx);
                let v_m = merge_linear_with_lora(&attn.v, lora.v_proj.as_ref(), pass_ctx);
                (
                    concat_linear_outputs(&[&q_m, &k_m, &v_m, &attn.gate]),
                    merge_linear_with_lora(&attn.out, lora.o_proj.as_ref(), pass_ctx),
                )
            }
        };
        let w1_m = merge_linear_with_lora(&self.w1, lora.w1.as_ref(), pass_ctx);
        let w3_m = merge_linear_with_lora(&self.w3, lora.w3.as_ref(), pass_ctx);
        let w1_w3 = concat_linear_outputs(&[&w1_m, &w3_m]);
        let w2 = merge_linear_with_lora(&self.w2, lora.w2.as_ref(), pass_ctx);
        MergedLayerLinears {
            op_in,
            op_out,
            w1_w3,
            w2,
        }
    }

    pub(crate) fn new_state(&self) -> LayerState {
        match &self.operator {
            Operator::Conv(_) => LayerState::Conv(None),
            Operator::Attention(attn) => {
                if attn.window.is_none() {
                    LayerState::PagedAttention(DecodeCache::new(true))
                } else {
                    LayerState::WindowedAttention(KvCache::default())
                }
            }
        }
    }

    pub(crate) fn forward(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
    ) -> Tensor<3> {
        self.forward_with_adapters(x, state, position, causal, None, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_operator(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
        loop_lora: Option<&LayerLoopLoRA>,
        pass_ctx: Option<(usize, usize)>,
        merged: Option<&MergedLayerLinears>,
    ) -> (Tensor<3>, FloatDType) {
        let dtype = tensor::dtype(&x);
        let normalized = self.operator_norm.forward(x.clone(), dtype);
        let op_override = merged.map(|m| (&m.op_in, &m.op_out));
        let y = match (&self.operator, state) {
            (Operator::Conv(conv), LayerState::Conv(state)) => {
                conv.forward_with_lora(normalized, state, loop_lora, pass_ctx, op_override)
            }
            (Operator::Attention(attn), attn_state) => attn.forward_with_lora(
                normalized,
                attn_state,
                position,
                causal,
                loop_lora,
                pass_ctx,
                op_override,
            ),
            _ => unreachable!("cache created for this model"),
        };
        let y = self
            .post_operator_norm
            .as_ref()
            .map_or(y.clone(), |norm| norm.forward(y, dtype));
        (x + y, dtype)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_ffn(
        &self,
        x: Tensor<3>,
        normalized: Tensor<3>,
        dtype: FloatDType,
        loop_lora: Option<&LayerLoopLoRA>,
        pass_ctx: Option<(usize, usize)>,
        merged: Option<&MergedLayerLinears>,
        rekey: Option<(&LoadedReKeyBank, usize)>,
    ) -> Tensor<3> {
        let y = if let Some(m) = merged {
            let gate_up = fast_linear(&m.w1_w3, normalized.clone());
            fast_linear(&m.w2, swiglu_split(gate_up))
        } else if loop_lora.is_none() {
            if let Some(w13) = &self.fused_w1_w3 {
                let gate_up = fast_linear(w13, normalized.clone());
                fast_linear(&self.w2, swiglu_split(gate_up))
            } else {
                let gate = silu(fast_linear(&self.w1, normalized.clone()));
                let up = fast_linear(&self.w3, normalized.clone());
                fast_linear(&self.w2, gate * up)
            }
        } else {
            let gate = silu(apply_linear_with_lora(
                &self.w1,
                loop_lora.and_then(|l| l.w1.as_ref()),
                normalized.clone(),
                pass_ctx,
            ));
            let up = apply_linear_with_lora(
                &self.w3,
                loop_lora.and_then(|l| l.w3.as_ref()),
                normalized.clone(),
                pass_ctx,
            );
            apply_linear_with_lora(
                &self.w2,
                loop_lora.and_then(|l| l.w2.as_ref()),
                gate * up,
                pass_ctx,
            )
        };
        let y = self
            .post_ffn_norm
            .as_ref()
            .map_or(y.clone(), |norm| norm.forward(y, dtype));
        let y = if let Some((bank, step_idx)) = rekey {
            bank.apply_step(step_idx, normalized, y)
        } else {
            y
        };
        x + y
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_adapters(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
        loop_lora: Option<&LayerLoopLoRA>,
        pass_ctx: Option<(usize, usize)>,
        merged: Option<&MergedLayerLinears>,
        rekey: Option<(&LoadedReKeyBank, usize)>,
    ) -> Tensor<3> {
        let (x, dtype) =
            self.forward_operator(x, state, position, causal, loop_lora, pass_ctx, merged);
        let normalized = self.ffn_norm.forward(x.clone(), dtype);
        self.forward_ffn(x, normalized, dtype, loop_lora, pass_ctx, merged, rekey)
    }

    /// One-shot in-place SwiGLU dormant-neuron rewrite (used by `lfm3-omni --depth-patch`
    /// without requiring backup/rollback state).
    pub(crate) fn apply_swiglu_inplace(
        &mut self,
        neuron_indices: &[usize],
        w1_rows: &[f32],
        w3_rows: &[f32],
        w2_cols: &[f32],
    ) -> Result<()> {
        let [hidden, inter] = self.w1.weight().dims();
        let mut w1_buf = self
            .w1
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w1: {e}")))?;
        let mut w3_buf = self
            .w3
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w3: {e}")))?;
        let mut w2_buf = self
            .w2
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w2: {e}")))?;
        self.write_swiglu_patch_buffers(
            hidden,
            inter,
            &mut w1_buf,
            &mut w3_buf,
            &mut w2_buf,
            neuron_indices,
            w1_rows,
            w3_rows,
            w2_cols,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_swiglu_patch_buffers(
        &mut self,
        hidden: usize,
        inter: usize,
        w1_buf: &mut [f32],
        w3_buf: &mut [f32],
        w2_buf: &mut [f32],
        neuron_indices: &[usize],
        w1_rows: &[f32],
        w3_rows: &[f32],
        w2_cols: &[f32],
    ) -> Result<()> {
        let k = neuron_indices.len();
        if k == 0
            || w1_rows.len() != k * hidden
            || w3_rows.len() != k * hidden
            || w2_cols.len() != hidden * k
        {
            return Err(Error::Config(
                "invalid SwiGLU in-place patch dimensions".into(),
            ));
        }
        let device = self.w1.weight().device();
        let dtype = self.w1.weight().dtype();

        for (j, &ni) in neuron_indices.iter().enumerate() {
            if ni >= inter {
                return Err(Error::Config("neuron index out of bounds".into()));
            }
            w1_buf[ni * hidden..(ni + 1) * hidden]
                .copy_from_slice(&w1_rows[j * hidden..(j + 1) * hidden]);
            w3_buf[ni * hidden..(ni + 1) * hidden]
                .copy_from_slice(&w3_rows[j * hidden..(j + 1) * hidden]);
        }
        for row in 0..hidden {
            let row_off = row * inter;
            let src_off = row * k;
            for (j, &ni) in neuron_indices.iter().enumerate() {
                w2_buf[row_off + ni] = w2_cols[src_off + j];
            }
        }
        self.w1 = Linear::from_parts(
            Tensor::<2>::from_data(TensorData::new(w1_buf.to_vec(), [inter, hidden]), &device)
                .cast(dtype),
            None,
        );
        self.w3 = Linear::from_parts(
            Tensor::<2>::from_data(TensorData::new(w3_buf.to_vec(), [inter, hidden]), &device)
                .cast(dtype),
            None,
        );
        self.w2 = Linear::from_parts(
            Tensor::<2>::from_data(TensorData::new(w2_buf.to_vec(), [hidden, inter]), &device)
                .cast(dtype),
            None,
        );
        if self.fused_w1_w3.is_some() {
            self.fused_w1_w3 = Some(concat_linear_outputs(&[&self.w1, &self.w3]));
        }
        Ok(())
    }
}
