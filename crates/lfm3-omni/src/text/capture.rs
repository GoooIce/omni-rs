//! Offline research capture, BaseRSI/ReGap telemetry, SwiGLU rollback state, and autodiff hooks.
//! Compiled only when the non-default `rsi-capture` Cargo feature is enabled.
use super::{
    TextModel,
    layer::{Layer, MergedLayerLinears, Operator},
    ops::LayerState,
};
use crate::{
    loop_adapter::LayerLoopLoRA,
    rekey::{LoadedReKeyBank, ReGapPairCapture, RouteKeyCapture, UnrolledStage, UnrolledStep},
};
use burn::tensor::{
    FloatDType, Tensor,
    activation::{log_softmax, silu},
};
use omni_r2t2::{
    Error, Result,
    tensor::{self, Linear},
};
use std::collections::{HashMap, HashSet};

pub(super) struct MlpInCapture {
    pub(super) start: usize,
    pub(super) tensor: Option<Tensor<3>>,
}

/// Captured per-layer intermediate GPU tensors for `DepthDecoder` in-place BaseRSI fitting.
/// Kept on device so callers can batch across frames/passes before a single readback.
pub(crate) struct DepthLayerCapture {
    pub(crate) mlpin: Option<Tensor<3>>,
    pub(crate) output: Option<Tensor<3>>,
    pub(crate) neuron_abs_sum: Option<Tensor<1>>,
}

/// Cached host FP32 copies of one `Layer`'s base SwiGLU weights so gamma line search avoids
/// repeated GPU-to-CPU weight downloads.
#[derive(Clone, Debug)]
pub struct SwiGluHostBase {
    pub hidden: usize,
    pub inter: usize,
    pub w1: Vec<f32>,
    pub w3: Vec<f32>,
    pub w2: Vec<f32>,
}

/// Reversible backup of a `Layer`'s three SwiGLU projection matrices (`w1`, `w2`, `w3`).
pub struct SwiGluBackup {
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

impl Clone for SwiGluBackup {
    fn clone(&self) -> Self {
        Self {
            w1: Linear::from_parts(self.w1.weight().clone().transpose(), None),
            w2: Linear::from_parts(self.w2.weight().clone().transpose(), None),
            w3: Linear::from_parts(self.w3.weight().clone().transpose(), None),
        }
    }
}

impl Layer {
    pub(crate) fn snapshot_swiglu(&self) -> SwiGluBackup {
        SwiGluBackup {
            w1: Linear::from_parts(self.w1.weight().clone().transpose(), None),
            w2: Linear::from_parts(self.w2.weight().clone().transpose(), None),
            w3: Linear::from_parts(self.w3.weight().clone().transpose(), None),
        }
    }

    pub(crate) fn restore_swiglu(&mut self, backup: &SwiGluBackup) {
        self.w1 = Linear::from_parts(backup.w1.weight().clone().transpose(), None);
        self.w2 = Linear::from_parts(backup.w2.weight().clone().transpose(), None);
        self.w3 = Linear::from_parts(backup.w3.weight().clone().transpose(), None);
    }

    pub(crate) fn w2_col_norms(&self) -> Result<Vec<f32>> {
        // Linear::weight is [input=inter, output=hidden]; each row j is checkpoint column j.
        let w = self.w2.weight().clone().cast(FloatDType::F32);
        let [inter, hidden] = w.dims();
        let data = w
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read w2 weights: {e}")))?;
        let mut norms = Vec::with_capacity(inter);
        for row in 0..inter {
            let mut sum = 0.0_f64;
            let base = row * hidden;
            for col in 0..hidden {
                let v = f64::from(data[base + col]);
                sum += v * v;
            }
            norms.push(sum.sqrt() as f32);
        }
        Ok(norms)
    }

    pub(crate) fn snapshot_swiglu_host(&self) -> Result<SwiGluHostBase> {
        let [hidden, inter] = self.w1.weight().dims();
        let w1 = self
            .w1
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w1: {e}")))?;
        let w3 = self
            .w3
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w3: {e}")))?;
        let w2 = self
            .w2
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w2: {e}")))?;
        Ok(SwiGluHostBase {
            hidden,
            inter,
            w1,
            w3,
            w2,
        })
    }

    pub(crate) fn apply_swiglu_inplace_from_base(
        &mut self,
        base: &SwiGluHostBase,
        neuron_indices: &[usize],
        w1_rows: &[f32],
        w3_rows: &[f32],
        w2_cols: &[f32],
    ) -> Result<()> {
        let mut w1_buf = base.w1.clone();
        let mut w3_buf = base.w3.clone();
        let mut w2_buf = base.w2.clone();
        self.write_swiglu_patch_buffers(
            base.hidden,
            base.inter,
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
    pub(crate) fn forward_with_depth_trace(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
        capture_io: bool,
        count_neurons: bool,
        patch_delta: Option<Tensor<3>>,
    ) -> Result<(Tensor<3>, Option<DepthLayerCapture>)> {
        let dtype = tensor::dtype(&x);
        let normalized_op = self.operator_norm.forward(x.clone(), dtype);
        let y_op = match (&self.operator, state) {
            (Operator::Conv(conv), LayerState::Conv(state)) => {
                conv.forward_with_lora(normalized_op, state, None, None, None)
            }
            (Operator::Attention(attn), attn_state) => attn.forward_with_lora(
                normalized_op,
                attn_state,
                position,
                causal,
                None,
                None,
                None,
            ),
            _ => unreachable!("cache created for this model"),
        };
        let y_op = self
            .post_operator_norm
            .as_ref()
            .map_or(y_op.clone(), |norm| norm.forward(y_op, dtype));
        let x = x + y_op;
        let normalized = self.ffn_norm.forward(x.clone(), dtype);
        let mlpin = capture_io.then(|| normalized.clone().cast(FloatDType::F32));
        let gate = silu(self.w1.forward(normalized.clone()));
        let up = self.w3.forward(normalized);
        let act = gate * up;
        let neuron_abs_sum = if count_neurons {
            let [_, _, inter] = act.dims();
            Some(
                act.clone()
                    .cast(FloatDType::F32)
                    .abs()
                    .sum_dim(0)
                    .sum_dim(1)
                    .reshape([inter]),
            )
        } else {
            None
        };
        let y = self.w2.forward(act);
        let y = self
            .post_ffn_norm
            .as_ref()
            .map_or(y.clone(), |norm| norm.forward(y, dtype));
        let mut out = x + y;
        if let Some(delta) = patch_delta {
            out = (out.cast(FloatDType::F32) + delta.cast(FloatDType::F32)).cast(dtype);
        }
        let cap = if capture_io || count_neurons {
            let output = capture_io.then(|| out.clone().cast(FloatDType::F32));
            Some(DepthLayerCapture {
                mlpin,
                output,
                neuron_abs_sum,
            })
        } else {
            None
        };
        Ok((out, cap))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_capture(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
        loop_lora: Option<&LayerLoopLoRA>,
        pass_ctx: Option<(usize, usize)>,
        merged: Option<&MergedLayerLinears>,
        rekey: Option<(&LoadedReKeyBank, usize)>,
        capture_mlpin: Option<&mut MlpInCapture>,
    ) -> Tensor<3> {
        let (x, dtype) =
            self.forward_operator(x, state, position, causal, loop_lora, pass_ctx, merged);
        let normalized = self.ffn_norm.forward(x.clone(), dtype);
        if let Some(cap) = capture_mlpin {
            let [_, seq_len, h] = normalized.dims();
            if cap.start < seq_len {
                cap.tensor = Some(
                    normalized
                        .clone()
                        .slice([0..1, cap.start..seq_len, 0..h])
                        .cast(FloatDType::F32),
                );
            }
        }
        self.forward_ffn(x, normalized, dtype, loop_lora, pass_ctx, merged, rekey)
    }
}

impl TextModel {
    /// Install adapter tensors without severing their Burn autodiff graph.
    ///
    /// This accepts the same `[rank, width]` and `[width, rank]` layout as
    /// `install_conv_lora`; callers retain the input tensors to read gradients.
    /// A successful replacement invalidates all caches for the previous model.
    pub fn install_conv_lora_tensors(
        &mut self,
        layer: usize,
        left: Tensor<2>,
        right: Tensor<2>,
    ) -> Result<()> {
        self.set_conv_lora_tensors(layer, left, right)
    }

    /// Predict each target using only the prompt and earlier target tokens.
    /// The prompt may already contain encoded audio or other media.
    pub fn teacher_forced_logits(&self, prompt: Tensor<3>, targets: &[u32]) -> Result<Tensor<3>> {
        let [batch, length, width] = prompt.dims();
        if batch != 1
            || length == 0
            || width != self.hidden_size()
            || targets.is_empty()
            || targets.iter().any(|id| *id as usize >= self.vocab_size())
            || length
                .checked_add(targets.len() - 1)
                .is_none_or(|n| n > self.config.max_position_embeddings)
        {
            return Err(Error::Inference("invalid teacher-forced text input".into()));
        }
        let embeddings = if targets.len() == 1 {
            prompt
        } else {
            Tensor::cat(
                vec![prompt, self.embed_tokens(&targets[..targets.len() - 1])?],
                1,
            )
        };
        let hidden = self.forward_embeddings(embeddings, &mut self.new_cache())?;
        let hidden = hidden.slice([0..1, length - 1..length - 1 + targets.len(), 0..width]);
        Ok(self.logits(hidden))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unrolled_step(
        &self,
        step: UnrolledStep,
        x: Tensor<3>,
        anchor: Option<&Tensor<3>>,
        s_prev: Option<&Tensor<3>>,
        prev_layer_out: Option<&Tensor<3>>,
        use_rekey: bool,
        capture_mlpin: Option<&mut MlpInCapture>,
    ) -> Result<Tensor<3>> {
        let rk = if use_rekey {
            self.rekey_bank.as_ref().map(|b| (b, step.step_idx))
        } else {
            None
        };
        if let Some(adapter) = &self.loop_adapter {
            let depth = adapter.runtime.depth;
            let use_mixer = adapter.config.use_cross_pass_mixer;
            let anchor_only = adapter.runtime.anchor_only;
            let layer = &self.layers[step.layer_idx];
            let mut state = layer.new_state();
            return Ok(match step.stage {
                UnrolledStage::Prelude => layer.forward_with_capture(
                    x,
                    &mut state,
                    0,
                    true,
                    None,
                    None,
                    None,
                    rk,
                    capture_mlpin,
                ),
                UnrolledStage::Core => {
                    if step.pass_idx == 0 {
                        layer.forward_with_capture(
                            x,
                            &mut state,
                            0,
                            true,
                            None,
                            None,
                            None,
                            rk,
                            capture_mlpin,
                        )
                    } else {
                        let p_idx = step.pass_idx - 1;
                        let rem_idx = depth.saturating_sub(1 + step.pass_idx);
                        let mut h = x;
                        if step.core_offset == 0 {
                            let anc = anchor.ok_or_else(|| {
                                Error::Inference("missing prelude anchor for core pass".into())
                            })?;
                            let sp = s_prev.ok_or_else(|| {
                                Error::Inference("missing s_prev for core pass".into())
                            })?;
                            h = adapter.workspace_entry.forward(
                                anc,
                                sp,
                                p_idx,
                                rem_idx,
                                anchor_only,
                            );
                        }
                        let c_off = step.core_offset as usize;
                        if use_mixer {
                            let plo = prev_layer_out.ok_or_else(|| {
                                Error::Inference("missing prev_layer_out for CrossPassMixer".into())
                            })?;
                            h = adapter.core_mixers[c_off].forward(
                                h,
                                plo,
                                p_idx,
                                rem_idx,
                                anchor_only,
                            );
                        }
                        let merged = self.merged_core_passes.get(p_idx).map(|pm| &pm[c_off]);
                        layer.forward_with_capture(
                            h,
                            &mut state,
                            0,
                            true,
                            if merged.is_some() {
                                None
                            } else {
                                Some(&adapter.core_loras[c_off])
                            },
                            if merged.is_some() {
                                None
                            } else {
                                Some((p_idx, rem_idx))
                            },
                            merged,
                            rk,
                            capture_mlpin,
                        )
                    }
                }
                UnrolledStage::Coda => {
                    let coda_idx = step.layer_idx - adapter.config.core_end;
                    let merged = if depth >= 2 {
                        self.merged_coda.get(coda_idx).and_then(|m| m.as_ref())
                    } else {
                        None
                    };
                    let lora = if depth >= 2 && merged.is_none() {
                        adapter.coda_loras[coda_idx].as_ref()
                    } else {
                        None
                    };
                    layer.forward_with_capture(
                        x,
                        &mut state,
                        0,
                        true,
                        lora,
                        None,
                        merged,
                        rk,
                        capture_mlpin,
                    )
                }
            });
        }
        let layer = &self.layers[step.layer_idx];
        let mut state = layer.new_state();
        Ok(layer.forward_with_capture(x, &mut state, 0, true, None, None, None, rk, capture_mlpin))
    }

    /// Exact telescopic paired Student/Teacher ReGap capture on `LoopLFM3` or the linear 24-layer
    /// backbone.
    ///
    /// Uses `use_rekey = false` on the Teacher stream (frozen base `M_0`), and evaluates the
    /// hybrid stream `concat(h_s[:, :cut_s], h_t[:, cut_t:])` at every step so the captured
    /// residual gaps `g_res = h_t[:, cut_t:] - h_hyb_out[:, cut_s:]` telescope across layers.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_regap_pair(
        &self,
        student_embeds: Tensor<3>,
        student_prompt_len: usize,
        teacher_embeds: Tensor<3>,
        teacher_prompt_len: usize,
        tail_positions: usize,
        target_steps: &[usize],
        check_exactness: bool,
    ) -> Result<ReGapPairCapture> {
        let [bs, t_s, h] = student_embeds.dims();
        let [bt, t_t, ht] = teacher_embeds.dims();
        if bs != 1 || bt != 1 || h != self.config.hidden_size || ht != h {
            return Err(Error::Inference("invalid ReGap embedding shape".into()));
        }
        if student_prompt_len == 0
            || teacher_prompt_len == 0
            || student_prompt_len > t_s
            || teacher_prompt_len > t_t
        {
            return Err(Error::Inference("invalid ReGap prompt lengths".into()));
        }
        let tail = tail_positions
            .min(student_prompt_len)
            .min(teacher_prompt_len)
            .max(1);
        let cut_s = student_prompt_len - tail;
        let cut_t = teacher_prompt_len - tail;
        let stream_len = t_s - cut_s;
        if stream_len != t_t - cut_t {
            return Err(Error::Inference(format!(
                "ReGap response suffix mismatch: student {stream_len} vs teacher {}",
                t_t - cut_t
            )));
        }

        let hybridize = |hs: &Tensor<3>, ht_t: &Tensor<3>| -> Tensor<3> {
            if cut_s == 0 {
                ht_t.clone().slice([0..1, cut_t..t_t, 0..h])
            } else {
                Tensor::cat(
                    vec![
                        hs.clone().slice([0..1, 0..cut_s, 0..h]),
                        ht_t.clone().slice([0..1, cut_t..t_t, 0..h]),
                    ],
                    1,
                )
            }
        };

        let target_set: HashSet<usize> = target_steps.iter().copied().collect();
        let steps = self.unrolled_steps();
        let depth = self.active_depth();
        let use_mixer = self
            .loop_adapter
            .as_ref()
            .is_some_and(|a| a.config.use_cross_pass_mixer);
        let core_start = self
            .loop_adapter
            .as_ref()
            .map_or(0, |a| a.config.core_start);

        let mut h_s = student_embeds.clone();
        let mut h_t = teacher_embeds;
        let mut h_sum_res = check_exactness.then_some(student_embeds);

        let mut anchor_s: Option<Tensor<3>> = None;
        let mut anchor_t: Option<Tensor<3>> = None;
        let mut anchor_res: Option<Tensor<3>> = None;
        let mut s_prev_s: Option<Tensor<3>> = None;
        let mut s_prev_t: Option<Tensor<3>> = None;
        let mut s_prev_res: Option<Tensor<3>> = None;
        let mut prev_s: Vec<Tensor<3>> = Vec::new();
        let mut prev_t: Vec<Tensor<3>> = Vec::new();
        let mut prev_res: Vec<Tensor<3>> = Vec::new();
        let mut curr_s: Vec<Tensor<3>> = Vec::new();
        let mut curr_t: Vec<Tensor<3>> = Vec::new();
        let mut curr_res: Vec<Tensor<3>> = Vec::new();
        let mut last_pass: i32 = -1;

        let mut captured_steps: Vec<usize> = Vec::new();
        let mut mlpin_tensors: Vec<Tensor<3>> = Vec::new();
        let mut gap_tensors: Vec<Tensor<3>> = Vec::new();

        for st in steps {
            if st.stage == UnrolledStage::Core && (st.pass_idx as i32) != last_pass {
                if last_pass >= 0 {
                    s_prev_s = Some(h_s.clone());
                    s_prev_t = Some(h_t.clone());
                    prev_s = std::mem::take(&mut curr_s);
                    prev_t = std::mem::take(&mut curr_t);
                    if let Some(ref hr) = h_sum_res {
                        s_prev_res = Some(hr.clone());
                        prev_res = std::mem::take(&mut curr_res);
                    }
                }
                curr_s.clear();
                curr_t.clear();
                curr_res.clear();
                last_pass = st.pass_idx as i32;
            }

            let need_p1 = st.stage == UnrolledStage::Core && st.pass_idx >= 1;
            let anc_hyb = if need_p1 && st.core_offset == 0 {
                Some(hybridize(
                    anchor_s.as_ref().expect("anchor_s"),
                    anchor_t.as_ref().expect("anchor_t"),
                ))
            } else {
                None
            };
            let sp_hyb = if need_p1 && st.core_offset == 0 {
                Some(hybridize(
                    s_prev_s.as_ref().expect("s_prev_s"),
                    s_prev_t.as_ref().expect("s_prev_t"),
                ))
            } else {
                None
            };
            let po_hyb = if need_p1 && use_mixer {
                let c_off = st.core_offset as usize;
                Some(hybridize(&prev_s[c_off], &prev_t[c_off]))
            } else {
                None
            };
            let po_s = (need_p1 && use_mixer).then(|| &prev_s[st.core_offset as usize]);
            let po_t = (need_p1 && use_mixer).then(|| &prev_t[st.core_offset as usize]);

            let h_hyb_in = hybridize(&h_s, &h_t);
            let mut cap = MlpInCapture {
                start: cut_s,
                tensor: None,
            };
            let capture_this = target_set.contains(&st.step_idx);
            let h_hyb_out = self.run_unrolled_step(
                st,
                h_hyb_in,
                anc_hyb.as_ref(),
                sp_hyb.as_ref(),
                po_hyb.as_ref(),
                false,
                capture_this.then_some(&mut cap),
            )?;

            h_s = self.run_unrolled_step(
                st,
                h_s,
                anchor_s.as_ref(),
                s_prev_s.as_ref(),
                po_s,
                false,
                None,
            )?;
            h_t = self.run_unrolled_step(
                st,
                h_t,
                anchor_t.as_ref(),
                s_prev_t.as_ref(),
                po_t,
                false,
                None,
            )?;

            let g_res_tensor = h_t
                .clone()
                .slice([0..1, cut_t..t_t, 0..h])
                .cast(FloatDType::F32)
                - h_hyb_out
                    .slice([0..1, cut_s..t_s, 0..h])
                    .cast(FloatDType::F32);

            // Queue captured GPU tensors across all unrolled steps without flushing the command
            // queue; perform a single batched readback after the loop.
            if capture_this {
                if let Some(u_t) = cap.tensor.take() {
                    captured_steps.push(st.step_idx);
                    mlpin_tensors.push(u_t);
                    gap_tensors.push(g_res_tensor.clone());
                }
            }

            if let Some(hr_in) = h_sum_res.take() {
                let po_r = (need_p1 && use_mixer).then(|| &prev_res[st.core_offset as usize]);
                let hr_step = self.run_unrolled_step(
                    st,
                    hr_in,
                    anchor_res.as_ref(),
                    s_prev_res.as_ref(),
                    po_r,
                    false,
                    None,
                )?;
                let hr_dtype = hr_step.dtype();
                let patched_suffix = (hr_step
                    .clone()
                    .slice([0..1, cut_s..t_s, 0..h])
                    .cast(FloatDType::F32)
                    + g_res_tensor)
                    .cast(hr_dtype);
                let hr_next = if cut_s == 0 {
                    patched_suffix
                } else {
                    Tensor::cat(
                        vec![hr_step.slice([0..1, 0..cut_s, 0..h]), patched_suffix],
                        1,
                    )
                };
                if st.stage == UnrolledStage::Prelude
                    && core_start > 0
                    && st.layer_idx == core_start - 1
                {
                    anchor_res = Some(hr_next.clone());
                }
                if st.stage == UnrolledStage::Core && depth > 1 && use_mixer {
                    curr_res.push(hr_next.clone());
                }
                h_sum_res = Some(hr_next);
            }

            if st.stage == UnrolledStage::Prelude
                && core_start > 0
                && st.layer_idx == core_start - 1
            {
                anchor_s = Some(h_s.clone());
                anchor_t = Some(h_t.clone());
            }
            if st.stage == UnrolledStage::Core && depth > 1 && use_mixer {
                curr_s.push(h_s.clone());
                curr_t.push(h_t.clone());
            }
        }

        let mut mlpin_by_step: HashMap<usize, Vec<f32>> =
            HashMap::with_capacity(captured_steps.len());
        let mut gap_by_step: HashMap<usize, Vec<f32>> =
            HashMap::with_capacity(captured_steps.len());
        if !captured_steps.is_empty() {
            let chunk_elems = stream_len * h;
            let all_mlpin = Tensor::cat(mlpin_tensors, 0)
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read batched mlpin tensors: {e}")))?;
            let all_gaps = Tensor::cat(gap_tensors, 0)
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read batched gap tensors: {e}")))?;
            for (i, &sid) in captured_steps.iter().enumerate() {
                let off = i * chunk_elems;
                mlpin_by_step.insert(sid, all_mlpin[off..off + chunk_elems].to_vec());
                gap_by_step.insert(sid, all_gaps[off..off + chunk_elems].to_vec());
            }
        }

        let exact_max_abs_diff = if let Some(hr) = h_sum_res {
            let diff = (hr.slice([0..1, cut_s..t_s, 0..h]).cast(FloatDType::F32)
                - h_t.slice([0..1, cut_t..t_t, 0..h]).cast(FloatDType::F32))
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read exactness diff: {e}")))?;
            diff.into_iter().next()
        } else {
            None
        };

        Ok(ReGapPairCapture {
            stream_len,
            tail_len: tail,
            mlpin_by_step,
            gap_by_step,
            exact_max_abs_diff,
        })
    }

    /// Capture per-step MLP input activations and 3-class route labels (`0=ctx, 1=routed, 2=unrouted`)
    /// on the frozen base graph (`use_rekey = false`).
    pub fn capture_route_inputs(
        &self,
        embeds: Tensor<3>,
        prompt_len: usize,
        tail_positions: usize,
        is_routed: bool,
        target_steps: &[usize],
    ) -> Result<RouteKeyCapture> {
        let [b, total, h] = embeds.dims();
        if b != 1 || total == 0 || h != self.config.hidden_size || prompt_len > total {
            return Err(Error::Inference(
                "invalid route-capture embedding shape".into(),
            ));
        }
        let tail = tail_positions.min(prompt_len).max(1);
        let cut = prompt_len - tail;
        let stream_cls: u8 = if is_routed { 1 } else { 2 };
        let mut classes = vec![0u8; total];
        for c in &mut classes[cut..total] {
            *c = stream_cls;
        }

        let target_set: HashSet<usize> = target_steps.iter().copied().collect();
        let steps = self.unrolled_steps();
        let depth = self.active_depth();
        let use_mixer = self
            .loop_adapter
            .as_ref()
            .is_some_and(|a| a.config.use_cross_pass_mixer);
        let core_start = self
            .loop_adapter
            .as_ref()
            .map_or(0, |a| a.config.core_start);

        let mut x = embeds;
        let mut anchor: Option<Tensor<3>> = None;
        let mut s_prev: Option<Tensor<3>> = None;
        let mut prev_outs: Vec<Tensor<3>> = Vec::new();
        let mut curr_outs: Vec<Tensor<3>> = Vec::new();
        let mut last_pass: i32 = -1;
        let mut captured_steps: Vec<usize> = Vec::new();
        let mut mlpin_tensors: Vec<Tensor<3>> = Vec::new();

        for st in steps {
            if st.stage == UnrolledStage::Core && (st.pass_idx as i32) != last_pass {
                if last_pass >= 0 {
                    s_prev = Some(x.clone());
                    prev_outs = std::mem::take(&mut curr_outs);
                }
                curr_outs.clear();
                last_pass = st.pass_idx as i32;
            }
            let need_p1 = st.stage == UnrolledStage::Core && st.pass_idx >= 1;
            let po = (need_p1 && use_mixer).then(|| &prev_outs[st.core_offset as usize]);
            let mut cap = MlpInCapture {
                start: 0,
                tensor: None,
            };
            let capture_this = target_set.contains(&st.step_idx);
            x = self.run_unrolled_step(
                st,
                x,
                anchor.as_ref(),
                s_prev.as_ref(),
                po,
                false,
                capture_this.then_some(&mut cap),
            )?;
            if capture_this {
                if let Some(u_t) = cap.tensor.take() {
                    captured_steps.push(st.step_idx);
                    mlpin_tensors.push(u_t);
                }
            }
            if st.stage == UnrolledStage::Prelude
                && core_start > 0
                && st.layer_idx == core_start - 1
            {
                anchor = Some(x.clone());
            }
            if st.stage == UnrolledStage::Core && depth > 1 && use_mixer {
                curr_outs.push(x.clone());
            }
        }
        let mut mlpin_by_step: HashMap<usize, Vec<f32>> =
            HashMap::with_capacity(captured_steps.len());
        if !captured_steps.is_empty() {
            let chunk_elems = total * h;
            let all_mlpin = Tensor::cat(mlpin_tensors, 0)
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read batched route mlpin: {e}")))?;
            for (i, &sid) in captured_steps.iter().enumerate() {
                let off = i * chunk_elems;
                mlpin_by_step.insert(sid, all_mlpin[off..off + chunk_elems].to_vec());
            }
        }
        Ok(RouteKeyCapture {
            total_tokens: total,
            classes,
            mlpin_by_step,
        })
    }

    /// Forward `embeds` with the active adapters and return FP32 log-probabilities `[count, vocab]`
    /// directly on the active GPU/CPU device (avoiding multi-MB vocab downloads for KL line search).
    pub fn forward_embeddings_logp_tensor(
        &self,
        embeds: Tensor<3>,
        start_pos: usize,
    ) -> Result<Tensor<2>> {
        let [b, total, width] = embeds.dims();
        if b != 1 || start_pos >= total || width != self.config.hidden_size {
            return Err(Error::Inference("invalid logp slice bounds".into()));
        }
        let hidden = self.forward_embeddings(embeds, &mut self.new_cache())?;
        let count = total - start_pos;
        let sub = hidden.slice([0..1, start_pos..total, 0..width]);
        let logits = self.logits(sub).reshape([count, self.config.vocab_size]);
        Ok(log_softmax(logits.cast(FloatDType::F32), 1))
    }

    /// Forward `embeds` with the active adapters and return FP32 log-probabilities `[count, vocab]`
    /// for positions `start_pos..total_len` (used for held-out KL line search).
    pub fn forward_embeddings_logp(
        &self,
        embeds: Tensor<3>,
        start_pos: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let lp_t = self.forward_embeddings_logp_tensor(embeds, start_pos)?;
        let [count, vocab] = lp_t.dims();
        let lp = lp_t
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read logp: {e}")))?;
        Ok((lp, count, vocab))
    }
}

/// Compute mean KL(teacher || student) directly on GPU from two `[rows, vocab]` FP32 log-prob
/// tensors, reading back only a single scalar float instead of transferring full-vocab arrays.
pub fn mean_kl_logp_tensors(teacher_logp: &Tensor<2>, student_logp: &Tensor<2>) -> Result<f64> {
    let [rt, vt] = teacher_logp.dims();
    let [rs, vs] = student_logp.dims();
    let r = rt.min(rs);
    let v = vt.min(vs);
    if r == 0 || v == 0 {
        return Ok(0.0);
    }
    let t = teacher_logp.clone().slice([0..r, 0..v]);
    let s = student_logp.clone().slice([0..r, 0..v]);
    let kl = (t.clone().exp() * (t - s)).sum_dim(1).clamp_min(0.0).mean();
    let val = kl
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| Error::Inference(format!("read gpu kl scalar: {e}")))?[0];
    Ok(f64::from(val))
}
