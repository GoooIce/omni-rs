//! Inference-time adapter lifecycle (`LoopLFM3` + `LoopCD-Hidden`, `ReKeyBank`, legacy `ConvLoRA`)
//! and looped forward execution.
use super::{
    NEXT_MODEL, TextModel,
    cache::{CacheStorage, TextCache},
    layer::{Layer, MergedLayerLinears, Operator},
    ops::{ConvLoRA, ShortConv},
};
use crate::{
    loop_adapter::{
        LoadedLoopAdapter, LoopAdapterConfig, LoopCdRef, LoopRuntimeOptions, loop_cd_hidden,
    },
    rekey::{LoadedReKeyBank, UnrolledStep, unrolled_steps},
};
use burn::tensor::{FloatDType, Tensor, TensorData};
use omni_r2t2::{
    Error, Result,
    tensor::{self, Linear},
};
use std::{path::Path, sync::atomic::Ordering};

impl TextModel {
    pub(super) fn has_any_conv_lora(&self) -> bool {
        self.layers.iter().any(|layer| {
            matches!(
                &layer.operator,
                Operator::Conv(ShortConv { lora: Some(_), .. })
            )
        })
    }

    /// Load and attach a validated `loop-lfm3-v1` adapter directory.
    /// Mutually exclusive with speech `ConvLoRA`; invalidates all existing caches.
    pub fn install_loop_adapter_from_dir(
        &mut self,
        directory: &Path,
        runtime_override: Option<LoopRuntimeOptions>,
    ) -> Result<()> {
        if self.has_any_conv_lora() {
            return Err(Error::Config(
                "cannot install loop adapter while a speech ConvLoRA is active".into(),
            ));
        }
        let adapter =
            LoadedLoopAdapter::load(directory, &self.config, runtime_override, &self.device)?;
        self.install_loop_adapter(adapter)
    }

    fn rebuild_merged_loop_weights(&mut self) {
        self.merged_core_passes.clear();
        self.merged_coda.clear();
        let Some(adapter) = &self.loop_adapter else {
            return;
        };
        let depth = adapter.runtime.depth;
        if depth < 2 {
            return;
        }
        let cs = adapter.config.core_start;
        let ce = adapter.config.core_end;
        // Pre-merge Core LoRA weights for T=2 (1 extra copy of core layers) or small models;
        // Coda LoRA is depth-independent for all depth >= 2.
        if depth == 2 || self.config.hidden_size < 1024 {
            for p in 1..depth {
                let p_idx = p - 1;
                let rem_idx = depth - 1 - p;
                let pass_merged: Vec<MergedLayerLinears> = self.layers[cs..ce]
                    .iter()
                    .enumerate()
                    .map(|(idx, layer)| {
                        layer.build_merged_linears(&adapter.core_loras[idx], Some((p_idx, rem_idx)))
                    })
                    .collect();
                self.merged_core_passes.push(pass_merged);
            }
        }
        self.merged_coda = self.layers[ce..]
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                adapter.coda_loras[idx]
                    .as_ref()
                    .map(|lora| layer.build_merged_linears(lora, None))
            })
            .collect();
    }

    /// Attach an already-validated `LoadedLoopAdapter` and invalidate prior caches.
    pub fn install_loop_adapter(&mut self, adapter: LoadedLoopAdapter) -> Result<()> {
        if self.has_any_conv_lora() {
            return Err(Error::Config(
                "cannot install loop adapter while a speech ConvLoRA is active".into(),
            ));
        }
        adapter.config.validate(&self.config)?;
        adapter.runtime.validate()?;
        if let Some(bank) = &self.rekey_bank {
            bank.config
                .validate(&self.config, Some(&adapter.config), adapter.runtime.depth)?;
        }
        self.loop_adapter = Some(adapter);
        self.rebuild_merged_loop_weights();
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Update loop inference controls (depth, LoopCD, anchor_only) and invalidate prior caches.
    pub fn set_loop_runtime(&mut self, runtime: LoopRuntimeOptions) -> Result<()> {
        runtime.validate()?;
        let adapter = self
            .loop_adapter
            .as_ref()
            .ok_or_else(|| Error::Config("no loop adapter is installed".into()))?;
        if let Some(bank) = &self.rekey_bank {
            bank.config
                .validate(&self.config, Some(&adapter.config), runtime.depth)?;
        }
        let adapter = self
            .loop_adapter
            .as_mut()
            .ok_or_else(|| Error::Config("no loop adapter is installed".into()))?;
        adapter.runtime = runtime;
        self.rebuild_merged_loop_weights();
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Remove the installed loop adapter, restoring the stock 24-layer path and invalidating caches.
    pub fn clear_loop_adapter(&mut self) {
        if self.loop_adapter.take().is_some() {
            self.merged_core_passes.clear();
            self.merged_coda.clear();
            self.rekey_bank = None;
            self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn loop_runtime(&self) -> Option<LoopRuntimeOptions> {
        self.loop_adapter.as_ref().map(|a| a.runtime)
    }

    pub fn loop_adapter_config(&self) -> Option<&LoopAdapterConfig> {
        self.loop_adapter.as_ref().map(|a| &a.config)
    }

    pub fn active_depth(&self) -> usize {
        self.loop_adapter.as_ref().map_or(1, |a| a.runtime.depth)
    }

    pub fn unrolled_steps(&self) -> Vec<UnrolledStep> {
        if let Some(adapter) = &self.loop_adapter {
            unrolled_steps(
                self.config.num_hidden_layers,
                adapter.config.core_start,
                adapter.config.core_end,
                adapter.runtime.depth,
            )
        } else {
            unrolled_steps(self.config.num_hidden_layers, 0, 0, 1)
        }
    }

    /// Load and attach a validated `rekey-lfm3-v1` residual key bank directory.
    /// Composes with `loop-lfm3-v1`; mutually exclusive with legacy speech `ConvLoRA`.
    pub fn install_rekey_bank_from_dir(&mut self, directory: &Path) -> Result<()> {
        if self.has_any_conv_lora() {
            return Err(Error::Config(
                "cannot install rekey bank while a speech ConvLoRA is active".into(),
            ));
        }
        let bank = LoadedReKeyBank::load(
            directory,
            &self.config,
            self.loop_adapter.as_ref().map(|a| &a.config),
            self.active_depth(),
            &self.device,
        )?;
        self.install_rekey_bank(bank)
    }

    /// Attach an already-validated device-resident `LoadedReKeyBank`.
    pub fn install_rekey_bank(&mut self, bank: LoadedReKeyBank) -> Result<()> {
        if self.has_any_conv_lora() {
            return Err(Error::Config(
                "cannot install rekey bank while a speech ConvLoRA is active".into(),
            ));
        }
        bank.config.validate(
            &self.config,
            self.loop_adapter.as_ref().map(|a| &a.config),
            self.active_depth(),
        )?;
        self.rekey_bank = Some(bank);
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Fast scalar gamma override for held-out KL line search without re-uploading weights.
    pub fn set_rekey_gamma(&mut self, gamma: f32) -> Result<()> {
        if !gamma.is_finite() {
            return Err(Error::Config("rekey gamma must be finite".into()));
        }
        let bank = self
            .rekey_bank
            .as_mut()
            .ok_or_else(|| Error::Config("no rekey bank is installed".into()))?;
        bank.gamma = gamma;
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Remove any active `rekey-lfm3-v1` bank and invalidate caches.
    pub fn clear_rekey_bank(&mut self) {
        if self.rekey_bank.take().is_some() {
            self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn rekey_bank(&self) -> Option<&LoadedReKeyBank> {
        self.rekey_bank.as_ref()
    }

    /// Install explicitly supplied low-rank weights at a conversation boundary.
    /// Callers must verify provenance and their candidate gate before invoking this method.
    pub fn install_conv_lora(
        &mut self,
        layer: usize,
        rank: usize,
        a: &[f32],
        b: &[f32],
    ) -> Result<()> {
        let width = self.config.hidden_size;
        if rank == 0
            || rank > 64
            || rank > width
            || width.checked_mul(rank) != Some(a.len())
            || a.len() != b.len()
            || a.iter().chain(b).any(|value| !value.is_finite())
        {
            return Err(Error::Config(
                "invalid convolution LoRA dimensions or values".into(),
            ));
        }
        let Some(Layer {
            operator: Operator::Conv(conv),
            ..
        }) = self.layers.get_mut(layer)
        else {
            return Err(Error::Config(
                "LoRA target must be a convolution layer".into(),
            ));
        };
        let device = conv.weight.device();
        let left = Tensor::<2>::from_data(TensorData::new(a.to_vec(), [rank, width]), &device);
        let right = Tensor::<2>::from_data(TensorData::new(b.to_vec(), [width, rank]), &device);
        self.set_conv_lora_tensors(layer, left, right)
    }

    pub(super) fn set_conv_lora_tensors(
        &mut self,
        layer: usize,
        left: Tensor<2>,
        right: Tensor<2>,
    ) -> Result<()> {
        if self.loop_adapter.is_some() || self.rekey_bank.is_some() {
            return Err(Error::Config(
                "cannot install speech ConvLoRA while a loop adapter or rekey bank is active"
                    .into(),
            ));
        }
        let [rank, width] = left.dims();
        if width != self.config.hidden_size
            || rank == 0
            || rank > 64
            || rank > width
            || right.dims() != [width, rank]
        {
            return Err(Error::Config("invalid convolution LoRA dimensions".into()));
        }
        let Some(Layer {
            operator: Operator::Conv(conv),
            ..
        }) = self.layers.get_mut(layer)
        else {
            return Err(Error::Config(
                "LoRA target must be a convolution layer".into(),
            ));
        };
        let device = conv.weight.device();
        if left.device() != device || right.device() != device {
            return Err(Error::Config(
                "LoRA tensors must be on the model device".into(),
            ));
        }
        let left = left.cast(FloatDType::F32);
        let right = right.cast(FloatDType::F32);
        for tensor in [&left, &right] {
            let values = tensor
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|error| Error::Inference(format!("LoRA tensor readback: {error}")))?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(Error::Config("non-finite convolution LoRA tensor".into()));
            }
        }
        conv.lora = Some(ConvLoRA {
            a: Linear::from_parts(left, None),
            b: Linear::from_parts(right, None),
        });
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Restore the base layer and invalidate caches from the previous weights.
    pub fn clear_conv_lora(&mut self, layer: usize) -> Result<()> {
        let Some(Layer {
            operator: Operator::Conv(conv),
            ..
        }) = self.layers.get_mut(layer)
        else {
            return Err(Error::Config(
                "LoRA target must be a convolution layer".into(),
            ));
        };
        if conv.lora.take().is_some() {
            self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    pub(super) fn forward_looped(
        &self,
        adapter: &LoadedLoopAdapter,
        mut x: Tensor<3>,
        cache: &mut TextCache,
    ) -> Result<Tensor<3>> {
        let [_, n, _] = x.dims();
        let CacheStorage::Looped {
            prelude,
            core_passes,
            coda,
        } = &mut cache.storage
        else {
            return Err(Error::Inference(
                "text cache layout does not match loop adapter".into(),
            ));
        };
        let cs = adapter.config.core_start;
        let ce = adapter.config.core_end;
        let depth = adapter.runtime.depth;
        if core_passes.len() < depth {
            return Err(Error::Inference(
                "text cache has fewer pass slots than active loop depth".into(),
            ));
        }
        let pos = cache.length;
        let use_mixer = adapter.config.use_cross_pass_mixer;
        let anchor_only = adapter.runtime.anchor_only;

        // 1. Prelude (stock, frozen + optional ReKeyBank)
        let rk = self.rekey_bank.as_ref();
        for (idx, (layer, state)) in self.layers[..cs].iter().zip(prelude.iter_mut()).enumerate() {
            let step_rk = rk.map(|b| (b, idx));
            x = layer.forward_with_adapters(x, state, pos, true, None, None, None, step_rk);
        }
        let anchor = x.clone();

        // 2. Core pass 0 (stock, frozen; no LoRA or CrossPassMixer + optional ReKeyBank)
        let core_len = ce - cs;
        let mut prev_layer_outs =
            Vec::with_capacity(if depth > 1 && use_mixer { core_len } else { 0 });
        for (idx, (layer, state)) in self.layers[cs..ce]
            .iter()
            .zip(core_passes[0].iter_mut())
            .enumerate()
        {
            let step_rk = rk.map(|b| (b, cs + idx));
            x = layer.forward_with_adapters(x, state, pos, true, None, None, None, step_rk);
            if depth > 1 && use_mixer {
                prev_layer_outs.push(x.clone());
            }
        }
        let s_first = x.clone();
        let mut s_prev = x;
        let mut s_prev_prev = s_prev.clone();

        // 3. Core passes p = 1..depth
        for p in 1..depth {
            let p_idx = p - 1;
            let rem_idx = depth - 1 - p;
            let mut h =
                adapter
                    .workspace_entry
                    .forward(&anchor, &s_prev, p_idx, rem_idx, anchor_only);
            let mut curr_layer_outs = Vec::with_capacity(if use_mixer { core_len } else { 0 });
            let pass_merged = self.merged_core_passes.get(p_idx);
            for ((idx, layer), state) in self.layers[cs..ce]
                .iter()
                .enumerate()
                .zip(core_passes[p].iter_mut())
            {
                if use_mixer {
                    h = adapter.core_mixers[idx].forward(
                        h,
                        &prev_layer_outs[idx],
                        p_idx,
                        rem_idx,
                        anchor_only,
                    );
                }
                let step_idx = cs + p * core_len + idx;
                let step_rk = rk.map(|b| (b, step_idx));
                let merged = pass_merged.map(|pm| &pm[idx]);
                h = layer.forward_with_adapters(
                    h,
                    state,
                    pos,
                    true,
                    if merged.is_some() {
                        None
                    } else {
                        Some(&adapter.core_loras[idx])
                    },
                    if merged.is_some() {
                        None
                    } else {
                        Some((p_idx, rem_idx))
                    },
                    merged,
                    step_rk,
                );
                if use_mixer {
                    curr_layer_outs.push(h.clone());
                }
            }
            s_prev_prev = s_prev;
            s_prev = h;
            prev_layer_outs = curr_layer_outs;
        }

        // 4. LoopCD-Hidden right before Coda
        let mut x = if depth >= 2 && adapter.runtime.cd_omega != 0.0 {
            let ref_state = match adapter.runtime.cd_ref {
                LoopCdRef::First => s_first,
                LoopCdRef::Prev => s_prev_prev,
            };
            loop_cd_hidden(
                s_prev,
                ref_state,
                adapter.runtime.cd_omega,
                adapter.config.norm_eps,
            )
        } else {
            s_prev
        };

        // 5. Coda (Coda LoRA enabled iff depth >= 2 + optional ReKeyBank)
        let coda_base = cs + depth * core_len;
        for ((idx, layer), state) in self.layers[ce..].iter().enumerate().zip(coda.iter_mut()) {
            let merged = if depth >= 2 {
                self.merged_coda.get(idx).and_then(|m| m.as_ref())
            } else {
                None
            };
            let lora = if depth >= 2 && merged.is_none() {
                adapter.coda_loras[idx].as_ref()
            } else {
                None
            };
            let step_rk = rk.map(|b| (b, coda_base + idx));
            x = layer.forward_with_adapters(x, state, pos, true, lora, None, merged, step_rk);
        }
        cache.length += n;
        let dtype = tensor::dtype(&x);
        Ok(self.final_norm.forward(x, dtype))
    }
}
