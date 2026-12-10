//! Local prompt rewriter and pure-text completer backed by `Qwen-Image/text_encoder`
//! (plus lazy-loaded `Vision` for `edit` tasks with reference images).

use super::{RewriteOutcome, Rewriter, TaskProfile, build_messages};
use crate::{
    Error, Precision, Progress, Result, check_cancel,
    config::{self, EncoderConfig, VisionConfig},
    reference,
    text::{
        DEFAULT_EOS_TOKEN_IDS, DEFAULT_LOCAL_MAX_NEW_TOKENS, GenerateOptions, GenerationOutput,
        TextEncoder,
    },
    vision::Vision,
};
use burn::tensor::{Device, Tensor, TensorData};
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

/// Default reference-image resolution used when encoding `edit` sources for
/// local prompt rewrite (`512` gives 256 visual tokens for a 1:1 image).
pub const DEFAULT_REWRITE_REFERENCE_RESOLUTION: usize = 512;

/// Read-only check for whether `root` contains a `Qwen-Image/text_encoder`
/// checkpoint usable for local prompt rewrite / TTS prompt enhancement.
pub fn checkpoint_has_text_encoder(root: &Path) -> bool {
    let text_dir = root.join("text_encoder");
    text_dir.join("config.json").is_file()
        && root.join("processor/tokenizer.json").is_file()
        && (text_dir.join("model.safetensors").is_file()
            || text_dir.join("model.safetensors.index.json").is_file())
}

/// Standalone local rewriter & text completer owning `Qwen-Image/text_encoder`
/// and a lazily loaded `Vision` tower (without loading DiT or VAE).
pub struct LocalRewriter {
    text: TextEncoder,
    vision: Option<Vision>,
    vision_config: VisionConfig,
    root: Option<PathBuf>,
    precision: Precision,
    device: Device,
    max_new_tokens: usize,
    reference_resolution: usize,
    eos_token_ids: Vec<u32>,
}

impl LocalRewriter {
    /// Load only `text_encoder` (+ `lm_head.weight`) from a `Qwen-Image-2.1-Turbo`
    /// directory. `Vision` stays unloaded until the first `TaskProfile::Edit` call.
    pub fn load(
        root: &Path,
        precision: Precision,
        device: &Device,
        cancel: &AtomicBool,
        mut progress: impl FnMut(Progress),
    ) -> Result<Self> {
        check_cancel(cancel)?;
        let encoder: EncoderConfig = config::read(root.join("text_encoder/config.json"))?;
        let mut text = TextEncoder::load(
            root,
            encoder.text_config,
            precision,
            device,
            cancel,
            &mut progress,
        )?;
        text.ensure_lm_head(cancel)?;
        Ok(Self::from_parts(
            text,
            None,
            encoder.vision_config,
            Some(root.to_path_buf()),
            precision,
            device.clone(),
        ))
    }

    pub fn from_parts(
        text: TextEncoder,
        vision: Option<Vision>,
        vision_config: VisionConfig,
        root: Option<PathBuf>,
        precision: Precision,
        device: Device,
    ) -> Self {
        Self {
            text,
            vision,
            vision_config,
            root,
            precision,
            device,
            max_new_tokens: DEFAULT_LOCAL_MAX_NEW_TOKENS,
            reference_resolution: DEFAULT_REWRITE_REFERENCE_RESOLUTION,
            eos_token_ids: DEFAULT_EOS_TOKEN_IDS.to_vec(),
        }
    }

    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens.max(1);
        self
    }

    pub fn with_reference_resolution(mut self, resolution: usize) -> Result<Self> {
        if !(256..=1024).contains(&resolution) || !resolution.is_multiple_of(32) {
            return Err(Error::Config(
                "参考图分辨率须为 256–1024 内 32 的倍数".into(),
            ));
        }
        self.reference_resolution = resolution;
        Ok(self)
    }

    pub fn with_eos_token_ids(mut self, eos_token_ids: Vec<u32>) -> Self {
        self.eos_token_ids = eos_token_ids;
        self
    }

    pub fn text_encoder(&self) -> &TextEncoder {
        &self.text
    }

    pub fn text_encoder_mut(&mut self) -> &mut TextEncoder {
        &mut self.text
    }

    pub fn options_for(&self, profile: TaskProfile) -> GenerateOptions {
        let s = profile.sampling();
        GenerateOptions {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            min_p: s.min_p,
            presence_penalty: s.presence_penalty,
            max_new_tokens: s.max_new_tokens.min(self.max_new_tokens),
            seed: s.seed,
            eos_token_ids: self.eos_token_ids.clone(),
        }
    }

    /// Run one prompt rewrite (`t2i` or multimodal `edit`) and return both the
    /// parsed [`RewriteOutcome`] and raw [`GenerationOutput`] timing/token stats.
    pub fn rewrite_detailed(
        &mut self,
        profile: TaskProfile,
        prompt: &str,
        images: &[PathBuf],
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
    ) -> Result<(RewriteOutcome, GenerationOutput)> {
        let options = self.options_for(profile);
        self.rewrite_with_options(profile, prompt, images, &options, cancel, progress)
    }

    /// Run one prompt rewrite with explicit [`GenerateOptions`] (e.g. custom
    /// temperature/top_p/max_new_tokens or seed).
    pub fn rewrite_with_options(
        &mut self,
        profile: TaskProfile,
        prompt: &str,
        images: &[PathBuf],
        options: &GenerateOptions,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(Progress),
    ) -> Result<(RewriteOutcome, GenerationOutput)> {
        rewrite_with_components(
            RewriteComponents {
                text: &mut self.text,
                vision: &mut self.vision,
                vision_config: &self.vision_config,
                root: self.root.as_deref(),
                precision: self.precision,
                device: &self.device,
                reference_resolution: self.reference_resolution,
            },
            RewriteRequest {
                profile,
                prompt,
                images,
                options,
            },
            cancel,
            progress,
        )
    }

    /// Pure-text chat completion entry usable by TTS prompt enhancement when
    /// local `Qwen-Image` weights exist on disk.
    pub fn complete_text(
        &mut self,
        system: &str,
        user: &str,
        options: &GenerateOptions,
        cancel: &AtomicBool,
    ) -> Result<GenerationOutput> {
        self.text.complete_text(system, user, options, cancel)
    }
}

impl Rewriter for LocalRewriter {
    fn rewrite(
        &mut self,
        profile: TaskProfile,
        prompt: &str,
        images: &[PathBuf],
    ) -> Result<RewriteOutcome> {
        let cancel = AtomicBool::new(false);
        self.rewrite_cancellable(profile, prompt, images, &cancel)
    }

    fn rewrite_cancellable(
        &mut self,
        profile: TaskProfile,
        prompt: &str,
        images: &[PathBuf],
        cancel: &AtomicBool,
    ) -> Result<RewriteOutcome> {
        self.rewrite_detailed(profile, prompt, images, cancel, &mut |_| {})
            .map(|(outcome, _)| outcome)
    }
}

pub(crate) struct RewriteComponents<'a> {
    pub text: &'a mut TextEncoder,
    pub vision: &'a mut Option<Vision>,
    pub vision_config: &'a VisionConfig,
    pub root: Option<&'a Path>,
    pub precision: Precision,
    pub device: &'a Device,
    pub reference_resolution: usize,
}

pub(crate) struct RewriteRequest<'a> {
    pub profile: TaskProfile,
    pub prompt: &'a str,
    pub images: &'a [PathBuf],
    pub options: &'a GenerateOptions,
}

pub(crate) fn rewrite_with_components(
    components: RewriteComponents<'_>,
    request: RewriteRequest<'_>,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(Progress),
) -> Result<(RewriteOutcome, GenerationOutput)> {
    let RewriteComponents {
        text,
        vision,
        vision_config,
        root,
        precision,
        device,
        reference_resolution,
    } = components;
    let RewriteRequest {
        profile,
        prompt,
        images,
        options,
    } = request;
    check_cancel(cancel)?;
    options.validate()?;
    let _messages = build_messages(profile, prompt, images)?;
    let mut features = Vec::with_capacity(images.len());
    let mut grids = Vec::with_capacity(images.len());
    if !images.is_empty() {
        let prepared = images
            .iter()
            .map(|path| {
                check_cancel(cancel)?;
                reference::prepare(&reference::open(path)?, reference_resolution, cancel)
            })
            .collect::<Result<Vec<_>>>()?;
        if vision.is_none() {
            let root = root.ok_or_else(|| {
                Error::Config("未关联模型目录，无法加载视觉编码器以改写编辑指令".into())
            })?;
            *vision = Some(Vision::load(
                root,
                vision_config.clone(),
                precision,
                device,
                cancel,
                progress,
            )?);
        }
        let vision_ref = vision.as_ref().expect("vision loaded");
        for (i, image) in prepared.into_iter().enumerate() {
            check_cancel(cancel)?;
            progress(Progress {
                stage: "reference",
                current: i + 1,
                total: images.len(),
            });
            let h = image.grid_height;
            let w = image.grid_width;
            let patches =
                Tensor::<3>::from_data(TensorData::new(image.patches, [1, h * w, 1536]), device)
                    .cast(precision.dtype());
            let feature = vision_ref.encode(patches, h, w, cancel, progress, &mut |_, _| Ok(()))?;
            grids.push((feature.height, feature.width));
            features.push(feature);
        }
    }
    let layout = text.layout_chat(profile.system_prompt(), prompt, &grids)?;
    let output = text.generate_multimodal(&layout, &features, options, cancel, progress)?;
    let outcome = RewriteOutcome::from_decoded(profile, &output.text);
    Ok((outcome, output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{TextConfig, VisionConfig};
    use crate::rewrite::{RatioDecision, Rewriter, TaskProfile};
    use crate::text::{GenerateOptions, SamplerRng, TextEncoder};
    use burn::tensor::{Device, Tensor, TensorData};
    use omni_r2t2::{Precision, weights::WeightSource};
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;

    struct MemWeights(HashMap<String, (Vec<usize>, Vec<f32>)>);

    impl MemWeights {
        fn insert(&mut self, name: impl Into<String>, shape: Vec<usize>, values: Vec<f32>) {
            self.0.insert(name.into(), (shape, values));
        }
    }

    impl WeightSource for MemWeights {
        fn contains(&self, name: &str) -> bool {
            self.0.contains_key(name)
        }
        fn tensor<const D: usize>(
            &self,
            name: &str,
            shape: [usize; D],
            precision: Precision,
            device: &Device,
        ) -> omni_r2t2::Result<Tensor<D>> {
            let (s, v) = self
                .0
                .get(name)
                .ok_or_else(|| omni_r2t2::Error::Checkpoint(format!("missing {name}")))?;
            assert_eq!(s.as_slice(), &shape);
            Ok(
                Tensor::<D>::from_data(TensorData::new(v.clone(), shape), device)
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
            let (s, v) = self
                .0
                .get(name)
                .ok_or_else(|| omni_r2t2::Error::Checkpoint(format!("missing {name}")))?;
            assert_eq!(s.as_slice(), &shape);
            Ok(Tensor::<2>::from_data(
                TensorData::new(
                    v[start * shape[1]..end * shape[1]].to_vec(),
                    [end - start, shape[1]],
                ),
                device,
            )
            .cast(precision.dtype()))
        }
    }

    fn json_test_tokenizer() -> tokenizers::Tokenizer {
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 6, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 7, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 8, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 9, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 10, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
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
                    "prompt": 4,
                    "{\"rewritten_prompt\":\"A_red_teapot\",\"wh_ratio\":\"3:2\"}": 5
                },
                "unk_token": "<unk>"
            }
        });
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap()
    }

    fn build_deterministic_local_rewriter() -> LocalRewriter {
        let tok = json_test_tokenizer();
        let image_token_id = tok.token_to_id("<|image_pad|>").unwrap();
        let vocab_size = tok.get_vocab_size(true);
        let c = TextConfig {
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            vocab_size,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
        };
        let mut w = MemWeights(HashMap::new());
        let base = "model.language_model";
        // Embedding: every token maps to [1, 1, ..., 1] except token 5 (the JSON token),
        // which maps to [-1, -1, ..., -1], so after emitting token 5 the next step emits EOS (id 7).
        let mut embed = vec![1.0f32; c.vocab_size * c.hidden_size];
        for d in 0..c.hidden_size {
            embed[5 * c.hidden_size + d] = -1.0;
        }
        w.insert(
            format!("{base}.embed_tokens.weight"),
            vec![c.vocab_size, c.hidden_size],
            embed,
        );
        let p = format!("{base}.layers.0");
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
        // Zero attention/MLP projections -> residual passes input embedding directly through!
        w.insert(
            format!("{p}.self_attn.q_proj.weight"),
            vec![c.hidden_size, c.hidden_size],
            vec![0.0; c.hidden_size * c.hidden_size],
        );
        w.insert(
            format!("{p}.self_attn.k_proj.weight"),
            vec![c.num_key_value_heads * c.head_dim, c.hidden_size],
            vec![0.0; c.num_key_value_heads * c.head_dim * c.hidden_size],
        );
        w.insert(
            format!("{p}.self_attn.v_proj.weight"),
            vec![c.num_key_value_heads * c.head_dim, c.hidden_size],
            vec![0.0; c.num_key_value_heads * c.head_dim * c.hidden_size],
        );
        w.insert(
            format!("{p}.self_attn.o_proj.weight"),
            vec![c.hidden_size, c.hidden_size],
            vec![0.0; c.hidden_size * c.hidden_size],
        );
        w.insert(
            format!("{p}.mlp.gate_proj.weight"),
            vec![c.intermediate_size, c.hidden_size],
            vec![0.0; c.intermediate_size * c.hidden_size],
        );
        w.insert(
            format!("{p}.mlp.up_proj.weight"),
            vec![c.intermediate_size, c.hidden_size],
            vec![0.0; c.intermediate_size * c.hidden_size],
        );
        w.insert(
            format!("{p}.mlp.down_proj.weight"),
            vec![c.hidden_size, c.intermediate_size],
            vec![0.0; c.hidden_size * c.intermediate_size],
        );
        w.insert(
            format!("{base}.norm.weight"),
            vec![c.hidden_size],
            vec![1.0; c.hidden_size],
        );

        // lm_head: row 5 = [+10, ...], row 7 (EOS) = [-10, ...].
        // Prefill last token has hidden = [+1, ...] -> logit[5] = +80, logit[7] = -80 -> emits 5!
        // Next step token 5 has hidden = [-1, ...] -> logit[5] = -80, logit[7] = +80 -> emits 7 (EOS)!
        let mut head = vec![0.0f32; c.vocab_size * c.hidden_size];
        for d in 0..c.hidden_size {
            head[5 * c.hidden_size + d] = 10.0;
            head[7 * c.hidden_size + d] = -10.0;
        }
        w.insert("lm_head.weight", vec![c.vocab_size, c.hidden_size], head);

        let device = Device::flex();
        let cancel = AtomicBool::new(false);
        let mut encoder = TextEncoder::from_weights(
            &w,
            c,
            tok,
            image_token_id,
            Precision::F32,
            &device,
            &cancel,
            &mut |_| {},
        )
        .unwrap();
        encoder.load_lm_head_from_weights(&w, &cancel).unwrap();

        let vision_config = VisionConfig {
            hidden_size: 16,
            intermediate_size: 32,
            out_hidden_size: 8,
            depth: 1,
            num_heads: 2,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            num_position_embeddings: 16,
            deepstack_visual_indexes: vec![0],
        };
        let _ = SamplerRng::new(0);
        LocalRewriter::from_parts(encoder, None, vision_config, None, Precision::F32, device)
            .with_eos_token_ids(vec![7])
    }

    #[test]
    fn local_rewriter_implements_rewriter_contract_and_complete_text() {
        let mut rewriter = build_deterministic_local_rewriter();
        let cancel = AtomicBool::new(false);

        // Contract validation rejects t2i with images, edit without images, and blank prompt.
        assert!(rewriter.rewrite(TaskProfile::T2i, "", &[]).is_err());
        assert!(
            rewriter
                .rewrite(TaskProfile::T2i, "prompt", &[PathBuf::from("a.png")])
                .is_err()
        );
        assert!(rewriter.rewrite(TaskProfile::Edit, "prompt", &[]).is_err());

        // Cancellation returns Error::Cancelled before running inference.
        assert!(matches!(
            rewriter.rewrite_cancellable(TaskProfile::T2i, "prompt", &[], &AtomicBool::new(true)),
            Err(crate::Error::Cancelled)
        ));

        // Successful t2i rewrite parses JSON and resolves RatioDecision.
        let outcome = rewriter.rewrite(TaskProfile::T2i, "prompt", &[]).unwrap();
        assert!(outcome.parse_ok);
        assert_eq!(outcome.task, "t2i");
        assert_eq!(outcome.positive_prompt, "A_red_teapot");
        assert_eq!(outcome.ratio, RatioDecision::WhRatio(3, 2));

        // Pure-text complete_text seam works for TTS enhancement callers.
        let opts = GenerateOptions {
            temperature: 0.0,
            max_new_tokens: 4,
            eos_token_ids: vec![7],
            ..Default::default()
        };
        let out = rewriter
            .complete_text("system", "prompt", &opts, &cancel)
            .unwrap();
        assert_eq!(out.generated_tokens, 1);
        assert!(out.text.contains("A_red_teapot"));
    }
}
