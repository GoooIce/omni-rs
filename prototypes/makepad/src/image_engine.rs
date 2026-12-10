use crate::gpu;
use crate::speech_enhancer::{FnTextCompleter, local_tts_generate_options};
use omni_breeze_tts::enhancement::{
    self, CompleteError, Pair as SpeechPair, PromptBudget, Source as SpeechSource,
};
use omni_hub::providers::ExternalProviderTarget;
use omni_qwen_image::rewrite::{
    RewriteOutcome, Rewriter, TaskProfile,
    local::{LocalRewriter, checkpoint_has_text_encoder},
    openai::OpenAiRewriter,
    resolve_canvas,
};
use omni_qwen_image::text::{DEFAULT_LOCAL_MAX_NEW_TOKENS, GenerateOptions, GenerationOutput};
use omni_qwen_image::{Config, Error, GeneratedImage, Model, Options, Progress};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

static SCRATCH_REF_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn scratch_reference_dir() -> PathBuf {
    std::env::temp_dir().join("omni-rs-makepad-edit-refs")
}

/// Allocate a unique, non-overwriting PNG path under `scratch_dir` for the
/// Edit-first "作为参考图继续编辑" loop without touching user files.
pub fn allocate_scratch_reference_path(scratch_dir: &Path) -> omni_qwen_image::Result<PathBuf> {
    std::fs::create_dir_all(scratch_dir)?;
    let pid = std::process::id();
    for _ in 0..32 {
        let seq = SCRATCH_REF_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let candidate = scratch_dir.join(format!("edit-ref-{pid}-{seq}-{nanos}.png"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_) => return Ok(candidate),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Err(Error::Config("无法创建临时参考图文件".into()))
}

pub fn write_scratch_reference_png(
    image: &GeneratedImage,
    scratch_dir: &Path,
) -> omni_qwen_image::Result<PathBuf> {
    let path = allocate_scratch_reference_path(scratch_dir)?;
    if let Err(err) = image.save_png(&path) {
        let _ = std::fs::remove_file(&path);
        return Err(err);
    }
    Ok(path)
}

/// Estimated host/GPU footprint of standalone `Qwen-Image/text_encoder` (8B FP16 + `lm_head`)
/// when loaded without DiT/VAE for local prompt rewrite or TTS prompt enhancement.
pub const LOCAL_REWRITER_ESTIMATED_BYTES: u64 = 17_000_000_000;

pub enum RewriteTarget {
    Local { checkpoint: PathBuf },
    External(ExternalProviderTarget),
}

pub enum Command {
    Load(PathBuf),
    References(Vec<PathBuf>),
    UseGeneratedAsReference(Arc<GeneratedImage>),
    Generate(Options),
    Rewrite {
        prompt: String,
        images: Vec<PathBuf>,
        target: RewriteTarget,
    },
    EnhanceSpeech {
        checkpoint: PathBuf,
        breeze_checkpoint: PathBuf,
        source: SpeechSource,
        prompt: String,
        seed: u64,
    },
}

pub struct ReferencePreview {
    pub paths: Vec<PathBuf>,
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u32>,
}

#[derive(serde::Serialize)]
pub struct Update {
    pub kind: &'static str,
    pub message: String,
    pub progress: f64,
    #[serde(skip)]
    pub image: Option<Arc<GeneratedImage>>,
    #[serde(skip)]
    pub reference: Option<Arc<ReferencePreview>>,
    #[serde(skip)]
    pub rewrite: Option<RewriteOutcome>,
    #[serde(skip)]
    pub rewrite_canvas: Option<(usize, usize)>,
    #[serde(skip)]
    pub enhanced_pair: Option<SpeechPair>,
}
impl Update {
    fn status(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            progress: 0.0,
            image: None,
            reference: None,
            rewrite: None,
            rewrite_canvas: None,
            enhanced_pair: None,
        }
    }
}
impl crate::engine_harness::Event for Update {
    fn lifecycle(kind: crate::engine_harness::Lifecycle, message: String, progress: f64) -> Self {
        let mut update = Self::status(kind.as_str(), message);
        update.progress = progress;
        update
    }
    fn trace(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

pub type Engine = crate::engine_harness::Engine<Worker>;

pub struct Worker {
    device: Option<gpu::Device>,
    model: Option<Model>,
    local_rewriter: Option<(PathBuf, LocalRewriter)>,
}

impl Worker {
    fn ensure_local_rewriter(
        &mut self,
        checkpoint: &Path,
        context: &crate::engine_harness::Context<Update>,
        progress_kind: &'static str,
    ) -> omni_qwen_image::Result<&mut LocalRewriter> {
        if !checkpoint_has_text_encoder(checkpoint) {
            return Err(Error::Config(format!(
                "本地 Qwen-Image/text_encoder 权重不可用（{}）；请先下载或选择 Qwen-Image-2.1-Turbo 目录，或在设置中切换到外部网关",
                checkpoint.display()
            )));
        }
        let matches_loaded = self
            .local_rewriter
            .as_ref()
            .is_some_and(|(path, _)| path == checkpoint);
        if !matches_loaded {
            if self.local_rewriter.take().is_some() {
                context.mark_unloaded();
            }
            context.evict_for_bytes(LOCAL_REWRITER_ESTIMATED_BYTES);
            if context.stop.load(Ordering::Acquire) {
                return Err(Error::Cancelled);
            }
            gpu::initialize();
            let device = self.device.get_or_insert_with(gpu::gpu_device);
            let rewriter = LocalRewriter::load(
                checkpoint,
                gpu::default_precision(),
                device,
                &context.stop,
                |p| {
                    let mut u = Update::status(
                        progress_kind,
                        format!("载入本地文本编码器 · {} / {}", p.current, p.total),
                    );
                    u.progress = 0.6 * p.current as f64 / p.total.max(1) as f64;
                    context.updates.publish(u);
                },
            )
            .map_err(|err| match err {
                Error::Cancelled => Error::Cancelled,
                other => Error::Config(crate::ui_feedback::format_checkpoint_io_error(
                    omni_hub::catalog::CheckpointId::QwenImage21Turbo,
                    checkpoint,
                    &other.to_string(),
                )),
            })?;
            self.local_rewriter = Some((checkpoint.to_path_buf(), rewriter));
            context.mark_resident_bytes(LOCAL_REWRITER_ESTIMATED_BYTES);
        }
        Ok(&mut self.local_rewriter.as_mut().unwrap().1)
    }
}

impl crate::engine_harness::Adapter for Worker {
    type Command = Command;
    type Update = Update;
    type Error = Error;
    const NAME: &'static str = "qwen-image";

    fn uses_model(command: &Command) -> bool {
        !matches!(
            command,
            Command::References(_) | Command::UseGeneratedAsReference(_)
        )
    }
    fn new() -> Self {
        Self {
            device: None,
            model: None,
            local_rewriter: None,
        }
    }
    fn unload(&mut self) {
        self.model = None;
        self.local_rewriter = None;
    }
    fn load_path(command: &Command) -> Option<&Path> {
        if let Command::Load(path) = command {
            Some(path)
        } else {
            None
        }
    }
    fn check_files(path: &Path) -> Result<(), String> {
        crate::model_location::check_checkpoint_ready(
            omni_hub::catalog::CheckpointId::QwenImage21Turbo,
            path,
        )?;
        Config::load(path).map_err(|e| {
            crate::ui_feedback::format_checkpoint_io_error(
                omni_hub::catalog::CheckpointId::QwenImage21Turbo,
                path,
                &e.to_string(),
            )
        })?;
        Ok(())
    }
    fn is_cancelled(error: &Error) -> bool {
        matches!(error, Error::Cancelled)
    }
    fn load(
        &mut self,
        path: &Path,
        context: &crate::engine_harness::Context<Update>,
    ) -> omni_qwen_image::Result<Update> {
        let stop = &context.stop;
        let start = Instant::now();
        let device = self.device.get_or_insert_with(gpu::gpu_device);
        self.model = Some(
            Model::load(&path, gpu::default_precision(), device, &stop, |p| {
                let (offset, weight, label) = match p.stage {
                    "load_text" => (0.0, 0.50, "文本编码器"),
                    "load_dit" => (0.50, 0.46, "图像生成主干"),
                    "load_vae_encoder" => (0.96, 0.02, "图像编码器"),
                    _ => (0.98, 0.02, "图像解码器"),
                };
                context.loading(
                    offset + weight * p.current as f64 / p.total.max(1) as f64,
                    format!("加载{label} · {} / {}", p.current, p.total),
                );
            })
            .map_err(|err| match err {
                Error::Cancelled => Error::Cancelled,
                other => Error::Config(crate::ui_feedback::format_checkpoint_io_error(
                    omni_hub::catalog::CheckpointId::QwenImage21Turbo,
                    path,
                    &other.to_string(),
                )),
            })?,
        );
        let mut ready = Update::status(
            "ready",
            format!(
                "Qwen-Image-2.1-Turbo 已就绪 · FP16 · 加载 {:.1} s",
                start.elapsed().as_secs_f64()
            ),
        );
        ready.progress = 1.0;
        Ok(ready)
    }
    fn run(
        &mut self,
        command: Command,
        context: &crate::engine_harness::Context<Update>,
    ) -> omni_qwen_image::Result<Update> {
        let stop = &context.stop;
        match command {
            Command::Load(_) => unreachable!("load is handled by the harness"),
            Command::References(paths) => {
                use omni_qwen_image::reference;
                if paths.is_empty() || paths.len() > reference::MAX_REFERENCES {
                    return Err(Error::Config("请选择 1–4 张参考图片".into()));
                }
                let mut preview = None;
                for path in &paths {
                    let image = reference::open(path).map_err(|e| {
                        Error::Config(crate::ui_feedback::format_file_io_error(
                            "参考图",
                            path,
                            &e.to_string(),
                        ))
                    })?;
                    reference::dimensions(image.width(), image.height(), 1024)?;
                    if preview.is_none() {
                        preview = Some(render_reference_thumbnail(&image, stop)?);
                    }
                }
                let (width, height, pixels) = preview.unwrap();
                let mut update = Update::status(
                    "reference_ready",
                    format!("已选择 {} 张参考图 · 请填写修改要求", paths.len()),
                );
                update.reference = Some(Arc::new(ReferencePreview {
                    paths,
                    width,
                    height,
                    pixels,
                }));
                Ok(update)
            }
            Command::UseGeneratedAsReference(generated) => {
                let path = write_scratch_reference_png(&generated, &scratch_reference_dir())?;
                let (width, height, pixels) = render_reference_thumbnail(&generated.image, stop)?;
                let mut update = Update::status(
                    "reference_ready",
                    "已将当前生成图设为参考图 · 请填写修改要求继续编辑",
                );
                update.reference = Some(Arc::new(ReferencePreview {
                    paths: vec![path],
                    width,
                    height,
                    pixels,
                }));
                Ok(update)
            }
            Command::Generate(options) => {
                let model = self
                    .model
                    .as_mut()
                    .ok_or_else(|| Error::Config("图像模型尚未载入".into()))?;
                let total = model.config.sigmas.len();
                let editing = !options.images.is_empty();
                for path in &options.images {
                    if let Err(err) = std::fs::metadata(path) {
                        return Err(Error::Config(crate::ui_feedback::format_std_file_io_error(
                            "参考图",
                            path,
                            &err,
                        )));
                    }
                }
                let mut track = ProgressTrack::default();
                let generated = Arc::new(model.generate(&options, &stop, |p: Progress| {
                    report_progress(context, &options, total, &mut track, p);
                })?);
                let mut update = Update::status(
                    "done",
                    format!(
                        "{}完成 · {} × {} · {:.1} s",
                        if editing { "编辑" } else { "生成" },
                        generated.report.width,
                        generated.report.height,
                        generated.report.elapsed_seconds
                    ),
                );
                update.progress = 1.0;
                update.image = Some(generated.clone());
                Ok(update)
            }
            Command::Rewrite {
                prompt,
                images,
                target,
            } => {
                let profile = TaskProfile::select(!images.is_empty());
                let start = Instant::now();
                let (outcome, source_label) = match target {
                    RewriteTarget::External(external) => {
                        let label = external.display_badge();
                        context.updates.publish(Update::status(
                            "progress",
                            format!("正在通过 {label} 改写提示词…"),
                        ));
                        let mut rewriter = OpenAiRewriter::from_target(&external)?;
                        let outcome =
                            rewriter.rewrite_cancellable(profile, &prompt, &images, stop)?;
                        (outcome, label)
                    }
                    RewriteTarget::Local { checkpoint } => {
                        let label = "本地 Qwen-Image/text_encoder".to_owned();
                        context.updates.publish(Update::status(
                            "progress",
                            "正在通过本地 Qwen-Image/text_encoder 改写提示词…",
                        ));
                        let outcome = if let Some(model) = self.model.as_mut() {
                            let (outcome, _) = model.rewrite_local(
                                profile,
                                &prompt,
                                &images,
                                DEFAULT_LOCAL_MAX_NEW_TOKENS,
                                stop,
                                |p| {
                                    let mut u = Update::status(
                                        "progress",
                                        format!("本地改写中 · {} / {}", p.current, p.total),
                                    );
                                    u.progress = p.current as f64 / p.total.max(1) as f64;
                                    context.updates.publish(u);
                                },
                            )?;
                            outcome
                        } else {
                            let rewriter =
                                self.ensure_local_rewriter(&checkpoint, context, "progress")?;
                            let (outcome, _) = rewriter.rewrite_detailed(
                                profile,
                                &prompt,
                                &images,
                                stop,
                                &mut |p| {
                                    let mut u = Update::status(
                                        "progress",
                                        format!("本地改写中 · {} / {}", p.current, p.total),
                                    );
                                    u.progress =
                                        0.6 + 0.4 * p.current as f64 / p.total.max(1) as f64;
                                    context.updates.publish(u);
                                },
                            )?;
                            outcome
                        };
                        (outcome, label)
                    }
                };
                let canvas = resolve_canvas(&outcome, &images, false)?;
                let mut msg = format!(
                    "提示词改写完成（{source_label} · {:.1} s）",
                    start.elapsed().as_secs_f64()
                );
                if let Some((w, h)) = canvas {
                    msg.push_str(&format!(" · 推荐画布 {w} × {h}"));
                }
                if !outcome.parse_ok {
                    msg.push_str(" · JSON 未完全匹配，已保留原始回答");
                }
                let mut update = Update::status("rewritten", msg);
                update.progress = 1.0;
                update.rewrite = Some(outcome);
                update.rewrite_canvas = canvas;
                Ok(update)
            }
            Command::EnhanceSpeech {
                checkpoint,
                breeze_checkpoint,
                source,
                prompt,
                seed,
            } => {
                context.updates.publish(Update::status(
                    "speech_enhance_progress",
                    "正在通过本地 Qwen-Image/text_encoder 增强朗读提示…",
                ));
                let budget = PromptBudget::from_checkpoint_dir(&breeze_checkpoint);
                let result: Result<SpeechPair, CompleteError> =
                    if let Some(model) = self.model.as_mut() {
                        enhance_speech_with_budget(
                            &prompt,
                            &source,
                            seed,
                            stop,
                            &budget,
                            |sys, user, opts, cancel| model.complete_text(sys, user, opts, cancel),
                        )
                    } else {
                        match self.ensure_local_rewriter(
                            &checkpoint,
                            context,
                            "speech_enhance_progress",
                        ) {
                            Ok(rewriter) => enhance_speech_with_budget(
                                &prompt,
                                &source,
                                seed,
                                stop,
                                &budget,
                                |sys, user, opts, cancel| {
                                    rewriter.complete_text(sys, user, opts, cancel)
                                },
                            ),
                            Err(Error::Cancelled) => Err(CompleteError::Cancelled),
                            Err(other) => Err(CompleteError::Failed(other.to_string())),
                        }
                    };
                match result {
                    Ok(pair) => {
                        let mut update =
                            Update::status("speech_enhanced", "本地提示词增强完成，开始合成");
                        update.enhanced_pair = Some(pair);
                        Ok(update)
                    }
                    Err(CompleteError::Cancelled) => Ok(Update::status(
                        "speech_enhance_cancelled",
                        "已停止提示词增强",
                    )),
                    Err(CompleteError::Failed(reason)) => {
                        Ok(Update::status("speech_enhance_error", reason))
                    }
                }
            }
        }
    }
}

fn render_reference_thumbnail(
    image: &omni_qwen_image::reference::RgbaImage,
    stop: &AtomicBool,
) -> omni_qwen_image::Result<(usize, usize, Vec<u32>)> {
    let scale = 160.0 / image.width().max(image.height()).max(1) as f64;
    let width = (image.width() as f64 * scale).round().max(1.0) as usize;
    let height = (image.height() as f64 * scale).round().max(1.0) as usize;
    let thumb = omni_qwen_image::reference::resize(image, width, height, stop)?;
    let pixels = thumb
        .enumerate_pixels()
        .map(|(x, y, p)| {
            let matte = if (x / 8 + y / 8) % 2 == 0 {
                225u32
            } else {
                195
            };
            let a = p[3] as u32;
            let c = |v: u8| (v as u32 * a + matte * (255 - a) + 127) / 255;
            0xff000000 | (c(p[0]) << 16) | (c(p[1]) << 8) | c(p[2])
        })
        .collect();
    Ok((width, height, pixels))
}

fn enhance_speech_with_budget<F>(
    prompt: &str,
    source: &SpeechSource,
    seed: u64,
    stop: &AtomicBool,
    budget: &PromptBudget,
    mut complete: F,
) -> Result<SpeechPair, CompleteError>
where
    F: FnMut(
        &str,
        &str,
        &GenerateOptions,
        &AtomicBool,
    ) -> omni_qwen_image::Result<GenerationOutput>,
{
    let mut completer = FnTextCompleter::new(|sys, user, s, cancel| {
        let opts = local_tts_generate_options(s);
        complete(sys, user, &opts, cancel)
            .map(|out| out.text)
            .map_err(|err| match err {
                Error::Cancelled => CompleteError::Cancelled,
                other => CompleteError::Failed(other.to_string()),
            })
    });
    enhancement::enhance(
        &mut completer,
        prompt,
        source,
        seed,
        stop,
        |speech, instr| budget.within_budget(speech, instr),
    )
}

#[derive(Default)]
struct ProgressTrack {
    step: usize,
    fraction_seen: f64,
    reference_index: usize,
}

fn report_progress(
    context: &crate::engine_harness::Context<Update>,
    options: &Options,
    total: usize,
    track: &mut ProgressTrack,
    p: Progress,
) {
    let branches = if options.guidance_enabled() { 2.0 } else { 1.0 };
    let editing = !options.images.is_empty();
    let base = if editing { 0.25 } else { 0.0 };
    let (fraction, message) = match p.stage {
        "load_vision" => (
            0.04 * p.current as f64 / p.total as f64,
            format!("首次加载视觉编码器 · {} / {}", p.current, p.total),
        ),
        "reference" => {
            track.reference_index = p.current;
            (0.04, format!("理解参考图片 · {} / {}", p.current, p.total))
        }
        "vision" | "vae_encode" => {
            let portion = if p.stage == "vision" { 0.0 } else { 0.5 };
            let fraction = 0.04
                + 0.21
                    * ((track.reference_index.saturating_sub(1)) as f64
                        + portion
                        + 0.5 * p.current as f64 / p.total as f64)
                    / options.images.len().max(1) as f64;
            (
                fraction,
                format!(
                    "{}参考图 {} · {} / {}",
                    if p.stage == "vision" {
                        "理解"
                    } else {
                        "编码"
                    },
                    track.reference_index,
                    p.current,
                    p.total
                ),
            )
        }
        "text" | "negative_text" => (
            base + 0.08
                * (if p.stage == "negative_text" { 1.0 } else { 0.0 }
                    + p.current as f64 / p.total as f64)
                / branches,
            format!(
                "理解{} · {} / {}",
                if p.stage == "negative_text" {
                    "负向提示词"
                } else {
                    "图片描述"
                },
                p.current,
                p.total
            ),
        ),
        "step" => {
            track.step = p.current;
            (
                base + 0.08 + (0.82 - base) * (track.step - 1) as f64 / total as f64,
                format!("生成图像 · 第 {} / {total} 步", track.step),
            )
        }
        "denoise_layer" | "negative_denoise_layer" => (
            base + 0.08
                + (0.82 - base)
                    * ((track.step - 1) as f64
                        + (if p.stage == "negative_denoise_layer" {
                            1.0
                        } else {
                            0.0
                        } + p.current as f64 / p.total as f64)
                            / branches)
                    / total as f64,
            format!(
                "生成图像 · 第 {} / {total} 步 · {}{} / {}",
                track.step,
                if p.stage == "negative_denoise_layer" {
                    "负向 "
                } else {
                    ""
                },
                p.current,
                p.total
            ),
        ),
        _ => (
            0.90 + 0.10 * p.current as f64 / p.total as f64,
            format!("解码图像 · {} / {}", p.current, p.total),
        ),
    };
    let mut update = Update::status("progress", message);
    track.fraction_seen = track.fraction_seen.max(fraction);
    update.progress = track.fraction_seen;
    context.updates.publish(update);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn local_rewrite_with_missing_text_encoder_returns_explicit_error_without_fallback() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let empty_dir = std::env::temp_dir().join(format!(
            "makepad-image-rewrite-missing-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&empty_dir).unwrap();

        let engine = Engine::spawn(|| {});
        engine
            .submit(Command::Rewrite {
                prompt: "一只红茶壶".to_owned(),
                images: Vec::new(),
                target: RewriteTarget::Local {
                    checkpoint: empty_dir.clone(),
                },
            })
            .unwrap();
        let update = loop {
            let u = engine.updates.recv_timeout(Duration::from_secs(3)).unwrap();
            if u.kind != "progress" {
                break u;
            }
        };
        assert_eq!(update.kind, "error");
        assert!(
            update.message.contains("text_encoder") || update.message.contains("Qwen-Image"),
            "unexpected message: {}",
            update.message
        );
        assert!(
            !update.message.contains("尚未接入"),
            "local rewrite must be wired, not stubbed: {}",
            update.message
        );

        std::fs::remove_dir_all(empty_dir).unwrap();
    }

    #[test]
    fn scratch_reference_png_allocates_unique_non_overwriting_paths_under_scratch_dir() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let scratch_dir = std::env::temp_dir().join(format!(
            "makepad-image-scratch-ref-{}-{nanos}",
            std::process::id()
        ));

        let first = allocate_scratch_reference_path(&scratch_dir).unwrap();
        std::fs::write(&first, b"first-image-bytes").unwrap();
        let second = allocate_scratch_reference_path(&scratch_dir).unwrap();
        std::fs::write(&second, b"second-image-bytes").unwrap();

        assert_ne!(
            first, second,
            "must never overwrite earlier scratch reference"
        );
        assert_eq!(first.parent(), Some(scratch_dir.as_path()));
        assert_eq!(first.extension().and_then(|s| s.to_str()), Some("png"));
        assert_eq!(std::fs::read(&first).unwrap(), b"first-image-bytes");
        assert_eq!(std::fs::read(&second).unwrap(), b"second-image-bytes");

        std::fs::remove_dir_all(scratch_dir).unwrap();
    }

    #[test]
    fn local_speech_enhancement_enforces_breeze_prompt_budget_instead_of_accepting_oversized_output()
     {
        use omni_qwen_image::text::FinishReason;

        let source = SpeechSource {
            speech_text: "明天上午九点开会".into(),
            voice_instruction: "温柔女声".into(),
        };
        let cancel = AtomicBool::new(false);
        let budget = PromptBudget::fallback();

        let huge_instruction = "温柔自然".repeat(400);
        let oversized_json = format!(
            r#"{{"speech_text":"明天上午九点开会","voice_instruction":"{huge_instruction}"}}"#
        );
        let err = enhance_speech_with_budget(
            "sys",
            &source,
            42,
            &cancel,
            &budget,
            |_sys, _user, _opts, _cancel| {
                Ok(GenerationOutput {
                    text: oversized_json.clone(),
                    generated_tokens: 1,
                    token_ids: vec![1],
                    prompt_tokens: 1,
                    finish_reason: FinishReason::Eos,
                    prefill_seconds: 0.0,
                    decode_seconds: 0.0,
                    elapsed_seconds: 0.0,
                })
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, CompleteError::Failed(ref msg) if msg.contains("上限")),
            "expected token/length ceiling rejection, got: {err:?}"
        );

        let valid_json = r#"{"speech_text":"明天上午九点开会[笑]","voice_instruction":"一位温柔自然的年轻女性"}"#;
        let pair = enhance_speech_with_budget(
            "sys",
            &source,
            42,
            &cancel,
            &budget,
            |_sys, _user, _opts, _cancel| {
                Ok(GenerationOutput {
                    text: valid_json.to_owned(),
                    generated_tokens: 1,
                    token_ids: vec![1],
                    prompt_tokens: 1,
                    finish_reason: FinishReason::Eos,
                    prefill_seconds: 0.0,
                    decode_seconds: 0.0,
                    elapsed_seconds: 0.0,
                })
            },
        )
        .unwrap();
        assert_eq!(pair.speech_text, "明天上午九点开会[笑]");
        assert_eq!(pair.voice_instruction, "一位温柔自然的年轻女性");
    }
}
