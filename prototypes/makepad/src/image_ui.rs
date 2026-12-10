use crate::ActionButtonState;
use crate::ui_feedback::{
    StatusTone, format_external_error, resolve_primary_cta_owner, sanitize_raw_io_error,
    set_status_label,
};
use crate::{
    App,
    image_engine::{Command, Engine, RewriteTarget},
    model_location,
};
use makepad_widgets::*;
use omni_hub::providers::CapabilitySlot;
use omni_qwen_image::{Options, dimensions};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageQualityTier {
    Fast512,
    #[default]
    Standard1024,
    High2K,
}

impl ImageQualityTier {
    pub const fn dimensions(self) -> (usize, usize) {
        match self {
            Self::Fast512 => (512, 512),
            Self::Standard1024 => (1024, 1024),
            Self::High2K => (2048, 2048),
        }
    }

    pub const fn from_dimensions(width: usize, height: usize) -> Option<Self> {
        match (width, height) {
            (512, 512) => Some(Self::Fast512),
            (1024, 1024) => Some(Self::Standard1024),
            (2048, 2048) => Some(Self::High2K),
            _ => None,
        }
    }

    pub const fn button_label(self, selected: bool) -> &'static str {
        match (self, selected) {
            (Self::Fast512, true) => "● 快速 512",
            (Self::Fast512, false) => "快速 512",
            (Self::Standard1024, true) => "● 标准 1024",
            (Self::Standard1024, false) => "标准 1024",
            (Self::High2K, true) => "● 高清 2K",
            (Self::High2K, false) => "高清 2K",
        }
    }

    pub const fn wait_hint(self) -> &'static str {
        match self {
            Self::Fast512 => "快速 512 × 512 · 适合构图试稿（预计等待约 5–15 秒）",
            Self::Standard1024 => "标准 1024 × 1024（默认）· 平衡画质与速度（预计等待约 15–45 秒）",
            Self::High2K => "高清 2048 × 2048 · 细节丰富（预计等待约 1–3 分钟）",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteSnapshot {
    pub prompt: String,
    pub width: String,
    pub height: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RewriteUndoState {
    pending: Option<RewriteSnapshot>,
    committed: Option<RewriteSnapshot>,
}

impl RewriteUndoState {
    pub fn begin(&mut self, prompt: String, width: String, height: String) {
        self.pending = Some(RewriteSnapshot {
            prompt,
            width,
            height,
        });
    }

    pub fn commit(&mut self) {
        if let Some(snapshot) = self.pending.take() {
            self.committed = Some(snapshot);
        }
    }

    pub fn abort(&mut self) {
        self.pending = None;
    }

    pub fn can_undo(&self) -> bool {
        self.committed.is_some()
    }

    pub fn undo(&mut self) -> Option<RewriteSnapshot> {
        self.pending = None;
        self.committed.take()
    }

    pub fn clear(&mut self) {
        self.pending = None;
        self.committed = None;
    }
}

pub const STICKER_NEGATIVE_PROMPT: &str = "opaque white background, solid background";
pub const STICKER_CFG_SCALE: &str = "2.5";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StickerPreset {
    pub prompt: String,
    pub tier: ImageQualityTier,
    pub cfg_enabled: bool,
    pub negative_prompt: &'static str,
    pub cfg_scale: &'static str,
}

pub fn apply_sticker_preset(current_prompt: &str, editing: bool) -> StickerPreset {
    let trimmed = current_prompt.trim();
    let prompt = if trimmed.is_empty() {
        if editing {
            "提取图中的主体制成透明底贴纸，去除全部背景并输出纯透明背景（transparent background, clean white sticker border, isolated subject），保持主体细节不变。".to_owned()
        } else {
            "一只戴着草帽的橘猫贴纸，主体居中，清晰白色描边，完整轮廓，纯透明背景（transparent background, isolated sticker, alpha channel）。".to_owned()
        }
    } else if trimmed.contains("透明背景")
        || trimmed
            .to_ascii_lowercase()
            .contains("transparent background")
    {
        trimmed.to_owned()
    } else if editing {
        format!(
            "{trimmed}，去除背景并制成透明底贴纸，输出纯透明背景（transparent background, clean white sticker border, isolated subject）"
        )
    } else {
        format!(
            "{trimmed}，贴纸风格，清晰白色描边与完整轮廓，纯透明背景（transparent background, isolated sticker, alpha channel）"
        )
    };
    StickerPreset {
        prompt,
        tier: ImageQualityTier::Standard1024,
        cfg_enabled: true,
        negative_prompt: STICKER_NEGATIVE_PROMPT,
        cfg_scale: STICKER_CFG_SCALE,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ImageControls {
    busy: bool,
    loading: bool,
    stopping: bool,
    ready: bool,
    has_image: bool,
    has_references: bool,
    can_undo_rewrite: bool,
    tier: Option<ImageQualityTier>,
    other_busy: bool,
    dialog_busy: bool,
    dialog_open: bool,
    enhance_external: bool,
    recovery_visible: bool,
}

pub struct State {
    engine: Engine,
    dialog: Option<crate::desktop_runtime::Dialog>,
    needs_directory: bool,
    output: Option<std::sync::Arc<omni_qwen_image::GeneratedImage>>,
    saving_snapshot: Option<crate::export::Snapshot>,
    exporting: Option<std::sync::mpsc::Receiver<Result<String, String>>>,
    path: PathBuf,
    initialized: bool,
    ready: bool,
    busy: bool,
    loading: bool,
    stopping: bool,
    picking: bool,
    picking_reference: bool,
    references: Vec<PathBuf>,
    scratch_references: Vec<PathBuf>,
    saving: bool,
    remember: bool,
    has_image: bool,
    advanced: bool,
    cfg_enabled: bool,
    rewriting: bool,
    rewrite_undo: RewriteUndoState,
    tier: Option<ImageQualityTier>,
    controls: Option<ImageControls>,
}
impl Drop for State {
    fn drop(&mut self) {
        for path in &self.scratch_references {
            let _ = std::fs::remove_file(path);
        }
    }
}
impl State {
    pub fn needs_model(&self) -> bool {
        !self.ready && !self.loading
    }
    pub fn set_directory_ready_for_load(&mut self, dir: PathBuf) {
        self.path = dir;
        self.needs_directory = false;
        self.remember = true;
        self.ready = false;
        self.controls = None;
    }

    pub fn new(path: PathBuf, runtime: crate::desktop_runtime::Runtime) -> Self {
        Self {
            engine: Engine::spawn_shared(SignalToUI::set_ui_signal, runtime),
            dialog: None,
            needs_directory: false,
            output: None,
            saving_snapshot: None,
            exporting: None,
            path,
            initialized: false,
            ready: false,
            busy: false,
            loading: false,
            stopping: false,
            picking: false,
            picking_reference: false,
            references: Vec::new(),
            scratch_references: Vec::new(),
            saving: false,
            remember: false,
            has_image: false,
            advanced: false,
            cfg_enabled: false,
            rewriting: false,
            rewrite_undo: RewriteUndoState::default(),
            tier: Some(ImageQualityTier::default()),
            controls: None,
        }
    }
}

impl App {
    pub fn submit_local_speech_enhance(
        &mut self,
        checkpoint: PathBuf,
        breeze_checkpoint: PathBuf,
        source: omni_breeze_tts::enhancement::Source,
        prompt: String,
        seed: u64,
    ) -> Result<(), String> {
        let Some(image) = self.image.as_ref() else {
            return Err("图像文本编码器尚未初始化".into());
        };
        image
            .engine
            .submit(Command::EnhanceSpeech {
                checkpoint,
                breeze_checkpoint,
                source,
                prompt,
                seed,
            })
            .map_err(|e| e.to_string())
    }
    pub fn on_image_provider_changed(&mut self, cx: &mut Cx) {
        if let Some(i) = self.image.as_mut() {
            i.controls = None;
        }
        self.ui
            .view(cx, ids!(image_rewrite_error))
            .set_visible(cx, false);
    }
    pub fn activate_image(&mut self, cx: &mut Cx) {
        if self.inference_busy() || self.runtime.dialog_busy() {
            return;
        }
        if self
            .image
            .as_ref()
            .is_some_and(|i| i.needs_directory && !i.busy)
        {
            self.choose_image(cx);
        } else if self.image.as_ref().is_some_and(|i| !i.ready && !i.busy) {
            self.load_image(cx);
        }
    }
    fn image_status_with_tone(&self, cx: &mut Cx, message: &str, tone: StatusTone) {
        set_status_label(&self.ui, cx, ids!(image_status), message, tone);
    }
    fn update_image_dimensions_hint(&mut self, cx: &mut Cx) {
        let width = self.ui.text_input(cx, ids!(image_width)).text();
        let height = self.ui.text_input(cx, ids!(image_height)).text();
        let parsed = (
            width.trim().parse::<usize>(),
            height.trim().parse::<usize>(),
        );
        let (message, tier, tier_hint) = match parsed {
            (Ok(w), Ok(h)) => {
                let tier = ImageQualityTier::from_dimensions(w, h);
                let tier_hint = match tier {
                    Some(t) => t.wait_hint().to_owned(),
                    None => format!("自定义尺寸 {w} × {h} · 按 32 像素对齐（高级参数可调）"),
                };
                let dim_msg = match dimensions::resolve(w, h) {
                    Ok((rw, rh)) if (w, h) != (rw, rh) => {
                        format!("按官方规则向下对齐：{rw} × {rh}")
                    }
                    _ => "自定义 256–2752 · 总像素不超过 430 万".into(),
                };
                (dim_msg, tier, tier_hint)
            }
            _ => (
                "自定义 256–2752 · 总像素不超过 430 万".into(),
                None,
                "自定义尺寸 · 请输入 256–2752 之间的整数".into(),
            ),
        };
        if let Some(i) = self.image.as_mut()
            && i.tier != tier
        {
            i.tier = tier;
            i.controls = None;
        }
        self.ui
            .label(cx, ids!(image_dimensions_hint))
            .set_text(cx, &message);
        self.ui
            .label(cx, ids!(image_tier_hint))
            .set_text(cx, &tier_hint);
    }
    fn apply_quality_tier(&mut self, cx: &mut Cx, tier: ImageQualityTier) {
        let (w, h) = tier.dimensions();
        self.ui
            .text_input(cx, ids!(image_width))
            .set_text(cx, &w.to_string());
        self.ui
            .text_input(cx, ids!(image_height))
            .set_text(cx, &h.to_string());
        if let Some(i) = self.image.as_mut() {
            i.tier = Some(tier);
            i.controls = None;
        }
        self.update_image_dimensions_hint(cx);
    }
    fn sync_image_cfg_ui(&self, cx: &mut Cx, cfg_enabled: bool) {
        self.ui.button(cx, ids!(image_cfg_toggle)).set_text(
            cx,
            if cfg_enabled {
                "负向引导 · 开启"
            } else {
                "负向引导 · 关闭"
            },
        );
        self.ui.label(cx, ids!(image_cfg_hint)).set_text(
            cx,
            if cfg_enabled {
                "每步多算一次；留空为无条件引导，效果需试验。"
            } else {
                "当前关闭，负向词不生效；Turbo 默认 CFG=1。"
            },
        );
        self.ui.label(cx, ids!(image_sampling_hint)).set_text(
            cx,
            if cfg_enabled {
                "8 步 · 32 像素对齐 · 负向引导开启"
            } else {
                "8 步 · 32 像素对齐 · 负向引导关闭"
            },
        );
    }
    fn image_progress(&self, cx: &mut Cx, progress: f64) {
        crate::workspace_ui::set_progress(
            &self.ui,
            cx,
            ids!(image_progress),
            ids!(image_progress_fill),
            progress,
        );
    }
    fn image_error(&mut self, cx: &mut Cx, message: &str, fatal: bool) {
        let enhance_external = self.slot_is_external(CapabilitySlot::PromptEnhancement);
        let i = self.image.as_mut().unwrap();
        let was_rewriting = i.rewriting;
        i.rewriting = false;
        if was_rewriting {
            i.rewrite_undo.abort();
        }
        if !was_rewriting && (fatal || i.loading) {
            i.ready = false;
        }
        i.busy = false;
        i.loading = false;
        i.stopping = false;
        self.ui
            .view(cx, ids!(image_progress))
            .set_visible(cx, false);
        if was_rewriting && enhance_external {
            let clean = sanitize_raw_io_error(message, "请检查外部提供方配置");
            let presented = format_external_error("提示词改写", &clean);
            self.ui
                .label(cx, ids!(image_rewrite_error_info))
                .set_text(cx, &presented.card_detail);
            self.ui
                .view(cx, ids!(image_rewrite_error))
                .set_visible(cx, true);
            self.image_status_with_tone(cx, &presented.status_line, StatusTone::Error);
            return;
        }
        let clean = sanitize_raw_io_error(message, "请检查模型目录或参考图片");
        if was_rewriting {
            self.image_status_with_tone(cx, &clean, StatusTone::Error);
            return;
        }
        self.ui
            .view(cx, ids!(image_recovery))
            .set_visible(cx, !i.ready);
        let not_ready = !i.ready;
        self.image_status_with_tone(cx, &clean, StatusTone::Error);
        if not_ready {
            self.notify_panel_load_error(
                cx,
                omni_hub::catalog::CheckpointId::QwenImage21Turbo,
                &clean,
            );
        }
    }
    fn load_image(&mut self, cx: &mut Cx) {
        if self.runtime.busy() {
            return;
        }
        let i = self.image.as_mut().unwrap();
        i.needs_directory = false;
        i.initialized = true;
        i.ready = false;
        i.busy = true;
        i.loading = true;
        i.stopping = false;
        let result = i.engine.submit(Command::Load(i.path.clone()));
        self.ui.view(cx, ids!(image_progress)).set_visible(cx, true);
        self.ui
            .view(cx, ids!(image_recovery))
            .set_visible(cx, false);
        self.image_progress(cx, 0.0);
        self.image_status_with_tone(cx, "正在加载 Qwen-Image-2.1-Turbo…", StatusTone::Warning);
        if let Err(error) = result {
            self.image_error(cx, &error.to_string(), true);
        }
    }
    fn choose_image(&mut self, cx: &mut Cx) {
        let i = self.image.as_mut().unwrap();
        if i.picking {
            return;
        }
        let Some(dialog) = self.runtime.dialog("image") else {
            return;
        };
        i.dialog = Some(dialog);
        i.needs_directory = false;
        i.picking = true;
        i.busy = true;
        crate::workspace_ui::choose_directory(
            cx,
            &i.path,
            "选择 Qwen-Image-2.1-Turbo 完整模型目录",
        );
    }
    pub fn refresh_image_controls(&mut self, cx: &mut Cx) {
        let other_busy = self.inference_busy();
        let dialog_busy = self.runtime.dialog_busy();
        let enhance_external = self.slot_is_external(CapabilitySlot::PromptEnhancement);
        let recovery_visible =
            self.checkpoint_recovery_visible(omni_hub::catalog::CheckpointId::QwenImage21Turbo);
        let cta_enabled = resolve_primary_cta_owner(false, recovery_visible).work_action_enabled();
        let Some(i) = self.image.as_mut() else {
            return;
        };
        let state = ImageControls {
            busy: i.busy,
            loading: i.loading,
            stopping: i.stopping,
            ready: i.ready,
            has_image: i.has_image,
            has_references: !i.references.is_empty(),
            can_undo_rewrite: i.rewrite_undo.can_undo(),
            tier: i.tier,
            other_busy,
            dialog_busy,
            dialog_open: i.picking || i.saving || i.picking_reference,
            enhance_external,
            recovery_visible,
        };
        if i.controls == Some(state) {
            return;
        }
        i.controls = Some(state);
        let idle = !other_busy && !i.busy && !dialog_busy;
        self.ui.button(cx, ids!(image_load)).set_visible(cx, false);
        self.ui
            .button(cx, ids!(image_rewrite))
            .set_action_enabled(cx, idle);
        self.ui
            .button(cx, ids!(image_rewrite_undo))
            .set_visible(cx, i.rewrite_undo.can_undo());
        self.ui
            .button(cx, ids!(image_rewrite_undo))
            .set_action_enabled(cx, idle && i.rewrite_undo.can_undo());
        for (id, tier) in [
            (ids!(image_tier_fast), ImageQualityTier::Fast512),
            (ids!(image_tier_standard), ImageQualityTier::Standard1024),
            (ids!(image_tier_high), ImageQualityTier::High2K),
        ] {
            self.ui
                .button(cx, id)
                .set_text(cx, tier.button_label(i.tier == Some(tier)));
            self.ui.button(cx, id).set_action_enabled(cx, idle);
        }
        self.ui.button(cx, ids!(image_generate)).set_text(
            cx,
            if !i.ready && cta_enabled {
                "载入图像模型"
            } else if i.references.is_empty() {
                "生成图像"
            } else {
                "编辑图像"
            },
        );
        self.ui
            .button(cx, ids!(image_generate))
            .set_action_enabled(cx, idle && !i.loading && cta_enabled);
        self.ui.button(cx, ids!(image_stop)).set_visible(cx, i.busy);
        self.ui.button(cx, ids!(image_stop)).set_action_enabled(
            cx,
            i.busy && !i.stopping && !i.picking && !i.picking_reference,
        );
        self.ui
            .button(cx, ids!(image_use_as_reference))
            .set_action_enabled(cx, idle && i.output.is_some());
        self.ui.button(cx, ids!(image_save)).set_action_enabled(
            cx,
            i.output.is_some() && !i.saving && !self.runtime.dialog_busy(),
        );
        for id in [
            ids!(image_choose),
            ids!(image_retry),
            ids!(image_example),
            ids!(image_sticker_preset),
            ids!(image_reference_choose),
            ids!(image_settings_toggle),
            ids!(image_cfg_toggle),
            ids!(image_random_seed),
            ids!(image_size_square),
            ids!(image_size_portrait),
            ids!(image_size_landscape),
            ids!(image_size_photo_landscape),
            ids!(image_size_photo_portrait),
            ids!(image_size_widescreen),
            ids!(image_size_vertical),
        ] {
            self.ui.button(cx, id).set_action_enabled(cx, idle);
        }
        self.ui
            .button(cx, ids!(image_reference_clear))
            .set_action_enabled(cx, idle && !i.references.is_empty());
    }
    pub fn poll_image(&mut self, cx: &mut Cx) {
        if let Some(i) = self.image.as_mut() {
            if let Some(result) = i.exporting.as_ref().and_then(|rx| rx.try_recv().ok()) {
                i.exporting = None;
                i.saving = false;
                i.controls = None;
                match result {
                    Ok(msg) => self.image_status_with_tone(cx, &msg, StatusTone::Ready),
                    Err(e) => self.image_status_with_tone(
                        cx,
                        &format!("保存失败：{e}"),
                        StatusTone::Error,
                    ),
                }
            }
        }
        let updates: Vec<_> = self
            .image
            .as_ref()
            .map(|i| i.engine.updates.try_iter().collect())
            .unwrap_or_default();
        for mut update in updates {
            match update.kind {
                "speech_enhance_progress" => {
                    self.on_local_speech_enhance_progress(cx, &update.message);
                    continue;
                }
                "speech_enhanced" => {
                    self.on_local_speech_enhanced(cx, update.enhanced_pair.take());
                    continue;
                }
                "speech_enhance_cancelled" => {
                    self.on_local_speech_enhance_cancelled(cx, &update.message);
                    continue;
                }
                "speech_enhance_error" => {
                    self.on_local_speech_enhance_error(cx, &update.message);
                    continue;
                }
                "fatal" if self.tts.as_ref().is_some_and(|t| t.is_local_enhancing()) => {
                    if let Some(i) = self.image.as_mut() {
                        i.ready = false;
                        i.controls = None;
                    }
                    self.on_local_speech_enhance_error(cx, &update.message);
                    continue;
                }
                _ => {}
            }
            let i = self.image.as_mut().unwrap();
            match update.kind {
                "reference_ready" => {
                    i.busy = false;
                    i.controls = None;
                    if let Some(reference) = update.reference {
                        let scratch_root = crate::image_engine::scratch_reference_dir();
                        for path in &reference.paths {
                            if path.starts_with(&scratch_root)
                                && !i.scratch_references.contains(path)
                            {
                                i.scratch_references.push(path.clone());
                            }
                        }
                        i.references = reference.paths.clone();
                        let name = reference.paths[0]
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy();
                        let short: String = name.chars().take(22).collect();
                        self.ui.label(cx, ids!(image_reference_name)).set_text(
                            cx,
                            &format!(
                                "{} 张 · {}{}",
                                reference.paths.len(),
                                short,
                                if name.chars().count() > 22 { "…" } else { "" }
                            ),
                        );
                        let texture = Texture::new_with_format(
                            cx,
                            TextureFormat::VecBGRAu8_32 {
                                width: reference.width,
                                height: reference.height,
                                data: Some(reference.pixels.clone()),
                                updated: TextureUpdated::Full,
                            },
                        );
                        self.ui
                            .image(cx, ids!(image_reference_preview))
                            .set_texture(cx, Some(texture));
                        self.ui
                            .view(cx, ids!(image_reference_thumb))
                            .set_visible(cx, true);
                    }
                    self.image_status_with_tone(cx, &update.message, StatusTone::Ready);
                }
                "loading" | "progress" => {
                    if !i.stopping {
                        self.image_status_with_tone(cx, &update.message, StatusTone::Warning);
                    }
                    self.image_progress(cx, update.progress);
                }
                "ready" => {
                    i.ready = true;
                    i.busy = false;
                    i.loading = false;
                    self.ui
                        .view(cx, ids!(image_progress))
                        .set_visible(cx, false);
                    let remember_path = i.remember.then(|| {
                        i.remember = false;
                        i.path.clone()
                    });
                    let remembered = remember_path
                        .map(|path| {
                            self.remember_checkpoint_directory(
                                omni_hub::catalog::CheckpointId::QwenImage21Turbo,
                                &path,
                            )
                        })
                        .transpose();
                    let (msg, tone) = match remembered {
                        Ok(_) => (update.message, StatusTone::Ready),
                        Err(error) => (
                            format!("{} · 目录未能保存：{error}", update.message),
                            StatusTone::Warning,
                        ),
                    };
                    self.image_status_with_tone(cx, &msg, tone);
                    self.clear_panel_load_error(
                        cx,
                        omni_hub::catalog::CheckpointId::QwenImage21Turbo,
                    );
                }
                "missing" => {
                    i.ready = false;
                    i.loading = false;
                    self.ui
                        .view(cx, ids!(image_progress))
                        .set_visible(cx, false);
                    self.ui.view(cx, ids!(image_recovery)).set_visible(cx, true);
                    i.busy = false;
                    i.loading = false;
                    i.needs_directory = false;
                    self.image_status_with_tone(cx, &update.message, StatusTone::Error);
                    self.notify_panel_missing(
                        cx,
                        omni_hub::catalog::CheckpointId::QwenImage21Turbo,
                    );
                }
                "done" => {
                    i.busy = false;
                    i.stopping = false;
                    i.has_image = true;
                    if let Some(result) = update.image {
                        i.output = Some(result.clone());
                        let r = &result.report;
                        self.ui.label(cx, ids!(image_metrics)).set_text(
                            cx,
                            &format!(
                                "{}文本 {:.2} s · 生成 {:.2} s · 解码 {:.2} s · 种子 {}{}",
                                if r.reference_count > 0 {
                                    format!("参考图 {:.2} s · ", r.reference_seconds)
                                } else {
                                    String::new()
                                },
                                r.text_seconds,
                                r.denoise_seconds,
                                r.decode_seconds,
                                r.seed,
                                if r.guidance_enabled {
                                    format!(" · CFG {}", r.true_cfg_scale)
                                } else {
                                    String::new()
                                }
                            ),
                        );
                        // Checkered matte only affects the preview; PNG retains its original alpha.
                        let pixels = result
                            .image
                            .enumerate_pixels()
                            .map(|(x, y, p)| {
                                let matte = if ((x / 16) + (y / 16)) % 2 == 0 {
                                    225u32
                                } else {
                                    195
                                };
                                let a = p[3] as u32;
                                let c = |v: u8| (v as u32 * a + matte * (255 - a) + 127) / 255;
                                0xff000000 | (c(p[0]) << 16) | (c(p[1]) << 8) | c(p[2])
                            })
                            .collect();
                        let texture = Texture::new_with_format(
                            cx,
                            TextureFormat::VecBGRAu8_32 {
                                width: r.width,
                                height: r.height,
                                data: Some(pixels),
                                updated: TextureUpdated::Full,
                            },
                        );
                        self.ui
                            .image(cx, ids!(image_preview))
                            .set_texture(cx, Some(texture));
                        self.ui
                            .view(cx, ids!(image_preview_single))
                            .set_visible(cx, true);
                        self.ui
                            .label(cx, ids!(image_preview_caption))
                            .set_text(cx, "");
                        self.ui.view(cx, ids!(image_preview_group)).redraw(cx);
                    }
                    self.ui
                        .view(cx, ids!(image_progress))
                        .set_visible(cx, false);
                    self.image_status_with_tone(cx, &update.message, StatusTone::Ready);
                }
                "cancelled" => {
                    i.busy = false;
                    if i.rewriting {
                        i.rewrite_undo.abort();
                    }
                    i.rewriting = false;
                    i.stopping = false;
                    self.ui
                        .view(cx, ids!(image_progress))
                        .set_visible(cx, false);
                    self.image_status_with_tone(cx, &update.message, StatusTone::Warning);
                }
                "rewritten" => {
                    i.busy = false;
                    i.rewriting = false;
                    i.stopping = false;
                    i.rewrite_undo.commit();
                    i.controls = None;
                    self.ui
                        .view(cx, ids!(image_progress))
                        .set_visible(cx, false);
                    self.ui
                        .view(cx, ids!(image_rewrite_error))
                        .set_visible(cx, false);
                    if let Some(outcome) = update.rewrite {
                        self.ui
                            .text_input(cx, ids!(image_prompt))
                            .set_text(cx, &outcome.positive_prompt);
                    }
                    if let Some((w, h)) = update.rewrite_canvas {
                        self.ui
                            .text_input(cx, ids!(image_width))
                            .set_text(cx, &w.to_string());
                        self.ui
                            .text_input(cx, ids!(image_height))
                            .set_text(cx, &h.to_string());
                        self.update_image_dimensions_hint(cx);
                    }
                    self.image_status_with_tone(cx, &update.message, StatusTone::Ready);
                }
                "error" | "fatal" | "load_cancelled" => {
                    if update.kind == "load_cancelled" {
                        i.busy = false;
                        i.loading = false;
                        i.ready = false;
                        i.stopping = false;
                        self.ui
                            .view(cx, ids!(image_progress))
                            .set_visible(cx, false);
                        self.image_status_with_tone(cx, &update.message, StatusTone::Warning);
                    } else {
                        self.image_error(cx, &update.message, update.kind != "error");
                    }
                }
                "unloaded" => {
                    i.ready = false;
                    i.busy = false;
                    i.loading = false;
                    i.stopping = false;
                    i.controls = None;
                    self.ui
                        .view(cx, ids!(image_progress))
                        .set_visible(cx, false);
                    self.image_status_with_tone(cx, &update.message, StatusTone::Warning);
                }
                _ => {}
            }
        }
    }
    pub fn handle_image_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        if self.image.is_none() {
            return;
        }
        let inference_busy = self.inference_busy();
        self.update_image_dimensions_hint(cx);
        for action in actions {
            let i = self.image.as_mut().unwrap();
            match action.downcast_ref::<FileDialogAction>() {
                Some(FileDialogAction::FileSelected { paths, .. }) if i.picking_reference => {
                    i.dialog.take();
                    i.picking_reference = false;
                    if let Err(error) = i.engine.submit(Command::References(paths.clone())) {
                        self.image_error(cx, &error.to_string(), false);
                    } else {
                        self.image_status_with_tone(cx, "正在读取参考图片…", StatusTone::Warning);
                    }
                }
                Some(FileDialogAction::FileCancelled { .. }) if i.picking_reference => {
                    i.dialog.take();
                    i.picking_reference = false;
                    i.busy = false;
                    self.image_status_with_tone(cx, "已取消选择参考图", StatusTone::Warning);
                }
                Some(FileDialogAction::FolderSelected(path)) if i.picking => {
                    i.dialog.take();
                    i.picking = false;
                    let selected = model_location::selected_directory(path);
                    i.path = selected.clone();
                    i.remember = true;
                    i.ready = false;
                    i.initialized = false;
                    i.busy = false;
                    i.loading = false;
                    self.sync_checkpoint_directory(
                        cx,
                        omni_hub::catalog::CheckpointId::QwenImage21Turbo,
                        selected,
                    );
                    if self.workspace.is_image() && !self.runtime.busy() {
                        self.load_image(cx);
                    }
                }
                Some(FileDialogAction::FolderCancelled) if i.picking => {
                    i.dialog.take();
                    i.picking = false;
                    i.busy = false;
                    i.loading = false;
                    self.image_status_with_tone(
                        cx,
                        "尚未选择模型 · 选择目录后自动加载",
                        StatusTone::Warning,
                    );
                }
                Some(FileDialogAction::SaveFileSelected { path, .. })
                    if i.saving && i.dialog.is_some() =>
                {
                    i.dialog.take();
                    i.exporting = i
                        .saving_snapshot
                        .take()
                        .map(|snapshot| snapshot.save(path.clone(), SignalToUI::set_ui_signal));
                    i.controls = None;
                }
                Some(FileDialogAction::SaveFileCancelled { .. })
                    if i.saving && i.dialog.is_some() =>
                {
                    i.dialog.take();
                    i.saving_snapshot = None;
                    i.saving = false;
                    i.controls = None;
                }
                _ => {}
            }
        }
        if !self.workspace.is_image() {
            return;
        }
        let i = self.image.as_mut().unwrap();
        if self.ui.button(cx, ids!(image_stop)).clicked(actions)
            && i.busy
            && !i.picking
            && !i.picking_reference
        {
            i.stopping = true;
            i.engine.cancel();
            self.image_status_with_tone(
                cx,
                "正在停止 · 等待当前 GPU 操作完成…",
                StatusTone::Warning,
            );
            return;
        }
        if self.ui.button(cx, ids!(image_save)).clicked(actions) && i.output.is_some() && !i.saving
        {
            let Some(dialog) = self.runtime.dialog("image") else {
                return;
            };
            i.dialog = Some(dialog);
            i.saving_snapshot = i.output.clone().map(crate::export::Snapshot::Image);
            i.saving = true;
            i.controls = None;
            cx.open_save_file_dialog(
                FileDialog::new()
                    .set_title("保存生成的图像".into())
                    .set_filename("qwen-image.png".into())
                    .add_filter("PNG 图像".into(), vec!["png".into()]),
            );
            return;
        }
        if i.busy || inference_busy || self.runtime.dialog_busy() {
            return;
        }
        if self
            .ui
            .button(cx, ids!(image_settings_toggle))
            .clicked(actions)
        {
            i.advanced = !i.advanced;
            self.ui
                .view(cx, ids!(image_advanced))
                .set_visible(cx, i.advanced);
            self.ui.button(cx, ids!(image_settings_toggle)).set_text(
                cx,
                if i.advanced {
                    "收起参数"
                } else {
                    "更多参数"
                },
            );
            return;
        }
        if self.ui.button(cx, ids!(image_cfg_toggle)).clicked(actions) {
            i.cfg_enabled = !i.cfg_enabled;
            let cfg_enabled = i.cfg_enabled;
            self.sync_image_cfg_ui(cx, cfg_enabled);
            return;
        }
        for (id, ratio) in [
            (ids!(image_size_square), "1:1"),
            (ids!(image_size_portrait), "3:4"),
            (ids!(image_size_landscape), "4:3"),
            (ids!(image_size_photo_landscape), "3:2"),
            (ids!(image_size_photo_portrait), "2:3"),
            (ids!(image_size_widescreen), "16:9"),
            (ids!(image_size_vertical), "9:16"),
        ] {
            if self.ui.button(cx, id).clicked(actions) {
                let (width, height) = dimensions::preset(ratio).expect("official aspect ratio");
                self.ui
                    .text_input(cx, ids!(image_width))
                    .set_text(cx, &width.to_string());
                self.ui
                    .text_input(cx, ids!(image_height))
                    .set_text(cx, &height.to_string());
                self.update_image_dimensions_hint(cx);
                return;
            }
        }
        if self.ui.button(cx, ids!(image_random_seed)).clicked(actions) {
            use std::hash::BuildHasher;
            let seed = std::collections::hash_map::RandomState::new().hash_one(i.references.len());
            self.ui
                .text_input(cx, ids!(image_seed))
                .set_text(cx, &seed.to_string());
            return;
        }
        if self.ui.button(cx, ids!(image_choose)).clicked(actions) {
            self.choose_image(cx);
            return;
        }
        if self.ui.button(cx, ids!(image_retry)).clicked(actions) {
            self.load_image(cx);
            return;
        }
        for (id, tier) in [
            (ids!(image_tier_fast), ImageQualityTier::Fast512),
            (ids!(image_tier_standard), ImageQualityTier::Standard1024),
            (ids!(image_tier_high), ImageQualityTier::High2K),
        ] {
            if self.ui.button(cx, id).clicked(actions) {
                self.apply_quality_tier(cx, tier);
                return;
            }
        }
        if self
            .ui
            .button(cx, ids!(image_use_as_reference))
            .clicked(actions)
            && let Some(output) = i.output.clone()
        {
            i.busy = true;
            i.controls = None;
            let result = i.engine.submit(Command::UseGeneratedAsReference(output));
            self.image_status_with_tone(cx, "正在将当前生成图送入参考图编辑…", StatusTone::Warning);
            if let Err(error) = result {
                self.image_error(cx, &error.to_string(), false);
            }
            return;
        }
        if self
            .ui
            .button(cx, ids!(image_sticker_preset))
            .clicked(actions)
        {
            let current = self.ui.text_input(cx, ids!(image_prompt)).text();
            let editing = !i.references.is_empty();
            let preset = apply_sticker_preset(&current, editing);
            i.rewrite_undo.clear();
            i.cfg_enabled = preset.cfg_enabled;
            i.controls = None;
            self.ui
                .text_input(cx, ids!(image_prompt))
                .set_text(cx, &preset.prompt);
            self.ui
                .text_input(cx, ids!(image_negative_prompt))
                .set_text(cx, preset.negative_prompt);
            self.ui
                .text_input(cx, ids!(image_cfg_scale))
                .set_text(cx, preset.cfg_scale);
            self.sync_image_cfg_ui(cx, preset.cfg_enabled);
            self.apply_quality_tier(cx, preset.tier);
            self.image_status_with_tone(
                cx,
                "已应用透明底贴纸预设（1024 × 1024 · 已开启负向引导 CFG 2.5，保存 PNG 保留透明底）",
                StatusTone::Ready,
            );
            return;
        }
        if self
            .ui
            .button(cx, ids!(image_rewrite_undo))
            .clicked(actions)
        {
            if let Some(snapshot) = i.rewrite_undo.undo() {
                i.controls = None;
                self.ui
                    .text_input(cx, ids!(image_prompt))
                    .set_text(cx, &snapshot.prompt);
                self.ui
                    .text_input(cx, ids!(image_width))
                    .set_text(cx, &snapshot.width);
                self.ui
                    .text_input(cx, ids!(image_height))
                    .set_text(cx, &snapshot.height);
                self.update_image_dimensions_hint(cx);
                self.image_status_with_tone(cx, "已撤销改写，恢复原稿", StatusTone::Ready);
            }
            return;
        }
        if self.ui.button(cx, ids!(image_example)).clicked(actions) {
            i.rewrite_undo.clear();
            self.ui.text_input(cx, ids!(image_prompt)).set_text(cx, if i.references.is_empty() {"一只红色陶瓷茶壶放在木桌上，窗外清晨的柔和阳光照进房间，写实摄影，细腻的陶瓷质感，简洁的构图。"} else {"把图中的主体改成蓝色，保持背景、光照和构图不变。"});
            return;
        }
        if self
            .ui
            .button(cx, ids!(image_rewrite_ext_switch_local))
            .clicked(actions)
        {
            self.switch_slot_to_local(cx, CapabilitySlot::PromptEnhancement);
            return;
        }
        if self
            .ui
            .button(cx, ids!(image_rewrite_ext_open_settings))
            .clicked(actions)
        {
            self.open_providers_settings(cx);
            return;
        }
        if self.ui.button(cx, ids!(image_rewrite)).clicked(actions)
            || self
                .ui
                .button(cx, ids!(image_rewrite_ext_retry))
                .clicked(actions)
        {
            let prompt = self.ui.text_input(cx, ids!(image_prompt)).text();
            if prompt.trim().is_empty() {
                self.image_status_with_tone(
                    cx,
                    "请先输入画面描述或编辑指令，再进行改写",
                    StatusTone::Error,
                );
                return;
            }
            let images = i.references.clone();
            let local_checkpoint = i.path.clone();
            let target = if self.slot_is_external(CapabilitySlot::PromptEnhancement) {
                match self.resolve_slot_external(CapabilitySlot::PromptEnhancement) {
                    Ok(Some(ext)) => RewriteTarget::External(ext),
                    Ok(None) => return,
                    Err(err) => {
                        let presented = format_external_error("提示词改写", &err);
                        self.ui
                            .label(cx, ids!(image_rewrite_error_info))
                            .set_text(cx, &presented.card_detail);
                        self.ui
                            .view(cx, ids!(image_rewrite_error))
                            .set_visible(cx, true);
                        self.image_status_with_tone(cx, &presented.status_line, StatusTone::Error);
                        return;
                    }
                }
            } else {
                RewriteTarget::Local {
                    checkpoint: local_checkpoint,
                }
            };
            self.ui
                .view(cx, ids!(image_rewrite_error))
                .set_visible(cx, false);
            let badge = if self.slot_is_external(CapabilitySlot::PromptEnhancement) {
                self.slot_badge(CapabilitySlot::PromptEnhancement)
            } else {
                "本地 Qwen-Image/text_encoder".to_owned()
            };
            let orig_width = self.ui.text_input(cx, ids!(image_width)).text();
            let orig_height = self.ui.text_input(cx, ids!(image_height)).text();
            let i = self.image.as_mut().unwrap();
            i.rewrite_undo
                .begin(prompt.clone(), orig_width, orig_height);
            i.busy = true;
            i.rewriting = true;
            i.stopping = false;
            let result = i.engine.submit(Command::Rewrite {
                prompt,
                images,
                target,
            });
            self.image_status_with_tone(
                cx,
                &format!("正在通过 {badge} 改写提示词…"),
                StatusTone::Warning,
            );
            if let Err(e) = result {
                self.image_error(cx, &e.to_string(), false);
            }
            return;
        }
        if self
            .ui
            .button(cx, ids!(image_reference_choose))
            .clicked(actions)
        {
            let Some(dialog) = self.runtime.dialog("image") else {
                return;
            };
            i.dialog = Some(dialog);
            i.picking_reference = true;
            i.busy = true;
            cx.open_select_file_dialog(
                FileDialog::new()
                    .set_title("选择 1–4 张参考图，按顺序用于编辑".into())
                    .set_multiple(true)
                    .add_filter(
                        "PNG / JPEG / WebP 图像".into(),
                        vec!["png".into(), "jpg".into(), "jpeg".into(), "webp".into()],
                    ),
            );
            return;
        }
        if self
            .ui
            .button(cx, ids!(image_reference_clear))
            .clicked(actions)
        {
            i.references.clear();
            i.controls = None;
            self.ui
                .image(cx, ids!(image_reference_preview))
                .set_texture(cx, None);
            self.ui
                .view(cx, ids!(image_reference_thumb))
                .set_visible(cx, false);
            self.ui
                .label(cx, ids!(image_reference_name))
                .set_text(cx, "未选择参考图 · 文生图");
            self.image_status_with_tone(
                cx,
                "已清除参考图 · 输入画面描述即可生成",
                StatusTone::Warning,
            );
            return;
        }

        if self.ui.button(cx, ids!(image_generate)).clicked(actions) && i.ready {
            let options = (|| -> Result<Options, String> {
                let mut o = Options {
                    prompt: self.ui.text_input(cx, ids!(image_prompt)).text(),
                    negative_prompt: i
                        .cfg_enabled
                        .then(|| self.ui.text_input(cx, ids!(image_negative_prompt)).text()),
                    true_cfg_scale: if i.cfg_enabled {
                        let value: f32 = self
                            .ui
                            .text_input(cx, ids!(image_cfg_scale))
                            .text()
                            .trim()
                            .parse()
                            .map_err(|_| "引导强度须为大于 1 的数字")?;
                        if value <= 1.0 {
                            return Err(
                                "开启负向引导时强度须大于 1；默认快速生成请关闭负向引导".into()
                            );
                        }
                        value
                    } else {
                        1.0
                    },
                    width: self
                        .ui
                        .text_input(cx, ids!(image_width))
                        .text()
                        .trim()
                        .parse()
                        .map_err(|_| "宽度须为整数")?,
                    height: self
                        .ui
                        .text_input(cx, ids!(image_height))
                        .text()
                        .trim()
                        .parse()
                        .map_err(|_| "高度须为整数")?,
                    seed: self
                        .ui
                        .text_input(cx, ids!(image_seed))
                        .text()
                        .trim()
                        .parse()
                        .map_err(|_| "种子须为非负整数")?,
                    images: i.references.clone(),
                    ..Default::default()
                };
                let resolved = o.output_dimensions().map_err(|e| e.to_string())?;
                (o.width, o.height) = resolved;
                // Keep reference quality in step with the requested canvas; cap
                // at the model's default 1024² area for predictable memory use.
                let side = (o.width as f64 * o.height as f64)
                    .sqrt()
                    .min(1024.0)
                    // Area rounding of a non-square 256² reference can fall
                    // below the VL processor's minimum and change its grid.
                    .max(288.0);
                o.reference_resolution = (side / 32.0).round_ties_even() as usize * 32;
                let reference_resolution = self
                    .ui
                    .text_input(cx, ids!(image_reference_resolution))
                    .text();
                if !o.images.is_empty()
                    && !reference_resolution.trim().is_empty()
                    && reference_resolution.trim() != "自动"
                {
                    o.reference_resolution = reference_resolution
                        .trim()
                        .parse()
                        .map_err(|_| "参考图分辨率须为“自动”或 288–1024 内 32 的倍数")?;
                    if o.reference_resolution < 288 {
                        return Err("界面参考图分辨率至少为 288，以适应非正方形图片".into());
                    }
                }
                o.validate().map_err(|e| e.to_string())?;
                Ok(o)
            })();
            let options = match options {
                Ok(o) => o,
                Err(e) => {
                    self.image_status_with_tone(cx, &e, StatusTone::Error);
                    return;
                }
            };
            // Show the effective canvas before dispatch; Diffusers rounds down.
            self.ui
                .text_input(cx, ids!(image_width))
                .set_text(cx, &options.width.to_string());
            self.ui
                .text_input(cx, ids!(image_height))
                .set_text(cx, &options.height.to_string());
            i.busy = true;
            i.stopping = false;
            let result = i.engine.submit(Command::Generate(options));
            self.image_status_with_tone(
                cx,
                "开始生成 · 首次运行需编译 GPU 算子…",
                StatusTone::Warning,
            );
            self.ui.view(cx, ids!(image_progress)).set_visible(cx, true);
            self.image_progress(cx, 0.0);
            if let Err(e) = result {
                self.image_error(cx, &e.to_string(), false);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_tiers_default_to_standard_1024_with_wait_hints() {
        assert_eq!(ImageQualityTier::default(), ImageQualityTier::Standard1024);
        assert_eq!(ImageQualityTier::Fast512.dimensions(), (512, 512));
        assert_eq!(ImageQualityTier::Standard1024.dimensions(), (1024, 1024));
        assert_eq!(ImageQualityTier::High2K.dimensions(), (2048, 2048));
        assert_eq!(
            ImageQualityTier::from_dimensions(512, 512),
            Some(ImageQualityTier::Fast512)
        );
        assert_eq!(
            ImageQualityTier::from_dimensions(1024, 1024),
            Some(ImageQualityTier::Standard1024)
        );
        assert_eq!(
            ImageQualityTier::from_dimensions(2048, 2048),
            Some(ImageQualityTier::High2K)
        );
        assert_eq!(ImageQualityTier::from_dimensions(1696, 2528), None);
        for tier in [
            ImageQualityTier::Fast512,
            ImageQualityTier::Standard1024,
            ImageQualityTier::High2K,
        ] {
            assert!(!tier.wait_hint().is_empty());
            assert!(tier.button_label(true).starts_with("● "));
            assert!(!tier.button_label(false).starts_with("● "));
        }
    }

    #[test]
    fn prompt_rewrite_undo_restores_original_prompt_and_canvas_and_ignores_aborted_attempts() {
        let mut history = RewriteUndoState::default();
        assert!(!history.can_undo());

        // Failed/cancelled rewrite must not expose an undo entry.
        history.begin("原稿一".into(), "1024".into(), "1024".into());
        assert!(!history.can_undo());
        history.abort();
        assert!(!history.can_undo());

        // Successful rewrite commits the undo snapshot.
        history.begin("一只红色陶瓷茶壶".into(), "1024".into(), "1024".into());
        history.commit();
        assert!(history.can_undo());

        // A later aborted rewrite preserves the previously committed undo snapshot.
        history.begin("改写后的长提示词".into(), "1696".into(), "2528".into());
        history.abort();
        assert!(history.can_undo());

        let restored = history.undo().expect("must restore committed original");
        assert_eq!(restored.prompt, "一只红色陶瓷茶壶");
        assert_eq!(restored.width, "1024");
        assert_eq!(restored.height, "1024");
        assert!(!history.can_undo());
    }

    #[test]
    fn transparent_sticker_preset_enables_negative_guidance_cfg_and_targets_standard_1024_rgba() {
        let starter = apply_sticker_preset("", false);
        assert_eq!(starter.tier, ImageQualityTier::Standard1024);
        assert!(starter.prompt.contains("透明背景"));
        assert!(starter.cfg_enabled);
        assert_eq!(
            starter.negative_prompt,
            "opaque white background, solid background"
        );
        assert_eq!(starter.cfg_scale, "2.5");
        assert!(starter.cfg_scale.parse::<f32>().unwrap() > 1.0);

        let edit_starter = apply_sticker_preset("   ", true);
        assert_eq!(edit_starter.tier, ImageQualityTier::Standard1024);
        assert!(edit_starter.prompt.contains("透明背景"));
        assert!(edit_starter.cfg_enabled);
        assert_eq!(edit_starter.negative_prompt, STICKER_NEGATIVE_PROMPT);
        assert_eq!(edit_starter.cfg_scale, STICKER_CFG_SCALE);

        let preserved = apply_sticker_preset("一只赛博朋克柯基", false);
        assert!(preserved.prompt.contains("一只赛博朋克柯基"));
        assert!(preserved.prompt.contains("透明背景"));
        assert!(preserved.cfg_enabled);

        // Applying twice does not duplicate the transparent directive.
        let once_more = apply_sticker_preset(&preserved.prompt, false);
        assert_eq!(once_more.prompt, preserved.prompt);
        assert!(once_more.cfg_enabled);
    }
}
