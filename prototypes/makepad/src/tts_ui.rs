use crate::ActionButtonState;
use crate::ui_feedback::{
    StatusTone, format_external_error, resolve_primary_cta_owner, sanitize_raw_io_error,
    set_status_label, tone_for_engine_update,
};
use crate::{
    App, model_location,
    speech_enhancer::{SpeechEnhancementAvailability, resolve_tts_enhancement_availability},
    tts_engine::{Command, Engine, ReferenceInput},
};
use makepad_widgets::*;
use omni_hub::providers::CapabilitySlot;
use std::path::{Path, PathBuf};

enum ReferenceSelection {
    File(PathBuf),
    Designed,
}

enum Pending {
    Idle,
    Sampling {
        reference: Option<crate::tts_engine::ReferenceInput>,
        design: bool,
        speech_seed: u64,
    },
    LocalEnhancing {
        reference: Option<crate::tts_engine::ReferenceInput>,
        design: bool,
        speech_seed: u64,
    },
    ReadyToSynthesize {
        pair: omni_breeze_tts::enhancement::Pair,
        reference: Option<crate::tts_engine::ReferenceInput>,
        design: bool,
        speech_seed: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExternalErrorOrigin {
    TtsSynthesize,
    PromptEnhance,
}

impl ExternalErrorOrigin {
    fn slot(self) -> CapabilitySlot {
        match self {
            Self::TtsSynthesize => CapabilitySlot::Tts,
            Self::PromptEnhance => CapabilitySlot::PromptEnhancement,
        }
    }

    fn retry_button_label(self) -> &'static str {
        match self {
            Self::TtsSynthesize => "重试合成",
            Self::PromptEnhance => "重试增强",
        }
    }
}

fn classify_external_error_origin(
    tts_external: bool,
    enhance_external: bool,
    pending: &Pending,
) -> Option<ExternalErrorOrigin> {
    if tts_external {
        return Some(ExternalErrorOrigin::TtsSynthesize);
    }
    if enhance_external {
        return match pending {
            Pending::Sampling { .. } => Some(ExternalErrorOrigin::PromptEnhance),
            Pending::Idle | Pending::LocalEnhancing { .. } | Pending::ReadyToSynthesize { .. } => {
                None
            }
        };
    }
    None
}

#[cfg(test)]
fn external_error_banner_text(origin: ExternalErrorOrigin, error: &str) -> String {
    format_external_error(origin.slot().display_name(), error).card_detail
}

pub struct State {
    engine: Engine,
    dialog: Option<crate::desktop_runtime::Dialog>,
    needs_directory: bool,
    output: Option<std::sync::Arc<[f32]>>,
    saving_snapshot: Option<crate::export::Snapshot>,
    exporting: Option<std::sync::mpsc::Receiver<Result<String, String>>>,
    path: PathBuf,
    loaded_path: Option<PathBuf>,
    initialized: bool,
    ready: bool,
    busy: bool,
    playing: bool,
    loading: bool,
    stopping: bool,
    picking: bool,
    saving: bool,
    remember: bool,
    has_audio: bool,
    reference: Option<ReferenceSelection>,
    picking_reference: bool,
    design: bool,
    reusable: bool,
    candidate: u64,
    controls: Option<[bool; 13]>,
    session: omni_breeze_tts::enhancement::Session,
    enhancement_settings: Option<PathBuf>,
    qwen_text_encoder_ready: bool,
    pending: Pending,
    external_error_origin: Option<ExternalErrorOrigin>,
}
impl State {
    pub fn playing(&self) -> bool {
        self.playing
    }
    pub fn is_local_enhancing(&self) -> bool {
        matches!(self.pending, Pending::LocalEnhancing { .. })
    }
    pub fn stop_playback(&mut self) {
        if self.playing {
            self.stopping = true;
            self.engine.cancel();
        }
    }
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

    pub fn new(_root: &Path, path: PathBuf, runtime: crate::desktop_runtime::Runtime) -> Self {
        let enhancement_settings = model_location::tts_enhancement_settings_path();
        let session = enhancement_settings
            .as_ref()
            .and_then(|path| std::fs::read(path).ok())
            .map(|bytes| omni_breeze_tts::enhancement::Session::load(&bytes))
            .unwrap_or_default();
        Self {
            engine: Engine::spawn_shared(SignalToUI::set_ui_signal, runtime),
            dialog: None,
            needs_directory: false,
            output: None,
            saving_snapshot: None,
            exporting: None,
            path,
            loaded_path: None,
            initialized: false,
            ready: false,
            busy: false,
            playing: false,
            loading: false,
            stopping: false,
            picking: false,
            saving: false,
            remember: false,
            has_audio: false,
            reference: None,
            picking_reference: false,
            design: false,
            reusable: false,
            candidate: 1,
            controls: None,
            session,
            enhancement_settings,
            qwen_text_encoder_ready: false,
            pending: Pending::Idle,
            external_error_origin: None,
        }
    }
}
impl App {
    pub fn refresh_tts_enhancement_availability(&mut self) {
        let image_dir =
            self.checkpoint_directory(omni_hub::catalog::CheckpointId::QwenImage21Turbo);
        let has_local = omni_qwen_image::rewrite::local::checkpoint_has_text_encoder(&image_dir);
        if let Some(t) = self.tts.as_mut()
            && t.qwen_text_encoder_ready != has_local
        {
            t.qwen_text_encoder_ready = has_local;
            t.controls = None;
        }
    }
    fn current_tts_enhancement_availability(&self) -> SpeechEnhancementAvailability {
        let tts_external = self.slot_is_external(CapabilitySlot::Tts);
        let enhance_external = self.slot_is_external(CapabilitySlot::PromptEnhancement);
        if tts_external {
            return SpeechEnhancementAvailability::Unavailable;
        }
        if enhance_external {
            return SpeechEnhancementAvailability::External;
        }
        let image_dir =
            self.checkpoint_directory(omni_hub::catalog::CheckpointId::QwenImage21Turbo);
        if self.tts.as_ref().is_some_and(|t| t.qwen_text_encoder_ready) {
            SpeechEnhancementAvailability::LocalQwenTextEncoder {
                checkpoint: image_dir,
            }
        } else {
            resolve_tts_enhancement_availability(false, false, &image_dir)
        }
    }
    pub fn on_local_speech_enhance_progress(&mut self, cx: &mut Cx, message: &str) {
        if self.tts.as_ref().is_some_and(|t| t.is_local_enhancing()) {
            self.tts_status_with_tone(cx, message, StatusTone::Warning);
        }
    }
    pub fn on_local_speech_enhanced(
        &mut self,
        cx: &mut Cx,
        pair: Option<omni_breeze_tts::enhancement::Pair>,
    ) {
        if self.tts.as_ref().is_some_and(|t| t.is_local_enhancing()) {
            self.enhanced_ready(cx, pair);
        }
    }
    pub fn on_local_speech_enhance_cancelled(&mut self, cx: &mut Cx, message: &str) {
        let Some(t) = self.tts.as_mut() else {
            return;
        };
        if !t.is_local_enhancing() {
            return;
        }
        t.pending = Pending::Idle;
        t.busy = false;
        t.stopping = false;
        t.controls = None;
        self.tts_status_with_tone(cx, message, StatusTone::Warning);
    }
    pub fn on_local_speech_enhance_error(&mut self, cx: &mut Cx, message: &str) {
        if self.tts.as_ref().is_some_and(|t| t.is_local_enhancing()) {
            self.tts_error(cx, message, false);
        }
    }
    pub fn on_tts_provider_changed(&mut self, cx: &mut Cx) {
        if let Some(t) = self.tts.as_mut() {
            t.controls = None;
            t.external_error_origin = None;
        }
        self.ui
            .view(cx, ids!(tts_external_error))
            .set_visible(cx, false);
        if self.slot_is_external(CapabilitySlot::Tts) {
            self.ui.view(cx, ids!(tts_recovery)).set_visible(cx, false);
            self.tts_status_with_tone(
                cx,
                &format!(
                    "已切至{} · 可直接合成并播放（Breeze 本地扩展已禁用）",
                    self.slot_badge(CapabilitySlot::Tts)
                ),
                StatusTone::Ready,
            );
        } else if self.tts.as_ref().is_some_and(|t| t.ready) {
            self.tts_status_with_tone(
                cx,
                "已切回本地模型 · Breeze-TTS-2 已就绪",
                StatusTone::Ready,
            );
        } else {
            self.tts_status_with_tone(
                cx,
                "已切回本地模型 · 点击「载入语音模型」使用 Breeze-TTS-2",
                StatusTone::Warning,
            );
        }
    }
    pub fn activate_tts(&mut self, cx: &mut Cx) {
        if self.inference_busy() || self.runtime.dialog_busy() {
            return;
        }
        if self
            .tts
            .as_ref()
            .is_some_and(|t| t.needs_directory && !t.busy)
        {
            self.choose_tts(cx);
            return;
        }
        if self.tts.as_ref().is_some_and(|t| !t.ready && !t.busy) {
            self.load_tts(cx);
        }
    }
    fn set_tts_design_mode(&mut self, cx: &mut Cx, design: bool) {
        let Some(t) = self.tts.as_mut() else {
            return;
        };
        t.design = design;
        t.controls = None;
        self.ui
            .view(cx, ids!(tts_reference_group))
            .set_visible(cx, !design);
        self.ui
            .view(cx, ids!(tts_design_presets))
            .set_visible(cx, design);
        self.ui
            .view(cx, ids!(tts_design_results))
            .set_visible(cx, design);
        self.ui.button(cx, ids!(tts_design_mode)).set_text(
            cx,
            if design {
                "● 音色设计"
            } else {
                "音色设计"
            },
        );
        self.ui.button(cx, ids!(tts_speech_mode)).set_text(
            cx,
            if design {
                "朗读与克隆"
            } else {
                "● 朗读与克隆"
            },
        );
        self.ui.label(cx, ids!(tts_text_title)).set_text(
            cx,
            if design {
                "试听文字"
            } else {
                "要朗读的文字"
            },
        );
        self.ui.label(cx, ids!(tts_instruction_title)).set_text(
            cx,
            if design {
                "想要的声音（必填）"
            } else {
                "声音描述（可选）"
            },
        );
        self.ui.button(cx, ids!(tts_synthesize)).set_text(
            cx,
            if design {
                "生成并试听"
            } else {
                "合成并播放"
            },
        );
        if design
            && self
                .ui
                .text_input(cx, ids!(tts_text))
                .text()
                .trim()
                .is_empty()
        {
            self.ui.text_input(cx, ids!(tts_text)).set_text(
                cx,
                "你好，很高兴认识你。今天一起听听这个声音，感受它的语气和节奏。",
            );
        }
    }
    fn tts_status_with_tone(&self, cx: &mut Cx, text: &str, tone: StatusTone) {
        set_status_label(&self.ui, cx, ids!(tts_status), text, tone);
    }
    fn load_tts(&mut self, cx: &mut Cx) {
        if self.runtime.busy() {
            return;
        }
        let Some(t) = self.tts.as_mut() else {
            return;
        };
        t.needs_directory = false;
        t.initialized = true;
        t.ready = false;
        t.busy = true;
        t.loading = true;
        t.reusable = false;
        if matches!(t.reference, Some(ReferenceSelection::Designed))
            && t.loaded_path.as_ref().is_some_and(|prev| prev != &t.path)
        {
            t.reference = None;
            self.ui
                .text_input(cx, ids!(tts_reference_text))
                .set_is_read_only(cx, false);
            self.ui
                .text_input(cx, ids!(tts_reference_text))
                .set_text(cx, "");
            self.ui
                .label(cx, ids!(tts_reference_name))
                .set_text(cx, "可选 · 建议 3–10 秒清晰人声");
        }
        let result = t.engine.submit(Command::Load(t.path.clone()));
        self.ui.view(cx, ids!(tts_recovery)).set_visible(cx, false);
        self.ui.view(cx, ids!(tts_progress)).set_visible(cx, true);
        self.tts_progress(cx, 0.0);
        self.tts_status_with_tone(cx, "正在加载 Breeze-TTS-2…", StatusTone::Warning);
        if let Err(error) = result {
            self.tts_error(cx, &error.to_string(), true);
        }
    }
    fn choose_tts(&mut self, cx: &mut Cx) {
        let Some(t) = self.tts.as_mut() else {
            return;
        };
        if t.picking || self.transcription.choosing_model() {
            return;
        }
        let Some(dialog) = self.runtime.dialog("tts") else {
            return;
        };
        t.dialog = Some(dialog);
        t.needs_directory = false;
        t.picking = true;
        t.busy = true;
        t.loading = true;
        crate::workspace_ui::choose_directory(
            cx,
            &t.path,
            "选择 Breeze-TTS-2 模型目录（需包含 audio_tokenizer 子目录）",
        );
    }
    fn tts_progress(&self, cx: &mut Cx, progress: f64) {
        crate::workspace_ui::set_progress(
            &self.ui,
            cx,
            ids!(tts_progress),
            ids!(tts_progress_fill),
            progress,
        );
    }
    fn tts_error(&mut self, cx: &mut Cx, error: &str, fatal: bool) {
        let tts_external = self.slot_is_external(CapabilitySlot::Tts);
        let enhance_external = self.slot_is_external(CapabilitySlot::PromptEnhancement);
        let origin = self.tts.as_ref().and_then(|t| {
            classify_external_error_origin(tts_external, enhance_external, &t.pending)
        });
        let Some(t) = self.tts.as_mut() else {
            return;
        };
        t.pending = Pending::Idle;
        if t.loading || fatal {
            t.ready = false;
        }
        t.busy = false;
        t.loading = false;
        t.stopping = false;
        t.playing = false;
        t.controls = None;
        self.ui.view(cx, ids!(tts_progress)).set_visible(cx, false);
        if let Some(origin) = origin {
            let clean = sanitize_raw_io_error(error, "请检查外部提供方配置");
            let presented = format_external_error(origin.slot().display_name(), &clean);
            t.external_error_origin = Some(origin);
            self.ui.view(cx, ids!(tts_recovery)).set_visible(cx, false);
            self.ui
                .label(cx, ids!(tts_ext_error_info))
                .set_text(cx, &presented.card_detail);
            self.ui
                .button(cx, ids!(tts_ext_retry))
                .set_text(cx, origin.retry_button_label());
            self.ui
                .view(cx, ids!(tts_external_error))
                .set_visible(cx, true);
            self.tts_status_with_tone(cx, &presented.status_line, StatusTone::Error);
            return;
        }
        let clean = sanitize_raw_io_error(error, "请检查模型目录或参考音频文件");
        self.ui
            .view(cx, ids!(tts_recovery))
            .set_visible(cx, !t.ready);
        let not_ready = !t.ready;
        self.tts_status_with_tone(cx, &format!("错误：{clean}"), StatusTone::Error);
        if not_ready {
            self.notify_panel_load_error(cx, omni_hub::catalog::CheckpointId::BreezeTts2, &clean);
        }
    }
    pub fn refresh_tts_controls(&mut self, cx: &mut Cx) {
        let other_busy = self.inference_busy();
        let dialog_busy = self.runtime.dialog_busy();
        let tts_external = self.slot_is_external(CapabilitySlot::Tts);
        let enhance_external = self.slot_is_external(CapabilitySlot::PromptEnhancement);
        let recovery_visible =
            self.checkpoint_recovery_visible(omni_hub::catalog::CheckpointId::BreezeTts2);
        let cta_enabled =
            resolve_primary_cta_owner(tts_external, recovery_visible).work_action_enabled();
        let Some(t) = self.tts.as_mut() else {
            return;
        };
        let state = [
            t.busy,
            t.loading,
            t.ready,
            t.stopping,
            t.has_audio,
            other_busy,
            dialog_busy,
            self.workspace.is_speech(),
            t.session.enabled(),
            tts_external,
            enhance_external,
            t.qwen_text_encoder_ready,
            recovery_visible,
        ];
        if t.controls == Some(state) {
            return;
        }
        t.controls = Some(state);
        let idle = !t.busy && !other_busy && !dialog_busy;
        let local_breeze = !tts_external;
        self.ui.button(cx, ids!(tts_load)).set_visible(cx, false);
        self.ui
            .view(cx, ids!(tts_external_notice_row))
            .set_visible(cx, tts_external);
        if tts_external {
            self.ui.label(cx, ids!(tts_external_notice)).set_text(
                cx,
                "当前使用外部 TTS（/v1/audio/speech），Breeze 本地声音克隆、音色设计与行内语音事件增强已禁用。",
            );
        }
        self.ui.button(cx, ids!(tts_synthesize)).set_text(
            cx,
            if tts_external {
                "合成并播放"
            } else if t.loading {
                "正在载入…"
            } else if !cta_enabled {
                if t.design {
                    "生成并试听"
                } else {
                    "合成并播放"
                }
            } else if !t.ready {
                "载入语音模型"
            } else if t.design {
                "生成并试听"
            } else {
                "合成并播放"
            },
        );
        self.ui
            .button(cx, ids!(tts_synthesize))
            .set_action_enabled(cx, idle && (tts_external || (!t.loading && cta_enabled)));
        self.ui.button(cx, ids!(tts_stop)).set_visible(cx, t.busy);
        self.ui.button(cx, ids!(tts_stop)).set_action_enabled(
            cx,
            t.busy && !t.stopping && !t.picking && !t.picking_reference,
        );
        self.ui.button(cx, ids!(tts_save)).set_action_enabled(
            cx,
            t.output.is_some() && !t.saving && !self.runtime.dialog_busy(),
        );
        self.ui
            .button(cx, ids!(tts_choose))
            .set_action_enabled(cx, idle && local_breeze);
        self.ui
            .button(cx, ids!(tts_retry))
            .set_action_enabled(cx, idle && local_breeze);
        self.ui.button(cx, ids!(tts_replay)).set_action_enabled(
            cx,
            !t.busy && t.output.is_some() && !self.runtime.dialog_busy(),
        );
        self.ui
            .button(cx, ids!(tts_design_mode))
            .set_action_enabled(cx, idle && local_breeze);
        self.ui
            .button(cx, ids!(tts_speech_mode))
            .set_action_enabled(cx, idle && local_breeze);
        self.ui
            .button(cx, ids!(tts_design_next))
            .set_action_enabled(cx, idle && local_breeze && t.ready && t.design);
        self.ui.button(cx, ids!(tts_design_use)).set_action_enabled(
            cx,
            idle && local_breeze && t.ready && t.design && t.reusable,
        );
        for id in [
            ids!(tts_voice_gentle),
            ids!(tts_voice_warm),
            ids!(tts_voice_bright),
            ids!(tts_voice_english),
        ] {
            self.ui
                .button(cx, id)
                .set_action_enabled(cx, idle && local_breeze);
        }
        self.ui
            .button(cx, ids!(tts_reference_choose))
            .set_action_enabled(cx, idle && local_breeze);
        self.ui
            .button(cx, ids!(tts_reference_clear))
            .set_action_enabled(cx, idle && local_breeze && t.reference.is_some());
        self.ui
            .text_input(cx, ids!(tts_instruction))
            .set_is_read_only(cx, tts_external);
        self.ui
            .text_input(cx, ids!(tts_reference_text))
            .set_is_read_only(
                cx,
                tts_external || matches!(t.reference, Some(ReferenceSelection::Designed)),
            );
        let enhance_available = local_breeze && (enhance_external || t.qwen_text_encoder_ready);
        self.ui
            .view(cx, ids!(tts_enhance_group))
            .set_visible(cx, enhance_available);
        if enhance_available {
            self.ui.button(cx, ids!(tts_enhance)).set_text(
                cx,
                if t.session.enabled() {
                    "● 提示词增强"
                } else {
                    "提示词增强"
                },
            );
            self.ui
                .button(cx, ids!(tts_enhance))
                .set_action_enabled(cx, idle && local_breeze);
        }
    }
    pub fn poll_tts(&mut self, cx: &mut Cx) {
        if let Some(t) = self.tts.as_mut() {
            if let Some(result) = t.exporting.as_ref().and_then(|rx| rx.try_recv().ok()) {
                t.exporting = None;
                t.saving = false;
                t.controls = None;
                match result {
                    Ok(msg) => self.tts_status_with_tone(cx, &msg, StatusTone::Ready),
                    Err(e) => {
                        self.tts_status_with_tone(cx, &format!("保存失败：{e}"), StatusTone::Error)
                    }
                }
            }
        }
        let updates: Vec<_> = self
            .tts
            .as_ref()
            .map(|t| t.engine.updates.try_iter().collect())
            .unwrap_or_default();
        for mut update in updates {
            if update.kind == "enhanced" {
                self.enhanced_ready(cx, update.enhanced_pair.take());
                continue;
            }
            let Some(t) = self.tts.as_mut() else {
                return;
            };
            match update.kind {
                "generated" => {
                    if let Some(audio) = update.audio {
                        t.output = Some(audio);
                    }
                    t.has_audio = t.output.is_some();
                    t.playing = true;
                    t.controls = None;
                }
                "replaying" => {
                    t.playing = true;
                    self.tts_status_with_tone(cx, &update.message, StatusTone::Warning);
                }
                "loading" => {
                    self.tts_progress(cx, update.progress);
                    self.tts_status_with_tone(cx, &update.message, StatusTone::Warning);
                }
                "ready" => {
                    t.ready = true;
                    t.loading = false;
                    t.loaded_path = Some(t.path.clone());
                    let remember_path = t.remember.then(|| {
                        t.remember = false;
                        t.path.clone()
                    });
                    let pending_synth = match std::mem::replace(&mut t.pending, Pending::Idle) {
                        Pending::ReadyToSynthesize {
                            pair,
                            reference,
                            design,
                            speech_seed,
                        } => Some((pair, reference, design, speech_seed)),
                        other => {
                            t.pending = other;
                            None
                        }
                    };
                    if pending_synth.is_none() {
                        t.busy = false;
                    }
                    let result = remember_path
                        .map(|path| {
                            self.remember_checkpoint_directory(
                                omni_hub::catalog::CheckpointId::BreezeTts2,
                                &path,
                            )
                        })
                        .transpose();
                    self.ui.view(cx, ids!(tts_progress)).set_visible(cx, false);
                    self.ui.view(cx, ids!(tts_recovery)).set_visible(cx, false);
                    self.clear_panel_load_error(cx, omni_hub::catalog::CheckpointId::BreezeTts2);
                    if let Some((pair, reference, design, speech_seed)) = pending_synth {
                        self.tts_status_with_tone(
                            cx,
                            "Breeze-TTS-2 已重载，正在合成增强后的朗读…",
                            StatusTone::Warning,
                        );
                        self.submit_pair(
                            cx,
                            pair.speech_text,
                            pair.voice_instruction,
                            speech_seed,
                            reference,
                            design,
                        );
                    } else {
                        self.tts_status_with_tone(cx, &update.message, StatusTone::Ready);
                        if let Err(error) = result {
                            self.tts_status_with_tone(
                                cx,
                                &format!("模型已就绪 · 目录未保存：{error}"),
                                StatusTone::Warning,
                            );
                        }
                    }
                }
                "missing" => {
                    t.ready = false;
                    self.ui.view(cx, ids!(tts_progress)).set_visible(cx, false);
                    self.ui.view(cx, ids!(tts_recovery)).set_visible(cx, true);
                    t.busy = false;
                    t.loading = false;
                    t.needs_directory = false;
                    self.tts_status_with_tone(cx, &update.message, StatusTone::Error);
                    self.notify_panel_missing(cx, omni_hub::catalog::CheckpointId::BreezeTts2);
                }
                "audio" | "draining" | "done" => {
                    t.has_audio = t.output.is_some();
                    if update.kind == "done" {
                        t.pending = Pending::Idle;
                        t.playing = false;
                        t.busy = false;
                        t.stopping = false;
                        t.reusable = update.reusable;
                        if let Some(seed) = update.design_seed {
                            self.ui.label(cx, ids!(tts_design_candidate)).set_text(
                                cx,
                                &format!("候选 {} · 已完成", seed.saturating_sub(41)),
                            );
                        } else if t.design {
                            self.ui
                                .label(cx, ids!(tts_design_candidate))
                                .set_text(cx, &format!("候选 {} · 未完成", t.candidate));
                        }
                    }
                    if !t.stopping {
                        let tone = if update.kind == "done" {
                            if update.message.starts_with("已停止")
                                || update.message.contains("上限")
                            {
                                StatusTone::Warning
                            } else {
                                StatusTone::Ready
                            }
                        } else {
                            StatusTone::Warning
                        };
                        self.tts_status_with_tone(cx, &update.message, tone);
                    }
                    if let Some(playback) = &update.playback {
                        let first = playback
                            .first_playback_seconds
                            .map(|s| format!("{s:.2} s"))
                            .unwrap_or_else(|| "等待播放".into());
                        self.ui.label(cx, ids!(tts_metrics)).set_text(
                            cx,
                            &format!(
                                "音频 {:.2} s  ·  首声 {}  ·  缓冲 {:.2} s  ·  生成 {:.2} s",
                                update.audio_seconds,
                                first,
                                playback.buffered_seconds,
                                update.elapsed
                            ),
                        );
                    } else {
                        self.ui.label(cx, ids!(tts_metrics)).set_text(
                            cx,
                            &format!(
                                "音频 {:.2} s  ·  首段 {:.2} s  ·  生成 {:.2} s  ·  RTF {:.3}",
                                update.audio_seconds,
                                update.first_audio.unwrap_or(0.0),
                                update.elapsed,
                                update.elapsed / update.audio_seconds.max(0.001)
                            ),
                        );
                    }
                }
                "replayed" | "voice_cancelled" => {
                    t.playing = false;
                    t.busy = false;
                    t.stopping = false;
                    t.controls = None;
                    let tone = if update.kind == "replayed" && !update.message.contains("已停止")
                    {
                        StatusTone::Ready
                    } else {
                        StatusTone::Warning
                    };
                    self.tts_status_with_tone(cx, &update.message, tone);
                }
                "voice_ready" => {
                    t.busy = false;
                    t.stopping = false;
                    t.reference = Some(ReferenceSelection::Designed);
                    t.controls = None;
                    self.ui.label(cx, ids!(tts_reference_name)).set_text(
                        cx,
                        &format!(
                            "已设计音色 · 候选 {}",
                            update.design_seed.unwrap_or(42).saturating_sub(41)
                        ),
                    );
                    self.ui
                        .text_input(cx, ids!(tts_reference_text))
                        .set_text(cx, update.reference_text.as_deref().unwrap_or_default());
                    self.ui
                        .text_input(cx, ids!(tts_reference_text))
                        .set_is_read_only(cx, true);
                    self.ui
                        .text_input(cx, ids!(tts_instruction))
                        .set_text(cx, "");
                    self.set_tts_design_mode(cx, false);
                    self.tts_status_with_tone(cx, &update.message, StatusTone::Ready);
                }
                "load_cancelled" | "cancelled" => {
                    if let Some(t) = self.tts.as_mut() {
                        t.pending = Pending::Idle;
                        if t.loading {
                            t.ready = false;
                        }
                        t.busy = false;
                        t.loading = false;
                        t.stopping = false;
                        t.playing = false;
                        t.controls = None;
                    }
                    self.ui.view(cx, ids!(tts_progress)).set_visible(cx, false);
                    self.tts_status_with_tone(cx, &update.message, StatusTone::Warning);
                }
                "error" | "fatal" => {
                    self.tts_error(cx, &update.message, update.kind == "fatal");
                }
                "unloaded" => {
                    t.ready = false;
                    t.loading = false;
                    t.reusable = false;
                    t.controls = None;
                    self.ui.view(cx, ids!(tts_progress)).set_visible(cx, false);
                    // When local Qwen-Image/text_encoder evicts idle Breeze on <=36 GB Macs
                    // during TTS prompt enhancement, keep the pending enhancement flow alive
                    // so Breeze reloads automatically once the enhanced pair returns.
                    if !t.is_local_enhancing() {
                        t.busy = false;
                        t.stopping = false;
                        t.pending = Pending::Idle;
                        self.tts_status_with_tone(cx, &update.message, StatusTone::Warning);
                    }
                }
                _ => self.tts_status_with_tone(
                    cx,
                    &update.message,
                    tone_for_engine_update(update.kind),
                ),
            }
        }
    }
    pub fn handle_tts_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        if self.tts.is_none() {
            return;
        }
        let inference_busy = self.inference_busy();
        for action in actions {
            let t = self.tts.as_mut().unwrap();
            match action.downcast_ref::<FileDialogAction>() {
                Some(FileDialogAction::FolderSelected(path)) if t.picking => {
                    t.dialog.take();
                    t.picking = false;
                    let selected = model_location::selected_directory(path);
                    t.path = selected.clone();
                    t.remember = true;
                    t.ready = false;
                    t.initialized = false;
                    t.busy = false;
                    t.loading = false;
                    self.sync_checkpoint_directory(
                        cx,
                        omni_hub::catalog::CheckpointId::BreezeTts2,
                        selected,
                    );
                    if self.workspace.is_speech() && !self.runtime.busy() {
                        self.load_tts(cx);
                    }
                }
                Some(FileDialogAction::FolderCancelled) if t.picking => {
                    t.dialog.take();
                    t.picking = false;
                    t.busy = false;
                    t.loading = false;
                    self.tts_status_with_tone(
                        cx,
                        "尚未选择模型 · 选择目录后自动加载",
                        StatusTone::Warning,
                    );
                }
                Some(FileDialogAction::SaveFileSelected { path, .. })
                    if t.saving && t.dialog.is_some() =>
                {
                    t.dialog.take();
                    t.exporting = t
                        .saving_snapshot
                        .take()
                        .map(|snapshot| snapshot.save(path.clone(), SignalToUI::set_ui_signal));
                    t.controls = None;
                }
                Some(FileDialogAction::SaveFileCancelled { .. })
                    if t.saving && t.dialog.is_some() =>
                {
                    t.dialog.take();
                    t.saving_snapshot = None;
                    t.saving = false;
                    t.controls = None;
                }
                Some(FileDialogAction::FileSelected { paths, .. }) if t.picking_reference => {
                    t.dialog.take();
                    t.picking_reference = false;
                    t.busy = false;
                    t.controls = None;
                    if let Some(path) = paths.first() {
                        t.reference = Some(ReferenceSelection::File(path.clone()));
                        self.ui
                            .text_input(cx, ids!(tts_reference_text))
                            .set_is_read_only(cx, false);
                        self.ui
                            .label(cx, ids!(tts_reference_name))
                            .set_text(cx, &path.file_name().unwrap_or_default().to_string_lossy());
                        self.tts_status_with_tone(
                            cx,
                            "已选择参考音频 · 请填写音频中实际说出的文字",
                            StatusTone::Ready,
                        );
                    }
                }
                Some(FileDialogAction::FileCancelled { .. }) if t.picking_reference => {
                    t.dialog.take();
                    t.picking_reference = false;
                    t.busy = false;
                    self.tts_status_with_tone(cx, "已取消选择参考音频", StatusTone::Warning);
                }
                _ => {}
            }
        }
        if !self.workspace.is_speech() {
            return;
        }
        let t = self.tts.as_mut().unwrap();
        if self.ui.button(cx, ids!(tts_stop)).clicked(actions)
            && t.busy
            && !t.picking
            && !t.picking_reference
        {
            t.stopping = true;
            if t.is_local_enhancing() {
                self.runtime.stop();
                self.tts_status_with_tone(cx, "正在停止本地提示词增强…", StatusTone::Warning);
            } else {
                t.engine.cancel();
                self.tts_status_with_tone(cx, "正在停止合成 · 扬声器已静音", StatusTone::Warning);
            }
            return;
        }
        if self.ui.button(cx, ids!(tts_save)).clicked(actions) && t.output.is_some() && !t.saving {
            let Some(dialog) = self.runtime.dialog("tts") else {
                return;
            };
            t.dialog = Some(dialog);
            t.saving_snapshot = t.output.clone().map(crate::export::Snapshot::Audio);
            t.saving = true;
            t.controls = None;
            cx.open_save_file_dialog(
                FileDialog::new()
                    .set_title("保存合成音频".into())
                    .set_filename("breeze.wav".into()),
            );
            return;
        }
        if self.ui.button(cx, ids!(tts_replay)).clicked(actions)
            && !t.busy
            && t.output.is_some()
            && !self.runtime.dialog_busy()
        {
            if let Some(o) = &mut self.omni {
                o.stop_playback();
            }
            t.playing = true;
            t.busy = true;
            t.stopping = false;
            if let Err(error) = t
                .engine
                .submit(Command::Replay(t.output.as_ref().unwrap().clone()))
            {
                self.tts_error(cx, &error.to_string(), false);
            }
            return;
        }
        if t.busy || inference_busy || self.runtime.dialog_busy() {
            return;
        }
        if self
            .ui
            .button(cx, ids!(tts_ext_switch_local))
            .clicked(actions)
        {
            let slot = self
                .tts
                .as_ref()
                .and_then(|t| t.external_error_origin)
                .map(ExternalErrorOrigin::slot)
                .unwrap_or(CapabilitySlot::Tts);
            self.switch_slot_to_local(cx, slot);
            return;
        }
        if self
            .ui
            .button(cx, ids!(tts_ext_open_settings))
            .clicked(actions)
        {
            self.open_providers_settings(cx);
            return;
        }
        let ext_retry_clicked = self.ui.button(cx, ids!(tts_ext_retry)).clicked(actions);
        let ext_retry_origin = ext_retry_clicked
            .then(|| self.tts.as_ref().and_then(|t| t.external_error_origin))
            .flatten();
        let tts_external = self.slot_is_external(CapabilitySlot::Tts);
        if tts_external
            && (self.ui.button(cx, ids!(tts_synthesize)).clicked(actions) || ext_retry_clicked)
        {
            let text = self.ui.text_input(cx, ids!(tts_text)).text();
            if text.trim().is_empty() {
                self.tts_status_with_tone(cx, "请输入要合成的文本", StatusTone::Error);
                return;
            }
            let target = match self.resolve_slot_external(CapabilitySlot::Tts) {
                Ok(Some(t)) => t,
                Ok(None) => return,
                Err(err) => {
                    self.tts_error(cx, &err, false);
                    return;
                }
            };
            self.ui
                .view(cx, ids!(tts_external_error))
                .set_visible(cx, false);
            if let Some(o) = &mut self.omni {
                o.stop_playback();
            }
            let t = self.tts.as_mut().unwrap();
            t.external_error_origin = None;
            t.busy = true;
            t.reusable = false;
            t.stopping = false;
            t.controls = None;
            let badge = target.display_badge();
            let result = t
                .engine
                .submit(Command::SynthesizeExternal { text, target });
            self.tts_status_with_tone(
                cx,
                &format!("正在请求 {badge} 合成语音…"),
                StatusTone::Warning,
            );
            if let Err(error) = result {
                self.tts_error(cx, &error.to_string(), false);
            }
            return;
        }
        if tts_external {
            return;
        }
        let t = self.tts.as_mut().unwrap();
        if self.ui.button(cx, ids!(tts_design_mode)).clicked(actions) {
            self.reveal_tts_details(cx);
            self.set_tts_design_mode(cx, true);
            self.tts_status_with_tone(
                cx,
                "描述想要的声音，生成试听后可换个候选或直接选用",
                StatusTone::Warning,
            );
            return;
        }
        if self.ui.button(cx, ids!(tts_speech_mode)).clicked(actions) {
            self.set_tts_design_mode(cx, false);
            return;
        }
        for (id, description) in [
            (
                ids!(tts_voice_gentle),
                "一位温柔自信的年轻女性，声音清晰，音色温暖柔和，语气亲切，语速自然。",
            ),
            (
                ids!(tts_voice_warm),
                "一位沉稳的成年男性，声音低沉温暖，吐字清晰，语气从容可靠，以平稳自然的节奏讲述。",
            ),
            (
                ids!(tts_voice_bright),
                "一位清朗的年轻男性，声音明亮有活力，吐字干净，语气轻快友好，语速自然。",
            ),
            (
                ids!(tts_voice_english),
                "A warm, thoughtful young woman with a clear voice and a calm, reflective delivery.",
            ),
        ] {
            if self.ui.button(cx, id).clicked(actions) && t.design {
                self.ui
                    .text_input(cx, ids!(tts_instruction))
                    .set_text(cx, description);
                return;
            }
        }

        if self.ui.button(cx, ids!(tts_design_use)).clicked(actions) && t.design && t.reusable {
            t.busy = true;
            t.stopping = false;
            if let Err(error) = t.engine.submit(Command::UseDesign) {
                self.tts_error(cx, &error.to_string(), false);
            }
            return;
        }
        if self
            .ui
            .button(cx, ids!(tts_reference_choose))
            .clicked(actions)
        {
            if t.design {
                return;
            }
            let Some(dialog) = self.runtime.dialog("tts") else {
                return;
            };
            t.dialog = Some(dialog);
            t.picking_reference = true;
            t.busy = true;
            cx.open_select_file_dialog(
                FileDialog::new()
                    .set_title("选择参考 WAV（建议 3–10 秒清晰人声）".into())
                    .add_filter("WAV 音频".into(), vec!["wav".into()]),
            );
            return;
        }
        if self
            .ui
            .button(cx, ids!(tts_reference_clear))
            .clicked(actions)
        {
            t.reference = None;
            self.ui
                .text_input(cx, ids!(tts_reference_text))
                .set_is_read_only(cx, false);
            t.controls = None;
            self.ui
                .text_input(cx, ids!(tts_reference_text))
                .set_text(cx, "");
            self.ui
                .label(cx, ids!(tts_reference_name))
                .set_text(cx, "可选 · 建议 3–10 秒清晰人声");
            self.tts_status_with_tone(cx, "已清除参考声音", StatusTone::Warning);
            return;
        }
        if self.ui.button(cx, ids!(tts_choose)).clicked(actions) {
            self.choose_tts(cx);
            return;
        }
        if self.ui.button(cx, ids!(tts_retry)).clicked(actions) {
            self.load_tts(cx);
            return;
        }
        if self.ui.button(cx, ids!(tts_enhance)).clicked(actions) {
            let enabled = !t.session.enabled();
            t.session.set_enabled(enabled);
            t.controls = None;
            if !enabled {
                t.pending = Pending::Idle;
            }
            self.remember_enhancement();
            self.tts_status_with_tone(
                cx,
                if enabled {
                    "提示词增强已打开。合成前会先改写朗读文字和声音描述"
                } else {
                    "提示词增强已关闭"
                },
                if enabled {
                    StatusTone::Ready
                } else {
                    StatusTone::Warning
                },
            );
            return;
        }

        let next_candidate = t.design && self.ui.button(cx, ids!(tts_design_next)).clicked(actions);
        let retry_enhance = ext_retry_origin == Some(ExternalErrorOrigin::PromptEnhance);
        if (self.ui.button(cx, ids!(tts_synthesize)).clicked(actions)
            || next_candidate
            || retry_enhance)
            && t.ready
        {
            let text = self.ui.text_input(cx, ids!(tts_text)).text();
            if text.trim().is_empty() {
                self.tts_status_with_tone(cx, "请输入要合成的文本", StatusTone::Error);
                return;
            }
            let instruction = self.ui.text_input(cx, ids!(tts_instruction)).text();
            if t.design && instruction.trim().is_empty() {
                self.tts_status_with_tone(
                    cx,
                    "请描述想要的声音，或选择一个描述示例",
                    StatusTone::Error,
                );
                return;
            }
            let reference_text = self.ui.text_input(cx, ids!(tts_reference_text)).text();
            let has_reference = t.reference.is_some();
            if !t.design && has_reference == reference_text.trim().is_empty() {
                self.tts_status_with_tone(
                    cx,
                    if has_reference {
                        "请填写参考音频中实际说出的文字"
                    } else {
                        "参考文字需要配套参考 WAV，请选择音频或清空参考文字"
                    },
                    StatusTone::Error,
                );
                return;
            }
            let reference = if t.design {
                None
            } else {
                t.reference.as_ref().map(|r| match r {
                    ReferenceSelection::File(path) => ReferenceInput::File {
                        path: path.clone(),
                        text: reference_text,
                    },
                    ReferenceSelection::Designed => ReferenceInput::Designed,
                })
            };
            if next_candidate {
                t.candidate = t.candidate.saturating_add(1);
            }
            let seed = if t.design {
                t.candidate.wrapping_add(41)
            } else {
                42
            };
            if t.design {
                self.ui
                    .label(cx, ids!(tts_design_candidate))
                    .set_text(cx, &format!("候选 {} · 正在生成", t.candidate));
            }
            let design = t.design;
            let session_enabled = t.session.enabled();
            let availability = self.current_tts_enhancement_availability();
            let enhance = session_enabled && availability.is_available();
            let t = self.tts.as_mut().unwrap();
            t.external_error_origin = None;
            t.busy = true;
            t.reusable = false;
            t.stopping = false;
            t.controls = None;
            if let Some(o) = &mut self.omni {
                o.stop_playback();
            }
            self.ui
                .view(cx, ids!(tts_external_error))
                .set_visible(cx, false);
            if enhance {
                match availability {
                    SpeechEnhancementAvailability::External => {
                        let target =
                            match self.resolve_slot_external(CapabilitySlot::PromptEnhancement) {
                                Ok(Some(target)) => target,
                                Ok(None) => {
                                    self.tts_error(cx, "未配置外部提示词增强网关", false);
                                    return;
                                }
                                Err(err) => {
                                    self.tts_error(cx, &err, false);
                                    return;
                                }
                            };
                        let enhance_badge = target.display_badge();
                        let t = self.tts.as_mut().unwrap();
                        t.pending = Pending::Sampling {
                            reference: reference.clone(),
                            design,
                            speech_seed: seed,
                        };
                        let enhance_seed = t.session.next_seed();
                        let prompt = t.session.enhancer_prompt().to_string();
                        let result = t.engine.submit(Command::EnhanceExternal {
                            source: omni_breeze_tts::enhancement::Source {
                                speech_text: text,
                                voice_instruction: instruction,
                            },
                            prompt,
                            seed: enhance_seed,
                            target,
                        });
                        self.tts_status_with_tone(
                            cx,
                            &format!("正在用 {enhance_badge} 增强朗读文字和声音描述"),
                            StatusTone::Warning,
                        );
                        if let Err(error) = result {
                            self.tts_error(cx, &error.to_string(), false);
                        }
                    }
                    SpeechEnhancementAvailability::LocalQwenTextEncoder { checkpoint } => {
                        let (breeze_checkpoint, enhance_seed, prompt) = {
                            let t = self.tts.as_mut().unwrap();
                            t.pending = Pending::LocalEnhancing {
                                reference: reference.clone(),
                                design,
                                speech_seed: seed,
                            };
                            (
                                t.path.clone(),
                                t.session.next_seed(),
                                t.session.enhancer_prompt().to_string(),
                            )
                        };
                        let result = self.submit_local_speech_enhance(
                            checkpoint,
                            breeze_checkpoint,
                            omni_breeze_tts::enhancement::Source {
                                speech_text: text,
                                voice_instruction: instruction,
                            },
                            prompt,
                            enhance_seed,
                        );
                        self.tts_status_with_tone(
                            cx,
                            "正在用本地 Qwen-Image/text_encoder 增强朗读文字和声音描述…",
                            StatusTone::Warning,
                        );
                        if let Err(error) = result {
                            self.tts_error(cx, &error, false);
                        }
                    }
                    SpeechEnhancementAvailability::Unavailable => {}
                }
            } else {
                let t = self.tts.as_mut().unwrap();
                let result = t.engine.submit(Command::Synthesize {
                    options: omni_breeze_tts::SynthesisOptions {
                        text,
                        instruction,
                        sampling: omni_breeze_tts::Sampling {
                            seed,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    reference,
                    design,
                });
                self.tts_status_with_tone(
                    cx,
                    "正在生成首段音频 · 自动缓冲，优先保持播放连贯",
                    StatusTone::Warning,
                );
                if let Err(error) = result {
                    self.tts_error(cx, &error.to_string(), false);
                }
            }
        }
    }

    fn remember_enhancement(&self) {
        let Some(t) = self.tts.as_ref() else {
            return;
        };
        let Some(path) = t.enhancement_settings.as_ref() else {
            return;
        };
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(path, t.session.store());
    }

    fn enhanced_ready(&mut self, cx: &mut Cx, pair: Option<omni_breeze_tts::enhancement::Pair>) {
        let step = {
            let Some(t) = self.tts.as_mut() else {
                return;
            };
            let pending = std::mem::replace(&mut t.pending, Pending::Idle);
            let (reference, design, speech_seed) = match pending {
                Pending::Sampling {
                    reference,
                    design,
                    speech_seed,
                }
                | Pending::LocalEnhancing {
                    reference,
                    design,
                    speech_seed,
                } => (reference, design, speech_seed),
                Pending::Idle | Pending::ReadyToSynthesize { .. } => {
                    t.busy = false;
                    t.controls = None;
                    return;
                }
            };
            match pair {
                Some(pair) => (pair, reference, design, speech_seed, t.ready),
                None => {
                    t.busy = false;
                    t.controls = None;
                    return;
                }
            }
        };
        let (pair, reference, design, seed, breeze_ready) = step;
        if breeze_ready {
            self.tts_status_with_tone(cx, "提示词增强完成，开始合成", StatusTone::Warning);
            self.submit_pair(
                cx,
                pair.speech_text,
                pair.voice_instruction,
                seed,
                reference,
                design,
            );
        } else {
            // Breeze was LRU-evicted by ResidencyBudget while local Qwen-Image/text_encoder ran;
            // reload Breeze (which automatically evicts the idle text_encoder) and continue.
            let result = {
                let t = self.tts.as_mut().unwrap();
                t.pending = Pending::ReadyToSynthesize {
                    pair,
                    reference,
                    design,
                    speech_seed: seed,
                };
                t.busy = true;
                t.loading = true;
                t.stopping = false;
                t.controls = None;
                t.engine.submit(Command::Load(t.path.clone()))
            };
            self.ui.view(cx, ids!(tts_progress)).set_visible(cx, true);
            self.tts_progress(cx, 0.0);
            self.tts_status_with_tone(
                cx,
                "提示词增强完成 · 正在重新载入 Breeze-TTS-2…",
                StatusTone::Warning,
            );
            if let Err(error) = result {
                self.tts_error(cx, &error.to_string(), true);
            }
        }
    }

    fn submit_pair(
        &mut self,
        cx: &mut Cx,
        text: String,
        instruction: String,
        seed: u64,
        reference: Option<ReferenceInput>,
        design: bool,
    ) {
        let Some(t) = self.tts.as_mut() else {
            return;
        };
        t.busy = true;
        t.reusable = false;
        t.stopping = false;
        t.controls = None;
        if let Err(error) = t.engine.submit(Command::Synthesize {
            options: omni_breeze_tts::SynthesisOptions {
                text,
                instruction,
                sampling: omni_breeze_tts::Sampling {
                    seed,
                    ..Default::default()
                },
                ..Default::default()
            },
            reference,
            design,
        }) {
            self.tts_error(cx, &error.to_string(), false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models_state::{ModelsController, ProviderCommand};
    use omni_hub::credentials::{CredentialStore, FileCredentialStore, MapEnv};
    use omni_hub::download::DownloadOptions;
    use std::sync::Arc;

    fn temp_controller(tag: &str) -> (PathBuf, ModelsController) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "makepad-tts-ui-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::with_env(
            dir.join("credentials.json"),
            MapEnv::default(),
        ));
        let ctrl = ModelsController::with_dependencies(
            dir.clone(),
            dir.join("app-settings.json"),
            store,
            DownloadOptions::default(),
            || {},
        );
        (dir, ctrl)
    }

    #[test]
    fn external_enhance_error_surfaces_banner_retry_and_switch_prompt_enhancement_to_local() {
        let (dir, mut ctrl) = temp_controller("enhance-err");
        ctrl.handle_provider(ProviderCommand::ApplyMagpiePreset);
        ctrl.handle_provider(ProviderCommand::SaveProfile);
        ctrl.handle_provider(ProviderCommand::SetSlotModel {
            slot: CapabilitySlot::PromptEnhancement,
            model: "qwen-pe".to_owned(),
        });
        ctrl.handle_provider(ProviderCommand::SetSlotMode {
            slot: CapabilitySlot::PromptEnhancement,
            external: true,
        });

        let pending = Pending::Sampling {
            reference: None,
            design: false,
            speech_seed: 42,
        };
        let origin = classify_external_error_origin(
            ctrl.is_slot_external(CapabilitySlot::Tts),
            ctrl.is_slot_external(CapabilitySlot::PromptEnhancement),
            &pending,
        )
        .expect("async external Enhance failure must classify before hearing reset");
        assert_eq!(origin, ExternalErrorOrigin::PromptEnhance);
        assert_eq!(origin.slot(), CapabilitySlot::PromptEnhancement);
        assert_eq!(origin.retry_button_label(), "重试增强");

        let banner = external_error_banner_text(origin, "HTTP 502 Bad Gateway");
        assert!(banner.contains("提示词增强"));
        assert!(banner.contains("不会静默回退本地"));
        assert!(banner.contains("HTTP 502 Bad Gateway"));

        // Clicking "切回本地模型" switches PromptEnhancement (not Tts) back to Local.
        ctrl.handle_provider(ProviderCommand::SwitchSlotToLocal(origin.slot()));
        assert!(!ctrl.is_slot_external(CapabilitySlot::PromptEnhancement));
        assert_eq!(
            ctrl.slot_badge(CapabilitySlot::PromptEnhancement),
            "本地模型"
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn local_enhance_and_external_tts_error_classification_respects_slot_boundaries() {
        // Local enhance failures must not surface the external error banner.
        assert_eq!(
            classify_external_error_origin(
                false,
                false,
                &Pending::Sampling {
                    reference: None,
                    design: false,
                    speech_seed: 1,
                }
            ),
            None
        );

        // External TTS failure attributes to CapabilitySlot::Tts.
        let tts_origin = classify_external_error_origin(true, false, &Pending::Idle).unwrap();
        assert_eq!(tts_origin, ExternalErrorOrigin::TtsSynthesize);
        assert_eq!(tts_origin.slot(), CapabilitySlot::Tts);
        assert_eq!(tts_origin.retry_button_label(), "重试合成");
    }
}
