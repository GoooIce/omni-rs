use crate::protocol::{self, Update};
use crate::ui_feedback::{
    StatusTone, format_external_error, resolve_primary_cta_owner, sanitize_raw_io_error,
    set_status_label,
};
use crate::{ActionButtonState, App, engine, model_location};
use makepad_widgets::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExternalAsrAction {
    Transcribe,
    Microphone,
}

impl ExternalAsrAction {
    fn as_command(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Microphone => "microphone",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TranscriptionControls {
    busy: bool,
    loading: bool,
    effective_ready: bool,
    transcript_empty: bool,
    stopping: bool,
    inference_busy: bool,
    external: bool,
    uploading: bool,
    recovery_visible: bool,
}

#[derive(Default)]
pub struct State {
    transcript: String,
    ready: bool,
    busy: bool,
    loading: bool,
    microphone: bool,
    stopping: bool,
    mode: usize,
    language_choice: String,
    controls: Option<TranscriptionControls>,
    directory: String,
    engine: Option<engine::Engine>,
    model_dialog: Option<crate::desktop_runtime::Dialog>,
    needs_directory: bool,
    pending_model_load: bool,
    picking_model: bool,
    picking_audio: bool,
    remember_model: bool,
    finish_recording: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    external_uploading: bool,
    external_error: Option<String>,
    last_external_action: Option<ExternalAsrAction>,
}

impl State {
    pub fn transcript(&self) -> &str {
        &self.transcript
    }

    pub fn busy(&self) -> bool {
        self.busy
    }

    pub fn choosing_model(&self) -> bool {
        self.picking_model
    }
}

impl App {
    pub fn apply_downloaded_asr_directory(&mut self, cx: &mut Cx, dir: &std::path::Path) {
        self.transcription.directory = dir.to_string_lossy().into_owned();
        self.ui
            .text_input(cx, ids!(model_path))
            .set_text(cx, &self.transcription.directory);
        self.transcription.remember_model = true;
        self.transcription.needs_directory = false;
        self.transcription.ready = false;
        self.transcription.pending_model_load = true;
        self.ui
            .view(cx, ids!(model_recovery))
            .set_visible(cx, false);
        self.status_with_tone(
            cx,
            "Confucius4-R2T2 下载并校验完成 · 正在自动载入…",
            StatusTone::Warning,
        );
        if self.workspace.is_speech() && !self.inference_busy() && !self.transcription.busy {
            self.start_model_load(cx);
        }
    }

    pub fn open_transcription(
        &mut self,
        cx: &mut Cx,
        root: &std::path::Path,
        directory: std::path::PathBuf,
    ) {
        self.transcription.directory = directory.to_string_lossy().into_owned();
        self.ui
            .text_input(cx, ids!(model_path))
            .set_text(cx, &self.transcription.directory);
        self.ui
            .label(cx, ids!(model_title))
            .set_text(cx, "转写模型");
        self.ui
            .label(cx, ids!(transcript_title))
            .set_text(cx, "转写文字");
        let sample = root.join("artifacts/Confucius4-R2T2-upstream/resources/test.wav");
        let sample = std::fs::canonicalize(&sample).unwrap_or(sample);
        self.set_audio_path_text(cx, &sample.to_string_lossy());
        self.refresh_audio_file(cx);
        self.transcription.language_choice = "自动".to_owned();
        self.refresh_language_choices(cx);
        self.refresh_speed_choices(cx);
        self.transcription.engine = Some(engine::Engine::spawn_shared(
            SignalToUI::set_ui_signal,
            self.runtime.clone(),
        ));
        self.ui
            .label(cx, ids!(backend))
            .set_text(cx, crate::gpu::initial_backend_label());
        if self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr) {
            self.status_with_tone(
                cx,
                &format!(
                    "已就绪（{} · 文件整段与录音后批处理模式）",
                    self.slot_badge(omni_hub::providers::CapabilitySlot::Asr)
                ),
                StatusTone::Ready,
            );
            self.refresh_speed_choices(cx);
        } else if self.workspace.is_speech() {
            self.start_model_load(cx);
        } else {
            self.transcription.pending_model_load = true;
            self.status_with_tone(
                cx,
                "转写模型尚未载入 · 进入语音工作区后自动加载",
                StatusTone::Warning,
            );
        }
    }

    pub fn on_asr_provider_changed(&mut self, cx: &mut Cx) {
        self.transcription.controls = None;
        self.transcription.external_error = None;
        self.ui
            .view(cx, ids!(asr_external_error))
            .set_visible(cx, false);
        self.refresh_speed_choices(cx);
        if self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr) {
            self.ui
                .view(cx, ids!(model_recovery))
                .set_visible(cx, false);
            self.status_with_tone(
                cx,
                &format!(
                    "已切至{} · 整段/录音后批处理模式（不提供本地低延迟流式字幕）",
                    self.slot_badge(omni_hub::providers::CapabilitySlot::Asr)
                ),
                StatusTone::Ready,
            );
        } else if self.transcription.ready {
            self.status_with_tone(
                cx,
                "已切回本地模型 · Confucius4-R2T2 流式转写就绪",
                StatusTone::Ready,
            );
        } else {
            self.transcription.pending_model_load = true;
            self.status_with_tone(
                cx,
                "已切回本地模型 · 正在准备加载 Confucius4-R2T2…",
                StatusTone::Warning,
            );
            if !self.settings_panel_open() && self.workspace.is_speech() && !self.inference_busy() {
                self.start_model_load(cx);
            }
        }
    }

    pub fn resume_transcription_model(&mut self, cx: &mut Cx) {
        if self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr) {
            return;
        }
        if self.transcription.needs_directory {
            self.choose_model(cx);
        } else if self.transcription.pending_model_load {
            self.start_model_load(cx);
        }
    }

    pub fn cancel_transcription(&mut self, cx: &mut Cx) {
        if !self.transcription.busy || self.transcription.stopping {
            return;
        }
        if self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr)
            && self.transcription.microphone
            && !self.transcription.external_uploading
        {
            if let Some(flag) = &self.transcription.finish_recording {
                flag.store(true, std::sync::atomic::Ordering::Release);
                self.transcription.external_uploading = true;
                self.transcription.controls = None;
                self.status_with_tone(
                    cx,
                    "录音结束 · 正在上传至外部网关批处理转写…",
                    StatusTone::Warning,
                );
                return;
            }
        }
        self.transcription.stopping = true;
        self.submit_transcription(cx, "stop");
        self.status_with_tone(cx, "正在打断识别 · 保留已确认文字…", StatusTone::Warning);
    }

    pub fn poll_transcription(&mut self, cx: &mut Cx, _event: &Event) {
        let updates: Vec<_> = self
            .transcription
            .engine
            .as_ref()
            .map(|engine| engine.updates.try_iter().collect())
            .unwrap_or_default();
        for update in updates {
            self.apply_update(cx, update);
        }
    }

    pub fn refresh_transcription_controls(&mut self, cx: &mut Cx) {
        let busy = self.transcription.busy || self.inference_busy();
        let external = self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr);
        let uploading = self.transcription.external_uploading;
        let recovery_visible =
            self.checkpoint_recovery_visible(omni_hub::catalog::CheckpointId::Confucius4R2t2);
        let cta_enabled =
            resolve_primary_cta_owner(external, recovery_visible).work_action_enabled();

        let effective_ready = external || self.transcription.ready;
        let state = TranscriptionControls {
            busy: self.transcription.busy,
            loading: self.transcription.loading,
            effective_ready,
            transcript_empty: self.transcription.transcript.is_empty(),
            stopping: self.transcription.stopping,
            inference_busy: self.inference_busy(),
            external,
            uploading,
            recovery_visible,
        };
        if self.transcription.controls == Some(state) {
            return;
        }
        self.transcription.controls = Some(state);
        self.ui
            .button(cx, ids!(load))
            .set_action_enabled(cx, !busy && !external);
        self.ui
            .button(cx, ids!(choose_model))
            .set_action_enabled(cx, !busy && !external);
        self.ui
            .button(cx, ids!(retry_model))
            .set_action_enabled(cx, !busy && !external);
        self.ui.button(cx, ids!(transcribe)).set_text(
            cx,
            if effective_ready || self.transcription.loading || !cta_enabled {
                "开始转写"
            } else {
                "载入转写模型"
            },
        );
        self.ui
            .button(cx, ids!(transcribe))
            .set_action_enabled(cx, !busy && !self.transcription.loading && cta_enabled);
        self.ui
            .button(cx, ids!(sample))
            .set_action_enabled(cx, !busy);
        self.ui
            .button(cx, ids!(choose_audio))
            .set_action_enabled(cx, !busy);
        for id in [
            ids!(asr_lang_auto),
            ids!(asr_lang_zh),
            ids!(asr_lang_en),
            ids!(asr_lang_yue),
            ids!(asr_lang_ja),
            ids!(asr_lang_ko),
        ] {
            self.ui.button(cx, id).set_action_enabled(cx, !busy);
        }
        for id in [
            ids!(speed_balanced),
            ids!(speed_low),
            ids!(speed_fast),
            ids!(speed_save),
        ] {
            self.ui
                .button(cx, id)
                .set_action_enabled(cx, !busy && !external);
        }
        self.ui
            .button(cx, ids!(microphone))
            .set_action_enabled(cx, effective_ready && !busy);
        self.ui
            .button(cx, ids!(stop))
            .set_visible(cx, self.transcription.busy);
        self.ui.button(cx, ids!(stop)).set_text(
            cx,
            if external && self.transcription.microphone && !uploading {
                "结束录音并转写"
            } else {
                "停止"
            },
        );
        self.ui
            .button(cx, ids!(stop))
            .set_action_enabled(cx, self.transcription.busy && !self.transcription.stopping);
        self.ui
            .button(cx, ids!(copy))
            .set_action_enabled(cx, !self.transcription.transcript.is_empty());
    }

    fn status_with_tone(&self, cx: &mut Cx, text: &str, tone: StatusTone) {
        let shown = text.replacen("模型已就绪", "转写已就绪", 1);
        set_status_label(&self.ui, cx, ids!(status), &shown, tone);
    }

    fn show_input_status(&self, cx: &mut Cx, text: &str) {
        self.ui
            .view(cx, ids!(input_status_row))
            .set_visible(cx, true);
        self.ui.label(cx, ids!(input_status)).set_text(cx, text);
    }

    fn audio_path_value(&self, cx: &mut Cx) -> String {
        self.ui
            .text_input(cx, ids!(audio_path))
            .text()
            .replace(['\n', '\r'], "")
    }

    fn set_audio_path_text(&self, cx: &mut Cx, path: &str) {
        let clean: Vec<char> = path
            .chars()
            .filter(|ch| *ch != '\n' && *ch != '\r')
            .collect();
        let mut split_at = None;
        let mut best_tail = 0usize;
        for (index, ch) in clean.iter().enumerate() {
            if *ch != '/' || index == 0 {
                continue;
            }
            let tail = clean.len() - index - 1;
            if tail > best_tail && tail <= 48 {
                best_tail = tail;
                split_at = Some(index);
            }
        }
        let shown = if let Some(index) = split_at {
            let head: String = clean[..=index].iter().collect();
            let tail: String = clean[index + 1..].iter().collect();
            format!("{head}\n{tail}")
        } else {
            clean.into_iter().collect()
        };
        self.ui
            .text_input(cx, ids!(audio_path))
            .set_text(cx, &shown);
    }

    fn refresh_audio_file(&self, cx: &mut Cx) {
        let path = self.audio_path_value(cx);
        let trimmed = path.trim();
        let name = if trimmed.is_empty() {
            "尚未选择音频".to_owned()
        } else {
            std::path::Path::new(trimmed)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| trimmed.to_owned())
        };
        self.ui.label(cx, ids!(audio_file)).set_text(cx, &name);
        self.ui.label(cx, ids!(audio_path_name)).set_text(cx, &name);
    }

    fn refresh_speed_choices(&self, cx: &mut Cx) {
        let choices = [
            (ids!(speed_balanced), 0usize),
            (ids!(speed_low), 1),
            (ids!(speed_fast), 2),
            (ids!(speed_save), 3),
        ];
        for (id, mode) in choices {
            let name = protocol::mode_label(mode);
            let label = if self.transcription.mode == mode {
                format!("● {name}")
            } else {
                name.to_owned()
            };
            self.ui.button(cx, id).set_text(cx, &label);
        }
        let speed_text = if self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr) {
            "外部 ASR 仅支持文件整段与录音后批处理转写，本地低延迟流式速度档位已禁用。".to_owned()
        } else {
            protocol::mode_hint(self.transcription.mode)
        };
        self.ui
            .label(cx, ids!(speed_hint))
            .set_text(cx, &speed_text);
    }

    fn asr_language_raw(&self, cx: &mut Cx) -> String {
        let custom = self.ui.text_input(cx, ids!(asr_language)).text();
        let custom = custom.trim();
        if !custom.is_empty() {
            return custom.to_string();
        }
        if self.transcription.language_choice.is_empty() {
            "自动".to_owned()
        } else {
            self.transcription.language_choice.clone()
        }
    }

    fn refresh_language_choices(&self, cx: &mut Cx) {
        let raw = self.asr_language_raw(cx);
        let selected = match protocol::asr_language(&raw) {
            Ok(None) => Some("自动"),
            Ok(Some(name)) => match name.as_str() {
                "Chinese" => Some("中文"),
                "English" => Some("英文"),
                "Cantonese" => Some("粤语"),
                "Japanese" => Some("日语"),
                "Korean" => Some("韩语"),
                _ => None,
            },
            Err(_) => None,
        };
        let caption = match selected {
            Some(_) => "语言".to_owned(),
            None if protocol::asr_language(&raw).is_err() => "语言 · 无法识别".to_owned(),
            None => format!("语言 · {}", raw.trim()),
        };
        self.ui
            .label(cx, ids!(asr_language_caption))
            .set_text(cx, &caption);
        for (id, name) in [
            (ids!(asr_lang_auto), "自动"),
            (ids!(asr_lang_zh), "中文"),
            (ids!(asr_lang_en), "英文"),
            (ids!(asr_lang_yue), "粤语"),
            (ids!(asr_lang_ja), "日语"),
            (ids!(asr_lang_ko), "韩语"),
        ] {
            let label = if selected == Some(name) {
                format!("● {name}")
            } else {
                name.to_owned()
            };
            self.ui.button(cx, id).set_text(cx, &label);
        }
    }

    fn set_transcript_language(&self, cx: &mut Cx, language: &str) {
        let title = if language.is_empty() {
            "转写文字".to_owned()
        } else {
            format!("转写文字 · {language}")
        };
        self.ui
            .label(cx, ids!(transcript_title))
            .set_text(cx, &title);
    }

    fn set_model_progress(&self, cx: &mut Cx, progress: f64) {
        crate::workspace_ui::set_progress(
            &self.ui,
            cx,
            ids!(model_progress),
            ids!(model_progress_fill),
            progress,
        );
    }

    fn start_model_load(&mut self, cx: &mut Cx) {
        if self.runtime.busy() {
            self.transcription.pending_model_load = true;
            self.transcription.busy = false;
            self.transcription.loading = false;
            return;
        }
        self.transcription.pending_model_load = false;
        self.transcription.needs_directory = false;
        self.transcription.busy = true;
        self.transcription.loading = true;
        self.transcription.ready = false;
        self.ui
            .view(cx, ids!(model_recovery))
            .set_visible(cx, false);
        self.set_model_progress(cx, 0.0);
        self.ui.view(cx, ids!(model_progress)).set_visible(cx, true);
        self.status_with_tone(cx, "正在加载 Confucius4-R2T2…", StatusTone::Warning);
        self.submit_transcription(cx, "load");
    }

    fn choose_audio(&mut self, cx: &mut Cx) {
        if self.transcription.picking_model || self.transcription.picking_audio {
            return;
        }
        let Some(dialog) = self.runtime.dialog("asr") else {
            return;
        };
        self.transcription.model_dialog = Some(dialog);
        self.transcription.picking_audio = true;
        self.transcription.busy = true;
        let current = std::path::PathBuf::from(self.audio_path_value(cx));
        let mut dialog = FileDialog::new()
            .set_title("选择要转写的 WAV".into())
            .add_filter("WAV 音频".into(), vec!["wav".into()]);
        if let Some(parent) = current.parent().filter(|path| path.is_dir()) {
            dialog = dialog.set_location(parent.to_owned());
        }
        cx.open_select_file_dialog(dialog);
    }

    fn choose_model(&mut self, cx: &mut Cx) {
        if self.transcription.picking_model || self.transcription.picking_audio {
            return;
        }
        let Some(dialog) = self.runtime.dialog("asr") else {
            return;
        };
        self.transcription.model_dialog = Some(dialog);
        self.transcription.needs_directory = false;
        self.transcription.picking_model = true;
        self.transcription.busy = true;
        self.transcription.loading = true;
        let current = std::path::PathBuf::from(self.ui.text_input(cx, ids!(model_path)).text());
        crate::workspace_ui::choose_directory(
            cx,
            &current,
            "选择 Confucius4-R2T2 模型目录（包含 config.json、tokenizer.json 和 safetensors 权重）",
        );
    }

    fn apply_update(&mut self, cx: &mut Cx, update: Update) {
        match update.kind.as_str() {
            "ready" => {
                if self.workspace.is_speech() && !update.backend.is_empty() {
                    self.ui
                        .label(cx, ids!(backend))
                        .set_text(cx, &update.backend);
                }
                self.transcription.ready = true;
                self.transcription.busy = false;
                self.transcription.loading = false;
                self.status_with_tone(cx, &update.message, StatusTone::Ready);
                self.clear_panel_load_error(cx, omni_hub::catalog::CheckpointId::Confucius4R2t2);
                self.ui
                    .view(cx, ids!(model_progress))
                    .set_visible(cx, false);
                self.ui
                    .view(cx, ids!(model_recovery))
                    .set_visible(cx, false);
                if self.transcription.remember_model {
                    self.transcription.remember_model = false;
                    let path = self.ui.text_input(cx, ids!(model_path)).text();
                    let result = self.remember_checkpoint_directory(
                        omni_hub::catalog::CheckpointId::Confucius4R2t2,
                        std::path::Path::new(&path),
                    );
                    if let Err(error) = result {
                        self.status_with_tone(
                            cx,
                            &format!("模型已就绪 · 目录未能保存：{error}"),
                            StatusTone::Warning,
                        );
                    }
                }
            }
            "loading" | "progress" | "notice" => {
                self.status_with_tone(cx, &update.message, StatusTone::Warning);
                if update.kind == "loading" {
                    self.set_model_progress(cx, update.progress);
                }
            }
            "missing" => {
                self.transcription.ready = false;
                self.status_with_tone(cx, &update.message, StatusTone::Error);
                self.ui
                    .view(cx, ids!(model_progress))
                    .set_visible(cx, false);
                self.ui.view(cx, ids!(model_recovery)).set_visible(cx, true);
                self.transcription.busy = false;
                self.transcription.loading = false;
                self.transcription.needs_directory = false;
                self.notify_panel_missing(cx, omni_hub::catalog::CheckpointId::Confucius4R2t2);
            }
            "unloaded" => {
                self.transcription.ready = false;
                self.transcription.busy = false;
                self.transcription.loading = false;
                self.transcription.pending_model_load = false;
                self.transcription.controls = None;
                self.ui
                    .view(cx, ids!(model_progress))
                    .set_visible(cx, false);
                self.status_with_tone(cx, &update.message, StatusTone::Warning);
            }
            "capture" => {
                if self.transcription.microphone && self.transcription.busy {
                    let bars = (update.level.clamp(0.0, 1.0).sqrt() * 12.0).round() as usize;
                    self.show_input_status(
                        cx,
                        &format!(
                            "{} · 已采集 {:.1}s · 待处理 {:.1}s · [{}{}]",
                            update.message,
                            update.captured_seconds,
                            update.backlog_seconds,
                            "|".repeat(bars),
                            "·".repeat(12 - bars)
                        ),
                    );
                }
            }
            "event" | "done" => {
                // Avoid relaying out the full transcript on empty deltas.
                // Engine messages still preserve every committed delta.
                if self.transcription.transcript != update.text {
                    self.transcription.transcript = update.text;
                    self.ui
                        .text_input(cx, ids!(transcript))
                        .set_text(cx, &self.transcription.transcript);
                }
                if !update.language.is_empty() {
                    self.set_transcript_language(cx, &update.language);
                }
                self.ui.label(cx, ids!(metrics)).set_text(
                    cx,
                    &format!(
                        "音频 {:.2} s  ·  推理 {:.2} s  ·  RTF {:.3}  ·  {} 段  ·  本段 {:.0} ms",
                        update.audio_seconds,
                        update.total_compute_ms / 1000.0,
                        update.rtf,
                        update.event_count,
                        update.compute_ms
                    ),
                );
                if update.kind == "done" {
                    self.transcription.busy = false;
                    self.transcription.stopping = false;
                    self.transcription.finish_recording = None;
                    self.transcription.external_uploading = false;
                    self.transcription.external_error = None;
                    self.ui
                        .view(cx, ids!(asr_external_error))
                        .set_visible(cx, false);
                    if self.transcription.microphone {
                        self.show_input_status(
                            cx,
                            &format!("录音已结束 · 已采集 {:.2} s", update.captured_seconds),
                        );
                    }
                    self.transcription.microphone = false;
                    self.status_with_tone(
                        cx,
                        if !update.message.is_empty() {
                            &update.message
                        } else if update.cancelled {
                            "已停止 · 保留已识别内容"
                        } else {
                            "转写完成 · 可再次运行观察预热后的速度"
                        },
                        if update.cancelled {
                            StatusTone::Warning
                        } else {
                            StatusTone::Ready
                        },
                    );
                } else {
                    self.status_with_tone(
                        cx,
                        if self.transcription.stopping {
                            "正在打断识别 · 保留已确认文字…"
                        } else if self.transcription.microphone {
                            "正在录音并转写 · 点击停止结束录音"
                        } else {
                            "正在转写 · 界面可以继续操作"
                        },
                        StatusTone::Warning,
                    );
                }
            }
            "error" | "fatal" | "load_cancelled" | "cancelled" => {
                self.transcription.busy = false;
                if self.transcription.loading || update.kind == "fatal" {
                    self.transcription.ready = false;
                }
                self.transcription.loading = false;
                self.transcription.stopping = false;
                if self.transcription.microphone {
                    self.show_input_status(cx, "麦克风已关闭");
                }
                self.transcription.microphone = false;
                self.transcription.finish_recording = None;
                self.transcription.external_uploading = false;
                if matches!(update.kind.as_str(), "cancelled" | "load_cancelled") {
                    self.status_with_tone(cx, &update.message, StatusTone::Warning);
                    return;
                }
                let clean_message =
                    sanitize_raw_io_error(&update.message, "请检查模型目录或所选音频文件");
                if self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr) {
                    self.transcription.external_error = Some(clean_message.clone());
                    let presented = format_external_error("语音转写", &clean_message);
                    self.status_with_tone(cx, &presented.status_line, StatusTone::Error);
                    self.ui
                        .label(cx, ids!(asr_ext_error_info))
                        .set_text(cx, &presented.card_detail);
                    self.ui
                        .view(cx, ids!(asr_external_error))
                        .set_visible(cx, true);
                } else {
                    self.status_with_tone(cx, &format!("错误：{clean_message}"), StatusTone::Error);
                    if !self.transcription.ready {
                        self.ui
                            .view(cx, ids!(model_progress))
                            .set_visible(cx, false);
                        self.ui.view(cx, ids!(model_recovery)).set_visible(cx, true);
                        self.notify_panel_load_error(
                            cx,
                            omni_hub::catalog::CheckpointId::Confucius4R2t2,
                            &clean_message,
                        );
                    }
                }
            }
            _ => (),
        }
    }

    pub fn submit_transcription(&mut self, cx: &mut Cx, command: &str) {
        self.transcription.directory = self.ui.text_input(cx, ids!(model_path)).text();
        let path = self.transcription.directory.clone();
        let audio = self.audio_path_value(cx);
        let context = self.ui.text_input(cx, ids!(context)).text();
        let language = if command == "transcribe" || command == "microphone" {
            match protocol::asr_language(&self.asr_language_raw(cx)) {
                Ok(language) => language,
                Err(error) => {
                    self.transcription.busy = false;
                    self.transcription.microphone = false;
                    self.status_with_tone(cx, &error, StatusTone::Error);
                    return;
                }
            }
        } else {
            None
        };
        let Some(engine) = &self.transcription.engine else {
            return;
        };
        if command == "stop" {
            engine.cancel();
            return;
        }
        let request = if command == "load" {
            engine::Command::Load(path)
        } else if self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr) {
            let target = match self.resolve_slot_external(omni_hub::providers::CapabilitySlot::Asr)
            {
                Ok(Some(t)) => t,
                Ok(None) => return,
                Err(err) => {
                    self.apply_update(cx, Update::status("error", err));
                    return;
                }
            };
            self.transcription.external_error = None;
            self.ui
                .view(cx, ids!(asr_external_error))
                .set_visible(cx, false);
            if command == "microphone" {
                let finish_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                self.transcription.finish_recording = Some(finish_flag.clone());
                self.transcription.external_uploading = false;
                self.transcription.last_external_action = Some(ExternalAsrAction::Microphone);
                engine::Command::MicrophoneExternal {
                    context,
                    language,
                    target,
                    finish_recording: finish_flag,
                }
            } else {
                self.transcription.last_external_action = Some(ExternalAsrAction::Transcribe);
                engine::Command::TranscribeExternal {
                    path: audio,
                    context,
                    language,
                    target,
                }
            }
        } else if command == "microphone" {
            engine::Command::Microphone {
                context,
                mode: self.transcription.mode,
                language,
            }
        } else {
            engine::Command::Transcribe {
                path: audio,
                context,
                mode: self.transcription.mode,
                language,
            }
        };
        if let Err(error) = engine.submit(request) {
            self.apply_update(
                cx,
                Update::status("error", format!("推理线程不可用：{error}")),
            );
        }
    }

    pub fn handle_transcription_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        for action in actions {
            if !self.transcription.picking_model && !self.transcription.picking_audio {
                continue;
            }
            match action.downcast_ref::<FileDialogAction>() {
                Some(FileDialogAction::FileSelected { paths, .. })
                    if self.transcription.picking_audio =>
                {
                    self.transcription.model_dialog.take();
                    self.transcription.picking_audio = false;
                    self.transcription.busy = false;
                    if let Some(path) = paths.first() {
                        self.set_audio_path_text(cx, &path.to_string_lossy());
                        self.refresh_audio_file(cx);
                        self.status_with_tone(
                            cx,
                            &format!(
                                "已选择 {} · 可以开始转写",
                                self.ui.label(cx, ids!(audio_file)).text()
                            ),
                            StatusTone::Ready,
                        );
                    }
                }
                Some(FileDialogAction::FileCancelled { .. })
                    if self.transcription.picking_audio =>
                {
                    self.transcription.model_dialog.take();
                    self.transcription.picking_audio = false;
                    self.transcription.busy = false;
                }
                Some(FileDialogAction::FolderSelected(path))
                    if self.transcription.picking_model =>
                {
                    self.transcription.model_dialog.take();
                    self.transcription.picking_model = false;
                    let directory = model_location::selected_directory(path);
                    self.transcription.directory = directory.to_string_lossy().into_owned();
                    self.ui
                        .text_input(cx, ids!(model_path))
                        .set_text(cx, &self.transcription.directory);
                    self.transcription.remember_model = true;
                    self.transcription.ready = false;
                    self.transcription.busy = false;
                    self.transcription.loading = false;
                    self.transcription.pending_model_load = true;
                    self.sync_checkpoint_directory(
                        cx,
                        omni_hub::catalog::CheckpointId::Confucius4R2t2,
                        directory,
                    );
                    if self.workspace.is_speech() && !self.inference_busy() {
                        self.start_model_load(cx);
                    }
                }
                Some(FileDialogAction::FolderCancelled) if self.transcription.picking_model => {
                    self.transcription.model_dialog.take();
                    self.transcription.picking_model = false;
                    self.transcription.busy = false;
                    self.transcription.loading = false;
                    self.status_with_tone(
                        cx,
                        "尚未选择模型 · 选择模型目录后自动加载",
                        StatusTone::Warning,
                    );
                }
                _ => (),
            }
        }
        if !self.workspace.is_speech() {
            return;
        }
        if self.ui.button(cx, ids!(choose_audio)).clicked(actions) && !self.transcription.busy {
            self.choose_audio(cx);
        }
        if self.ui.button(cx, ids!(choose_model)).clicked(actions) && !self.transcription.busy {
            self.choose_model(cx);
        }
        if self.ui.button(cx, ids!(retry_model)).clicked(actions) && !self.transcription.busy {
            self.start_model_load(cx);
        }
        if self
            .ui
            .button(cx, ids!(asr_ext_switch_local))
            .clicked(actions)
            && !self.transcription.busy
        {
            self.switch_slot_to_local(cx, omni_hub::providers::CapabilitySlot::Asr);
            return;
        }
        if self
            .ui
            .button(cx, ids!(asr_ext_open_settings))
            .clicked(actions)
        {
            self.open_providers_settings(cx);
            return;
        }
        if self.ui.button(cx, ids!(asr_ext_retry)).clicked(actions)
            && !self.transcription.busy
            && !self.inference_busy()
        {
            let action = self
                .transcription
                .last_external_action
                .unwrap_or(ExternalAsrAction::Transcribe);
            self.transcription.busy = true;
            self.transcription.microphone = action == ExternalAsrAction::Microphone;
            self.transcription.stopping = false;
            self.transcription.transcript.clear();
            self.ui.text_input(cx, ids!(transcript)).set_text(cx, "");
            self.submit_transcription(cx, action.as_command());
            return;
        }
        let speed_choice = [
            (ids!(speed_balanced), 0usize),
            (ids!(speed_low), 1),
            (ids!(speed_fast), 2),
            (ids!(speed_save), 3),
        ];
        for (id, mode) in speed_choice {
            if self.ui.button(cx, id).clicked(actions)
                && !self.transcription.busy
                && !self.inference_busy()
            {
                if mode < protocol::mode_count() {
                    self.transcription.mode = mode;
                    self.refresh_speed_choices(cx);
                }
            }
        }
        if self.ui.button(cx, ids!(copy)).clicked(actions) {
            cx.copy_to_clipboard(&self.transcription.transcript);
        }
        if self.ui.button(cx, ids!(stop)).clicked(actions) {
            self.cancel_transcription(cx);
        }
        if self
            .ui
            .text_input(cx, ids!(audio_path))
            .changed(actions)
            .is_some()
        {
            self.refresh_audio_file(cx);
        }
        if let Some(text) = self.ui.text_input(cx, ids!(asr_language)).changed(actions) {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                self.refresh_language_choices(cx);
            } else if let Some(choice) = ["自动", "中文", "英文", "粤语", "日语", "韩语"]
                .into_iter()
                .find(|choice| *choice == trimmed)
            {
                self.transcription.language_choice = choice.to_owned();
                self.ui.text_input(cx, ids!(asr_language)).set_text(cx, "");
                self.refresh_language_choices(cx);
            } else {
                self.refresh_language_choices(cx);
                if let Err(error) = protocol::asr_language(trimmed) {
                    self.status_with_tone(cx, &error, StatusTone::Error);
                }
            }
        }
        for (id, value) in [
            (ids!(asr_lang_auto), "自动"),
            (ids!(asr_lang_zh), "中文"),
            (ids!(asr_lang_en), "英文"),
            (ids!(asr_lang_yue), "粤语"),
            (ids!(asr_lang_ja), "日语"),
            (ids!(asr_lang_ko), "韩语"),
        ] {
            if self.ui.button(cx, id).clicked(actions)
                && !self.transcription.busy
                && !self.inference_busy()
            {
                self.transcription.language_choice = value.to_owned();
                self.ui.text_input(cx, ids!(asr_language)).set_text(cx, "");
                self.refresh_language_choices(cx);
            }
        }
        if self.ui.button(cx, ids!(sample)).clicked(actions) && !self.transcription.busy {
            let sample = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../artifacts/Confucius4-R2T2-upstream/resources/test.wav");
            let sample = std::fs::canonicalize(&sample).unwrap_or(sample);
            self.set_audio_path_text(cx, &sample.to_string_lossy());
            self.refresh_audio_file(cx);
            self.status_with_tone(cx, "已填入官方示例 · 可以开始转写", StatusTone::Ready);
        }
        if self.ui.button(cx, ids!(transcribe)).clicked(actions)
            && !self.transcription.busy
            && !self.inference_busy()
        {
            let external = self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr);
            if !external && !self.transcription.ready {
                self.start_model_load(cx);
                return;
            }
            if let Err(error) = protocol::asr_language(&self.asr_language_raw(cx)) {
                self.status_with_tone(cx, &error, StatusTone::Error);
                return;
            }
            self.transcription.busy = true;
            self.transcription.transcript.clear();
            self.ui.text_input(cx, ids!(transcript)).set_text(cx, "");
            self.set_transcript_language(cx, "");
            self.status_with_tone(
                cx,
                if external {
                    "开始外部整段转写 · 正在准备上传 WAV…"
                } else {
                    "开始转写 · 首次运行可能需要较长时间"
                },
                StatusTone::Warning,
            );
            self.submit_transcription(cx, "transcribe");
        }
        let mic_ready = self.transcription.ready
            || self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr);
        if self.ui.button(cx, ids!(microphone)).clicked(actions)
            && !self.transcription.busy
            && !self.inference_busy()
            && mic_ready
        {
            if let Err(error) = protocol::asr_language(&self.asr_language_raw(cx)) {
                self.status_with_tone(cx, &error, StatusTone::Error);
                return;
            }
            self.transcription.busy = true;
            self.transcription.microphone = true;
            self.transcription.stopping = false;
            self.transcription.transcript.clear();
            self.ui.text_input(cx, ids!(transcript)).set_text(cx, "");
            self.set_transcript_language(cx, "");
            self.show_input_status(cx, "正在打开默认输入设备…");
            let ext_mic = self.slot_is_external(omni_hub::providers::CapabilitySlot::Asr);
            self.status_with_tone(
                cx,
                if ext_mic {
                    "外部 ASR 批处理录音中 · 说完请点击「结束录音并转写」上传"
                } else {
                    "正在开启麦克风 · 首次使用请允许录音权限"
                },
                StatusTone::Warning,
            );
            self.submit_transcription(cx, "microphone");
        }
    }
}
