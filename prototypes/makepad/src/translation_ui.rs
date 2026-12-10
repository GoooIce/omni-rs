use crate::ActionButtonState;
use crate::ui_feedback::{
    StatusTone, format_external_error, sanitize_raw_io_error, set_label_tone, set_status_label,
    tone_for_engine_update, tone_for_readiness,
};
use crate::{
    App, model_location,
    translation_engine::{Command, Engine},
};
use makepad_widgets::*;
use omni_hub::providers::CapabilitySlot;
use omni_hy_mt::{Options, Request};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TranslationSource {
    #[default]
    Asr,
    Tts,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PanelModel {
    open: bool,
    source: TranslationSource,
    result: String,
}

impl PanelModel {
    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn source(&self) -> TranslationSource {
        self.source
    }

    pub fn result(&self) -> &str {
        &self.result
    }

    pub fn has_result(&self) -> bool {
        !self.result.is_empty()
    }

    pub fn set_result(&mut self, text: String) {
        self.result = text;
    }

    pub fn toggle(&mut self) -> bool {
        self.open = !self.open;
        self.open
    }

    pub fn open_for(&mut self, source: TranslationSource) {
        self.source = source;
        self.open = true;
    }

    pub fn select_source(&mut self, source: TranslationSource) {
        self.source = source;
    }

    pub fn source_text<'a>(&self, asr_transcript: &'a str, tts_text: &'a str) -> &'a str {
        match self.source {
            TranslationSource::Asr => asr_transcript,
            TranslationSource::Tts => tts_text,
        }
    }

    pub fn can_translate(
        &self,
        effective_ready: bool,
        asr_transcript: &str,
        tts_text: &str,
    ) -> bool {
        if !effective_ready {
            return true;
        }
        !self.source_text(asr_transcript, tts_text).trim().is_empty()
    }

    pub fn toggle_label(&self) -> &'static str {
        if self.open {
            "收起翻译"
        } else {
            "翻译（按需展开）"
        }
    }

    pub fn readiness_label(&self, external: bool, ready: bool) -> &'static str {
        let scope = match self.source {
            TranslationSource::Asr => "翻译转写文字",
            TranslationSource::Tts => "翻译朗读文字",
        };
        match (scope, external, ready) {
            ("翻译转写文字", true, _) => "翻译转写文字 · 外部网关已就绪",
            ("翻译转写文字", false, true) => "翻译转写文字 · Hy-MT2-7B 已就绪",
            ("翻译转写文字", false, false) => "翻译转写文字 · 模型尚未载入",
            (_, true, _) => "翻译朗读文字 · 外部网关已就绪",
            (_, false, true) => "翻译朗读文字 · Hy-MT2-7B 已就绪",
            (_, false, false) => "翻译朗读文字 · 模型尚未载入",
        }
    }
}

pub struct State {
    engine: Engine,
    dialog: Option<crate::desktop_runtime::Dialog>,
    path: PathBuf,
    ready: bool,
    pub busy: bool,
    picking: bool,
    stopping: bool,
    next_id: u64,
    current: Option<u64>,
    pending: Option<Request>,
    panel: PanelModel,
    last_external: Option<Request>,
}
impl State {
    pub fn ready(&self) -> bool {
        self.ready
    }
    pub fn set_directory(&mut self, dir: PathBuf) {
        self.path = dir;
        self.ready = false;
    }
    pub fn running(&self) -> Option<bool> {
        (self.busy && !self.picking).then_some(self.stopping)
    }
    pub fn new(path: PathBuf, runtime: crate::desktop_runtime::Runtime) -> Self {
        Self {
            engine: Engine::spawn_shared(SignalToUI::set_ui_signal, runtime),
            dialog: None,
            path,
            ready: false,
            busy: false,
            picking: false,
            stopping: false,
            next_id: 0,
            current: None,
            pending: None,
            panel: PanelModel::default(),
            last_external: None,
        }
    }
}
impl App {
    pub fn on_translation_provider_changed(&mut self, cx: &mut Cx) {
        self.ui
            .view(cx, ids!(translation_external_error))
            .set_visible(cx, false);
        if self.slot_is_external(CapabilitySlot::Translation) {
            self.ui
                .view(cx, ids!(translation_recovery))
                .set_visible(cx, false);
            self.translation_status_with_tone(
                cx,
                &format!(
                    "翻译已切至{} · 可直接翻译",
                    self.slot_badge(CapabilitySlot::Translation)
                ),
                StatusTone::Ready,
            );
        } else {
            let ready = self.translation.as_ref().is_some_and(|s| s.ready);
            self.translation_status_with_tone(
                cx,
                "翻译已切回本地模型 · Hy-MT2-7B",
                tone_for_readiness(ready),
            );
        }
    }
    pub fn stop_translation(&mut self, cx: &mut Cx) {
        let Some(state) = self.translation.as_mut() else {
            return;
        };
        if state.running().is_none() {
            return;
        }
        state.stopping = true;
        let pending = state.pending.take().is_some();
        state.engine.cancel();
        if pending && state.ready {
            state.busy = false;
            state.stopping = false;
            state.current = None;
        }
        self.translation_status_with_tone(cx, "正在停止翻译…", StatusTone::Warning);
    }
    fn translation_status_with_tone(&self, cx: &mut Cx, message: &str, tone: StatusTone) {
        self.ui
            .view(cx, ids!(translation_status_row))
            .set_visible(cx, !message.is_empty());
        set_status_label(&self.ui, cx, ids!(translation_status), message, tone);
    }
    pub fn refresh_translation_controls(&mut self, cx: &mut Cx) {
        let other_busy = self.runtime.busy() || self.runtime.dialog_busy();
        let external = self.slot_is_external(CapabilitySlot::Translation);
        let tts_text = self.ui.text_input(cx, ids!(tts_text)).text();
        let Some(state) = self.translation.as_ref() else {
            return;
        };
        let open = state.panel.is_open();
        self.ui
            .button(cx, ids!(speech_translate_toggle))
            .set_text(cx, state.panel.toggle_label());
        self.ui
            .view(cx, ids!(speech_translation_panel))
            .set_visible(cx, open);
        if !open {
            return;
        }
        let effective_ready = external || state.ready;
        let idle = !state.busy && !other_busy;
        self.ui.button(cx, ids!(translation_source_asr)).set_text(
            cx,
            if state.panel.source() == TranslationSource::Asr {
                "● 转写文字"
            } else {
                "转写文字"
            },
        );
        self.ui.button(cx, ids!(translation_source_tts)).set_text(
            cx,
            if state.panel.source() == TranslationSource::Tts {
                "● 朗读文字"
            } else {
                "朗读文字"
            },
        );
        self.ui
            .button(cx, ids!(translation_source_asr))
            .set_action_enabled(cx, idle);
        self.ui
            .button(cx, ids!(translation_source_tts))
            .set_action_enabled(cx, idle);
        self.ui.button(cx, ids!(translation_run)).set_text(
            cx,
            if effective_ready {
                "翻译"
            } else {
                "载入翻译模型"
            },
        );
        self.ui
            .label(cx, ids!(translation_readiness))
            .set_text(cx, state.panel.readiness_label(external, state.ready));
        set_label_tone(
            &self.ui,
            cx,
            ids!(translation_readiness),
            tone_for_readiness(effective_ready),
        );
        self.ui
            .button(cx, ids!(translation_run))
            .set_action_enabled(
                cx,
                idle && state.panel.can_translate(
                    effective_ready,
                    self.transcription.transcript(),
                    &tts_text,
                ),
            );
        self.ui
            .button(cx, ids!(translation_stop))
            .set_visible(cx, state.busy);
        self.ui
            .button(cx, ids!(translation_stop))
            .set_action_enabled(cx, state.busy && !state.stopping && !state.picking);
        self.ui
            .button(cx, ids!(translation_model))
            .set_visible(cx, !external && state.ready);
        self.ui
            .button(cx, ids!(translation_model))
            .set_action_enabled(cx, idle && !external);
        let has_result = state.panel.has_result();
        self.ui
            .view(cx, ids!(translation_well))
            .set_visible(cx, has_result);
        self.ui
            .button(cx, ids!(translation_copy))
            .set_visible(cx, has_result);
        self.ui
            .button(cx, ids!(translation_copy))
            .set_action_enabled(cx, has_result);
        self.ui
            .button(cx, ids!(translation_to_tts))
            .set_visible(cx, has_result);
        self.ui
            .button(cx, ids!(translation_to_tts))
            .set_action_enabled(cx, idle && has_result);
    }
    fn load_translation_model(&mut self, cx: &mut Cx) {
        let state = self.translation.as_mut().unwrap();
        if state.ready || state.busy {
            return;
        }
        state.next_id += 1;
        state.current = Some(state.next_id);
        state.busy = true;
        state.stopping = false;
        state.pending = None;
        let command = Command::Load(state.path.clone());
        if let Err(error) = state.engine.submit(command) {
            state.busy = false;
            state.current = None;
            self.translation_status_with_tone(cx, &error.to_string(), StatusTone::Error);
        } else {
            self.translation_status_with_tone(cx, "正在载入翻译模型…", StatusTone::Warning);
        }
    }
    fn submit_translation(&mut self, cx: &mut Cx, request: Request) {
        if let Err(error) = request.validate() {
            self.translation_status_with_tone(cx, &error.to_string(), StatusTone::Error);
            return;
        }
        let external = self.slot_is_external(CapabilitySlot::Translation);
        if external {
            let target = match self.resolve_slot_external(CapabilitySlot::Translation) {
                Ok(Some(t)) => t,
                Ok(None) => return,
                Err(err) => {
                    let presented = format_external_error("文本翻译", &err);
                    self.ui
                        .label(cx, ids!(translation_ext_error_info))
                        .set_text(cx, &presented.card_detail);
                    self.ui
                        .view(cx, ids!(translation_external_error))
                        .set_visible(cx, true);
                    self.translation_status_with_tone(
                        cx,
                        &presented.status_line,
                        StatusTone::Error,
                    );
                    return;
                }
            };
            self.ui
                .view(cx, ids!(translation_external_error))
                .set_visible(cx, false);
            let badge = target.display_badge();
            let state = self.translation.as_mut().unwrap();
            state.next_id += 1;
            state.current = Some(state.next_id);
            state.busy = true;
            state.stopping = false;
            state.pending = None;
            state.last_external = Some(request.clone());
            let command = Command::TranslateExternal {
                job_id: state.next_id,
                request,
                target,
            };
            if let Err(error) = state.engine.submit(command) {
                state.busy = false;
                state.current = None;
                self.translation_status_with_tone(cx, &error.to_string(), StatusTone::Error);
            } else {
                self.translation_status_with_tone(
                    cx,
                    &format!("正在通过 {badge} 翻译…"),
                    StatusTone::Warning,
                );
            }
            return;
        }
        let state = self.translation.as_mut().unwrap();
        state.next_id += 1;
        state.current = Some(state.next_id);
        state.busy = true;
        state.stopping = false;
        let command = if state.ready {
            Command::Translate {
                job_id: state.next_id,
                request,
            }
        } else {
            state.pending = Some(request);
            Command::Load(state.path.clone())
        };
        if let Err(error) = state.engine.submit(command) {
            state.busy = false;
            state.pending = None;
            state.current = None;
            self.translation_status_with_tone(cx, &error.to_string(), StatusTone::Error);
        } else {
            self.translation_status_with_tone(
                cx,
                "正在准备翻译 · 首次使用会载入 Hy-MT2-7B…",
                StatusTone::Warning,
            );
        }
    }
    pub fn open_translation_folder_picker(&mut self, cx: &mut Cx) {
        if self.runtime.busy()
            || self.runtime.dialog_busy()
            || self.translation.as_ref().is_some_and(|s| s.busy)
        {
            return;
        }
        let Some(state) = self.translation.as_mut() else {
            return;
        };
        let Some(dialog) = self.runtime.dialog("translation") else {
            return;
        };
        state.dialog = Some(dialog);
        state.picking = true;
        state.busy = true;
        crate::workspace_ui::choose_directory(cx, &state.path, "选择 Hy-MT2-7B 模型目录");
    }
    pub fn handle_translation_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        if self.translation.is_none() {
            return;
        }
        for action in actions {
            if !self.translation.as_ref().unwrap().picking {
                break;
            }
            match action.downcast_ref::<FileDialogAction>() {
                Some(FileDialogAction::FolderSelected(path)) => {
                    let state = self.translation.as_mut().unwrap();
                    state.dialog.take();
                    state.picking = false;
                    state.busy = false;
                    let selected = model_location::selected_directory(path);
                    state.path = selected.clone();
                    state.ready = false;
                    self.sync_checkpoint_directory(
                        cx,
                        omni_hub::catalog::CheckpointId::HyMt2_7b,
                        selected,
                    );
                    self.translation_status_with_tone(
                        cx,
                        "翻译目录已选择 · 点击翻译以载入模型",
                        StatusTone::Warning,
                    );
                }
                Some(FileDialogAction::FolderCancelled) => {
                    let state = self.translation.as_mut().unwrap();
                    state.dialog.take();
                    state.picking = false;
                    state.busy = false;
                }
                _ => {}
            }
        }
        if !self.workspace.is_speech() {
            return;
        }
        if self
            .ui
            .button(cx, ids!(speech_translate_toggle))
            .clicked(actions)
        {
            self.translation.as_mut().unwrap().panel.toggle();
            return;
        }
        if self
            .ui
            .button(cx, ids!(asr_open_translate))
            .clicked(actions)
        {
            self.translation
                .as_mut()
                .unwrap()
                .panel
                .open_for(TranslationSource::Asr);
            return;
        }
        if self.ui.button(cx, ids!(translation_copy)).clicked(actions) {
            cx.copy_to_clipboard(self.translation.as_ref().unwrap().panel.result());
        }
        if self.ui.button(cx, ids!(translation_stop)).clicked(actions) {
            self.stop_translation(cx);
            return;
        }
        if self.runtime.busy()
            || self.runtime.dialog_busy()
            || self.translation.as_ref().is_some_and(|s| s.busy)
        {
            return;
        }
        if self
            .ui
            .button(cx, ids!(translation_source_asr))
            .clicked(actions)
        {
            self.translation
                .as_mut()
                .unwrap()
                .panel
                .select_source(TranslationSource::Asr);
            return;
        }
        if self
            .ui
            .button(cx, ids!(translation_source_tts))
            .clicked(actions)
        {
            self.translation
                .as_mut()
                .unwrap()
                .panel
                .select_source(TranslationSource::Tts);
            return;
        }
        if self.ui.button(cx, ids!(translation_model)).clicked(actions) {
            self.open_translation_folder_picker(cx);
            return;
        }
        if self
            .ui
            .button(cx, ids!(translation_to_tts))
            .clicked(actions)
        {
            let text = self.translation.as_ref().unwrap().panel.result().to_owned();
            if !text.is_empty() {
                self.ui.text_input(cx, ids!(tts_text)).set_text(cx, &text);
                set_status_label(
                    &self.ui,
                    cx,
                    ids!(tts_status),
                    "已填入译文 · 可编辑后朗读",
                    StatusTone::Ready,
                );
            }
            return;
        }
        if self
            .ui
            .button(cx, ids!(translation_ext_switch_local))
            .clicked(actions)
        {
            self.switch_slot_to_local(cx, CapabilitySlot::Translation);
            return;
        }
        if self
            .ui
            .button(cx, ids!(translation_ext_open_settings))
            .clicked(actions)
        {
            self.open_providers_settings(cx);
            return;
        }
        if self
            .ui
            .button(cx, ids!(translation_ext_retry))
            .clicked(actions)
        {
            if let Some(request) = self
                .translation
                .as_ref()
                .and_then(|s| s.last_external.clone())
            {
                self.submit_translation(cx, request);
            }
            return;
        }
        if !self.ui.button(cx, ids!(translation_run)).clicked(actions) {
            return;
        }
        if !self.slot_is_external(CapabilitySlot::Translation)
            && !self.translation.as_ref().is_some_and(|state| state.ready())
        {
            self.load_translation_model(cx);
            return;
        }
        let tts_text = self.ui.text_input(cx, ids!(tts_text)).text();
        let text = self
            .translation
            .as_ref()
            .unwrap()
            .panel
            .source_text(self.transcription.transcript(), &tts_text)
            .to_owned();
        let target_language = self.ui.text_input(cx, ids!(translation_language)).text();
        self.submit_translation(
            cx,
            Request {
                text,
                target_language,
                options: Options::default(),
            },
        );
    }
    pub fn poll_translation(&mut self, cx: &mut Cx) {
        if self.translation.is_none() {
            return;
        }
        let updates: Vec<_> = self
            .translation
            .as_ref()
            .map(|s| s.engine.updates.try_iter().collect())
            .unwrap_or_default();
        for update in updates {
            let state = self.translation.as_mut().unwrap();
            if update.job_id != 0 && state.current != Some(update.job_id) {
                continue;
            }
            match update.kind {
                "ready" => {
                    state.ready = true;
                    let remembered_path = state.path.clone();
                    if state.pending.is_none() {
                        state.busy = false;
                        state.current = None;
                    }
                    let stopping = state.stopping;
                    if stopping {
                        state.stopping = false;
                    }
                    let _ = self.remember_checkpoint_directory(
                        omni_hub::catalog::CheckpointId::HyMt2_7b,
                        &remembered_path,
                    );
                    if stopping {
                        self.translation_status_with_tone(
                            cx,
                            "翻译已停止 · 模型已就绪",
                            StatusTone::Warning,
                        );
                        continue;
                    }
                }
                "translation" | "done" | "cancelled" => {
                    if state.current.is_some() && update.job_id != 0 {
                        state.panel.set_result(update.text.clone());
                        self.ui
                            .text_input(cx, ids!(translation_output))
                            .set_text(cx, &update.text);
                    }
                    if update.kind != "translation" {
                        state.busy = false;
                        state.stopping = false;
                        state.current = None;
                        state.pending = None;
                    }
                }
                "missing" | "error" | "fatal" | "load_cancelled" => {
                    state.busy = false;
                    state.stopping = false;
                    state.current = None;
                    state.pending = None;
                    if update.kind != "error" {
                        state.ready = false;
                    }
                    if update.kind == "load_cancelled" {
                        self.translation_status_with_tone(cx, &update.message, StatusTone::Warning);
                        continue;
                    }
                    let clean = sanitize_raw_io_error(&update.message, "请检查翻译模型目录");
                    if self.slot_is_external(CapabilitySlot::Translation) {
                        let presented = format_external_error("文本翻译", &clean);
                        self.ui
                            .label(cx, ids!(translation_ext_error_info))
                            .set_text(cx, &presented.card_detail);
                        self.ui
                            .view(cx, ids!(translation_external_error))
                            .set_visible(cx, true);
                        self.translation_status_with_tone(
                            cx,
                            &presented.status_line,
                            StatusTone::Error,
                        );
                        continue;
                    } else if update.kind == "missing" {
                        self.notify_panel_missing(cx, omni_hub::catalog::CheckpointId::HyMt2_7b);
                    }
                    self.translation_status_with_tone(cx, &clean, StatusTone::Error);
                    continue;
                }
                "unloaded" => {
                    state.ready = false;
                    state.busy = false;
                    state.stopping = false;
                    state.current = None;
                    state.pending = None;
                }
                _ => {}
            }
            let tone = if update.kind == "done" && update.message.contains("上限") {
                StatusTone::Warning
            } else {
                tone_for_engine_update(update.kind)
            };
            self.translation_status_with_tone(cx, &update.message, tone);
        }
        if !self.runtime.busy() {
            let state = self.translation.as_mut().unwrap();
            if state.ready && !state.stopping {
                if let (Some(request), Some(job_id)) = (state.pending.as_ref(), state.current) {
                    match state.engine.submit(Command::Translate {
                        job_id,
                        request: request.clone(),
                    }) {
                        Ok(()) => {
                            state.pending = None;
                        }
                        Err(crate::engine_harness::SubmitError::Busy) => {}
                        Err(error) => {
                            state.pending = None;
                            state.current = None;
                            state.busy = false;
                            self.translation_status_with_tone(
                                cx,
                                &error.to_string(),
                                StatusTone::Error,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_inline_translation_panel_is_collapsed_by_default_and_switches_asr_or_tts_source() {
        let mut panel = PanelModel::default();
        assert!(
            !panel.is_open(),
            "inline translation must be on-demand (collapsed by default)"
        );
        assert_eq!(panel.source(), TranslationSource::Asr);
        assert_eq!(panel.toggle_label(), "翻译（按需展开）");
        assert!(!panel.has_result());

        // Opening for TTS switches source and expands the single panel.
        panel.open_for(TranslationSource::Tts);
        assert!(panel.is_open());
        assert_eq!(panel.source(), TranslationSource::Tts);
        assert_eq!(panel.toggle_label(), "收起翻译");
        assert_eq!(panel.source_text("你好转写", "朗读内容"), "朗读内容");
        assert!(panel.can_translate(true, "", "朗读内容"));
        assert!(!panel.can_translate(true, "你好转写", "   "));
        // Cold local model allows clicking to load even when source is empty.
        assert!(panel.can_translate(false, "", ""));

        // Switching back to ASR selects transcript without creating a second buffer.
        panel.select_source(TranslationSource::Asr);
        assert_eq!(panel.source_text("你好转写", "朗读内容"), "你好转写");
        panel.set_result("Hello transcript".to_owned());
        assert!(panel.has_result());
        assert_eq!(panel.result(), "Hello transcript");

        // Toggling closes panel while retaining the translation result.
        assert!(!panel.toggle());
        assert!(!panel.is_open());
        assert_eq!(panel.result(), "Hello transcript");
    }
}
