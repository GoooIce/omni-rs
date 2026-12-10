use crate::{
    ActionButtonState, App,
    omni_engine::{Command, Engine, Part},
    ui_feedback::{
        StatusTone, resolve_primary_cta_owner, sanitize_raw_io_error, set_status_label,
        tone_for_engine_update,
    },
};
use makepad_widgets::*;
use omni_lfm3::generate::OutputMode;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::Receiver,
    },
};

const OMNI_AUDIO_SAMPLE_RATE: f64 = 24_000.0;

#[derive(Clone)]
pub struct OmniTurn {
    pub turn_index: usize,
    pub user_summary: String,
    pub assistant_text: String,
    pub audio: Option<Arc<[f32]>>,
    pub cancelled: bool,
}

impl OmniTurn {
    pub fn audio_duration_secs(&self) -> Option<f64> {
        self.audio
            .as_ref()
            .filter(|samples| !samples.is_empty())
            .map(|samples| samples.len() as f64 / OMNI_AUDIO_SAMPLE_RATE)
    }

    fn assistant_display(&self) -> String {
        let trimmed = self.assistant_text.trim();
        let voice_tag = self
            .audio_duration_secs()
            .map(|secs| format!("[语音回复 · {secs:.1}s]"));
        let mut body = match (trimmed.is_empty(), voice_tag) {
            (false, Some(tag)) => format!("{trimmed} {tag}"),
            (false, None) => trimmed.to_owned(),
            (true, Some(tag)) => tag,
            (true, None) => {
                if self.cancelled {
                    "[已停止，无输出]".to_owned()
                } else {
                    "[无文字输出]".to_owned()
                }
            }
        };
        if self.cancelled && !body.contains("已停止") {
            body.push_str("（已停止）");
        }
        body
    }
}

#[derive(Default)]
pub struct ConversationHistory {
    turns: Vec<OmniTurn>,
    selected_audio_turn: Option<usize>,
}

impl ConversationHistory {
    pub fn push_turn(
        &mut self,
        user_summary: String,
        assistant_text: String,
        audio: Option<Arc<[f32]>>,
        cancelled: bool,
    ) {
        let audio = audio.filter(|samples| !samples.is_empty());
        let turn_index = self.turns.len() + 1;
        let idx = self.turns.len();
        if audio.is_some() {
            self.selected_audio_turn = Some(idx);
        }
        self.turns.push(OmniTurn {
            turn_index,
            user_summary,
            assistant_text,
            audio,
            cancelled,
        });
    }

    pub fn clear(&mut self) {
        self.turns.clear();
        self.selected_audio_turn = None;
    }

    fn audio_indices(&self) -> Vec<usize> {
        self.turns
            .iter()
            .enumerate()
            .filter_map(|(idx, turn)| turn.audio.is_some().then_some(idx))
            .collect()
    }

    pub fn has_audio(&self) -> bool {
        self.selected_audio_turn
            .and_then(|idx| self.turns.get(idx))
            .is_some_and(|turn| turn.audio.is_some())
    }

    pub fn selected_audio(&self) -> Option<(usize, Arc<[f32]>)> {
        let turn = self.turns.get(self.selected_audio_turn?)?;
        let audio = turn.audio.clone()?;
        Some((turn.turn_index, audio))
    }

    pub fn can_select_prev_audio(&self) -> bool {
        let Some(current) = self.selected_audio_turn else {
            return false;
        };
        self.audio_indices().iter().any(|&idx| idx < current)
    }

    pub fn can_select_next_audio(&self) -> bool {
        let Some(current) = self.selected_audio_turn else {
            return false;
        };
        self.audio_indices().iter().any(|&idx| idx > current)
    }

    pub fn select_prev_audio(&mut self) -> bool {
        let Some(current) = self.selected_audio_turn else {
            return false;
        };
        let indices = self.audio_indices();
        if let Some(&prev) = indices.iter().rev().find(|&&idx| idx < current) {
            self.selected_audio_turn = Some(prev);
            true
        } else {
            false
        }
    }

    pub fn select_next_audio(&mut self) -> bool {
        let Some(current) = self.selected_audio_turn else {
            return false;
        };
        let indices = self.audio_indices();
        if let Some(&next) = indices.iter().find(|&&idx| idx > current) {
            self.selected_audio_turn = Some(next);
            true
        } else {
            false
        }
    }

    pub fn selected_audio_label(&self) -> String {
        let indices = self.audio_indices();
        let Some(current) = self.selected_audio_turn else {
            return "尚无语音回复".to_owned();
        };
        let Some(turn) = self.turns.get(current) else {
            return "尚无语音回复".to_owned();
        };
        let pos = indices
            .iter()
            .position(|&idx| idx == current)
            .map(|p| p + 1)
            .unwrap_or(1);
        let secs = turn.audio_duration_secs().unwrap_or(0.0);
        format!(
            "语音历史 [{pos}/{}] · 第 {} 轮（{secs:.1}s）",
            indices.len(),
            turn.turn_index
        )
    }

    pub fn selected_save_filename(&self) -> String {
        match self.selected_audio() {
            Some((turn_index, _)) => format!("omni-turn-{turn_index}.wav"),
            None => "omni.wav".to_owned(),
        }
    }

    pub fn render_transcript(&self, pending_user: &str, streaming_text: &str) -> String {
        let mut out = String::new();
        for turn in &self.turns {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&format!(
                "[第 {} 轮]\n你：{}\n助手：{}\n",
                turn.turn_index,
                turn.user_summary,
                turn.assistant_display()
            ));
        }
        if !pending_user.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            let assistant = if streaming_text.is_empty() {
                "正在生成…"
            } else {
                streaming_text
            };
            out.push_str(&format!(
                "[第 {} 轮]\n你：{pending_user}\n助手：{assistant}",
                self.turns.len() + 1
            ));
        }
        out
    }
}

enum Picking {
    Model,
    Media,
    Save(crate::export::Snapshot),
}
pub struct State {
    engine: Engine,
    dialog: Option<crate::desktop_runtime::Dialog>,
    picking: Option<Picking>,
    exporting: Option<Receiver<Result<String, String>>>,
    ready: bool,
    loaded_path: Option<PathBuf>,
    loading_path: Option<PathBuf>,
    busy: bool,
    playing: bool,
    stopping: bool,
    settings_open: bool,
    listening: Option<Arc<AtomicBool>>,
    stable_listen: bool,
    heard: String,
    can_continue: bool,
    mode: usize,
    parts: Vec<Part>,
    submitted: Option<String>,
    pending_user: String,
    response: String,
    history: ConversationHistory,
}
impl State {
    fn apply_ready(&mut self) -> Option<PathBuf> {
        self.ready = true;
        self.can_continue = true;
        self.loaded_path = self.loading_path.take();
        self.loaded_path.clone()
    }

    fn apply_cleared(&mut self) {
        self.history.clear();
        self.response.clear();
        self.pending_user.clear();
        self.can_continue = true;
    }

    fn apply_unloaded(&mut self) {
        self.ready = false;
        self.loaded_path = None;
        self.loading_path = None;
    }

    fn new(runtime: crate::desktop_runtime::Runtime) -> Self {
        Self {
            engine: Engine::spawn_shared(SignalToUI::set_ui_signal, runtime),
            dialog: None,
            picking: None,
            exporting: None,
            ready: false,
            loaded_path: None,
            loading_path: None,
            busy: false,
            playing: false,
            stopping: false,
            settings_open: false,
            listening: None,
            stable_listen: false,
            heard: String::new(),
            can_continue: true,
            mode: 0,
            parts: Vec::new(),
            submitted: None,
            pending_user: String::new(),
            response: String::new(),
            history: ConversationHistory::default(),
        }
    }
    pub fn playing(&self) -> bool {
        self.playing
    }
    pub fn stop_playback(&mut self) {
        if self.playing {
            self.stopping = true;
            self.engine.cancel();
        }
    }
}
fn part_label(part: &Part) -> String {
    match part {
        Part::Text(text) => format!("文字：{}", text.chars().take(24).collect::<String>()),
        Part::File(path) => path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
    }
}
impl App {
    pub fn initialize_omni(&mut self, cx: &mut Cx, path: PathBuf) {
        let state = State::new(self.runtime.clone());
        self.ui
            .text_input(cx, ids!(omni_model))
            .set_text(cx, &path.to_string_lossy());
        self.omni = Some(state);
    }
    fn omni_status_with_tone(&self, cx: &mut Cx, message: &str, tone: StatusTone) {
        set_status_label(&self.ui, cx, ids!(omni_status), message, tone);
    }
    fn set_omni_live(&self, cx: &mut Cx, text: &str) {
        let label = self.ui.label(cx, ids!(omni_live));
        label.set_visible(cx, !text.is_empty());
        label.set_text(cx, text);
    }
    fn omni_parts(&self, cx: &mut Cx) {
        let Some(state) = &self.omni else {
            return;
        };
        let label = if state.parts.is_empty() {
            "当前轮次尚未加入内容".to_owned()
        } else {
            format!(
                "已排入：{}",
                state
                    .parts
                    .iter()
                    .map(part_label)
                    .collect::<Vec<_>>()
                    .join(" → ")
            )
        };
        self.ui.label(cx, ids!(omni_parts)).set_text(cx, &label);
    }
    fn omni_transcript(&self, cx: &mut Cx) {
        let Some(state) = &self.omni else {
            return;
        };
        let rendered = state
            .history
            .render_transcript(&state.pending_user, &state.response);
        self.ui
            .text_input(cx, ids!(omni_transcript))
            .set_text(cx, &rendered);
    }
    pub fn refresh_omni_controls(&mut self, cx: &mut Cx) {
        let recovery_visible =
            self.checkpoint_recovery_visible(omni_hub::catalog::CheckpointId::Lfm3Omni2b);
        let cta_enabled = resolve_primary_cta_owner(false, recovery_visible).work_action_enabled();
        let Some(state) = &self.omni else {
            return;
        };
        let idle = !state.busy && !self.runtime.busy() && !self.runtime.dialog_busy();
        for id in [
            ids!(omni_choose_model),
            ids!(omni_load),
            ids!(omni_add_text),
            ids!(omni_add_media),
            ids!(omni_clear_parts),
            ids!(omni_mode),
            ids!(omni_listen_route),
        ] {
            self.ui.button(cx, id).set_action_enabled(cx, idle);
        }
        self.ui.button(cx, ids!(omni_settings_toggle)).set_text(
            cx,
            if state.settings_open {
                "收起对话设置"
            } else {
                "对话设置"
            },
        );
        self.ui
            .view(cx, ids!(omni_settings))
            .set_visible(cx, state.settings_open);
        self.ui.button(cx, ids!(omni_send)).set_text(
            cx,
            if state.ready || !cta_enabled {
                "发送"
            } else {
                "载入全能模型"
            },
        );
        self.ui.button(cx, ids!(omni_send)).set_action_enabled(
            cx,
            idle && cta_enabled && (!state.ready || state.can_continue),
        );
        self.ui
            .button(cx, ids!(omni_new))
            .set_action_enabled(cx, idle && state.ready);
        self.ui
            .button(cx, ids!(omni_stop))
            .set_visible(cx, state.busy);
        self.ui
            .button(cx, ids!(omni_stop))
            .set_action_enabled(cx, state.busy && !state.stopping);
        self.ui.button(cx, ids!(omni_microphone)).set_text(
            cx,
            if state.listening.is_some() {
                "结束录音"
            } else {
                "中文听写"
            },
        );
        self.ui
            .button(cx, ids!(omni_microphone))
            .set_action_enabled(
                cx,
                state
                    .listening
                    .as_ref()
                    .map_or(idle && state.ready, |finish| {
                        !state.stopping && !finish.load(Ordering::Acquire)
                    }),
            );
        let has_audio = state.history.has_audio();
        self.ui
            .view(cx, ids!(omni_audio_bar))
            .set_visible(cx, has_audio);
        if has_audio {
            self.ui
                .label(cx, ids!(omni_audio_selected))
                .set_text(cx, &state.history.selected_audio_label());
            self.ui
                .button(cx, ids!(omni_audio_prev))
                .set_action_enabled(cx, !state.busy && state.history.can_select_prev_audio());
            self.ui
                .button(cx, ids!(omni_audio_next))
                .set_action_enabled(cx, !state.busy && state.history.can_select_next_audio());
        }
        self.ui
            .button(cx, ids!(omni_play))
            .set_action_enabled(cx, !state.busy && !self.runtime.dialog_busy() && has_audio);
        self.ui.button(cx, ids!(omni_save)).set_action_enabled(
            cx,
            !self.runtime.dialog_busy() && has_audio && state.exporting.is_none(),
        );
        self.ui.button(cx, ids!(omni_mode)).set_text(
            cx,
            [
                "输出：自动",
                "输出：文字",
                "输出：语音",
                "输出：文字语音交错",
            ][state.mode],
        );
        self.ui.button(cx, ids!(omni_listen_route)).set_text(
            cx,
            if state.stable_listen {
                "听写：稳定出字"
            } else {
                "听写：预览校正"
            },
        );
    }
    pub fn poll_omni(&mut self, cx: &mut Cx) {
        if let Some(state) = self.omni.as_mut() {
            if let Some(result) = state.exporting.as_ref().and_then(|rx| rx.try_recv().ok()) {
                state.exporting = None;
                match result {
                    Ok(msg) => self.omni_status_with_tone(cx, &msg, StatusTone::Ready),
                    Err(error) => self.omni_status_with_tone(
                        cx,
                        &format!("保存失败：{error}"),
                        StatusTone::Error,
                    ),
                }
            }
        }
        let updates: Vec<_> = self
            .omni
            .as_ref()
            .map(|s| s.engine.updates.try_iter().collect())
            .unwrap_or_default();
        for update in updates {
            let state = self.omni.as_mut().unwrap();
            if matches!(
                update.kind,
                "loading" | "preparing" | "playing" | "speech" | "listening" | "refining"
            ) {
                if !state.stopping {
                    self.omni_status_with_tone(cx, &update.message, StatusTone::Warning);
                }
                continue;
            }
            if update.kind == "text" {
                state.response = update.text;
                self.omni_transcript(cx);
                continue;
            }
            if matches!(update.kind, "heard" | "heard_final" | "heard_stable") {
                state.heard = update.text;
                let live_text = format!(
                    "{}：{}",
                    match update.kind {
                        "heard" => "实时预览",
                        "heard_stable" => "已确认",
                        _ => "完整转写",
                    },
                    state.heard
                );
                self.set_omni_live(cx, &live_text);
                continue;
            }
            state.busy = false;
            state.playing = false;
            state.stopping = false;
            if state.listening.take().is_some() {
                let text = if update.text.is_empty() {
                    std::mem::take(&mut state.heard)
                } else {
                    update.text.clone()
                };
                state.heard.clear();
                self.set_omni_live(cx, "");
                if !text.is_empty() {
                    let current = self.ui.text_input(cx, ids!(omni_draft)).text();
                    let separator = if current.is_empty() { "" } else { "\n" };
                    self.ui
                        .text_input(cx, ids!(omni_draft))
                        .set_text(cx, &format!("{current}{separator}{text}"));
                }
                let tone = if update.kind == "heard_done" && update.message.contains("上限") {
                    StatusTone::Warning
                } else {
                    tone_for_engine_update(update.kind)
                };
                let shown = if tone == StatusTone::Error {
                    sanitize_raw_io_error(&update.message, "请检查模型目录或音频设备")
                } else {
                    update.message
                };
                self.omni_status_with_tone(cx, &shown, tone);
                continue;
            }
            let mut status_message = update.message.clone();
            let status_tone = if update.kind == "ready" {
                let loaded_path = state.apply_ready();
                self.clear_panel_load_error(cx, omni_hub::catalog::CheckpointId::Lfm3Omni2b);
                if let Some(path) = loaded_path {
                    let _ = self.remember_checkpoint_directory(
                        omni_hub::catalog::CheckpointId::Lfm3Omni2b,
                        &path,
                    );
                }
                StatusTone::Ready
            } else if update.kind == "cleared" {
                state.apply_cleared();
                StatusTone::Ready
            } else if matches!(update.kind, "done" | "cancelled") && state.submitted.is_some() {
                if !update.text.is_empty() {
                    state.response = update.text;
                }
                let cancelled = update.kind == "cancelled";
                state.can_continue = !cancelled && update.can_continue;
                let user_summary = std::mem::take(&mut state.pending_user);
                let assistant_text = std::mem::take(&mut state.response);
                state
                    .history
                    .push_turn(user_summary, assistant_text, update.audio, cancelled);
                if update.kind == "done"
                    && state.submitted.as_deref()
                        == Some(self.ui.text_input(cx, ids!(omni_draft)).text().as_str())
                {
                    self.ui.text_input(cx, ids!(omni_draft)).set_text(cx, "");
                }
                if update.kind == "done" {
                    state.parts.clear();
                }
                state.submitted = None;
                if cancelled || status_message.contains("上限") {
                    StatusTone::Warning
                } else {
                    StatusTone::Ready
                }
            } else if matches!(
                update.kind,
                "missing" | "load_cancelled" | "fatal" | "unloaded"
            ) {
                state.apply_unloaded();
                if update.kind == "missing" {
                    self.notify_panel_missing(cx, omni_hub::catalog::CheckpointId::Lfm3Omni2b);
                    StatusTone::Error
                } else if update.kind == "fatal" {
                    status_message =
                        sanitize_raw_io_error(&status_message, "请检查模型目录或媒体文件");
                    self.notify_panel_load_error(
                        cx,
                        omni_hub::catalog::CheckpointId::Lfm3Omni2b,
                        &status_message,
                    );
                    StatusTone::Error
                } else {
                    StatusTone::Warning
                }
            } else if update.kind == "error" {
                let was_loading = state.loading_path.take().is_some();
                if state.submitted.is_some() {
                    state.can_continue = false;
                }
                state.submitted = None;
                status_message = sanitize_raw_io_error(&status_message, "请检查模型目录或媒体文件");
                if was_loading {
                    self.notify_panel_load_error(
                        cx,
                        omni_hub::catalog::CheckpointId::Lfm3Omni2b,
                        &status_message,
                    );
                }
                StatusTone::Error
            } else if update.kind == "replayed" && status_message.contains("已停止") {
                StatusTone::Warning
            } else {
                tone_for_engine_update(update.kind)
            };
            self.omni_status_with_tone(cx, &status_message, status_tone);
            self.omni_parts(cx);
            self.omni_transcript(cx);
        }
    }
    pub fn open_omni_model_picker(&mut self, cx: &mut Cx) {
        let Some(dialog) = self.runtime.dialog("lfm3-omni") else {
            return;
        };
        let Some(state) = self.omni.as_mut() else {
            return;
        };
        state.dialog = Some(dialog);
        state.picking = Some(Picking::Model);
        crate::workspace_ui::choose_directory(
            cx,
            Path::new(&self.ui.text_input(cx, ids!(omni_model)).text()),
            "选择 LFM3-Omni-2B 模型目录",
        );
    }
    pub fn handle_omni_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        if self.omni.is_none() {
            return;
        }
        let mut chosen_omni_dir: Option<PathBuf> = None;
        for action in actions {
            let Some(action) = action.downcast_ref::<FileDialogAction>() else {
                continue;
            };
            let state = self.omni.as_mut().unwrap();
            match action {
                FileDialogAction::FolderSelected(path)
                    if matches!(state.picking, Some(Picking::Model)) =>
                {
                    let dir = crate::model_location::selected_directory(path);
                    self.ui
                        .text_input(cx, ids!(omni_model))
                        .set_text(cx, &dir.to_string_lossy());
                    chosen_omni_dir = Some(dir);
                }
                FileDialogAction::FileSelected { paths, .. }
                    if matches!(state.picking, Some(Picking::Media)) =>
                {
                    for path in paths {
                        state.parts.push(Part::File(path.clone()));
                    }
                }
                FileDialogAction::SaveFileSelected { path, .. }
                    if matches!(state.picking, Some(Picking::Save(_))) =>
                {
                    if let Some(Picking::Save(snapshot)) = state.picking.take() {
                        state.exporting =
                            Some(snapshot.save(path.clone(), SignalToUI::set_ui_signal));
                    }
                }
                FileDialogAction::FolderCancelled
                    if matches!(state.picking, Some(Picking::Model)) => {}
                FileDialogAction::FileCancelled { .. }
                    if matches!(state.picking, Some(Picking::Media)) => {}
                FileDialogAction::SaveFileCancelled { .. }
                    if matches!(state.picking, Some(Picking::Save(_))) => {}
                _ => continue,
            }
            state.picking = None;
            state.dialog = None;
            self.omni_parts(cx);
        }
        if let Some(dir) = chosen_omni_dir {
            self.sync_checkpoint_directory(cx, omni_hub::catalog::CheckpointId::Lfm3Omni2b, dir);
        }
        if !self.workspace.is_omni() {
            return;
        }
        if self
            .ui
            .button(cx, ids!(omni_settings_toggle))
            .clicked(actions)
        {
            let state = self.omni.as_mut().unwrap();
            state.settings_open = !state.settings_open;
            return;
        }
        if self.ui.button(cx, ids!(omni_audio_prev)).clicked(actions) {
            self.omni.as_mut().unwrap().history.select_prev_audio();
            return;
        }
        if self.ui.button(cx, ids!(omni_audio_next)).clicked(actions) {
            self.omni.as_mut().unwrap().history.select_next_audio();
            return;
        }
        if self.ui.button(cx, ids!(omni_listen_route)).clicked(actions) {
            let state = self.omni.as_mut().unwrap();
            state.stable_listen = !state.stable_listen;
            self.refresh_omni_controls(cx);
            return;
        }
        if self.ui.button(cx, ids!(omni_microphone)).clicked(actions) {
            let state = self.omni.as_mut().unwrap();
            if let Some(finish) = &state.listening {
                finish.store(true, Ordering::Release);
                self.omni_status_with_tone(cx, "正在结束录音并处理尾音…", StatusTone::Warning);
            } else {
                let path = PathBuf::from(self.ui.text_input(cx, ids!(omni_model)).text());
                if state.loaded_path.as_ref() != Some(&path) {
                    self.omni_status_with_tone(cx, "模型目录已改变，请重新载入", StatusTone::Error);
                    return;
                }
                let finish = Arc::new(AtomicBool::new(false));
                let command = if state.stable_listen {
                    Command::ListenStable(finish.clone())
                } else {
                    Command::Listen(finish.clone())
                };
                match state.engine.submit(command) {
                    Ok(()) => {
                        state.listening = Some(finish);
                        state.heard.clear();
                        state.busy = true;
                        state.stopping = false;
                        self.set_omni_live(cx, "");
                        self.omni_status_with_tone(cx, "正在准备麦克风…", StatusTone::Warning);
                    }
                    Err(error) => {
                        self.omni_status_with_tone(cx, &error.to_string(), StatusTone::Error)
                    }
                }
            }
            return;
        }
        if self.ui.button(cx, ids!(omni_stop)).clicked(actions) {
            let state = self.omni.as_mut().unwrap();
            if state.busy {
                state.engine.cancel();
                state.stopping = true;
                self.omni_status_with_tone(cx, "正在停止…", StatusTone::Warning);
            }
            return;
        }
        if self.ui.button(cx, ids!(omni_choose_model)).clicked(actions)
            || self.ui.button(cx, ids!(omni_add_media)).clicked(actions)
        {
            let model = self.ui.button(cx, ids!(omni_choose_model)).clicked(actions);
            let Some(dialog) = self.runtime.dialog("lfm3-omni") else {
                return;
            };
            let state = self.omni.as_mut().unwrap();
            state.dialog = Some(dialog);
            if model {
                state.picking = Some(Picking::Model);
                crate::workspace_ui::choose_directory(
                    cx,
                    Path::new(&self.ui.text_input(cx, ids!(omni_model)).text()),
                    "选择 LFM3-Omni-2B 模型目录",
                );
            } else {
                state.picking = Some(Picking::Media);
                cx.open_select_file_dialog(
                    FileDialog::new()
                        .set_title("选择图片、音频或视频".into())
                        .add_filter(
                            "媒体".into(),
                            vec![
                                "png".into(),
                                "jpg".into(),
                                "jpeg".into(),
                                "webp".into(),
                                "wav".into(),
                                "mp3".into(),
                                "m4a".into(),
                                "flac".into(),
                                "ogg".into(),
                                "mp4".into(),
                                "mov".into(),
                                "mkv".into(),
                                "webm".into(),
                            ],
                        ),
                );
            }
            return;
        }
        if self.ui.button(cx, ids!(omni_save)).clicked(actions) {
            let Some((audio, filename)) = self.omni.as_ref().and_then(|s| {
                s.history
                    .selected_audio()
                    .map(|(_, pcm)| (pcm, s.history.selected_save_filename()))
            }) else {
                return;
            };
            let Some(dialog) = self.runtime.dialog("lfm3-omni") else {
                return;
            };
            let state = self.omni.as_mut().unwrap();
            state.dialog = Some(dialog);
            state.picking = Some(Picking::Save(crate::export::Snapshot::Audio(audio)));
            cx.open_save_file_dialog(
                FileDialog::new()
                    .set_title("保存对话语音".into())
                    .set_filename(filename),
            );
            return;
        }
        if self.ui.button(cx, ids!(omni_add_text)).clicked(actions) {
            let text = self.ui.text_input(cx, ids!(omni_draft)).text();
            if !text.trim().is_empty() {
                self.omni.as_mut().unwrap().parts.push(Part::Text(text));
                self.ui.text_input(cx, ids!(omni_draft)).set_text(cx, "");
                self.omni_parts(cx);
            }
        }
        if self.ui.button(cx, ids!(omni_clear_parts)).clicked(actions) {
            self.omni.as_mut().unwrap().parts.clear();
            self.omni_parts(cx);
        }
        if self.ui.button(cx, ids!(omni_mode)).clicked(actions) {
            let state = self.omni.as_mut().unwrap();
            state.mode = (state.mode + 1) % 4;
        }
        let command = if self.ui.button(cx, ids!(omni_load)).clicked(actions)
            || (self.ui.button(cx, ids!(omni_send)).clicked(actions)
                && !self.omni.as_ref().unwrap().ready)
        {
            let path = PathBuf::from(self.ui.text_input(cx, ids!(omni_model)).text());
            let state = self.omni.as_mut().unwrap();
            state.ready = false;
            state.loaded_path = None;
            state.loading_path = Some(path.clone());
            Some(Command::Load(path))
        } else if self.ui.button(cx, ids!(omni_new)).clicked(actions) {
            Some(Command::Clear)
        } else if self.ui.button(cx, ids!(omni_play)).clicked(actions) {
            if let Some(t) = &mut self.tts {
                t.stop_playback();
            }
            self.omni
                .as_ref()
                .and_then(|s| s.history.selected_audio().map(|(_, audio)| audio))
                .map(Command::Replay)
        } else if self.ui.button(cx, ids!(omni_send)).clicked(actions) {
            let draft = self.ui.text_input(cx, ids!(omni_draft)).text();
            let temperature_text = self.ui.text_input(cx, ids!(omni_temperature)).text();
            let audio_temperature = if temperature_text.trim().is_empty() {
                None
            } else {
                match temperature_text.trim().parse::<f32>() {
                    Ok(value) if value.is_finite() && value >= 0.0 => Some(value),
                    _ => {
                        self.omni_status_with_tone(
                            cx,
                            "语音温度必须是非负有限数值",
                            StatusTone::Error,
                        );
                        return;
                    }
                }
            };
            let top_k_text = self.ui.text_input(cx, ids!(omni_top_k)).text();
            let audio_top_k = if top_k_text.trim().is_empty() {
                None
            } else {
                match top_k_text.trim().parse::<usize>() {
                    Ok(value) => Some(value),
                    Err(_) => {
                        self.omni_status_with_tone(cx, "top-k 必须是非负整数", StatusTone::Error);
                        return;
                    }
                }
            };
            let state = self.omni.as_mut().unwrap();
            if state.loaded_path.as_ref()
                != Some(&PathBuf::from(
                    self.ui.text_input(cx, ids!(omni_model)).text(),
                ))
            {
                self.omni_status_with_tone(cx, "模型目录已改变，请重新载入", StatusTone::Error);
                return;
            }
            let mut parts = state.parts.clone();
            if !draft.trim().is_empty() {
                parts.push(Part::Text(draft.clone()));
            }
            if parts.is_empty() {
                self.omni_status_with_tone(cx, "请输入文字或加入媒体", StatusTone::Error);
                return;
            }
            state.pending_user = parts.iter().map(part_label).collect::<Vec<_>>().join(" → ");
            state.response.clear();
            state.submitted = Some(draft);
            Some(Command::Generate {
                parts,
                audio_temperature,
                audio_top_k,
                mode: [
                    OutputMode::Auto,
                    OutputMode::Text,
                    OutputMode::Audio,
                    OutputMode::Interleaved,
                ][state.mode],
            })
        } else {
            None
        };
        if let Some(command) = command {
            let state = self.omni.as_mut().unwrap();
            state.playing = matches!(command, Command::Replay(_));
            match state.engine.submit(command) {
                Ok(()) => {
                    state.busy = true;
                    state.stopping = false;
                    self.omni_status_with_tone(cx, "正在准备…", StatusTone::Warning);
                    self.omni_transcript(cx);
                }
                Err(error) => {
                    state.playing = false;
                    state.submitted = None;
                    state.pending_user.clear();
                    self.omni_status_with_tone(cx, &error.to_string(), StatusTone::Error);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_turn_voice_history_marks_voice_replies_and_preserves_prior_turn_audio() {
        let mut history = ConversationHistory::default();
        assert!(!history.has_audio());
        assert_eq!(history.selected_audio(), None);
        assert_eq!(history.selected_audio_label(), "尚无语音回复");

        // Turn 1: pure voice reply (empty text + 2.5s @ 24 kHz audio).
        let audio_turn_1: Arc<[f32]> = Arc::from(vec![0.1f32; 60_000]);
        history.push_turn(
            "文字：你好".to_owned(),
            String::new(),
            Some(audio_turn_1.clone()),
            false,
        );

        let transcript_after_1 = history.render_transcript("", "");
        assert!(
            transcript_after_1.contains("[语音回复 · 2.5s]"),
            "voice-only reply must show duration tag instead of blank assistant line: {transcript_after_1}"
        );
        assert!(
            !transcript_after_1.contains("助手：\n"),
            "must never render empty assistant line: {transcript_after_1}"
        );
        assert_eq!(history.selected_audio().map(|(n, _)| n), Some(1));
        assert_eq!(history.selected_save_filename(), "omni-turn-1.wav");

        // Turn 2: pure text reply must NOT overwrite turn 1's audio selection.
        history.push_turn(
            "文字：再说一遍".to_owned(),
            "这是纯文字回答。".to_owned(),
            None,
            false,
        );
        assert_eq!(history.selected_audio().map(|(n, _)| n), Some(1));

        // Turn 3: interleaved text + 1.0s audio advances selection to turn 3 while retaining turn 1.
        let audio_turn_3: Arc<[f32]> = Arc::from(vec![0.2f32; 24_000]);
        history.push_turn(
            "文字：用语音总结".to_owned(),
            "好的，总结如下。".to_owned(),
            Some(audio_turn_3.clone()),
            false,
        );
        let transcript_after_3 = history.render_transcript("", "");
        assert!(transcript_after_3.contains("好的，总结如下。"));
        assert!(transcript_after_3.contains("[语音回复 · 1.0s]"));
        assert_eq!(history.selected_audio().map(|(n, _)| n), Some(3));
        assert_eq!(history.selected_save_filename(), "omni-turn-3.wav");
        assert!(history.can_select_prev_audio());
        assert!(!history.can_select_next_audio());

        // User can select prior turn 1 audio for independent replay/export.
        assert!(history.select_prev_audio());
        let (selected_turn, selected_pcm) = history.selected_audio().unwrap();
        assert_eq!(selected_turn, 1);
        assert_eq!(selected_pcm.len(), audio_turn_1.len());
        assert_eq!(history.selected_save_filename(), "omni-turn-1.wav");
        assert!(history.selected_audio_label().contains("第 1 轮"));
        assert!(history.selected_audio_label().contains("2.5s"));
        assert!(!history.can_select_prev_audio());
        assert!(history.can_select_next_audio());

        assert!(history.select_next_audio());
        assert_eq!(history.selected_audio().map(|(n, _)| n), Some(3));

        // New conversation clears all turns and audio selection.
        history.clear();
        assert!(!history.has_audio());
        assert_eq!(history.selected_audio(), None);
        assert!(history.render_transcript("", "").is_empty());
    }

    #[test]
    fn cancelled_turn_retains_partial_text_or_audio_without_empty_line() {
        let mut history = ConversationHistory::default();
        let partial_audio: Arc<[f32]> = Arc::from(vec![0.05f32; 12_000]);
        history.push_turn(
            "文字：讲个长故事".to_owned(),
            "从前有座山".to_owned(),
            Some(partial_audio),
            true,
        );
        let rendered = history.render_transcript("", "");
        assert!(rendered.contains("从前有座山"));
        assert!(rendered.contains("[语音回复 · 0.5s]"));
        assert!(rendered.contains("已停止"));
        assert_eq!(history.selected_audio().map(|(n, _)| n), Some(1));
    }

    #[test]
    fn reload_after_unload_preserves_retained_voice_history_until_explicit_clear() {
        let mut state = State::new(crate::desktop_runtime::Runtime::default());
        state.loading_path = Some(PathBuf::from("/models/LFM3-Omni-2B"));
        state.apply_ready();

        let voice_turn: Arc<[f32]> = Arc::from(vec![0.15f32; 24_000]);
        state.history.push_turn(
            "文字：介绍一下你自己".to_owned(),
            "我是全能语音助手。".to_owned(),
            Some(voice_turn.clone()),
            false,
        );
        assert!(state.history.has_audio());

        // LRU eviction or manual unload followed by reload must retain prior turns & voice audio.
        state.apply_unloaded();
        assert!(!state.ready);
        state.loading_path = Some(PathBuf::from("/models/LFM3-Omni-2B"));
        state.apply_ready();
        assert!(state.ready);
        assert!(
            state.history.has_audio(),
            "reloading Omni after unload must preserve retained voice history"
        );
        let (turn_index, retained_pcm) = state
            .history
            .selected_audio()
            .expect("retained audio must still be selectable");
        assert_eq!(turn_index, 1);
        assert_eq!(retained_pcm.len(), voice_turn.len());
        assert!(
            state
                .history
                .render_transcript("", "")
                .contains("我是全能语音助手。")
        );

        // Explicit new conversation clears retained history.
        state.apply_cleared();
        assert!(!state.history.has_audio());
        assert!(state.history.render_transcript("", "").is_empty());
    }
}
