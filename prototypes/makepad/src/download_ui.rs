//! Makepad desktop bindings for inline missing-model recovery cards (all 6
//! workbench panels) and the unified Models & Download Settings panel.

use crate::models_state::{
    DownloadCommand, FallbackPreset, ModelsController, ProviderCommand, ProviderOutcome,
    RecoveryCardModel, RoutePreset, TokenCommand, TokenTarget, TokenView,
};
use crate::{ActionButtonState, App};
use makepad_widgets::*;
use omni_hub::catalog::CheckpointId;
use omni_hub::providers::{CapabilitySlot, ExternalProviderTarget};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SettingsTab {
    ModelsAndDownload,
    ExternalProviders,
}

struct TokenFieldIds {
    target: TokenTarget,
    input: &'static [LiveId],
    toggle: &'static [LiveId],
    save: &'static [LiveId],
    clear: &'static [LiveId],
}

struct RecoveryCardIds {
    container: &'static [LiveId],
    info: &'static [LiveId],
    hint: &'static [LiveId],
    download: &'static [LiveId],
    pause: Option<&'static [LiveId]>,
    cancel: Option<&'static [LiveId]>,
}

struct SlotRowIds {
    index: usize,
    slot: CapabilitySlot,
    badge: &'static [LiveId],
    local: &'static [LiveId],
    external: &'static [LiveId],
    provider: &'static [LiveId],
    model: &'static [LiveId],
    use_first: &'static [LiveId],
}

fn slot_rows() -> [SlotRowIds; 4] {
    [
        SlotRowIds {
            index: 0,
            slot: CapabilitySlot::PromptEnhancement,
            badge: ids!(slot_enhance_badge),
            local: ids!(slot_enhance_local),
            external: ids!(slot_enhance_external),
            provider: ids!(slot_enhance_provider),
            model: ids!(slot_enhance_model),
            use_first: ids!(slot_enhance_use_first),
        },
        SlotRowIds {
            index: 1,
            slot: CapabilitySlot::Asr,
            badge: ids!(slot_asr_badge),
            local: ids!(slot_asr_local),
            external: ids!(slot_asr_external),
            provider: ids!(slot_asr_provider),
            model: ids!(slot_asr_model),
            use_first: ids!(slot_asr_use_first),
        },
        SlotRowIds {
            index: 2,
            slot: CapabilitySlot::Tts,
            badge: ids!(slot_tts_badge),
            local: ids!(slot_tts_local),
            external: ids!(slot_tts_external),
            provider: ids!(slot_tts_provider),
            model: ids!(slot_tts_model),
            use_first: ids!(slot_tts_use_first),
        },
        SlotRowIds {
            index: 3,
            slot: CapabilitySlot::Translation,
            badge: ids!(slot_translation_badge),
            local: ids!(slot_translation_local),
            external: ids!(slot_translation_external),
            provider: ids!(slot_translation_provider),
            model: ids!(slot_translation_model),
            use_first: ids!(slot_translation_use_first),
        },
    ]
}

fn slot_model_input_ids(slot: CapabilitySlot) -> &'static [LiveId] {
    match slot {
        CapabilitySlot::PromptEnhancement => ids!(slot_enhance_model),
        CapabilitySlot::Asr => ids!(slot_asr_model),
        CapabilitySlot::Tts => ids!(slot_tts_model),
        CapabilitySlot::Translation => ids!(slot_translation_model),
    }
}

struct RowIds {
    id: CheckpointId,
    status: &'static [LiveId],
    progress: &'static [LiveId],
    progress_fill: &'static [LiveId],
    hint: &'static [LiveId],
    action: &'static [LiveId],
    pause: &'static [LiveId],
    cancel: &'static [LiveId],
    choose: &'static [LiveId],
}

fn checkpoint_rows() -> [RowIds; 9] {
    [
        RowIds {
            id: CheckpointId::Confucius4R2t2,
            status: ids!(ckpt_asr_status),
            progress: ids!(ckpt_asr_progress),
            progress_fill: ids!(ckpt_asr_progress_fill),
            hint: ids!(ckpt_asr_hint),
            action: ids!(ckpt_asr_action),
            pause: ids!(ckpt_asr_pause),
            cancel: ids!(ckpt_asr_cancel),
            choose: ids!(ckpt_asr_choose),
        },
        RowIds {
            id: CheckpointId::BreezeTts2,
            status: ids!(ckpt_tts_status),
            progress: ids!(ckpt_tts_progress),
            progress_fill: ids!(ckpt_tts_progress_fill),
            hint: ids!(ckpt_tts_hint),
            action: ids!(ckpt_tts_action),
            pause: ids!(ckpt_tts_pause),
            cancel: ids!(ckpt_tts_cancel),
            choose: ids!(ckpt_tts_choose),
        },
        RowIds {
            id: CheckpointId::HyMt2_7b,
            status: ids!(ckpt_hymt_status),
            progress: ids!(ckpt_hymt_progress),
            progress_fill: ids!(ckpt_hymt_progress_fill),
            hint: ids!(ckpt_hymt_hint),
            action: ids!(ckpt_hymt_action),
            pause: ids!(ckpt_hymt_pause),
            cancel: ids!(ckpt_hymt_cancel),
            choose: ids!(ckpt_hymt_choose),
        },
        RowIds {
            id: CheckpointId::QwenImage21Turbo,
            status: ids!(ckpt_image_status),
            progress: ids!(ckpt_image_progress),
            progress_fill: ids!(ckpt_image_progress_fill),
            hint: ids!(ckpt_image_hint),
            action: ids!(ckpt_image_action),
            pause: ids!(ckpt_image_pause),
            cancel: ids!(ckpt_image_cancel),
            choose: ids!(ckpt_image_choose),
        },
        RowIds {
            id: CheckpointId::MertV2FullSong,
            status: ids!(ckpt_mert_status),
            progress: ids!(ckpt_mert_progress),
            progress_fill: ids!(ckpt_mert_progress_fill),
            hint: ids!(ckpt_mert_hint),
            action: ids!(ckpt_mert_action),
            pause: ids!(ckpt_mert_pause),
            cancel: ids!(ckpt_mert_cancel),
            choose: ids!(ckpt_mert_choose),
        },
        RowIds {
            id: CheckpointId::SheetSage2,
            status: ids!(ckpt_sheetsage_status),
            progress: ids!(ckpt_sheetsage_progress),
            progress_fill: ids!(ckpt_sheetsage_progress_fill),
            hint: ids!(ckpt_sheetsage_hint),
            action: ids!(ckpt_sheetsage_action),
            pause: ids!(ckpt_sheetsage_pause),
            cancel: ids!(ckpt_sheetsage_cancel),
            choose: ids!(ckpt_sheetsage_choose),
        },
        RowIds {
            id: CheckpointId::Yue2_3b,
            status: ids!(ckpt_yue3b_status),
            progress: ids!(ckpt_yue3b_progress),
            progress_fill: ids!(ckpt_yue3b_progress_fill),
            hint: ids!(ckpt_yue3b_hint),
            action: ids!(ckpt_yue3b_action),
            pause: ids!(ckpt_yue3b_pause),
            cancel: ids!(ckpt_yue3b_cancel),
            choose: ids!(ckpt_yue3b_choose),
        },
        RowIds {
            id: CheckpointId::Yue2Vae,
            status: ids!(ckpt_yuevae_status),
            progress: ids!(ckpt_yuevae_progress),
            progress_fill: ids!(ckpt_yuevae_progress_fill),
            hint: ids!(ckpt_yuevae_hint),
            action: ids!(ckpt_yuevae_action),
            pause: ids!(ckpt_yuevae_pause),
            cancel: ids!(ckpt_yuevae_cancel),
            choose: ids!(ckpt_yuevae_choose),
        },
        RowIds {
            id: CheckpointId::Lfm3Omni2b,
            status: ids!(ckpt_omni_status),
            progress: ids!(ckpt_omni_progress),
            progress_fill: ids!(ckpt_omni_progress_fill),
            hint: ids!(ckpt_omni_hint),
            action: ids!(ckpt_omni_action),
            pause: ids!(ckpt_omni_pause),
            cancel: ids!(ckpt_omni_cancel),
            choose: ids!(ckpt_omni_choose),
        },
    ]
}

pub struct UiState {
    ctrl: ModelsController,
    settings_open: bool,
    settings_tab: SettingsTab,
    picking: Option<CheckpointId>,
    dialog: Option<crate::desktop_runtime::Dialog>,
    asr_missing_shown: bool,
    asr_load_error: Option<String>,
    tts_missing_shown: bool,
    tts_load_error: Option<String>,
    translation_missing_shown: bool,
    image_missing_shown: bool,
    image_load_error: Option<String>,
    music_missing_checkpoint: Option<CheckpointId>,
    omni_missing_shown: bool,
}

impl UiState {
    pub fn new(root: &Path) -> Self {
        let ctrl = ModelsController::new(root.to_path_buf(), SignalToUI::set_ui_signal);
        Self {
            ctrl,
            settings_open: false,
            settings_tab: SettingsTab::ModelsAndDownload,
            picking: None,
            dialog: None,
            asr_missing_shown: false,
            asr_load_error: None,
            tts_missing_shown: false,
            tts_load_error: None,
            translation_missing_shown: false,
            image_missing_shown: false,
            image_load_error: None,
            music_missing_checkpoint: None,
            omni_missing_shown: false,
        }
    }
}

impl App {
    pub fn initialize_downloads(&mut self, cx: &mut Cx, root: &Path) {
        let state = UiState::new(root);

        // Seed route, token, and provider inputs once without clobbering later unsaved edits.
        let view = state.ctrl.downloads_view();
        self.ui
            .text_input(cx, ids!(mirror_url_input))
            .set_text(cx, &view.mirror_url);
        self.ui
            .text_input(cx, ids!(proxy_url_input))
            .set_text(cx, &view.proxy_url);
        self.apply_token_view(cx, ids!(hf_token_input), &view.hf_token);
        self.apply_token_view(cx, ids!(ms_token_input), &view.ms_token);
        self.seed_provider_inputs(cx, &state);

        self.downloads = Some(state);
    }

    pub fn checkpoint_directory(&self, id: CheckpointId) -> PathBuf {
        self.downloads
            .as_ref()
            .expect("downloads initialized before panels")
            .ctrl
            .directory(id)
    }

    pub fn music_models_root(&self) -> PathBuf {
        self.downloads
            .as_ref()
            .expect("downloads initialized before panels")
            .ctrl
            .music_models_root()
    }

    pub fn remember_checkpoint_directory(
        &mut self,
        id: CheckpointId,
        dir: &Path,
    ) -> Result<(), String> {
        let Some(d) = self.downloads.as_mut() else {
            return Err("找不到用户设置状态".to_owned());
        };
        d.ctrl.remember_directory(id, dir)
    }

    pub fn remember_music_models_root(&mut self, root: &Path) -> Result<(), String> {
        let Some(d) = self.downloads.as_mut() else {
            return Err("找不到用户设置状态".to_owned());
        };
        d.ctrl.remember_music_root(root)
    }

    fn apply_token_view(&self, cx: &mut Cx, input_id: &[LiveId], view: &TokenView) {
        let input = self.ui.text_input(cx, input_id);
        input.set_is_password(cx, view.is_masked);
        input.set_text(cx, &view.input_text);
        input.set_is_read_only(cx, view.is_read_only);
    }

    fn seed_provider_inputs(&self, cx: &mut Cx, state: &UiState) {
        let form = state.ctrl.provider_form_view();
        self.ui
            .text_input(cx, ids!(provider_id_input))
            .set_text(cx, &form.id);
        self.ui
            .text_input(cx, ids!(provider_name_input))
            .set_text(cx, &form.name);
        self.ui
            .text_input(cx, ids!(provider_base_url_input))
            .set_text(cx, &form.base_url);
        self.ui
            .text_input(cx, ids!(provider_timeout_input))
            .set_text(cx, &form.timeout_secs);
        self.ui
            .text_input(cx, ids!(provider_api_key_env_input))
            .set_text(cx, &form.api_key_env);
        self.ui
            .text_input(cx, ids!(provider_custom_headers_input))
            .set_text(cx, &form.custom_headers);
        self.apply_token_view(cx, ids!(provider_api_key_input), &form.api_key);

        for row in slot_rows() {
            self.ui
                .text_input(cx, row.model)
                .set_text(cx, &form.slot_models[row.index]);
        }
        self.ui
            .text_input(cx, ids!(slot_tts_voice))
            .set_text(cx, &form.tts_voice);
    }

    fn apply_provider_outcome(&mut self, cx: &mut Cx, outcome: ProviderOutcome) {
        if outcome.reseed_inputs
            && let Some(state) = self.downloads.take()
        {
            self.seed_provider_inputs(cx, &state);
            self.downloads = Some(state);
        } else if outcome.refresh_api_key_input
            && let Some(state) = self.downloads.take()
        {
            let form = state.ctrl.provider_form_view();
            self.apply_token_view(cx, ids!(provider_api_key_input), &form.api_key);
            self.downloads = Some(state);
        }
        if let Some((slot, model)) = outcome.filled_slot_model {
            self.ui
                .text_input(cx, slot_model_input_ids(slot))
                .set_text(cx, &model);
        }
        for slot in outcome.changed_slots {
            self.on_slot_routing_changed(cx, slot);
        }
    }

    fn dispatch_provider(&mut self, cx: &mut Cx, cmd: ProviderCommand) {
        let Some(outcome) = self.downloads.as_mut().map(|d| d.ctrl.handle_provider(cmd)) else {
            return;
        };
        self.apply_provider_outcome(cx, outcome);
    }

    pub fn slot_is_external(&self, slot: CapabilitySlot) -> bool {
        self.downloads
            .as_ref()
            .is_some_and(|d| d.ctrl.is_slot_external(slot))
    }

    pub fn slot_badge(&self, slot: CapabilitySlot) -> String {
        self.downloads
            .as_ref()
            .map(|d| d.ctrl.slot_badge(slot))
            .unwrap_or_else(|| "本地模型".to_owned())
    }

    pub fn resolve_slot_external(
        &self,
        slot: CapabilitySlot,
    ) -> Result<Option<ExternalProviderTarget>, String> {
        let Some(d) = self.downloads.as_ref() else {
            return Ok(None);
        };
        d.ctrl
            .resolve_slot_external(slot)
            .map_err(|e| e.to_string())
    }

    pub fn switch_slot_to_local(&mut self, cx: &mut Cx, slot: CapabilitySlot) {
        self.dispatch_provider(cx, ProviderCommand::SwitchSlotToLocal(slot));
        self.refresh_download_controls(cx);
    }

    pub fn open_providers_settings(&mut self, cx: &mut Cx) {
        if let Some(d) = self.downloads.as_mut() {
            d.settings_tab = SettingsTab::ExternalProviders;
        }
        self.open_settings_panel(cx);
    }

    fn on_slot_routing_changed(&mut self, cx: &mut Cx, slot: CapabilitySlot) {
        match slot {
            CapabilitySlot::Asr => self.on_asr_provider_changed(cx),
            CapabilitySlot::Tts => self.on_tts_provider_changed(cx),
            CapabilitySlot::Translation => self.on_translation_provider_changed(cx),
            CapabilitySlot::PromptEnhancement => {
                self.on_tts_provider_changed(cx);
                self.on_image_provider_changed(cx);
            }
        }
    }

    pub fn settings_panel_open(&self) -> bool {
        self.downloads.as_ref().is_some_and(|d| d.settings_open)
    }

    pub fn open_settings_panel(&mut self, cx: &mut Cx) {
        if let Some(d) = self.downloads.as_mut() {
            d.settings_open = true;
            d.ctrl.handle_download(DownloadCommand::RefreshAllReadiness);
        }
        self.ui.view(cx, ids!(settings_panel)).set_visible(cx, true);
        self.ui.view(cx, ids!(page_stage)).set_visible(cx, false);
        self.ui
            .view(cx, ids!(pages))
            .set_scroll_pos(cx, Vec2d::default());
        self.refresh_download_controls(cx);
    }

    pub fn close_settings_panel(&mut self, cx: &mut Cx) {
        if let Some(d) = self.downloads.as_mut() {
            if !d.settings_open {
                return;
            }
            d.settings_open = false;
        }
        self.ui
            .view(cx, ids!(settings_panel))
            .set_visible(cx, false);
        self.ui.view(cx, ids!(page_stage)).set_visible(cx, true);
        self.ui
            .view(cx, ids!(pages))
            .set_scroll_pos(cx, Vec2d::default());
        self.refresh_download_controls(cx);
    }

    pub fn notify_panel_load_error(&mut self, cx: &mut Cx, id: CheckpointId, error: &str) {
        if let Some(d) = self.downloads.as_mut() {
            match id {
                CheckpointId::Confucius4R2t2 => d.asr_load_error = Some(error.to_owned()),
                CheckpointId::BreezeTts2 => d.tts_load_error = Some(error.to_owned()),
                CheckpointId::QwenImage21Turbo => d.image_load_error = Some(error.to_owned()),
                _ => {}
            }
        }
        self.refresh_download_controls(cx);
    }

    pub fn clear_panel_load_error(&mut self, cx: &mut Cx, id: CheckpointId) {
        if let Some(d) = self.downloads.as_mut() {
            match id {
                CheckpointId::Confucius4R2t2 => d.asr_load_error = None,
                CheckpointId::BreezeTts2 => d.tts_load_error = None,
                CheckpointId::QwenImage21Turbo => d.image_load_error = None,
                _ => {}
            }
        }
        self.refresh_download_controls(cx);
    }

    pub fn notify_panel_missing(&mut self, cx: &mut Cx, id: CheckpointId) {
        if let Some(d) = self.downloads.as_mut() {
            d.ctrl
                .handle_download(DownloadCommand::RefreshReadiness(id));
            match id {
                CheckpointId::Confucius4R2t2 => d.asr_missing_shown = true,
                CheckpointId::BreezeTts2 => d.tts_missing_shown = true,
                CheckpointId::HyMt2_7b => d.translation_missing_shown = true,
                CheckpointId::QwenImage21Turbo => d.image_missing_shown = true,
                CheckpointId::MertV2FullSong
                | CheckpointId::SheetSage2
                | CheckpointId::Yue2_3b
                | CheckpointId::Yue2Vae => d.music_missing_checkpoint = Some(id),
                CheckpointId::Lfm3Omni2b => d.omni_missing_shown = true,
            }
        }
        self.refresh_download_controls(cx);
    }

    pub fn sync_checkpoint_directory(&mut self, cx: &mut Cx, id: CheckpointId, dir: PathBuf) {
        if let Some(d) = self.downloads.as_mut() {
            d.ctrl.set_directory(id, dir);
            if d.ctrl.is_ready(id) {
                match id {
                    CheckpointId::Confucius4R2t2 => d.asr_missing_shown = false,
                    CheckpointId::BreezeTts2 => d.tts_missing_shown = false,
                    CheckpointId::HyMt2_7b => d.translation_missing_shown = false,
                    CheckpointId::QwenImage21Turbo => d.image_missing_shown = false,
                    CheckpointId::MertV2FullSong
                    | CheckpointId::SheetSage2
                    | CheckpointId::Yue2_3b
                    | CheckpointId::Yue2Vae => {
                        if d.music_missing_checkpoint == Some(id) {
                            d.music_missing_checkpoint = None;
                        }
                    }
                    CheckpointId::Lfm3Omni2b => d.omni_missing_shown = false,
                }
            }
        }
        self.refresh_download_controls(cx);
    }

    fn trigger_checkpoint_primary_action(&mut self, cx: &mut Cx, id: CheckpointId) {
        if let Some(d) = self.downloads.as_mut() {
            d.ctrl.handle_download(DownloadCommand::TriggerPrimary(id));
        }
        self.refresh_download_controls(cx);
    }

    fn choose_checkpoint_directory(&mut self, cx: &mut Cx, id: CheckpointId) {
        let Some(dialog) = self.runtime.dialog("models-settings") else {
            return;
        };
        let Some(d) = self.downloads.as_mut() else {
            return;
        };
        d.dialog = Some(dialog);
        d.picking = Some(id);
        let current = d.ctrl.directory(id);
        let title = format!("选择 {} 模型目录", id.descriptor().display_name);
        crate::workspace_ui::choose_directory(cx, &current, &title);
    }

    fn apply_ready_checkpoint_to_panels(&mut self, cx: &mut Cx, id: CheckpointId, dir: &Path) {
        match id {
            CheckpointId::Confucius4R2t2 => {
                self.apply_downloaded_asr_directory(cx, dir);
            }
            CheckpointId::BreezeTts2 => {
                if let Some(t) = self.tts.as_mut() {
                    t.set_directory_ready_for_load(dir.to_path_buf());
                }
                self.ui.view(cx, ids!(tts_recovery)).set_visible(cx, false);
                self.ui.label(cx, ids!(tts_status)).set_text(
                    cx,
                    "Breeze-TTS-2 下载并校验完成 · 点击「载入语音模型」即可使用",
                );
            }
            CheckpointId::HyMt2_7b => {
                if let Some(tr) = self.translation.as_mut() {
                    tr.set_directory(dir.to_path_buf());
                }
                self.ui
                    .view(cx, ids!(translation_recovery))
                    .set_visible(cx, false);
                self.ui
                    .view(cx, ids!(asr_translation_note))
                    .set_visible(cx, true);
                for label in [ids!(asr_translation_status), ids!(tts_translation_status)] {
                    self.ui
                        .label(cx, label)
                        .set_text(cx, "Hy-MT2-7B 下载并校验完成 · 点击翻译即可自动载入");
                }
            }
            CheckpointId::QwenImage21Turbo => {
                if let Some(img) = self.image.as_mut() {
                    img.set_directory_ready_for_load(dir.to_path_buf());
                }
                self.ui
                    .view(cx, ids!(image_recovery))
                    .set_visible(cx, false);
                self.ui.label(cx, ids!(image_status)).set_text(
                    cx,
                    "Qwen-Image-2.1-Turbo 下载并校验完成 · 点击「载入图像模型」即可使用",
                );
            }
            CheckpointId::MertV2FullSong
            | CheckpointId::SheetSage2
            | CheckpointId::Yue2_3b
            | CheckpointId::Yue2Vae => {
                if let Some(parent) = dir.parent() {
                    self.ui
                        .text_input(cx, ids!(music_models))
                        .set_text(cx, &parent.to_string_lossy());
                }
                self.ui
                    .view(cx, ids!(music_recovery))
                    .set_visible(cx, false);
                self.ui.label(cx, ids!(music_status)).set_text(
                    cx,
                    &format!(
                        "{} 下载并校验完成 · 可继续创作或转谱",
                        id.descriptor().display_name
                    ),
                );
            }
            CheckpointId::Lfm3Omni2b => {
                self.ui
                    .text_input(cx, ids!(omni_model))
                    .set_text(cx, &dir.to_string_lossy());
                self.ui.view(cx, ids!(omni_recovery)).set_visible(cx, false);
                self.ui
                    .label(cx, ids!(omni_status))
                    .set_text(cx, "LFM3-Omni-2B 目录已就绪 · 点击「载入」即可使用");
            }
        }
    }

    pub fn poll_downloads(&mut self, cx: &mut Cx) {
        let ready_items: Vec<(CheckpointId, PathBuf)> = {
            let Some(d) = self.downloads.as_mut() else {
                return;
            };
            let newly_ready = d.ctrl.poll();
            newly_ready
                .into_iter()
                .map(|id| {
                    match id {
                        CheckpointId::Confucius4R2t2 => d.asr_missing_shown = false,
                        CheckpointId::BreezeTts2 => d.tts_missing_shown = false,
                        CheckpointId::HyMt2_7b => d.translation_missing_shown = false,
                        CheckpointId::QwenImage21Turbo => d.image_missing_shown = false,
                        CheckpointId::MertV2FullSong
                        | CheckpointId::SheetSage2
                        | CheckpointId::Yue2_3b
                        | CheckpointId::Yue2Vae => {
                            if d.music_missing_checkpoint == Some(id) {
                                d.music_missing_checkpoint = None;
                            }
                        }
                        CheckpointId::Lfm3Omni2b => d.omni_missing_shown = false,
                    }
                    (id, d.ctrl.directory(id))
                })
                .collect()
        };

        for (id, dir) in ready_items {
            self.apply_ready_checkpoint_to_panels(cx, id, &dir);
        }
    }

    pub fn handle_download_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        if self.downloads.is_none() {
            return;
        }

        // Handle directory picker completion from Settings rows.
        let mut chosen_from_settings: Option<(CheckpointId, PathBuf)> = None;
        for action in actions {
            let d = self.downloads.as_mut().unwrap();
            let Some(id) = d.picking else {
                break;
            };
            match action.downcast_ref::<FileDialogAction>() {
                Some(FileDialogAction::FolderSelected(path)) => {
                    let selected = crate::model_location::selected_directory(path);
                    d.picking = None;
                    d.dialog = None;
                    chosen_from_settings = Some((id, selected));
                }
                Some(FileDialogAction::FolderCancelled) => {
                    d.picking = None;
                    d.dialog = None;
                }
                _ => {}
            }
        }
        if let Some((id, dir)) = chosen_from_settings {
            if let Some(d) = self.downloads.as_mut() {
                d.ctrl
                    .handle_download(DownloadCommand::SaveChosenDirectory {
                        id,
                        directory: dir.clone(),
                    });
            }
            if self.downloads.as_ref().is_some_and(|d| d.ctrl.is_ready(id)) {
                self.apply_ready_checkpoint_to_panels(cx, id, &dir);
            }
        }

        // Top-bar settings toggle & background download banner button.
        if self.ui.button(cx, ids!(settings_toggle)).clicked(actions) {
            if self.settings_panel_open() {
                self.close_settings_panel(cx);
            } else {
                self.open_settings_panel(cx);
            }
            return;
        }
        if self
            .ui
            .button(cx, ids!(download_banner_open))
            .clicked(actions)
        {
            self.open_settings_panel(cx);
            return;
        }
        if self.ui.button(cx, ids!(settings_close)).clicked(actions) {
            self.close_settings_panel(cx);
            return;
        }

        // Inline workbench recovery card actions (all 6 panels).
        if self.ui.button(cx, ids!(asr_open_settings)).clicked(actions)
            || self.ui.button(cx, ids!(tts_open_settings)).clicked(actions)
            || self
                .ui
                .button(cx, ids!(translation_open_settings))
                .clicked(actions)
            || self
                .ui
                .button(cx, ids!(image_open_settings))
                .clicked(actions)
            || self
                .ui
                .button(cx, ids!(music_open_settings))
                .clicked(actions)
            || self
                .ui
                .button(cx, ids!(omni_open_settings))
                .clicked(actions)
        {
            self.open_settings_panel(cx);
            return;
        }

        for (id, download_btn, pause_btn, cancel_btn) in [
            (
                CheckpointId::Confucius4R2t2,
                ids!(asr_download_model),
                ids!(asr_download_pause),
                ids!(asr_download_cancel),
            ),
            (
                CheckpointId::BreezeTts2,
                ids!(tts_download_model),
                ids!(tts_download_pause),
                ids!(tts_download_cancel),
            ),
            (
                CheckpointId::HyMt2_7b,
                ids!(translation_download_model),
                ids!(translation_download_pause),
                ids!(translation_download_cancel),
            ),
            (
                CheckpointId::QwenImage21Turbo,
                ids!(image_download_model),
                ids!(image_download_pause),
                ids!(image_download_cancel),
            ),
        ] {
            if self.ui.button(cx, download_btn).clicked(actions) {
                self.trigger_checkpoint_primary_action(cx, id);
            }
            if self.ui.button(cx, pause_btn).clicked(actions)
                && let Some(d) = self.downloads.as_mut()
            {
                d.ctrl.handle_download(DownloadCommand::Pause(id));
            }
            if self.ui.button(cx, cancel_btn).clicked(actions)
                && let Some(d) = self.downloads.as_mut()
            {
                d.ctrl.handle_download(DownloadCommand::Cancel(id));
            }
        }
        if self
            .ui
            .button(cx, ids!(translation_choose_model))
            .clicked(actions)
        {
            self.open_translation_folder_picker(cx);
        }

        let music_target = self
            .downloads
            .as_ref()
            .and_then(|d| d.music_missing_checkpoint)
            .unwrap_or(CheckpointId::Yue2_3b);
        if self
            .ui
            .button(cx, ids!(music_download_model))
            .clicked(actions)
        {
            self.trigger_checkpoint_primary_action(cx, music_target);
        }
        if self
            .ui
            .button(cx, ids!(music_download_pause))
            .clicked(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            d.ctrl.handle_download(DownloadCommand::Pause(music_target));
        }
        if self
            .ui
            .button(cx, ids!(music_download_cancel))
            .clicked(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            d.ctrl
                .handle_download(DownloadCommand::Cancel(music_target));
        }
        if self
            .ui
            .button(cx, ids!(music_choose_recovery))
            .clicked(actions)
        {
            self.open_music_models_picker(cx);
        }
        if self
            .ui
            .button(cx, ids!(omni_choose_recovery))
            .clicked(actions)
        {
            self.open_omni_model_picker(cx);
        }

        if !self.settings_panel_open() {
            return;
        }

        // Settings sub-tab switch (Models & Download vs External Providers & Slots).
        if self
            .ui
            .button(cx, ids!(settings_tab_models))
            .clicked(actions)
        {
            if let Some(d) = self.downloads.as_mut() {
                d.settings_tab = SettingsTab::ModelsAndDownload;
            }
            self.ui
                .view(cx, ids!(pages))
                .set_scroll_pos(cx, Vec2d::default());
            return;
        }
        if self
            .ui
            .button(cx, ids!(settings_tab_providers))
            .clicked(actions)
        {
            if let Some(d) = self.downloads.as_mut() {
                d.settings_tab = SettingsTab::ExternalProviders;
            }
            self.ui
                .view(cx, ids!(pages))
                .set_scroll_pos(cx, Vec2d::default());
            return;
        }

        let active_tab = self
            .downloads
            .as_ref()
            .map(|d| d.settings_tab)
            .unwrap_or(SettingsTab::ModelsAndDownload);
        if active_tab == SettingsTab::ExternalProviders {
            self.handle_provider_settings_actions(cx, actions);
            return;
        }

        // Track unsaved edits in mirror / proxy / token inputs.
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(mirror_url_input))
            .changed(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            d.ctrl.handle_download(DownloadCommand::EditMirrorUrl(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(proxy_url_input))
            .changed(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            d.ctrl.handle_download(DownloadCommand::EditProxyUrl(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(hf_token_input))
            .changed(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            let _ = d
                .ctrl
                .handle_token(TokenTarget::Hf, TokenCommand::SetDraft(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(ms_token_input))
            .changed(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            let _ = d
                .ctrl
                .handle_token(TokenTarget::ModelScope, TokenCommand::SetDraft(text));
        }

        // Route & fallback presets.
        for (btn, preset) in [
            (ids!(route_modelscope), RoutePreset::ModelScope),
            (ids!(route_huggingface), RoutePreset::HuggingFace),
            (ids!(route_custom_mirror), RoutePreset::CustomMirror),
        ] {
            if self.ui.button(cx, btn).clicked(actions)
                && let Some(d) = self.downloads.as_mut()
            {
                d.ctrl.handle_download(DownloadCommand::SelectRoute(preset));
            }
        }
        for (btn, preset) in [
            (ids!(fallback_prompt), FallbackPreset::Prompt),
            (ids!(fallback_hf), FallbackPreset::UseHuggingFace),
            (ids!(fallback_mirror), FallbackPreset::UseCustomMirror),
        ] {
            if self.ui.button(cx, btn).clicked(actions)
                && let Some(d) = self.downloads.as_mut()
            {
                d.ctrl
                    .handle_download(DownloadCommand::SelectFallback(preset));
            }
        }

        // Save route / Test connection.
        if self
            .ui
            .button(cx, ids!(settings_save_route))
            .clicked(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            d.ctrl.handle_download(DownloadCommand::SaveRoute);
        }
        if self
            .ui
            .button(cx, ids!(settings_test_connection))
            .clicked(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            d.ctrl.handle_download(DownloadCommand::TestConnectivity);
        }

        // Token toggle / save / clear (HF & ModelScope).
        self.handle_token_buttons(
            cx,
            actions,
            &TokenFieldIds {
                target: TokenTarget::Hf,
                input: ids!(hf_token_input),
                toggle: ids!(hf_token_toggle),
                save: ids!(hf_token_save),
                clear: ids!(hf_token_clear),
            },
        );
        self.handle_token_buttons(
            cx,
            actions,
            &TokenFieldIds {
                target: TokenTarget::ModelScope,
                input: ids!(ms_token_input),
                toggle: ids!(ms_token_toggle),
                save: ids!(ms_token_save),
                clear: ids!(ms_token_clear),
            },
        );

        // Per-checkpoint download/pause/cancel/choose actions in Settings list.
        for row in checkpoint_rows() {
            if self.ui.button(cx, row.action).clicked(actions) {
                self.trigger_checkpoint_primary_action(cx, row.id);
            } else if self.ui.button(cx, row.pause).clicked(actions) {
                if let Some(d) = self.downloads.as_mut() {
                    d.ctrl.handle_download(DownloadCommand::Pause(row.id));
                }
            } else if self.ui.button(cx, row.cancel).clicked(actions) {
                if let Some(d) = self.downloads.as_mut() {
                    d.ctrl.handle_download(DownloadCommand::Cancel(row.id));
                }
            } else if self.ui.button(cx, row.choose).clicked(actions) {
                self.choose_checkpoint_directory(cx, row.id);
            }
        }
    }

    fn handle_provider_settings_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        // Saved profile switcher, deletion, and presets.
        if self
            .ui
            .button(cx, ids!(provider_profile_prev))
            .clicked(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::StepProfile(-1));
            return;
        }
        if self
            .ui
            .button(cx, ids!(provider_profile_next))
            .clicked(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::StepProfile(1));
            return;
        }
        if self.ui.button(cx, ids!(provider_delete)).clicked(actions) {
            self.dispatch_provider(cx, ProviderCommand::DeleteCurrentProfile);
            return;
        }
        if self
            .ui
            .button(cx, ids!(provider_preset_magpie))
            .clicked(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::ApplyMagpiePreset);
            return;
        }
        if self
            .ui
            .button(cx, ids!(provider_preset_custom))
            .clicked(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::ApplyCustomPreset);
            return;
        }

        // Provider text inputs.
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(provider_id_input))
            .changed(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::EditId(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(provider_name_input))
            .changed(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::EditName(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(provider_base_url_input))
            .changed(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::EditBaseUrl(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(provider_timeout_input))
            .changed(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::EditTimeoutSecs(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(provider_api_key_env_input))
            .changed(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::EditApiKeyEnv(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(provider_custom_headers_input))
            .changed(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::EditCustomHeaders(text));
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(provider_api_key_input))
            .changed(actions)
            && let Some(d) = self.downloads.as_mut()
        {
            let _ = d
                .ctrl
                .handle_token(TokenTarget::ProviderApiKey, TokenCommand::SetDraft(text));
        }

        // Provider API key reveal / save / clear.
        self.handle_token_buttons(
            cx,
            actions,
            &TokenFieldIds {
                target: TokenTarget::ProviderApiKey,
                input: ids!(provider_api_key_input),
                toggle: ids!(provider_api_key_toggle),
                save: ids!(provider_api_key_save),
                clear: ids!(provider_api_key_clear),
            },
        );

        // Save provider profile / fetch /v1/models.
        if self.ui.button(cx, ids!(provider_save)).clicked(actions) {
            self.dispatch_provider(cx, ProviderCommand::SaveProfile);
        }
        if self
            .ui
            .button(cx, ids!(provider_fetch_models))
            .clicked(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::ProbeModels);
        }

        // Per-slot model & voice text inputs.
        for row in slot_rows() {
            if let Some(text) = self.ui.text_input(cx, row.model).changed(actions) {
                self.dispatch_provider(
                    cx,
                    ProviderCommand::SetSlotModel {
                        slot: row.slot,
                        model: text,
                    },
                );
            }
        }
        if let Some(text) = self
            .ui
            .text_input(cx, ids!(slot_tts_voice))
            .changed(actions)
        {
            self.dispatch_provider(cx, ProviderCommand::SetTtsVoice(text));
        }

        // Per-slot Local / External toggles, provider profile selector, and quick-fill buttons.
        for row in slot_rows() {
            if self.ui.button(cx, row.local).clicked(actions) {
                self.dispatch_provider(
                    cx,
                    ProviderCommand::SetSlotMode {
                        slot: row.slot,
                        external: false,
                    },
                );
            } else if self.ui.button(cx, row.external).clicked(actions) {
                self.dispatch_provider(
                    cx,
                    ProviderCommand::SetSlotMode {
                        slot: row.slot,
                        external: true,
                    },
                );
            } else if self.ui.button(cx, row.provider).clicked(actions) {
                self.dispatch_provider(cx, ProviderCommand::CycleSlotProvider(row.slot));
            } else if self.ui.button(cx, row.use_first).clicked(actions) {
                self.dispatch_provider(cx, ProviderCommand::UseFirstDiscoveredModel(row.slot));
            }
        }

        if self.ui.button(cx, ids!(slot_save_all)).clicked(actions) {
            self.dispatch_provider(cx, ProviderCommand::SaveAllSlots);
        }
    }

    fn handle_token_buttons(&mut self, cx: &mut Cx, actions: &Actions, ids: &TokenFieldIds) {
        let cmd = if self.ui.button(cx, ids.toggle).clicked(actions) {
            TokenCommand::ToggleReveal
        } else if self.ui.button(cx, ids.save).clicked(actions) {
            TokenCommand::Save
        } else if self.ui.button(cx, ids.clear).clicked(actions) {
            TokenCommand::Clear
        } else {
            return;
        };
        let Some(view) = self
            .downloads
            .as_mut()
            .map(|d| d.ctrl.handle_token(ids.target, cmd))
        else {
            return;
        };
        self.apply_token_view(cx, ids.input, &view);
    }

    pub fn refresh_download_controls(&mut self, cx: &mut Cx) {
        let Some(d) = self.downloads.as_ref() else {
            return;
        };
        let dl_view = d.ctrl.downloads_view();

        // Top-bar settings button label + non-blocking background download banner.
        self.ui.button(cx, ids!(settings_toggle)).set_text(
            cx,
            if d.settings_open {
                "● 模型与设置"
            } else {
                "模型与设置"
            },
        );
        let show_banner = dl_view.active_summary.is_some() && !d.settings_open;
        self.ui
            .view(cx, ids!(download_banner))
            .set_visible(cx, show_banner);
        if let Some(summary) = &dl_view.active_summary {
            self.ui
                .label(cx, ids!(download_banner_status))
                .set_text(cx, summary);
        }

        // Paint active-provider badges on every workbench header.
        let asr_badge = format!("当前提供方：{}", d.ctrl.slot_badge(CapabilitySlot::Asr));
        self.ui
            .label(cx, ids!(asr_provider_badge))
            .set_text(cx, &asr_badge);
        let tts_badge = format!("当前提供方：{}", d.ctrl.slot_badge(CapabilitySlot::Tts));
        self.ui
            .label(cx, ids!(tts_provider_badge))
            .set_text(cx, &tts_badge);
        let enhance_badge = format!(
            "提示词增强提供方：{}",
            d.ctrl.slot_badge(CapabilitySlot::PromptEnhancement)
        );
        self.ui
            .label(cx, ids!(tts_enhance_provider_badge))
            .set_text(cx, &enhance_badge);
        let image_enhance_badge = format!(
            "提示词改写：{}",
            d.ctrl.slot_badge(CapabilitySlot::PromptEnhancement)
        );
        self.ui
            .label(cx, ids!(image_rewrite_badge))
            .set_text(cx, &image_enhance_badge);
        let tr_badge = format!(
            "翻译提供方：{}",
            d.ctrl.slot_badge(CapabilitySlot::Translation)
        );
        self.ui
            .label(cx, ids!(translation_provider_badge))
            .set_text(cx, &tr_badge);
        self.ui
            .label(cx, ids!(tts_translation_provider_badge))
            .set_text(cx, &tr_badge);

        // Refresh all 6 inline workbench recovery cards (suppressed when slot is External).
        let asr_external = d.ctrl.is_slot_external(CapabilitySlot::Asr);
        let mut asr_card = d.ctrl.recovery_card(
            CheckpointId::Confucius4R2t2,
            d.asr_missing_shown && !asr_external,
            (!asr_external)
                .then_some(d.asr_load_error.as_deref())
                .flatten(),
        );
        if asr_external {
            asr_card.visible = false;
        }
        self.paint_inline_recovery(
            cx,
            &asr_card,
            &RecoveryCardIds {
                container: ids!(model_recovery),
                info: ids!(asr_recovery_info),
                hint: ids!(asr_recovery_hint),
                download: ids!(asr_download_model),
                pause: Some(ids!(asr_download_pause)),
                cancel: Some(ids!(asr_download_cancel)),
            },
            !self.transcription.busy(),
        );

        let tts_external = d.ctrl.is_slot_external(CapabilitySlot::Tts);
        let mut tts_card = d.ctrl.recovery_card(
            CheckpointId::BreezeTts2,
            d.tts_missing_shown && !tts_external,
            (!tts_external)
                .then_some(d.tts_load_error.as_deref())
                .flatten(),
        );
        if tts_external {
            tts_card.visible = false;
        }
        self.paint_inline_recovery(
            cx,
            &tts_card,
            &RecoveryCardIds {
                container: ids!(tts_recovery),
                info: ids!(tts_recovery_info),
                hint: ids!(tts_recovery_hint),
                download: ids!(tts_download_model),
                pause: Some(ids!(tts_download_pause)),
                cancel: Some(ids!(tts_download_cancel)),
            },
            true,
        );

        let tr_external = d.ctrl.is_slot_external(CapabilitySlot::Translation);
        let mut tr_card = d.ctrl.recovery_card(
            CheckpointId::HyMt2_7b,
            d.translation_missing_shown && !tr_external,
            None,
        );
        if tr_external {
            tr_card.visible = false;
        }
        self.paint_inline_recovery(
            cx,
            &tr_card,
            &RecoveryCardIds {
                container: ids!(translation_recovery),
                info: ids!(translation_recovery_info),
                hint: ids!(translation_recovery_hint),
                download: ids!(translation_download_model),
                pause: Some(ids!(translation_download_pause)),
                cancel: Some(ids!(translation_download_cancel)),
            },
            true,
        );

        let image_card = d.ctrl.recovery_card(
            CheckpointId::QwenImage21Turbo,
            d.image_missing_shown,
            d.image_load_error.as_deref(),
        );
        self.paint_inline_recovery(
            cx,
            &image_card,
            &RecoveryCardIds {
                container: ids!(image_recovery),
                info: ids!(image_recovery_info),
                hint: ids!(image_recovery_hint),
                download: ids!(image_download_model),
                pause: Some(ids!(image_download_pause)),
                cancel: Some(ids!(image_download_cancel)),
            },
            true,
        );

        let music_id = d.music_missing_checkpoint.unwrap_or(CheckpointId::Yue2_3b);
        let music_card = d
            .ctrl
            .recovery_card(music_id, d.music_missing_checkpoint.is_some(), None);
        self.paint_inline_recovery(
            cx,
            &music_card,
            &RecoveryCardIds {
                container: ids!(music_recovery),
                info: ids!(music_recovery_info),
                hint: ids!(music_recovery_hint),
                download: ids!(music_download_model),
                pause: Some(ids!(music_download_pause)),
                cancel: Some(ids!(music_download_cancel)),
            },
            true,
        );

        let omni_show = d.omni_missing_shown || self.omni.as_ref().is_some_and(|o| o.visible());
        let omni_card = d
            .ctrl
            .recovery_card(CheckpointId::Lfm3Omni2b, omni_show, None);
        self.paint_inline_recovery(
            cx,
            &omni_card,
            &RecoveryCardIds {
                container: ids!(omni_recovery),
                info: ids!(omni_recovery_info),
                hint: ids!(omni_recovery_hint),
                download: ids!(omni_download_model),
                pause: None,
                cancel: None,
            },
            true,
        );

        if !d.settings_open {
            return;
        }

        // Settings sub-tab visibility & labels.
        let on_models = d.settings_tab == SettingsTab::ModelsAndDownload;
        self.ui.button(cx, ids!(settings_tab_models)).set_text(
            cx,
            if on_models {
                "● 模型与下载"
            } else {
                "模型与下载"
            },
        );
        self.ui.button(cx, ids!(settings_tab_providers)).set_text(
            cx,
            if on_models {
                "外部提供方与槽位"
            } else {
                "● 外部提供方与槽位"
            },
        );
        self.ui
            .view(cx, ids!(settings_models_section))
            .set_visible(cx, on_models);
        self.ui
            .view(cx, ids!(settings_providers_section))
            .set_visible(cx, !on_models);

        if !on_models {
            self.paint_provider_settings(cx, d);
            return;
        }

        // Paint Settings panel route & proxy controls.
        self.ui.button(cx, ids!(route_modelscope)).set_text(
            cx,
            if dl_view.route_preset == RoutePreset::ModelScope {
                "● 魔搭 ModelScope（默认）"
            } else {
                "魔搭 ModelScope"
            },
        );
        self.ui.button(cx, ids!(route_huggingface)).set_text(
            cx,
            if dl_view.route_preset == RoutePreset::HuggingFace {
                "● Hugging Face 官方"
            } else {
                "Hugging Face 官方"
            },
        );
        self.ui.button(cx, ids!(route_custom_mirror)).set_text(
            cx,
            if dl_view.route_preset == RoutePreset::CustomMirror {
                "● 自定义 HF 镜像"
            } else {
                "自定义 HF 镜像"
            },
        );

        self.ui.button(cx, ids!(fallback_prompt)).set_text(
            cx,
            if dl_view.fallback_preset == FallbackPreset::Prompt {
                "● 仅 HF 模型时提示切换"
            } else {
                "仅 HF 模型时提示切换"
            },
        );
        self.ui.button(cx, ids!(fallback_hf)).set_text(
            cx,
            if dl_view.fallback_preset == FallbackPreset::UseHuggingFace {
                "● 自动走 HF 官方"
            } else {
                "自动走 HF 官方"
            },
        );
        self.ui.button(cx, ids!(fallback_mirror)).set_text(
            cx,
            if dl_view.fallback_preset == FallbackPreset::UseCustomMirror {
                "● 自动走自定义镜像"
            } else {
                "自动走自定义镜像"
            },
        );

        self.ui
            .label(cx, ids!(mirror_url_hint))
            .set_text(cx, &dl_view.mirror_hint);
        self.ui
            .label(cx, ids!(proxy_url_hint))
            .set_text(cx, &dl_view.proxy_hint);

        self.ui
            .button(cx, ids!(settings_save_route))
            .set_action_enabled(cx, dl_view.can_save);
        self.ui
            .button(cx, ids!(settings_test_connection))
            .set_action_enabled(cx, !dl_view.connectivity_testing && dl_view.can_save);
        self.ui.button(cx, ids!(settings_test_connection)).set_text(
            cx,
            if dl_view.connectivity_testing {
                "测试中…"
            } else {
                "测试连接"
            },
        );

        self.ui
            .label(cx, ids!(settings_save_status))
            .set_text(cx, &dl_view.route_status);
        self.ui
            .label(cx, ids!(connectivity_status))
            .set_text(cx, &dl_view.connectivity_message);

        // Token status & button labels.
        self.ui
            .label(cx, ids!(hf_token_source))
            .set_text(cx, &dl_view.hf_token.source_badge);
        self.ui.button(cx, ids!(hf_token_toggle)).set_text(
            cx,
            if dl_view.hf_token.revealed {
                "隐藏"
            } else {
                "显示"
            },
        );
        self.ui
            .button(cx, ids!(hf_token_clear))
            .set_action_enabled(cx, dl_view.hf_token.can_clear);

        self.ui
            .label(cx, ids!(ms_token_source))
            .set_text(cx, &dl_view.ms_token.source_badge);
        self.ui.button(cx, ids!(ms_token_toggle)).set_text(
            cx,
            if dl_view.ms_token.revealed {
                "隐藏"
            } else {
                "显示"
            },
        );
        self.ui
            .button(cx, ids!(ms_token_clear))
            .set_action_enabled(cx, dl_view.ms_token.can_clear);

        self.ui
            .label(cx, ids!(token_status))
            .set_text(cx, &dl_view.token_note);

        // Paint all 9 managed checkpoint rows in Settings.
        for row in checkpoint_rows() {
            let rv = d.ctrl.checkpoint_row_view(row.id);
            self.ui.label(cx, row.status).set_text(cx, &rv.status_line);
            self.ui
                .view(cx, row.progress)
                .set_visible(cx, rv.show_progress);
            if rv.show_progress {
                crate::workspace_ui::set_progress(
                    &self.ui,
                    cx,
                    row.progress,
                    row.progress_fill,
                    rv.progress,
                );
            }
            self.ui.label(cx, row.hint).set_text(cx, &rv.hint);
            self.ui
                .button(cx, row.action)
                .set_text(cx, &rv.action_label);
            self.ui
                .button(cx, row.action)
                .set_action_enabled(cx, rv.action_enabled);
            self.ui.button(cx, row.pause).set_visible(cx, rv.can_pause);
            self.ui
                .button(cx, row.pause)
                .set_action_enabled(cx, rv.can_pause);
            self.ui
                .button(cx, row.cancel)
                .set_visible(cx, rv.can_cancel);
            self.ui
                .button(cx, row.cancel)
                .set_action_enabled(cx, rv.can_cancel);
            self.ui
                .button(cx, row.choose)
                .set_action_enabled(cx, rv.can_choose && !self.runtime.dialog_busy());
        }
    }

    fn paint_inline_recovery(
        &self,
        cx: &mut Cx,
        card: &RecoveryCardModel,
        ids: &RecoveryCardIds,
        extra_allow_download: bool,
    ) {
        self.ui
            .view(cx, ids.container)
            .set_visible(cx, card.visible);
        if !card.visible {
            return;
        }
        self.ui.label(cx, ids.info).set_text(cx, &card.info_text);
        self.ui.label(cx, ids.hint).set_text(cx, &card.hint_text);
        self.ui
            .button(cx, ids.download)
            .set_text(cx, &card.download_button_text);
        self.ui
            .button(cx, ids.download)
            .set_action_enabled(cx, card.download_enabled && extra_allow_download);
        if let Some(pause) = ids.pause {
            self.ui.button(cx, pause).set_visible(cx, card.can_pause);
            self.ui
                .button(cx, pause)
                .set_action_enabled(cx, card.can_pause);
        }
        if let Some(cancel) = ids.cancel {
            self.ui.button(cx, cancel).set_visible(cx, card.can_cancel);
            self.ui
                .button(cx, cancel)
                .set_action_enabled(cx, card.can_cancel);
        }
    }

    fn paint_provider_settings(&self, cx: &mut Cx, d: &UiState) {
        let view = d.ctrl.providers_view();
        self.ui
            .label(cx, ids!(provider_profile_summary))
            .set_text(cx, &view.profile_summary);
        self.ui
            .button(cx, ids!(provider_profile_prev))
            .set_action_enabled(cx, view.can_switch_profile);
        self.ui
            .button(cx, ids!(provider_profile_next))
            .set_action_enabled(cx, view.can_switch_profile);
        self.ui
            .button(cx, ids!(provider_delete))
            .set_action_enabled(cx, view.current_is_saved);

        self.ui
            .label(cx, ids!(provider_url_hint))
            .set_text(cx, &view.url_hint);
        self.ui
            .label(cx, ids!(provider_api_key_source))
            .set_text(cx, &view.api_key.source_badge);
        self.ui.button(cx, ids!(provider_api_key_toggle)).set_text(
            cx,
            if view.api_key.revealed {
                "隐藏"
            } else {
                "显示"
            },
        );
        self.ui
            .button(cx, ids!(provider_api_key_clear))
            .set_action_enabled(cx, view.api_key.can_clear);

        self.ui
            .button(cx, ids!(provider_save))
            .set_action_enabled(cx, view.can_save);
        self.ui
            .button(cx, ids!(provider_fetch_models))
            .set_action_enabled(cx, !view.probing && view.can_save);
        self.ui.button(cx, ids!(provider_fetch_models)).set_text(
            cx,
            if view.probing {
                "查询中…"
            } else {
                "拉取模型 / 测试连接"
            },
        );

        self.ui
            .label(cx, ids!(provider_save_status))
            .set_text(cx, &view.save_status);
        self.ui
            .label(cx, ids!(provider_probe_status))
            .set_text(cx, &view.probe_status);
        self.ui
            .label(cx, ids!(provider_models_summary))
            .set_text(cx, &view.models_summary);

        for row in slot_rows() {
            let slot_view = &view.slots[row.index];
            self.ui.label(cx, row.badge).set_text(cx, &slot_view.badge);
            self.ui.button(cx, row.local).set_text(
                cx,
                if slot_view.external {
                    "本地模型"
                } else {
                    "● 本地模型"
                },
            );
            self.ui.button(cx, row.external).set_text(
                cx,
                if slot_view.external {
                    "● 外部网关"
                } else {
                    "外部网关"
                },
            );
            self.ui
                .button(cx, row.provider)
                .set_text(cx, &slot_view.provider_label);
            self.ui
                .button(cx, row.provider)
                .set_action_enabled(cx, view.saved_count > 1);
            self.ui
                .button(cx, row.use_first)
                .set_action_enabled(cx, view.any_models);
        }

        self.ui
            .label(cx, ids!(slot_save_status))
            .set_text(cx, &view.slot_status);
    }
}
