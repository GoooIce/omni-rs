//! Pure-Rust desktop state coordinator for checkpoint readiness, background
//! downloads, external capability providers, and masked credentials.
//!
//! Splits the two orthogonal domains into private deep submodules
//! (`checkpoint_downloads` and `provider_slots`) and exposes a narrow
//! command/snapshot facade to `download_ui` free of Makepad `Cx` widgets.

mod checkpoint_downloads;
mod provider_slots;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use omni_hub::catalog::CheckpointId;
use omni_hub::config::{AppSettings, app_settings_path, credentials_path};
use omni_hub::credentials::{
    CredentialKey, CredentialResolution, CredentialSource, CredentialStore, EnvLookup,
    FileCredentialStore, SecretString, SystemEnv,
};
use omni_hub::download::DownloadOptions;
use omni_hub::providers::{CapabilitySlot, ExternalProviderTarget, ProviderError};

use checkpoint_downloads::CheckpointDownloadsState;
use provider_slots::ProviderSlotsState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutePreset {
    Auto,
    ModelScope,
    HuggingFace,
    CustomMirror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackPreset {
    Prompt,
    UseHuggingFace,
    UseCustomMirror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenTarget {
    Hf,
    ModelScope,
    ProviderApiKey,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenCommand {
    SetDraft(String),
    ToggleReveal,
    Save,
    Clear,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadCommand {
    EditMirrorUrl(String),
    EditProxyUrl(String),
    SelectRoute(RoutePreset),
    SelectFallback(FallbackPreset),
    SaveRoute,
    TestConnectivity,
    TriggerPrimary(CheckpointId),
    Pause(CheckpointId),
    Cancel(CheckpointId),
    RefreshReadiness(CheckpointId),
    RefreshAllReadiness,
    SaveChosenDirectory {
        id: CheckpointId,
        directory: PathBuf,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProviderCommand {
    StepProfile(isize),
    DeleteCurrentProfile,
    ApplyMagpiePreset,
    ApplyCustomPreset,
    EditId(String),
    EditName(String),
    EditBaseUrl(String),
    EditTimeoutSecs(String),
    EditApiKeyEnv(String),
    EditCustomHeaders(String),
    SaveProfile,
    ProbeModels,
    SetSlotMode {
        slot: CapabilitySlot,
        external: bool,
    },
    SetSlotModel {
        slot: CapabilitySlot,
        model: String,
    },
    SetTtsVoice(String),
    CycleSlotProvider(CapabilitySlot),
    UseFirstDiscoveredModel(CapabilitySlot),
    SwitchSlotToLocal(CapabilitySlot),
    SaveAllSlots,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProviderOutcome {
    pub reseed_inputs: bool,
    pub refresh_api_key_input: bool,
    pub changed_slots: Vec<CapabilitySlot>,
    pub filled_slot_model: Option<(CapabilitySlot, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenView {
    pub input_text: String,
    pub is_masked: bool,
    pub is_read_only: bool,
    pub source_badge: String,
    pub compact_badge: String,
    pub revealed: bool,
    pub can_clear: bool,
}

/// Summary model for inline missing-model recovery cards in every workbench panel.
#[derive(Clone, Debug)]
pub struct RecoveryCardModel {
    pub visible: bool,
    pub info_text: String,
    pub hint_text: String,
    pub download_button_text: String,
    pub download_enabled: bool,
    pub can_pause: bool,
    pub can_cancel: bool,
}

#[derive(Clone, Debug)]
pub struct CheckpointRowView {
    pub status_line: String,
    pub show_progress: bool,
    pub progress: f64,
    pub hint: String,
    pub action_label: String,
    pub action_enabled: bool,
    pub can_pause: bool,
    pub can_cancel: bool,
    pub can_choose: bool,
}

#[derive(Clone, Debug)]
pub struct DownloadsView {
    pub route_preset: RoutePreset,
    pub fallback_preset: FallbackPreset,
    pub mirror_url: String,
    pub proxy_url: String,
    pub mirror_hint: String,
    pub proxy_hint: String,
    pub can_save: bool,
    pub connectivity_testing: bool,
    pub route_status: String,
    pub connectivity_message: String,
    pub hf_token: TokenView,
    pub ms_token: TokenView,
    pub token_note: String,
    pub active_summary: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ProviderFormView {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub timeout_secs: String,
    pub api_key_env: String,
    pub custom_headers: String,
    pub api_key: TokenView,
    pub slot_models: [String; 4],
    pub tts_voice: String,
}

#[derive(Clone, Debug)]
pub struct SlotRowView {
    pub external: bool,
    pub badge: String,
    pub provider_label: String,
}

#[derive(Clone, Debug)]
pub struct ProvidersView {
    pub profile_summary: String,
    pub can_switch_profile: bool,
    pub current_is_saved: bool,
    pub saved_count: usize,
    pub url_hint: String,
    pub api_key: TokenView,
    pub can_save: bool,
    pub probing: bool,
    pub save_status: String,
    pub probe_status: String,
    pub models_summary: String,
    pub any_models: bool,
    pub slots: [SlotRowView; 4],
    pub slot_status: String,
}

#[derive(Clone, Debug)]
pub(super) struct TokenFieldState {
    key: CredentialKey,
    revealed: bool,
    pub(super) draft_input: String,
    env_override: Option<String>,
    has_saved_file: bool,
}

impl TokenFieldState {
    pub(super) fn new(key: CredentialKey, store: &dyn CredentialStore) -> Self {
        let mut state = Self {
            key,
            revealed: false,
            draft_input: String::new(),
            env_override: None,
            has_saved_file: false,
        };
        state.refresh_from_store(store);
        state
    }

    fn refresh_from_store(&mut self, store: &dyn CredentialStore) {
        if let Ok(res) = store.resolve(&self.key) {
            self.apply_resolution(&res);
        }
    }

    fn apply_resolution(&mut self, res: &CredentialResolution) {
        self.has_saved_file = res.has_saved_file_value;
        self.env_override = match &res.source {
            CredentialSource::Environment(name) => Some(name.clone()),
            _ => None,
        };
    }

    fn source_badge(&self, empty_override: Option<&str>) -> String {
        match (&self.env_override, self.has_saved_file) {
            (Some(env), true) => format!("由环境变量 {env} 覆盖（本地 0600 文件另有备份）"),
            (Some(env), false) => format!("由环境变量 {env} 提供（优先于本地配置）"),
            (None, true) => "已保存于独立 0600 凭据文件（默认掩码）".to_owned(),
            (None, false) => empty_override
                .unwrap_or("未配置（公开模型可留空）")
                .to_owned(),
        }
    }

    fn compact_badge(&self, empty_override: Option<&str>) -> String {
        match (&self.env_override, self.has_saved_file) {
            (Some(_), _) => "已由环境变量提供".to_owned(),
            (None, true) => "已保存（已掩码）".to_owned(),
            (None, false) => empty_override.unwrap_or("未配置").to_owned(),
        }
    }

    fn is_masked(&self) -> bool {
        !self.revealed
    }

    fn rendered_input(&self, store: &dyn CredentialStore) -> (String, bool) {
        if self.revealed {
            if !self.draft_input.is_empty() {
                return (self.draft_input.clone(), false);
            }
            if let Ok(res) = store.resolve(&self.key) {
                if res.has_saved_file_value
                    && let Ok(file_val) = read_file_only_secret(store, &self.key)
                {
                    return (file_val, false);
                }
                if let Some(val) = res.value {
                    return (val.expose().to_owned(), false);
                }
            }
            (String::new(), false)
        } else if self.has_saved_file && self.draft_input.is_empty() {
            ("••••••••".to_owned(), true)
        } else {
            (self.draft_input.clone(), false)
        }
    }

    pub(super) fn to_view(
        &self,
        store: &dyn CredentialStore,
        empty_override: Option<&str>,
    ) -> TokenView {
        let (input_text, is_read_only) = self.rendered_input(store);
        TokenView {
            input_text,
            is_masked: self.is_masked(),
            is_read_only,
            source_badge: self.source_badge(empty_override),
            compact_badge: self.compact_badge(empty_override),
            revealed: self.revealed,
            can_clear: self.has_saved_file || !self.draft_input.is_empty(),
        }
    }

    pub(super) fn toggle_reveal(&mut self, store: &dyn CredentialStore) {
        if self.revealed {
            self.revealed = false;
            if self.has_saved_file {
                self.draft_input.clear();
            }
        } else {
            self.revealed = true;
            if self.draft_input.is_empty() {
                if let Ok(val) = read_file_only_secret(store, &self.key) {
                    self.draft_input = val;
                } else if let Ok(res) = store.resolve(&self.key)
                    && let Some(val) = res.value
                {
                    self.draft_input = val.expose().to_owned();
                }
            }
        }
    }

    pub(super) fn set_draft(&mut self, text: String) {
        // Ignore the synthetic mask string if echoed back by the widget.
        if !self.revealed && self.has_saved_file && text == "••••••••" {
            return;
        }
        self.draft_input = text;
    }

    pub(super) fn save(&mut self, store: &dyn CredentialStore) -> Result<String, String> {
        let trimmed = self.draft_input.trim();
        if trimmed.is_empty() {
            return Err("Token 为空；如需删除请点击「清除」".to_owned());
        }
        store
            .save(&self.key, &SecretString::new(trimmed))
            .map_err(|e| e.to_string())?;
        self.draft_input.clear();
        self.revealed = false;
        self.refresh_from_store(store);
        Ok("凭据已安全保存（0600 受限权限）并自动掩码".to_owned())
    }

    pub(super) fn clear(&mut self, store: &dyn CredentialStore) -> Result<String, String> {
        store.clear(&self.key).map_err(|e| e.to_string())?;
        self.draft_input.clear();
        self.revealed = false;
        self.refresh_from_store(store);
        if let Some(env) = &self.env_override {
            Ok(format!(
                "已清除本地保存的 Token（当前仍受环境变量 {env} 覆盖）"
            ))
        } else {
            Ok("已清除本地保存的 Token".to_owned())
        }
    }
}

fn read_file_only_secret(store: &dyn CredentialStore, key: &CredentialKey) -> Result<String, ()> {
    let res = store.resolve(key).map_err(|_| ())?;
    if res.source == CredentialSource::File {
        return res.value.map(|s| s.expose().to_owned()).ok_or(());
    }
    Err(())
}

pub struct ModelsController {
    settings_path: PathBuf,
    settings: AppSettings,
    credentials: Arc<dyn CredentialStore>,
    downloads: CheckpointDownloadsState,
    providers: ProviderSlotsState,
}

impl ModelsController {
    pub fn new(root: PathBuf, notify: impl Fn() + Send + Sync + 'static) -> Self {
        let settings_path = app_settings_path().unwrap_or_else(|| root.join("app-settings.json"));
        let cred_path = credentials_path().unwrap_or_else(|| root.join("credentials.json"));
        let credentials: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::new(cred_path));
        Self::with_env_and_dependencies(
            root,
            settings_path,
            credentials,
            Arc::new(SystemEnv),
            DownloadOptions::default(),
            notify,
        )
    }

    #[cfg(test)]
    pub(crate) fn with_dependencies(
        root: PathBuf,
        settings_path: PathBuf,
        credentials: Arc<dyn CredentialStore>,
        options: DownloadOptions,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        Self::with_env_and_dependencies(
            root,
            settings_path,
            credentials,
            Arc::new(omni_hub::credentials::MapEnv::default()),
            options,
            notify,
        )
    }

    fn with_env_and_dependencies(
        root: PathBuf,
        settings_path: PathBuf,
        credentials: Arc<dyn CredentialStore>,
        env: Arc<dyn EnvLookup>,
        options: DownloadOptions,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let mut settings = AppSettings::load(&settings_path).unwrap_or_default();
        if let Some(legacy_dir) = settings_path.parent().filter(|p| !p.as_os_str().is_empty())
            && crate::model_location::migrate_legacy_directories(
                legacy_dir,
                &mut settings,
                env.as_ref(),
            )
        {
            let _ = settings.save(&settings_path);
        }

        let notify_arc: Arc<dyn Fn() + Send + Sync> = Arc::new(notify);
        let downloads = CheckpointDownloadsState::new(
            root,
            &settings,
            credentials.as_ref(),
            env,
            options,
            Arc::clone(&notify_arc),
        );
        let providers = ProviderSlotsState::new(&settings, credentials.as_ref(), notify_arc);

        Self {
            settings_path,
            settings,
            credentials,
            downloads,
            providers,
        }
    }

    pub fn directory(&self, id: CheckpointId) -> PathBuf {
        self.downloads.directory(id)
    }

    pub fn set_directory(&mut self, id: CheckpointId, dir: PathBuf) {
        self.downloads.set_directory(id, dir);
    }

    pub fn remember_directory(&mut self, id: CheckpointId, dir: &Path) -> Result<(), String> {
        self.downloads
            .remember_directory(id, dir, &mut self.settings, &self.settings_path)
    }

    pub fn is_ready(&self, id: CheckpointId) -> bool {
        self.downloads.is_ready(id)
    }

    pub fn poll(&mut self) -> Vec<CheckpointId> {
        self.providers.poll(&mut self.settings, &self.settings_path);
        self.downloads.poll(&mut self.settings, &self.settings_path)
    }

    pub fn handle_download(&mut self, cmd: DownloadCommand) {
        self.downloads.handle_command(
            cmd,
            &mut self.settings,
            &self.settings_path,
            &self.credentials,
        );
    }

    pub fn handle_token(&mut self, target: TokenTarget, cmd: TokenCommand) -> TokenView {
        match target {
            TokenTarget::Hf => self
                .downloads
                .handle_hf_token(cmd, self.credentials.as_ref()),
            TokenTarget::ModelScope => self
                .downloads
                .handle_ms_token(cmd, self.credentials.as_ref()),
            TokenTarget::ProviderApiKey => self
                .providers
                .handle_api_key_token(cmd, self.credentials.as_ref()),
        }
    }

    pub fn handle_provider(&mut self, cmd: ProviderCommand) -> ProviderOutcome {
        self.providers.handle_command(
            cmd,
            &mut self.settings,
            &self.settings_path,
            self.credentials.as_ref(),
        )
    }

    pub fn recovery_card(
        &self,
        id: CheckpointId,
        force_show_when_missing: bool,
        load_error: Option<&str>,
    ) -> RecoveryCardModel {
        self.downloads
            .recovery_card(id, force_show_when_missing, load_error, &self.settings)
    }

    pub fn checkpoint_row_view(&self, id: CheckpointId) -> CheckpointRowView {
        self.downloads.checkpoint_row_view(id, &self.settings)
    }

    pub fn downloads_view(&self) -> DownloadsView {
        self.downloads
            .downloads_view(&self.settings, self.credentials.as_ref())
    }

    pub fn provider_form_view(&self) -> ProviderFormView {
        self.providers.form_view(self.credentials.as_ref())
    }

    pub fn providers_view(&self) -> ProvidersView {
        self.providers
            .providers_view(&self.settings, self.credentials.as_ref())
    }

    pub fn is_slot_external(&self, slot: CapabilitySlot) -> bool {
        self.providers.is_slot_external(slot, &self.settings)
    }

    pub fn slot_badge(&self, slot: CapabilitySlot) -> String {
        self.providers.slot_badge(slot, &self.settings)
    }

    pub fn resolve_slot_external(
        &self,
        slot: CapabilitySlot,
    ) -> Result<Option<ExternalProviderTarget>, ProviderError> {
        self.providers
            .resolve_slot_external(slot, &self.settings, self.credentials.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_hub::credentials::MapEnv;
    use omni_hub::download::{DownloadError, EndpointOverrides, ErrorCategory, sha256_bytes};
    use omni_hub::providers::MAGPIE_LOCAL_ID;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    fn temp_workspace(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "makepad-models-state-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sha256_hex(data: &[u8]) -> String {
        sha256_bytes(data)
    }

    fn spawn_mock_hf_server(delay_ms: u64) -> (String, Arc<AtomicBool>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let cfg = b"{}".to_vec();
        let tok = b"{}".to_vec();
        let weights = vec![3u8; 32 * 1024];
        let codec_cfg = b"{}".to_vec();
        let codec_w = vec![5u8; 4 * 1024];

        let files = [
            ("config.json", cfg),
            ("tokenizer.json", tok),
            ("model.safetensors", weights),
            ("audio_tokenizer/config.json", codec_cfg),
            ("audio_tokenizer/model.safetensors", codec_w),
        ];

        std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                if let Ok((mut stream, _)) = listener.accept() {
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(&stream);
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        continue;
                    }
                    let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
                    loop {
                        let mut hdr = String::new();
                        if reader.read_line(&mut hdr).unwrap_or(0) == 0 || hdr.trim().is_empty() {
                            break;
                        }
                    }
                    if path.starts_with("/api/whoami-v2")
                        || path.contains("revision/") && !path.contains("blobs=true")
                    {
                        let body = b"{\"ok\":true}";
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(body);
                    } else if path.contains("blobs=true") {
                        let siblings: Vec<_> = files
                            .iter()
                            .map(|(name, data)| {
                                serde_json::json!({
                                    "rfilename": name,
                                    "size": data.len(),
                                    "lfs": {"sha256": sha256_hex(data)}
                                })
                            })
                            .collect();
                        let body = serde_json::json!({
                            "sha": "3e28c5151381a722f1d8661b4118c298caa77aa4",
                            "siblings": siblings
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(body.as_bytes());
                    } else if let Some((_, data)) = files.iter().find(|(name, _)| {
                        path == format!(
                            "/BreezeBlue/Breeze-TTS-2/resolve/3e28c5151381a722f1d8661b4118c298caa77aa4/{name}"
                        )
                    }) {
                        if delay_ms > 0 {
                            std::thread::sleep(Duration::from_millis(delay_ms));
                        }
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(data);
                    } else {
                        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        });
        (format!("http://{addr}"), stop)
    }

    #[test]
    fn duplicate_click_guard_source_asymmetry_and_auto_readiness_refresh() {
        let root = temp_workspace("flow");
        let (base_url, stop) = spawn_mock_hf_server(40);
        let store: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::with_env(
            root.join("credentials.json"),
            MapEnv::default(),
        ));
        let options = DownloadOptions {
            overrides: EndpointOverrides {
                modelscope_base_url: "http://127.0.0.1:1".to_owned(),
                huggingface_base_url: base_url.clone(),
            },
            ..Default::default()
        };
        let mut ctrl = ModelsController::with_dependencies(
            root.clone(),
            root.join("app-settings.json"),
            store,
            options,
            || {},
        );

        // 0) Default Auto route exposes resolved target host/size for HF-only checkpoints
        //    and enables pinned LFM3-Omni-2B for automatic download.
        assert_eq!(ctrl.downloads_view().route_preset, RoutePreset::Auto);
        let auto_tts_card = ctrl.recovery_card(CheckpointId::BreezeTts2, true, None);
        assert!(auto_tts_card.visible);
        assert!(auto_tts_card.download_enabled);
        assert!(auto_tts_card.info_text.contains("Hugging Face"));
        assert!(auto_tts_card.hint_text.contains("从 Hugging Face"));

        let omni_card = ctrl.recovery_card(CheckpointId::Lfm3Omni2b, true, None);
        assert!(omni_card.visible);
        assert!(omni_card.download_enabled);
        assert!(omni_card.hint_text.contains("从 Hugging Face"));

        // 1) Pinned ModelScope route + HF-only Breeze-TTS-2 surfaces explicit source asymmetry notice.
        ctrl.handle_download(DownloadCommand::SelectRoute(RoutePreset::ModelScope));
        let err = ctrl
            .downloads
            .start_download(
                CheckpointId::BreezeTts2,
                None,
                &ctrl.settings,
                &ctrl.credentials,
            )
            .unwrap_err();
        assert_eq!(err.category(), ErrorCategory::SourceUnavailable);
        let card = ctrl.recovery_card(CheckpointId::BreezeTts2, true, None);
        assert!(card.visible);
        assert_eq!(card.download_button_text, "改用 HF/镜像下载");

        // 2) One-click fallback starts download; immediate duplicate click is blocked.
        ctrl.downloads
            .download_via_hf_fallback(CheckpointId::BreezeTts2, &ctrl.settings, &ctrl.credentials)
            .unwrap();
        let dup = ctrl.downloads.download_via_hf_fallback(
            CheckpointId::BreezeTts2,
            &ctrl.settings,
            &ctrl.credentials,
        );
        assert!(matches!(dup, Err(DownloadError::AlreadyActive)));

        // 3) Poll until download completes and verify automatic readiness refresh list.
        let mut refreshed = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            refreshed.extend(ctrl.poll());
            if refreshed.contains(&CheckpointId::BreezeTts2) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(refreshed.contains(&CheckpointId::BreezeTts2));
        assert!(ctrl.is_ready(CheckpointId::BreezeTts2));
        assert!(
            !ctrl
                .recovery_card(CheckpointId::BreezeTts2, true, None)
                .visible
        );

        stop.store(true, Ordering::Release);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn connectivity_test_preserves_unsaved_drafts_and_token_masking_works() {
        let root = temp_workspace("draft-mask");
        let (base_url, stop) = spawn_mock_hf_server(0);
        let store: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::with_env(
            root.join("credentials.json"),
            MapEnv::default(),
        ));
        let options = DownloadOptions {
            overrides: EndpointOverrides {
                modelscope_base_url: base_url.clone(),
                huggingface_base_url: base_url.clone(),
            },
            ..Default::default()
        };
        let mut ctrl = ModelsController::with_dependencies(
            root.clone(),
            root.join("app-settings.json"),
            Arc::clone(&store),
            options,
            || {},
        );

        // Unsaved form input survives connectivity testing and panel toggling.
        ctrl.handle_download(DownloadCommand::SelectRoute(RoutePreset::CustomMirror));
        ctrl.handle_download(DownloadCommand::EditMirrorUrl(base_url.clone()));
        assert!(
            ctrl.downloads
                .start_connectivity_test(&ctrl.settings, &ctrl.credentials)
        );

        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.downloads.connectivity_testing() && Instant::now() < deadline {
            ctrl.poll();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!ctrl.downloads.connectivity_testing());
        assert!(ctrl.downloads.connectivity_message().contains("连接正常"));
        assert!(
            ctrl.downloads.route_draft().dirty,
            "unsaved draft must remain intact"
        );
        assert_eq!(ctrl.downloads.route_draft().mirror_url, base_url);

        // Token masking -> while typing (is_masked == true) -> save -> reveal -> hide -> clear.
        assert!(
            ctrl.downloads_view().hf_token.is_masked,
            "new token input must be masked by default"
        );
        let typing = ctrl.handle_token(
            TokenTarget::Hf,
            TokenCommand::SetDraft("hf_ui_test_secret_42".to_owned()),
        );
        assert!(
            typing.is_masked,
            "typing draft must remain masked while revealed == false"
        );
        let saved = ctrl.handle_token(TokenTarget::Hf, TokenCommand::Save);
        assert_eq!(saved.input_text, "••••••••");
        assert!(saved.is_read_only);
        assert!(saved.is_masked);
        assert!(!saved.input_text.contains("hf_ui_test_secret"));

        let revealed = ctrl.handle_token(TokenTarget::Hf, TokenCommand::ToggleReveal);
        assert_eq!(revealed.input_text, "hf_ui_test_secret_42");
        assert!(!revealed.is_read_only);
        assert!(!revealed.is_masked);

        let cleared = ctrl.handle_token(TokenTarget::Hf, TokenCommand::Clear);
        assert_eq!(cleared.input_text, "");
        assert!(!cleared.is_read_only);
        assert!(
            cleared.is_masked,
            "cleared input must stay masked for next typing"
        );

        stop.store(true, Ordering::Release);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn provider_magpie_preset_models_fetch_and_independent_slot_switching() {
        let root = temp_workspace("providers");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                if let Ok((mut stream, _)) = listener.accept() {
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(&stream);
                    let mut line = String::new();
                    let _ = reader.read_line(&mut line);
                    loop {
                        let mut hdr = String::new();
                        if reader.read_line(&mut hdr).unwrap_or(0) == 0 || hdr.trim().is_empty() {
                            break;
                        }
                    }
                    let body = br#"{"data":[{"id":"qwen-pe"},{"id":"whisper-large"},{"id":"tts-hd"},{"id":"qwen-mt"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(body);
                } else {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        });

        let store: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::with_env(
            root.join("credentials.json"),
            MapEnv::default(),
        ));
        let mut ctrl = ModelsController::with_dependencies(
            root.clone(),
            root.join("app-settings.json"),
            Arc::clone(&store),
            DownloadOptions::default(),
            || {},
        );

        // Default: all 4 slots are local.
        for slot in CapabilitySlot::ALL {
            assert!(!ctrl.is_slot_external(slot));
            assert_eq!(ctrl.slot_badge(slot), "本地模型");
            assert!(ctrl.resolve_slot_external(slot).unwrap().is_none());
        }

        // Apply Magpie preset -> populates http://127.0.0.1:3425/v1
        ctrl.handle_provider(ProviderCommand::ApplyMagpiePreset);
        assert_eq!(
            ctrl.providers.provider_draft().base_url,
            "http://127.0.0.1:3425/v1"
        );

        // Point to mock server, save, and probe /v1/models
        ctrl.handle_provider(ProviderCommand::EditBaseUrl(format!("http://{addr}/v1")));
        ctrl.providers
            .save_provider_draft(
                &mut ctrl.settings,
                &ctrl.settings_path,
                ctrl.credentials.as_ref(),
            )
            .unwrap();
        assert!(
            ctrl.providers
                .start_provider_probe(&ctrl.settings, ctrl.credentials.as_ref())
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.providers.provider_probing() && Instant::now() < deadline {
            ctrl.poll();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!ctrl.providers.provider_probing());
        assert!(ctrl.providers.provider_probe_message().contains("连接正常"));
        assert_eq!(
            ctrl.providers.provider_draft().discovered_models,
            vec!["qwen-pe", "whisper-large", "tts-hd", "qwen-mt"]
        );

        // Switch ASR independently -> only ASR becomes external; other 3 stay Local.
        ctrl.handle_provider(ProviderCommand::SetSlotModel {
            slot: CapabilitySlot::Asr,
            model: "whisper-large".to_owned(),
        });
        ctrl.providers
            .set_slot_mode(
                CapabilitySlot::Asr,
                true,
                &mut ctrl.settings,
                &ctrl.settings_path,
                ctrl.credentials.as_ref(),
            )
            .unwrap();
        assert!(ctrl.is_slot_external(CapabilitySlot::Asr));
        assert!(!ctrl.is_slot_external(CapabilitySlot::Tts));
        assert!(!ctrl.is_slot_external(CapabilitySlot::Translation));
        assert!(!ctrl.is_slot_external(CapabilitySlot::PromptEnhancement));
        assert!(
            ctrl.slot_badge(CapabilitySlot::Asr)
                .contains("Magpie 本地网关 / whisper-large")
        );
        assert_eq!(ctrl.slot_badge(CapabilitySlot::Tts), "本地模型");

        // Switch TTS with custom voice -> verify badge & target
        ctrl.handle_provider(ProviderCommand::SetSlotModel {
            slot: CapabilitySlot::Tts,
            model: "tts-hd".to_owned(),
        });
        ctrl.handle_provider(ProviderCommand::SetTtsVoice("nova".to_owned()));
        ctrl.providers
            .set_slot_mode(
                CapabilitySlot::Tts,
                true,
                &mut ctrl.settings,
                &ctrl.settings_path,
                ctrl.credentials.as_ref(),
            )
            .unwrap();
        let tts_target = ctrl
            .resolve_slot_external(CapabilitySlot::Tts)
            .unwrap()
            .unwrap();
        assert_eq!(tts_target.model, "tts-hd");
        assert_eq!(tts_target.voice.as_deref(), Some("nova"));
        assert!(ctrl.slot_badge(CapabilitySlot::Tts).contains("音色 nova"));

        // Switch ASR back to local via explicit recovery helper
        ctrl.handle_provider(ProviderCommand::SwitchSlotToLocal(CapabilitySlot::Asr));
        assert!(!ctrl.is_slot_external(CapabilitySlot::Asr));
        assert_eq!(ctrl.slot_badge(CapabilitySlot::Asr), "本地模型");

        stop.store(true, Ordering::Release);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn custom_profile_creation_per_slot_binding_profile_switching_and_custom_headers_preserve() {
        let root = temp_workspace("custom-profiles-headers");
        let settings_path = root.join("app-settings.json");
        let store: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::with_env(
            root.join("credentials.json"),
            MapEnv::default(),
        ));
        let mut ctrl = ModelsController::with_dependencies(
            root.clone(),
            settings_path.clone(),
            Arc::clone(&store),
            DownloadOptions::default(),
            || {},
        );

        // 1) Save Magpie profile first.
        ctrl.handle_provider(ProviderCommand::ApplyMagpiePreset);
        ctrl.providers
            .save_provider_draft(
                &mut ctrl.settings,
                &ctrl.settings_path,
                ctrl.credentials.as_ref(),
            )
            .unwrap();
        assert_eq!(ctrl.settings.providers.profiles.len(), 1);

        // 2) Create a custom OpenAI-compatible profile with custom_headers.
        ctrl.handle_provider(ProviderCommand::ApplyCustomPreset);
        assert_eq!(ctrl.providers.provider_draft().id, "custom-openai");
        ctrl.handle_provider(ProviderCommand::EditName("OpenRouter 网关".to_owned()));
        ctrl.handle_provider(ProviderCommand::EditBaseUrl(
            "https://openrouter.ai/api/v1".to_owned(),
        ));
        ctrl.handle_provider(ProviderCommand::EditCustomHeaders(
            "HTTP-Referer: https://omni-rs.local\nX-Title: Omni RS\n".to_owned(),
        ));
        let saved_custom = ctrl
            .providers
            .save_provider_draft(
                &mut ctrl.settings,
                &ctrl.settings_path,
                ctrl.credentials.as_ref(),
            )
            .unwrap();
        assert_eq!(saved_custom.id, "custom-openai");
        assert_eq!(
            saved_custom
                .custom_headers
                .get("HTTP-Referer")
                .map(String::as_str),
            Some("https://omni-rs.local")
        );
        assert_eq!(
            saved_custom
                .custom_headers
                .get("X-Title")
                .map(String::as_str),
            Some("Omni RS")
        );
        assert_eq!(ctrl.settings.providers.profiles.len(), 2);

        // Invalid custom header syntax is rejected cleanly before saving.
        ctrl.providers.provider_draft_mut().custom_headers =
            "MalformedHeaderWithoutColon".to_owned();
        assert!(
            ctrl.providers
                .save_provider_draft(
                    &mut ctrl.settings,
                    &ctrl.settings_path,
                    ctrl.credentials.as_ref()
                )
                .is_err()
        );

        // 3) Switch between saved profiles using select_provider_profile and step_provider_profile.
        assert!(ctrl.providers.select_provider_profile(
            MAGPIE_LOCAL_ID,
            &ctrl.settings,
            ctrl.credentials.as_ref()
        ));
        assert_eq!(ctrl.providers.provider_draft().id, MAGPIE_LOCAL_ID);
        assert_eq!(ctrl.providers.provider_draft().custom_headers, "");

        assert_eq!(
            ctrl.providers
                .step_provider_profile(1, &ctrl.settings, ctrl.credentials.as_ref())
                .as_deref(),
            Some("custom-openai")
        );
        assert_eq!(ctrl.providers.provider_draft().name, "OpenRouter 网关");
        assert!(
            ctrl.providers
                .provider_draft()
                .custom_headers
                .contains("HTTP-Referer: https://omni-rs.local")
        );
        assert!(
            ctrl.providers
                .provider_draft()
                .custom_headers
                .contains("X-Title: Omni RS")
        );

        // 4) Bind Translation slot to custom-openai even though magpie-local exists,
        //    while ASR binds to magpie-local.
        ctrl.providers
            .set_slot_provider(
                CapabilitySlot::Translation,
                "custom-openai",
                &mut ctrl.settings,
                &ctrl.settings_path,
            )
            .unwrap();
        ctrl.handle_provider(ProviderCommand::SetSlotModel {
            slot: CapabilitySlot::Translation,
            model: "openai/gpt-4o-mini".to_owned(),
        });
        ctrl.providers
            .set_slot_mode(
                CapabilitySlot::Translation,
                true,
                &mut ctrl.settings,
                &ctrl.settings_path,
                ctrl.credentials.as_ref(),
            )
            .unwrap();

        ctrl.providers
            .set_slot_provider(
                CapabilitySlot::Asr,
                MAGPIE_LOCAL_ID,
                &mut ctrl.settings,
                &ctrl.settings_path,
            )
            .unwrap();
        ctrl.handle_provider(ProviderCommand::SetSlotModel {
            slot: CapabilitySlot::Asr,
            model: "whisper-large".to_owned(),
        });
        ctrl.providers
            .set_slot_mode(
                CapabilitySlot::Asr,
                true,
                &mut ctrl.settings,
                &ctrl.settings_path,
                ctrl.credentials.as_ref(),
            )
            .unwrap();

        let tr_target = ctrl
            .resolve_slot_external(CapabilitySlot::Translation)
            .unwrap()
            .unwrap();
        assert_eq!(tr_target.profile.id, "custom-openai");
        assert_eq!(
            tr_target
                .profile
                .custom_headers
                .get("X-Title")
                .map(String::as_str),
            Some("Omni RS")
        );
        let asr_target = ctrl
            .resolve_slot_external(CapabilitySlot::Asr)
            .unwrap()
            .unwrap();
        assert_eq!(asr_target.profile.id, MAGPIE_LOCAL_ID);

        // 5) Reload from disk and verify custom_headers + per-slot bindings persisted intact.
        let mut reloaded = ModelsController::with_dependencies(
            root.clone(),
            settings_path.clone(),
            Arc::clone(&store),
            DownloadOptions::default(),
            || {},
        );
        assert_eq!(reloaded.settings.providers.profiles.len(), 2);
        assert!(reloaded.providers.select_provider_profile(
            "custom-openai",
            &reloaded.settings,
            reloaded.credentials.as_ref()
        ));
        assert!(
            reloaded
                .providers
                .provider_draft()
                .custom_headers
                .contains("HTTP-Referer: https://omni-rs.local")
        );
        assert!(
            reloaded
                .providers
                .provider_draft()
                .custom_headers
                .contains("X-Title: Omni RS")
        );
        // Re-saving without touching custom_headers preserves them.
        reloaded
            .providers
            .save_provider_draft(
                &mut reloaded.settings,
                &reloaded.settings_path,
                reloaded.credentials.as_ref(),
            )
            .unwrap();
        let reloaded_target = reloaded
            .resolve_slot_external(CapabilitySlot::Translation)
            .unwrap()
            .unwrap();
        assert_eq!(reloaded_target.profile.id, "custom-openai");
        assert_eq!(reloaded_target.profile.custom_headers.len(), 2);

        // 6) Deleting custom-openai resets Translation back to Local while keeping ASR on Magpie.
        let reset = reloaded
            .providers
            .delete_current_provider_profile(
                &mut reloaded.settings,
                &reloaded.settings_path,
                reloaded.credentials.as_ref(),
            )
            .unwrap();
        assert_eq!(reset, vec![CapabilitySlot::Translation]);
        assert!(!reloaded.is_slot_external(CapabilitySlot::Translation));
        assert!(reloaded.is_slot_external(CapabilitySlot::Asr));

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn settings_chosen_directory_survives_restart_even_when_stale_legacy_json_exists() {
        let root = temp_workspace("no-dual-track-overwrite");
        let settings_path = root.join("app-settings.json");
        let stale_dir = root.join("stale-breeze");
        let chosen_dir = root.join("chosen-breeze");
        std::fs::create_dir_all(&stale_dir).unwrap();
        std::fs::create_dir_all(&chosen_dir).unwrap();

        // Simulate an existing legacy per-engine JSON file alongside app-settings.json.
        std::fs::write(
            root.join("breeze-tts.json"),
            serde_json::json!({ "model_directory": stale_dir }).to_string(),
        )
        .unwrap();

        let store: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::with_env(
            root.join("credentials.json"),
            MapEnv::default(),
        ));

        // 1) First boot migrates legacy breeze-tts.json into app-settings.json.
        let mut first = ModelsController::with_dependencies(
            root.clone(),
            settings_path.clone(),
            Arc::clone(&store),
            DownloadOptions::default(),
            || {},
        );
        assert_eq!(first.directory(CheckpointId::BreezeTts2), stale_dir);

        // 2) User selects a new directory in Settings.
        first.handle_download(DownloadCommand::SaveChosenDirectory {
            id: CheckpointId::BreezeTts2,
            directory: chosen_dir.clone(),
        });
        assert_eq!(first.directory(CheckpointId::BreezeTts2), chosen_dir);

        // 3) Next launch MUST keep chosen_dir, never letting stale breeze-tts.json overwrite it.
        let second = ModelsController::with_dependencies(
            root.clone(),
            settings_path,
            store,
            DownloadOptions::default(),
            || {},
        );
        assert_eq!(second.directory(CheckpointId::BreezeTts2), chosen_dir);

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn auto_route_discloses_pre_download_host_and_size_and_enables_lfm3_omni_download() {
        let root = temp_workspace("auto-pre-download");
        let store: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::with_env(
            root.join("credentials.json"),
            MapEnv::default(),
        ));
        let mut ctrl = ModelsController::with_dependencies(
            root.clone(),
            root.join("app-settings.json"),
            store,
            DownloadOptions::default(),
            || {},
        );

        // Default route is Auto ("智能直达（默认）").
        assert_eq!(ctrl.downloads_view().route_preset, RoutePreset::Auto);

        // Dual-source ASR resolves to ModelScope with host + size disclosure.
        let asr_row = ctrl.checkpoint_row_view(CheckpointId::Confucius4R2t2);
        assert!(asr_row.action_enabled);
        assert!(asr_row.hint.contains("modelscope.cn"), "{}", asr_row.hint);
        assert!(
            asr_row
                .action_label
                .contains(&CheckpointId::Confucius4R2t2.descriptor().formatted_size()),
            "{}",
            asr_row.action_label
        );

        // LFM3-Omni-2B is pinned and auto-downloadable via HF with host + size disclosure.
        let omni_row = ctrl.checkpoint_row_view(CheckpointId::Lfm3Omni2b);
        assert!(omni_row.action_enabled);
        assert!(!omni_row.action_label.contains("暂不支持"));
        assert!(
            omni_row.hint.contains("huggingface.co"),
            "{}",
            omni_row.hint
        );
        assert!(
            omni_row
                .action_label
                .contains(&CheckpointId::Lfm3Omni2b.descriptor().formatted_size()),
            "{}",
            omni_row.action_label
        );

        // Pinned ModelScope + explicit HF fallback must also show pre_download_label() host + size.
        ctrl.handle_download(DownloadCommand::SelectRoute(RoutePreset::ModelScope));
        ctrl.handle_download(DownloadCommand::SelectFallback(
            FallbackPreset::UseHuggingFace,
        ));
        let tts_card = ctrl.recovery_card(CheckpointId::BreezeTts2, true, None);
        assert!(
            tts_card.hint_text.contains("huggingface.co"),
            "fallback hint must disclose resolved host: {}",
            tts_card.hint_text
        );
        assert!(
            tts_card
                .hint_text
                .contains(&CheckpointId::BreezeTts2.descriptor().formatted_size()),
            "{}",
            tts_card.hint_text
        );

        // Custom mirror discloses mirror host for HF-only LFM3-Omni-2B.
        ctrl.handle_download(DownloadCommand::SelectRoute(RoutePreset::CustomMirror));
        ctrl.handle_download(DownloadCommand::EditMirrorUrl(
            "https://hf-mirror.com".to_owned(),
        ));
        let mirror_omni = ctrl.recovery_card(CheckpointId::Lfm3Omni2b, true, None);
        assert!(
            mirror_omni.hint_text.contains("hf-mirror.com"),
            "{}",
            mirror_omni.hint_text
        );

        // Slim first-screen API key badge omits 0600 file-permission boilerplate while full badge keeps it.
        let _ = ctrl.handle_token(
            TokenTarget::ProviderApiKey,
            TokenCommand::SetDraft("sk-test-slim".to_owned()),
        );
        let key_view = ctrl.handle_token(TokenTarget::ProviderApiKey, TokenCommand::Save);
        assert!(key_view.source_badge.contains("0600"));
        assert!(
            !key_view.compact_badge.contains("0600"),
            "first screen badge must stay concise: {}",
            key_view.compact_badge
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn auto_route_saves_cleanly_even_with_hidden_use_custom_mirror_fallback_and_empty_mirror() {
        let root = temp_workspace("auto-hidden-fallback");
        let store: Arc<dyn CredentialStore> = Arc::new(FileCredentialStore::with_env(
            root.join("credentials.json"),
            MapEnv::default(),
        ));
        let mut ctrl = ModelsController::with_dependencies(
            root.clone(),
            root.join("app-settings.json"),
            Arc::clone(&store),
            DownloadOptions::default(),
            || {},
        );

        // User previously picked ModelScope + UseCustomMirror, then switched to Auto and cleared mirror URL.
        ctrl.handle_download(DownloadCommand::SelectRoute(RoutePreset::ModelScope));
        ctrl.handle_download(DownloadCommand::SelectFallback(
            FallbackPreset::UseCustomMirror,
        ));
        assert!(
            !ctrl.downloads_view().can_save,
            "ModelScope + UseCustomMirror without mirror URL must block saving"
        );

        ctrl.handle_download(DownloadCommand::SelectRoute(RoutePreset::Auto));
        ctrl.handle_download(DownloadCommand::EditMirrorUrl(String::new()));
        let view = ctrl.downloads_view();
        assert!(
            view.can_save,
            "Auto route with hidden UseCustomMirror fallback must allow saving: {}",
            view.route_status
        );
        ctrl.handle_download(DownloadCommand::SaveRoute);
        let after = ctrl.downloads_view();
        assert!(
            !after.route_status.contains("无法保存") && !after.route_status.contains("失败"),
            "saving Auto route failed: {}",
            after.route_status
        );
        assert_eq!(
            ctrl.settings.download.route,
            omni_hub::config::DownloadRoute::Auto
        );

        std::fs::remove_dir_all(root).unwrap();
    }
}
