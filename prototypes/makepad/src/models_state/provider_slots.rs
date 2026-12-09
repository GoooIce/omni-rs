//! Internal state machine for external OpenAI-compatible capability providers,
//! `/v1/models` connectivity probing, API key drafts, and per-slot routing.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use omni_hub::config::{AppSettings, validate_http_url};
use omni_hub::credentials::{CredentialKey, CredentialStore, SecretString};
use omni_hub::providers::{
    CapabilitySlot, DEFAULT_TIMEOUT_SECS, DEFAULT_TTS_FORMAT, DEFAULT_TTS_VOICE,
    ExternalProviderTarget, MAGPIE_LOCAL_BASE_URL, MAGPIE_LOCAL_ID, OpenAiCompatibleClient,
    ProviderError, ProviderPreset, ProviderProbeReport, ProviderProfile, SlotProvider,
};

use super::checkpoint_downloads::apply_token_command;
use super::{
    ProviderCommand, ProviderFormView, ProviderOutcome, ProvidersView, SlotRowView, TokenCommand,
    TokenFieldState, TokenView,
};

const EMPTY_PROVIDER_KEY_BADGE: &str = "未配置（本地 Magpie 网关可留空）";

fn format_custom_headers(headers: &BTreeMap<String, String>) -> String {
    headers
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn parse_custom_headers(raw: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((name, value)) = trimmed.split_once(':') else {
            return Err(format!(
                "自定义请求头第 {} 行缺少冒号分隔符（请使用 Header-Name: value 格式）",
                idx + 1
            ));
        };
        let name = name.trim();
        let value = value.trim();
        if name.is_empty() || name.contains(['\r', '\n', ':']) {
            return Err(format!("自定义请求头第 {} 行名称无效", idx + 1));
        }
        out.insert(name.to_owned(), value.to_owned());
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProviderFormDraft {
    pub(super) id: String,
    pub(super) name: String,
    pub(super) preset: ProviderPreset,
    pub(super) base_url: String,
    pub(super) api_key_env: String,
    pub(super) custom_headers: String,
    pub(super) timeout_secs: String,
    pub(super) discovered_models: Vec<String>,
    pub(super) dirty: bool,
}

impl ProviderFormDraft {
    fn from_profile(profile: &ProviderProfile) -> Self {
        Self {
            id: profile.id.clone(),
            name: profile.name.clone(),
            preset: profile.preset,
            base_url: profile.base_url.clone(),
            api_key_env: profile.api_key_env.clone().unwrap_or_default(),
            custom_headers: format_custom_headers(&profile.custom_headers),
            timeout_secs: profile.timeout_secs.to_string(),
            discovered_models: profile.discovered_models.clone(),
            dirty: false,
        }
    }

    fn magpie_preset() -> Self {
        let mut draft = Self::from_profile(&ProviderProfile::magpie_local());
        draft.dirty = true;
        draft
    }

    fn custom_preset_with_id(id: impl Into<String>) -> Self {
        let mut draft = Self::from_profile(&ProviderProfile::custom(
            id,
            "自定义 OpenAI 兼容",
            "https://api.openai.com/v1",
        ));
        draft.dirty = true;
        draft
    }

    fn credential_key(&self) -> CredentialKey {
        let env_var = {
            let trimmed = self.api_key_env.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        };
        CredentialKey::ProviderApiKey {
            provider_id: if self.id.trim().is_empty() {
                MAGPIE_LOCAL_ID.to_owned()
            } else {
                self.id.trim().to_owned()
            },
            env_var,
        }
    }

    fn url_validation_hint(&self) -> Option<String> {
        validate_http_url("网关地址（Base URL）", &self.base_url, true)
            .err()
            .map(|e| e.to_string())
    }

    fn to_profile(&self) -> Result<ProviderProfile, String> {
        let timeout_secs: u64 = self
            .timeout_secs
            .trim()
            .parse()
            .map_err(|_| "请求超时须为 1–600 的整数秒".to_owned())?;
        let custom_headers = parse_custom_headers(&self.custom_headers)?;
        let profile = ProviderProfile {
            id: self.id.trim().to_owned(),
            name: self.name.trim().to_owned(),
            preset: self.preset,
            base_url: self.base_url.trim().trim_end_matches('/').to_owned(),
            api_key_env: {
                let t = self.api_key_env.trim();
                (!t.is_empty()).then(|| t.to_owned())
            },
            custom_headers,
            timeout_secs,
            discovered_models: self.discovered_models.clone(),
        };
        profile.validate().map_err(|e| e.to_string())?;
        Ok(profile)
    }

    fn can_save(&self) -> Result<(), String> {
        self.to_profile().map(|_| ())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SlotFormDraft {
    external: bool,
    provider_id: String,
    model: String,
    voice: String,
}

impl SlotFormDraft {
    fn from_slot(slot: CapabilitySlot, provider: &SlotProvider, fallback_provider: &str) -> Self {
        match provider {
            SlotProvider::Local => Self {
                external: false,
                provider_id: fallback_provider.to_owned(),
                model: String::new(),
                voice: if slot == CapabilitySlot::Tts {
                    DEFAULT_TTS_VOICE.to_owned()
                } else {
                    String::new()
                },
            },
            SlotProvider::External {
                provider_id,
                model,
                voice,
                ..
            } => Self {
                external: true,
                provider_id: provider_id.clone(),
                model: model.clone(),
                voice: voice.clone().unwrap_or_else(|| {
                    if slot == CapabilitySlot::Tts {
                        DEFAULT_TTS_VOICE.to_owned()
                    } else {
                        String::new()
                    }
                }),
            },
        }
    }

    fn to_slot_provider(&self, slot: CapabilitySlot) -> SlotProvider {
        if !self.external {
            return SlotProvider::Local;
        }
        let voice = if slot == CapabilitySlot::Tts {
            let v = self.voice.trim();
            Some(if v.is_empty() {
                DEFAULT_TTS_VOICE.to_owned()
            } else {
                v.to_owned()
            })
        } else {
            None
        };
        let response_format = (slot == CapabilitySlot::Tts).then(|| DEFAULT_TTS_FORMAT.to_owned());
        SlotProvider::External {
            provider_id: self.provider_id.trim().to_owned(),
            model: self.model.trim().to_owned(),
            voice,
            speed: None,
            response_format,
        }
    }
}

pub(super) fn slot_index(slot: CapabilitySlot) -> usize {
    match slot {
        CapabilitySlot::PromptEnhancement => 0,
        CapabilitySlot::Asr => 1,
        CapabilitySlot::Tts => 2,
        CapabilitySlot::Translation => 3,
    }
}

pub(super) struct ProviderSlotsState {
    notify: Arc<dyn Fn() + Send + Sync>,
    provider_draft: ProviderFormDraft,
    provider_api_key: TokenFieldState,
    provider_feedback: String,
    provider_probing: bool,
    provider_probe_message: String,
    provider_probe_rx: Option<mpsc::Receiver<(String, ProviderProbeReport)>>,
    slot_drafts: [SlotFormDraft; 4],
    slot_feedback: String,
}

impl ProviderSlotsState {
    pub(super) fn new(
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
        notify: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        let provider_draft = settings
            .providers
            .profiles
            .first()
            .map(ProviderFormDraft::from_profile)
            .unwrap_or_else(|| ProviderFormDraft {
                id: MAGPIE_LOCAL_ID.to_owned(),
                name: "Magpie 本地网关".to_owned(),
                preset: ProviderPreset::MagpieLocal,
                base_url: MAGPIE_LOCAL_BASE_URL.to_owned(),
                api_key_env: String::new(),
                custom_headers: String::new(),
                timeout_secs: DEFAULT_TIMEOUT_SECS.to_string(),
                discovered_models: Vec::new(),
                dirty: false,
            });
        let provider_api_key = TokenFieldState::new(provider_draft.credential_key(), credentials);
        let fallback_provider = provider_draft.id.clone();
        let slot_drafts = CapabilitySlot::ALL.map(|slot| {
            SlotFormDraft::from_slot(slot, settings.providers.slots.get(slot), &fallback_provider)
        });

        Self {
            notify,
            provider_draft,
            provider_api_key,
            provider_feedback: String::new(),
            provider_probing: false,
            provider_probe_message:
                "点击「拉取模型 / 测试连接」查询 GET /v1/models（默认纯本地，不自动发起网络请求）"
                    .to_owned(),
            provider_probe_rx: None,
            slot_drafts,
            slot_feedback: String::new(),
        }
    }

    pub(super) fn poll(&mut self, settings: &mut AppSettings, settings_path: &Path) {
        if let Some(rx) = &self.provider_probe_rx
            && let Ok((profile_id, report)) = rx.try_recv()
        {
            self.provider_probing = false;
            self.provider_probe_message = report.message.clone();
            if report.ok {
                if self.provider_draft.id == profile_id {
                    self.provider_draft.discovered_models = report.models.clone();
                }
                if let Some(profile) = settings.providers.profile_mut(&profile_id) {
                    profile.discovered_models = report.models.clone();
                    let _ = settings.save(settings_path);
                }
            }
            self.provider_probe_rx = None;
        }
    }

    pub(super) fn handle_api_key_token(
        &mut self,
        cmd: TokenCommand,
        credentials: &dyn CredentialStore,
    ) -> TokenView {
        apply_token_command(
            &mut self.provider_api_key,
            &mut self.provider_feedback,
            cmd,
            credentials,
            Some(EMPTY_PROVIDER_KEY_BADGE),
        )
    }

    pub(super) fn handle_command(
        &mut self,
        cmd: ProviderCommand,
        settings: &mut AppSettings,
        settings_path: &Path,
        credentials: &dyn CredentialStore,
    ) -> ProviderOutcome {
        let mut outcome = ProviderOutcome::default();
        match cmd {
            ProviderCommand::StepProfile(delta) => {
                outcome.reseed_inputs = self
                    .step_provider_profile(delta, settings, credentials)
                    .is_some();
            }
            ProviderCommand::DeleteCurrentProfile => {
                match self.delete_current_provider_profile(settings, settings_path, credentials) {
                    Ok(slots) => {
                        outcome.reseed_inputs = true;
                        outcome.changed_slots = slots;
                    }
                    Err(err) => {
                        self.provider_feedback = err;
                    }
                }
            }
            ProviderCommand::ApplyMagpiePreset => {
                self.apply_magpie_preset(credentials);
                outcome.reseed_inputs = true;
            }
            ProviderCommand::ApplyCustomPreset => {
                self.apply_custom_preset(settings, credentials);
                outcome.reseed_inputs = true;
            }
            ProviderCommand::EditId(id) => {
                self.provider_draft.id = id;
                self.provider_draft.dirty = true;
                self.sync_provider_api_key_state(credentials);
                outcome.refresh_api_key_input = true;
            }
            ProviderCommand::EditName(name) => {
                self.provider_draft.name = name;
                self.provider_draft.dirty = true;
            }
            ProviderCommand::EditBaseUrl(base_url) => {
                self.provider_draft.base_url = base_url;
                self.provider_draft.dirty = true;
            }
            ProviderCommand::EditTimeoutSecs(timeout_secs) => {
                self.provider_draft.timeout_secs = timeout_secs;
                self.provider_draft.dirty = true;
            }
            ProviderCommand::EditApiKeyEnv(api_key_env) => {
                self.provider_draft.api_key_env = api_key_env;
                self.provider_draft.dirty = true;
                self.sync_provider_api_key_state(credentials);
            }
            ProviderCommand::EditCustomHeaders(custom_headers) => {
                self.provider_draft.custom_headers = custom_headers;
                self.provider_draft.dirty = true;
            }
            ProviderCommand::SaveProfile => {
                if let Err(err) = self.save_provider_draft(settings, settings_path, credentials) {
                    self.provider_feedback = format!("保存失败：{err}");
                }
            }
            ProviderCommand::ProbeModels => {
                self.start_provider_probe(settings, credentials);
            }
            ProviderCommand::SetSlotMode { slot, external } => {
                match self.set_slot_mode(slot, external, settings, settings_path, credentials) {
                    Ok(()) => {
                        if external {
                            outcome.filled_slot_model =
                                Some((slot, self.slot_drafts[slot_index(slot)].model.clone()));
                        }
                        outcome.changed_slots.push(slot);
                    }
                    Err(err) => {
                        self.slot_feedback = format!("切换失败：{err}");
                    }
                }
            }
            ProviderCommand::SetSlotModel { slot, model } => {
                self.set_slot_model(slot, model, settings, settings_path);
            }
            ProviderCommand::SetTtsVoice(voice) => {
                self.set_tts_slot_voice(voice, settings, settings_path);
            }
            ProviderCommand::CycleSlotProvider(slot) => {
                match self.cycle_slot_provider(slot, settings, settings_path) {
                    Ok(_) => {
                        if self.is_slot_external(slot, settings) {
                            outcome.changed_slots.push(slot);
                        }
                    }
                    Err(err) => {
                        self.slot_feedback = err;
                    }
                }
            }
            ProviderCommand::UseFirstDiscoveredModel(slot) => {
                if let Some(model) = self.use_first_discovered_model(slot, settings, settings_path)
                {
                    outcome.filled_slot_model = Some((slot, model));
                } else {
                    self.slot_feedback =
                        "尚未拉取到可用模型，请先点击「拉取模型 / 测试连接」".to_owned();
                }
            }
            ProviderCommand::SwitchSlotToLocal(slot) => {
                self.switch_slot_to_local(slot, settings, settings_path);
                outcome.changed_slots.push(slot);
            }
            ProviderCommand::SaveAllSlots => {
                if let Err(err) = self.save_all_slots(settings, settings_path, credentials) {
                    self.slot_feedback = format!("保存失败：{err}");
                } else {
                    outcome
                        .changed_slots
                        .extend_from_slice(&CapabilitySlot::ALL);
                }
            }
        }
        outcome
    }

    fn next_custom_profile_id(&self, settings: &AppSettings) -> String {
        if settings.providers.profile("custom-openai").is_none() {
            return "custom-openai".to_owned();
        }
        for n in 2..=999 {
            let candidate = format!("custom-openai-{n}");
            if settings.providers.profile(&candidate).is_none() {
                return candidate;
            }
        }
        "custom-openai-extra".to_owned()
    }

    pub(super) fn apply_magpie_preset(&mut self, credentials: &dyn CredentialStore) {
        self.provider_draft = ProviderFormDraft::magpie_preset();
        self.sync_provider_api_key_state(credentials);
        self.provider_feedback =
            "已填入 Magpie 本地网关预设（http://127.0.0.1:3425/v1，允许空 API Key）".to_owned();
    }

    pub(super) fn apply_custom_preset(
        &mut self,
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
    ) {
        let next_id = self.next_custom_profile_id(settings);
        self.provider_draft = ProviderFormDraft::custom_preset_with_id(next_id);
        self.sync_provider_api_key_state(credentials);
        self.provider_feedback =
            "已填入新的自定义 OpenAI 兼容模板 · 可修改 ID、名称、Base URL 与自定义请求头并保存"
                .to_owned();
    }

    pub(super) fn select_provider_profile(
        &mut self,
        id: &str,
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
    ) -> bool {
        let Some(profile) = settings.providers.profile(id).cloned() else {
            return false;
        };
        self.provider_draft = ProviderFormDraft::from_profile(&profile);
        self.sync_provider_api_key_state(credentials);
        self.provider_feedback =
            format!("正在编辑已保存提供方：{}（{}）", profile.name, profile.id);
        true
    }

    pub(super) fn step_provider_profile(
        &mut self,
        delta: isize,
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
    ) -> Option<String> {
        let profiles = &settings.providers.profiles;
        if profiles.is_empty() {
            return None;
        }
        let current_idx = profiles
            .iter()
            .position(|p| p.id == self.provider_draft.id.trim());
        let target_idx = match current_idx {
            Some(idx) => {
                let len = profiles.len() as isize;
                ((idx as isize + delta).rem_euclid(len)) as usize
            }
            None => {
                if delta >= 0 {
                    0
                } else {
                    profiles.len() - 1
                }
            }
        };
        let target_id = profiles[target_idx].id.clone();
        self.select_provider_profile(&target_id, settings, credentials)
            .then_some(target_id)
    }

    pub(super) fn delete_current_provider_profile(
        &mut self,
        settings: &mut AppSettings,
        settings_path: &Path,
        credentials: &dyn CredentialStore,
    ) -> Result<Vec<CapabilitySlot>, String> {
        let id = self.provider_draft.id.trim().to_owned();
        if settings.providers.profile(&id).is_none() {
            return Err("当前配置尚未保存，无需删除".to_owned());
        }
        let mut reset_slots = Vec::new();
        for slot in CapabilitySlot::ALL {
            if let SlotProvider::External { provider_id, .. } = settings.providers.slots.get(slot)
                && provider_id == &id
            {
                reset_slots.push(slot);
            }
        }
        settings.providers.remove_profile(&id);
        settings.save(settings_path).map_err(|e| e.to_string())?;

        let fallback_id = settings
            .providers
            .profiles
            .first()
            .map(|p| p.id.clone())
            .unwrap_or_else(|| MAGPIE_LOCAL_ID.to_owned());
        for slot in CapabilitySlot::ALL {
            let idx = slot_index(slot);
            if self.slot_drafts[idx].provider_id == id {
                self.slot_drafts[idx].provider_id = fallback_id.clone();
            }
            if reset_slots.contains(&slot) {
                self.slot_drafts[idx].external = false;
            }
        }
        if let Some(first_id) = settings.providers.profiles.first().map(|p| p.id.clone()) {
            self.select_provider_profile(&first_id, settings, credentials);
        } else {
            self.provider_draft = ProviderFormDraft::magpie_preset();
            self.provider_draft.dirty = false;
            self.sync_provider_api_key_state(credentials);
        }
        self.provider_feedback = if reset_slots.is_empty() {
            format!("已删除外部提供方「{id}」")
        } else {
            format!("已删除外部提供方「{id}」，已将关联槽位切回本地模型")
        };
        Ok(reset_slots)
    }

    fn provider_profile_summary(&self, settings: &AppSettings) -> String {
        let profiles = &settings.providers.profiles;
        if profiles.is_empty() {
            return format!(
                "尚未保存任何外部提供方 · 当前草稿：{}",
                self.provider_draft.id.trim()
            );
        }
        match profiles
            .iter()
            .position(|p| p.id == self.provider_draft.id.trim())
        {
            Some(idx) => {
                let p = &profiles[idx];
                format!(
                    "已保存提供方 [{}/{}]：{}（{}）",
                    idx + 1,
                    profiles.len(),
                    p.name,
                    p.id
                )
            }
            None => format!(
                "新建未保存草稿（{}）· 已有 {} 个已保存配置",
                self.provider_draft.id.trim(),
                profiles.len()
            ),
        }
    }

    fn sync_provider_api_key_state(&mut self, credentials: &dyn CredentialStore) {
        self.provider_api_key =
            TokenFieldState::new(self.provider_draft.credential_key(), credentials);
    }

    pub(super) fn save_provider_draft(
        &mut self,
        settings: &mut AppSettings,
        settings_path: &Path,
        credentials: &dyn CredentialStore,
    ) -> Result<ProviderProfile, String> {
        let profile = self.provider_draft.to_profile()?;
        settings.providers.upsert_profile(profile.clone());
        settings.save(settings_path).map_err(|e| e.to_string())?;
        self.provider_draft.dirty = false;
        self.sync_provider_api_key_state(credentials);
        for draft in &mut self.slot_drafts {
            if draft.provider_id.trim().is_empty()
                || settings.providers.profile(&draft.provider_id).is_none()
            {
                draft.provider_id = profile.id.clone();
            }
        }
        self.provider_feedback =
            format!("已保存外部提供方：{}（{}）", profile.name, profile.base_url);
        Ok(profile)
    }

    pub(super) fn start_provider_probe(
        &mut self,
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
    ) -> bool {
        if self.provider_probing {
            return false;
        }
        let profile = match self.provider_draft.to_profile() {
            Ok(p) => p,
            Err(err) => {
                self.provider_probe_message = format!("配置无效：{err}");
                return false;
            }
        };
        let key = profile.credential_key();
        let resolved_key = credentials
            .resolve(&key)
            .ok()
            .and_then(|r| r.value)
            .or_else(|| {
                let draft = self.provider_api_key.draft_input.trim();
                (!draft.is_empty() && draft != "••••••••").then(|| SecretString::new(draft))
            });
        let known_secrets = credentials.known_secrets();
        let proxy_url = settings.download.normalized_proxy_url();
        let client = match OpenAiCompatibleClient::new(
            profile.clone(),
            resolved_key,
            proxy_url,
            known_secrets,
        ) {
            Ok(c) => c,
            Err(err) => {
                self.provider_probe_message = err.to_string();
                return false;
            }
        };
        let (tx, rx) = mpsc::channel();
        let notify = Arc::clone(&self.notify);
        let profile_id = profile.id.clone();
        self.provider_probing = true;
        self.provider_probe_message = format!("正在查询 {}/models…", profile.normalized_base_url());
        self.provider_probe_rx = Some(rx);

        std::thread::spawn(move || {
            let cancel = AtomicBool::new(false);
            let report = client.test_connection(&cancel);
            let _ = tx.send((profile_id, report));
            (notify)();
        });
        true
    }

    fn slot_provider_label(&self, slot: CapabilitySlot, settings: &AppSettings) -> String {
        let idx = slot_index(slot);
        let pid = self.slot_drafts[idx].provider_id.trim();
        if let Some(profile) = settings.providers.profile(pid) {
            format!("提供方：{}", profile.name)
        } else if let Some(first) = settings.providers.profiles.first() {
            format!("提供方：{}", first.name)
        } else {
            "提供方：未保存".to_owned()
        }
    }

    pub(super) fn set_slot_provider(
        &mut self,
        slot: CapabilitySlot,
        provider_id: impl Into<String>,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) -> Result<(), String> {
        let pid = provider_id.into();
        let pid_trimmed = pid.trim().to_owned();
        if settings.providers.profile(&pid_trimmed).is_none() {
            return Err(format!("找不到已保存的外部提供方「{pid_trimmed}」"));
        }
        let idx = slot_index(slot);
        self.slot_drafts[idx].provider_id = pid_trimmed.clone();
        if self.slot_drafts[idx].external {
            self.commit_slot(slot, settings, settings_path)?;
        } else if let Some(profile) = settings.providers.profile(&pid_trimmed) {
            self.slot_feedback = format!(
                "{}已绑定外部提供方：{}（切至「外部网关」后生效）",
                slot.display_name(),
                profile.name
            );
        }
        Ok(())
    }

    fn cycle_slot_provider(
        &mut self,
        slot: CapabilitySlot,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) -> Result<String, String> {
        let profiles = &settings.providers.profiles;
        if profiles.is_empty() {
            return Err("请先保存至少一个外部提供方配置".to_owned());
        }
        let idx = slot_index(slot);
        let current = self.slot_drafts[idx].provider_id.trim();
        let next_pos = profiles
            .iter()
            .position(|p| p.id == current)
            .map(|pos| (pos + 1) % profiles.len())
            .unwrap_or(0);
        let next_id = profiles[next_pos].id.clone();
        self.set_slot_provider(slot, next_id.clone(), settings, settings_path)?;
        Ok(next_id)
    }

    pub(super) fn set_slot_mode(
        &mut self,
        slot: CapabilitySlot,
        external: bool,
        settings: &mut AppSettings,
        settings_path: &Path,
        credentials: &dyn CredentialStore,
    ) -> Result<(), String> {
        let idx = slot_index(slot);
        if external {
            let target_provider_id = if settings
                .providers
                .profile(&self.slot_drafts[idx].provider_id)
                .is_some()
            {
                self.slot_drafts[idx].provider_id.clone()
            } else if settings
                .providers
                .profile(self.provider_draft.id.trim())
                .is_some()
            {
                self.provider_draft.id.trim().to_owned()
            } else if let Some(first) = settings.providers.profiles.first() {
                first.id.clone()
            } else {
                let saved = self.save_provider_draft(settings, settings_path, credentials)?;
                saved.id
            };
            self.slot_drafts[idx].provider_id = target_provider_id.clone();
            if self.slot_drafts[idx].model.trim().is_empty() {
                let first_model = settings
                    .providers
                    .profile(&target_provider_id)
                    .and_then(|p| p.discovered_models.first().cloned())
                    .or_else(|| self.provider_draft.discovered_models.first().cloned());
                if let Some(first_model) = first_model {
                    self.slot_drafts[idx].model = first_model;
                }
            }
        }
        self.slot_drafts[idx].external = external;
        self.commit_slot(slot, settings, settings_path)
    }

    pub(super) fn set_slot_model(
        &mut self,
        slot: CapabilitySlot,
        model: String,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) {
        let idx = slot_index(slot);
        self.slot_drafts[idx].model = model;
        if self.slot_drafts[idx].external {
            let _ = self.commit_slot(slot, settings, settings_path);
        }
    }

    pub(super) fn set_tts_slot_voice(
        &mut self,
        voice: String,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) {
        let idx = slot_index(CapabilitySlot::Tts);
        self.slot_drafts[idx].voice = voice;
        if self.slot_drafts[idx].external {
            let _ = self.commit_slot(CapabilitySlot::Tts, settings, settings_path);
        }
    }

    fn use_first_discovered_model(
        &mut self,
        slot: CapabilitySlot,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) -> Option<String> {
        let idx = slot_index(slot);
        let bound_id = self.slot_drafts[idx].provider_id.clone();
        let first = settings
            .providers
            .profile(&bound_id)
            .and_then(|p| p.discovered_models.first().cloned())
            .or_else(|| self.provider_draft.discovered_models.first().cloned())
            .or_else(|| {
                settings
                    .providers
                    .profiles
                    .iter()
                    .find_map(|p| p.discovered_models.first().cloned())
            })?;
        self.slot_drafts[idx].model = first.clone();
        if self.slot_drafts[idx].external {
            let _ = self.commit_slot(slot, settings, settings_path);
        }
        Some(first)
    }

    pub(super) fn switch_slot_to_local(
        &mut self,
        slot: CapabilitySlot,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) {
        let idx = slot_index(slot);
        self.slot_drafts[idx].external = false;
        let _ = self.commit_slot(slot, settings, settings_path);
    }

    fn commit_slot(
        &mut self,
        slot: CapabilitySlot,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) -> Result<(), String> {
        let idx = slot_index(slot);
        let provider = self.slot_drafts[idx].to_slot_provider(slot);
        settings.providers.slots.set(slot, provider);
        settings.save(settings_path).map_err(|e| e.to_string())?;
        self.slot_feedback = format!(
            "{}已设为：{}",
            slot.display_name(),
            self.slot_badge(slot, settings)
        );
        Ok(())
    }

    fn save_all_slots(
        &mut self,
        settings: &mut AppSettings,
        settings_path: &Path,
        credentials: &dyn CredentialStore,
    ) -> Result<(), String> {
        for slot in CapabilitySlot::ALL {
            let idx = slot_index(slot);
            if self.slot_drafts[idx].external
                && settings
                    .providers
                    .profile(&self.slot_drafts[idx].provider_id)
                    .is_none()
            {
                let saved = self.save_provider_draft(settings, settings_path, credentials)?;
                self.slot_drafts[idx].provider_id = saved.id;
            }
            let provider = self.slot_drafts[idx].to_slot_provider(slot);
            settings.providers.slots.set(slot, provider);
        }
        settings.save(settings_path).map_err(|e| e.to_string())?;
        self.slot_feedback = "已保存全部 4 个能力槽位路由配置".to_owned();
        Ok(())
    }

    pub(super) fn is_slot_external(&self, slot: CapabilitySlot, settings: &AppSettings) -> bool {
        settings.providers.slots.get(slot).is_external()
    }

    pub(super) fn slot_badge(&self, slot: CapabilitySlot, settings: &AppSettings) -> String {
        settings.providers.active_badge(slot)
    }

    pub(super) fn resolve_slot_external(
        &self,
        slot: CapabilitySlot,
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
    ) -> Result<Option<ExternalProviderTarget>, ProviderError> {
        settings.providers.resolve_external_target(
            slot,
            credentials,
            settings.download.normalized_proxy_url(),
        )
    }

    pub(super) fn form_view(&self, credentials: &dyn CredentialStore) -> ProviderFormView {
        ProviderFormView {
            id: self.provider_draft.id.clone(),
            name: self.provider_draft.name.clone(),
            base_url: self.provider_draft.base_url.clone(),
            timeout_secs: self.provider_draft.timeout_secs.clone(),
            api_key_env: self.provider_draft.api_key_env.clone(),
            custom_headers: self.provider_draft.custom_headers.clone(),
            api_key: self
                .provider_api_key
                .to_view(credentials, Some(EMPTY_PROVIDER_KEY_BADGE)),
            slot_models: CapabilitySlot::ALL
                .map(|slot| self.slot_drafts[slot_index(slot)].model.clone()),
            tts_voice: self.slot_drafts[slot_index(CapabilitySlot::Tts)]
                .voice
                .clone(),
        }
    }

    pub(super) fn providers_view(
        &self,
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
    ) -> ProvidersView {
        let draft = &self.provider_draft;
        let saved_count = settings.providers.profiles.len();
        let current_is_saved = settings.providers.profile(draft.id.trim()).is_some();
        let can_switch_profile = saved_count > 1 || (saved_count > 0 && !current_is_saved);
        let url_hint = draft.url_validation_hint().unwrap_or_else(|| {
            "默认 Magpie 本地网关为 http://127.0.0.1:3425/v1（允许空 API Key），也可填写任意 OpenAI 兼容网关。".to_owned()
        });
        let save_check = draft.can_save();
        let save_status = if let Err(ref reason) = save_check {
            format!("无法保存：{reason}")
        } else if !self.provider_feedback.is_empty() {
            self.provider_feedback.clone()
        } else if draft.dirty {
            "有未保存的网关配置 · 可先「拉取模型 / 测试连接」或「保存提供方」".to_owned()
        } else {
            format!("已配置 {saved_count} 个外部提供方")
        };
        let models_summary = if draft.discovered_models.is_empty() {
            "尚未拉取模型列表 · 点击「拉取模型 / 测试连接」从 GET /v1/models 自动发现".to_owned()
        } else {
            let preview: Vec<&str> = draft
                .discovered_models
                .iter()
                .take(8)
                .map(String::as_str)
                .collect();
            format!(
                "已发现 {} 个模型：{}{}",
                draft.discovered_models.len(),
                preview.join("、"),
                if draft.discovered_models.len() > 8 {
                    "…"
                } else {
                    ""
                }
            )
        };
        let any_models = !draft.discovered_models.is_empty()
            || settings
                .providers
                .profiles
                .iter()
                .any(|p| !p.discovered_models.is_empty());
        let slots = CapabilitySlot::ALL.map(|slot| SlotRowView {
            external: self.is_slot_external(slot, settings),
            badge: self.slot_badge(slot, settings),
            provider_label: self.slot_provider_label(slot, settings),
        });
        let slot_status = if self.slot_feedback.is_empty() {
            "4 个能力槽位互不干扰，修改后立即生效并保存到 app-settings.json。".to_owned()
        } else {
            self.slot_feedback.clone()
        };
        ProvidersView {
            profile_summary: self.provider_profile_summary(settings),
            can_switch_profile,
            current_is_saved,
            saved_count,
            url_hint,
            api_key: self
                .provider_api_key
                .to_view(credentials, Some(EMPTY_PROVIDER_KEY_BADGE)),
            can_save: save_check.is_ok(),
            probing: self.provider_probing,
            save_status,
            probe_status: self.provider_probe_message.clone(),
            models_summary,
            any_models,
            slots,
            slot_status,
        }
    }

    #[cfg(test)]
    pub(super) fn provider_draft(&self) -> &ProviderFormDraft {
        &self.provider_draft
    }

    #[cfg(test)]
    pub(super) fn provider_draft_mut(&mut self) -> &mut ProviderFormDraft {
        &mut self.provider_draft
    }

    #[cfg(test)]
    pub(super) fn provider_probing(&self) -> bool {
        self.provider_probing
    }

    #[cfg(test)]
    pub(super) fn provider_probe_message(&self) -> &str {
        &self.provider_probe_message
    }
}
