//! Internal state machine for the 9 managed checkpoints: directory tracking,
//! local readiness inspection, download lifecycle, route/proxy drafts,
//! connectivity probing, and HF/ModelScope credential summaries.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use omni_hub::catalog::{
    CheckpointCatalog, CheckpointId, MUSIC_CHECKPOINTS, ReadinessReport, format_bytes,
    inspect_readiness,
};
use omni_hub::config::{
    AppSettings, DownloadRoute, DownloadSettings, DownloadSource, HfFallbackPolicy,
    validate_http_url,
};
use omni_hub::credentials::{CredentialKey, CredentialStore, EnvLookup};
use omni_hub::download::{
    ConnectivityReport, DownloadError, DownloadEvent, DownloadManager, DownloadOptions,
    ErrorCategory, clean_part_files, probe_connectivity, resolve_route,
};

use super::{
    CheckpointRowView, DownloadCommand, DownloadsView, FallbackPreset, RecoveryCardModel,
    RoutePreset, TokenCommand, TokenFieldState, TokenView,
};
use crate::model_location;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum CheckpointLifecycle {
    NotDownloaded {
        report: ReadinessReport,
    },
    Queued,
    Listing {
        route_label: String,
    },
    Downloading {
        file: String,
        completed_files: usize,
        total_files: usize,
        downloaded_bytes: u64,
        total_bytes: u64,
        bytes_per_sec: f64,
    },
    Verifying {
        file: String,
    },
    Paused {
        downloaded_bytes: u64,
        total_bytes: u64,
    },
    Ready,
    Failed {
        error: DownloadError,
        hint: String,
        can_switch_hf: bool,
        can_clean_retry: bool,
    },
}

impl CheckpointLifecycle {
    pub(super) fn is_active(&self) -> bool {
        matches!(
            self,
            Self::Queued | Self::Listing { .. } | Self::Downloading { .. } | Self::Verifying { .. }
        )
    }

    pub(super) fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }

    fn progress_fraction(&self) -> f64 {
        match self {
            Self::Downloading {
                downloaded_bytes,
                total_bytes,
                completed_files,
                total_files,
                ..
            } => {
                if *total_bytes > 0 {
                    (*downloaded_bytes as f64 / *total_bytes as f64).clamp(0.0, 1.0)
                } else if *total_files > 0 {
                    (*completed_files as f64 / *total_files as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            Self::Verifying { .. } | Self::Ready => 1.0,
            Self::Paused {
                downloaded_bytes,
                total_bytes,
            } if *total_bytes > 0 => {
                (*downloaded_bytes as f64 / *total_bytes as f64).clamp(0.0, 1.0)
            }
            _ => 0.0,
        }
    }

    fn status_badge(&self) -> String {
        match self {
            Self::NotDownloaded { .. } => "未下载".to_owned(),
            Self::Queued => "排队中…".to_owned(),
            Self::Listing { .. } => "读取文件清单…".to_owned(),
            Self::Downloading {
                file,
                completed_files,
                total_files,
                downloaded_bytes,
                total_bytes,
                bytes_per_sec,
            } => {
                let pct = if *total_bytes > 0 {
                    (*downloaded_bytes as f64 * 100.0 / *total_bytes as f64).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                format!(
                    "下载中 {pct:.0}% · {}/{} 文件 · {}/{} · {}/s · {file}",
                    completed_files,
                    total_files,
                    format_bytes(*downloaded_bytes),
                    format_bytes(*total_bytes),
                    format_bytes(*bytes_per_sec as u64),
                )
            }
            Self::Verifying { file } => format!("校验中：{file}"),
            Self::Paused {
                downloaded_bytes,
                total_bytes,
            } => format!(
                "已暂停（{}/{}，可断点续传）",
                format_bytes(*downloaded_bytes),
                format_bytes(*total_bytes)
            ),
            Self::Ready => "已就绪".to_owned(),
            Self::Failed { error, .. } => format!("失败：{error}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RouteFormDraft {
    pub(super) route_preset: RoutePreset,
    pub(super) fallback_preset: FallbackPreset,
    pub(super) mirror_url: String,
    pub(super) proxy_url: String,
    pub(super) dirty: bool,
}

impl RouteFormDraft {
    fn from_settings(settings: &DownloadSettings) -> Self {
        let route_preset = match &settings.route {
            DownloadRoute::Auto => RoutePreset::Auto,
            DownloadRoute::ModelScope => RoutePreset::ModelScope,
            DownloadRoute::HuggingFace => RoutePreset::HuggingFace,
            DownloadRoute::CustomMirror { .. } => RoutePreset::CustomMirror,
        };
        let fallback_preset = match &settings.hf_fallback {
            HfFallbackPolicy::Prompt => FallbackPreset::Prompt,
            HfFallbackPolicy::UseHuggingFace => FallbackPreset::UseHuggingFace,
            HfFallbackPolicy::UseCustomMirror { .. } => FallbackPreset::UseCustomMirror,
        };
        let mirror_url = match &settings.route {
            DownloadRoute::CustomMirror { base_url } if !base_url.trim().is_empty() => {
                base_url.clone()
            }
            _ => settings.custom_mirror_url.clone(),
        };
        Self {
            route_preset,
            fallback_preset,
            mirror_url,
            proxy_url: settings.proxy_url.clone(),
            dirty: false,
        }
    }

    fn to_download_settings(&self, max_concurrency: usize) -> DownloadSettings {
        let route = match self.route_preset {
            RoutePreset::Auto => DownloadRoute::Auto,
            RoutePreset::ModelScope => DownloadRoute::ModelScope,
            RoutePreset::HuggingFace => DownloadRoute::HuggingFace,
            RoutePreset::CustomMirror => DownloadRoute::CustomMirror {
                base_url: self.mirror_url.trim().to_owned(),
            },
        };
        let hf_fallback = match self.fallback_preset {
            FallbackPreset::Prompt => HfFallbackPolicy::Prompt,
            FallbackPreset::UseHuggingFace => HfFallbackPolicy::UseHuggingFace,
            FallbackPreset::UseCustomMirror => HfFallbackPolicy::UseCustomMirror {
                base_url: self.mirror_url.trim().to_owned(),
            },
        };
        DownloadSettings {
            route,
            custom_mirror_url: self.mirror_url.trim().to_owned(),
            proxy_url: self.proxy_url.trim().to_owned(),
            hf_fallback,
            max_concurrency,
        }
    }

    fn mirror_validation_hint(&self) -> Option<String> {
        let required = self.route_preset == RoutePreset::CustomMirror
            || self.fallback_preset == FallbackPreset::UseCustomMirror;
        validate_http_url("自定义镜像地址", &self.mirror_url, required)
            .err()
            .map(|e| e.to_string())
    }

    fn proxy_validation_hint(&self) -> Option<String> {
        if self.proxy_url.trim().is_empty() {
            return None;
        }
        validate_http_url("HTTP(S) 代理地址", &self.proxy_url, false)
            .err()
            .map(|e| e.to_string())
    }

    fn can_save(&self) -> Result<(), String> {
        if let Some(err) = self.mirror_validation_hint() {
            return Err(err);
        }
        if let Some(err) = self.proxy_validation_hint() {
            return Err(err);
        }
        Ok(())
    }
}

pub(super) struct CheckpointDownloadsState {
    root: PathBuf,
    env: Arc<dyn EnvLookup>,
    manager: DownloadManager,
    options: DownloadOptions,
    notify: Arc<dyn Fn() + Send + Sync>,
    directories: BTreeMap<CheckpointId, PathBuf>,
    lifecycles: BTreeMap<CheckpointId, CheckpointLifecycle>,
    notices: BTreeMap<CheckpointId, String>,
    route_overrides: BTreeMap<CheckpointId, DownloadRoute>,
    route_draft: RouteFormDraft,
    route_feedback: String,
    hf_token: TokenFieldState,
    ms_token: TokenFieldState,
    token_feedback: String,
    connectivity_testing: bool,
    connectivity_message: String,
    probe_rx: Option<mpsc::Receiver<ConnectivityReport>>,
}

impl CheckpointDownloadsState {
    pub(super) fn new(
        root: PathBuf,
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
        env: Arc<dyn EnvLookup>,
        options: DownloadOptions,
        notify: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        let notify_for_mgr = Arc::clone(&notify);
        let manager = DownloadManager::new(move || (notify_for_mgr)());

        let mut directories = BTreeMap::new();
        for desc in CheckpointCatalog::all() {
            let dir = model_location::resolve_directory(desc.id, &root, settings, env.as_ref());
            directories.insert(desc.id, dir);
        }

        let route_draft = RouteFormDraft::from_settings(&settings.download);
        let hf_token = TokenFieldState::new(CredentialKey::HfToken, credentials);
        let ms_token = TokenFieldState::new(CredentialKey::ModelScopeToken, credentials);

        let mut state = Self {
            root,
            env,
            manager,
            options,
            notify,
            directories,
            lifecycles: BTreeMap::new(),
            notices: BTreeMap::new(),
            route_overrides: BTreeMap::new(),
            route_draft,
            route_feedback: String::new(),
            hf_token,
            ms_token,
            token_feedback: String::new(),
            connectivity_testing: false,
            connectivity_message: "点击「测试连接」验证当前线路与 Token（不下载模型权重）"
                .to_owned(),
            probe_rx: None,
        };
        state.refresh_all_readiness();
        state
    }

    pub(super) fn directory(&self, id: CheckpointId) -> PathBuf {
        self.directories
            .get(&id)
            .cloned()
            .unwrap_or_else(|| self.root.join(id.descriptor().default_rel_dir))
    }

    pub(super) fn music_models_root(&self, settings: &AppSettings) -> PathBuf {
        model_location::resolve_music_root(&self.root, settings, self.env.as_ref())
    }

    /// Update in-memory directory tracking and refresh local readiness without
    /// writing to disk (used before a newly selected directory has been loaded).
    pub(super) fn set_directory(&mut self, id: CheckpointId, dir: PathBuf) {
        self.directories.insert(id, dir);
        self.refresh_readiness(id);
    }

    pub(super) fn save_chosen_directory(
        &mut self,
        id: CheckpointId,
        dir: PathBuf,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) {
        self.directories.insert(id, dir.clone());
        settings.model_directories.insert(id.slug().to_owned(), dir);
        let _ = settings.save(settings_path);
        self.refresh_readiness(id);
    }

    pub(super) fn remember_directory(
        &mut self,
        id: CheckpointId,
        dir: &Path,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) -> Result<(), String> {
        let canonical = model_location::remember_checkpoint(
            id,
            dir,
            settings,
            settings_path,
            self.env.as_ref(),
        )?;
        self.directories.insert(id, canonical);
        self.refresh_readiness(id);
        Ok(())
    }

    pub(super) fn remember_music_root(
        &mut self,
        root: &Path,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) -> Result<(), String> {
        let canonical =
            model_location::remember_music_root(root, settings, settings_path, self.env.as_ref())?;
        for id in MUSIC_CHECKPOINTS {
            self.directories
                .insert(id, canonical.join(id.descriptor().dir_name()));
            self.refresh_readiness(id);
        }
        Ok(())
    }

    pub(super) fn refresh_all_readiness(&mut self) {
        for id in CheckpointId::ALL {
            self.refresh_readiness(id);
        }
    }

    pub(super) fn refresh_readiness(&mut self, id: CheckpointId) {
        if self.lifecycles.get(&id).is_some_and(|l| l.is_active()) {
            return;
        }
        let dir = self.directory(id);
        let report = inspect_readiness(id, &dir);
        let next = if report.ready {
            CheckpointLifecycle::Ready
        } else {
            CheckpointLifecycle::NotDownloaded { report }
        };
        self.lifecycles.insert(id, next);
    }

    pub(super) fn lifecycle(&self, id: CheckpointId) -> &CheckpointLifecycle {
        self.lifecycles
            .get(&id)
            .expect("all checkpoints initialized in lifecycles")
    }

    pub(super) fn is_ready(&self, id: CheckpointId) -> bool {
        self.lifecycle(id).is_ready()
    }

    pub(super) fn active_download_summary(&self) -> Option<String> {
        for id in CheckpointId::ALL {
            let lc = self.lifecycle(id);
            if lc.is_active() {
                return Some(format!(
                    "后台下载中：{} · {}",
                    id.descriptor().display_name,
                    lc.status_badge()
                ));
            }
        }
        None
    }

    pub(super) fn handle_command(
        &mut self,
        cmd: DownloadCommand,
        settings: &mut AppSettings,
        settings_path: &Path,
        credentials: &Arc<dyn CredentialStore>,
    ) {
        match cmd {
            DownloadCommand::EditMirrorUrl(url) => {
                self.route_draft.mirror_url = url;
                self.route_draft.dirty = true;
            }
            DownloadCommand::EditProxyUrl(url) => {
                self.route_draft.proxy_url = url;
                self.route_draft.dirty = true;
            }
            DownloadCommand::SelectRoute(preset) => {
                self.route_draft.route_preset = preset;
                self.route_draft.dirty = true;
            }
            DownloadCommand::SelectFallback(preset) => {
                self.route_draft.fallback_preset = preset;
                self.route_draft.dirty = true;
            }
            DownloadCommand::SaveRoute => {
                if let Err(err) = self.save_route_draft(settings, settings_path) {
                    self.route_feedback = format!("保存失败：{err}");
                }
            }
            DownloadCommand::TestConnectivity => {
                self.start_connectivity_test(settings, credentials);
            }
            DownloadCommand::TriggerPrimary(id) => {
                self.trigger_primary(id, settings, credentials);
            }
            DownloadCommand::Pause(id) => {
                self.manager.pause(id);
            }
            DownloadCommand::Cancel(id) => {
                self.manager.cancel(id);
            }
            DownloadCommand::RefreshReadiness(id) => {
                self.refresh_readiness(id);
            }
            DownloadCommand::RefreshAllReadiness => {
                self.refresh_all_readiness();
            }
            DownloadCommand::SaveChosenDirectory { id, directory } => {
                self.save_chosen_directory(id, directory, settings, settings_path);
            }
        }
    }

    pub(super) fn handle_hf_token(
        &mut self,
        cmd: TokenCommand,
        credentials: &dyn CredentialStore,
    ) -> TokenView {
        apply_token_command(
            &mut self.hf_token,
            &mut self.token_feedback,
            cmd,
            credentials,
            None,
        )
    }

    pub(super) fn handle_ms_token(
        &mut self,
        cmd: TokenCommand,
        credentials: &dyn CredentialStore,
    ) -> TokenView {
        apply_token_command(
            &mut self.ms_token,
            &mut self.token_feedback,
            cmd,
            credentials,
            None,
        )
    }

    pub(super) fn save_route_draft(
        &mut self,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) -> Result<(), String> {
        self.route_draft.can_save()?;
        let next = self
            .route_draft
            .to_download_settings(settings.download.effective_max_concurrency());
        settings.download = next;
        settings.save(settings_path).map_err(|e| e.to_string())?;
        self.route_draft.dirty = false;
        self.route_feedback = format!(
            "已保存线路配置：{}",
            settings.download.route.display_label()
        );
        Ok(())
    }

    /// Start an async connectivity probe using the *current unsaved draft* so
    /// testing never discards or overwrites user form input.
    pub(super) fn start_connectivity_test(
        &mut self,
        settings: &AppSettings,
        credentials: &Arc<dyn CredentialStore>,
    ) -> bool {
        if self.connectivity_testing {
            return false;
        }
        let draft_settings = self
            .route_draft
            .to_download_settings(settings.download.effective_max_concurrency());
        if let Err(err) = draft_settings.validate() {
            self.connectivity_message = format!("配置无效：{err}");
            return false;
        }
        let (tx, rx) = mpsc::channel();
        let store = Arc::clone(credentials);
        let options = self.options.clone();
        let notify = Arc::clone(&self.notify);
        self.connectivity_testing = true;
        self.connectivity_message =
            format!("正在测试连接（{}）…", draft_settings.route.display_label());
        self.probe_rx = Some(rx);

        std::thread::spawn(move || {
            let report = probe_connectivity(&draft_settings, store.as_ref(), &options);
            let _ = tx.send(report);
            (notify)();
        });
        true
    }

    fn trigger_primary(
        &mut self,
        id: CheckpointId,
        settings: &AppSettings,
        credentials: &Arc<dyn CredentialStore>,
    ) {
        let lc = self.lifecycle(id).clone();
        match lc {
            CheckpointLifecycle::Failed {
                can_switch_hf: true,
                ..
            } => {
                let _ = self.download_via_hf_fallback(id, settings, credentials);
            }
            CheckpointLifecycle::Failed {
                can_clean_retry: true,
                ..
            } => {
                let _ = self.clean_and_redownload(id, settings, credentials);
            }
            CheckpointLifecycle::Ready => {}
            _ => {
                let _ = self.start_download(id, None, settings, credentials);
            }
        }
    }

    /// Start downloading a checkpoint. Prevents duplicate submissions and
    /// surfaces source asymmetry explicitly without issuing bogus ModelScope URLs.
    pub(super) fn start_download(
        &mut self,
        id: CheckpointId,
        explicit_route_override: Option<DownloadRoute>,
        settings: &AppSettings,
        credentials: &Arc<dyn CredentialStore>,
    ) -> Result<(), DownloadError> {
        if self.lifecycle(id).is_active() || self.manager.is_active(id) {
            return Err(DownloadError::AlreadyActive);
        }

        let desc = id.descriptor();
        let mut effective = self
            .route_draft
            .to_download_settings(settings.download.effective_max_concurrency());
        let chosen_override = explicit_route_override.or_else(|| {
            matches!(self.lifecycle(id), CheckpointLifecycle::Paused { .. })
                .then(|| self.route_overrides.get(&id).cloned())
                .flatten()
        });
        if let Some(route) = chosen_override.clone() {
            effective.route = route;
        }

        // Pre-validate route resolution synchronously so UI immediately shows
        // source-asymmetry notices without spawning a doomed thread.
        if let Err(err) = resolve_route(desc, &effective, &self.options.overrides) {
            let can_switch_hf = matches!(
                &err,
                DownloadError::SourceUnavailableOnRoute {
                    available_sources,
                    ..
                } if available_sources.contains(&DownloadSource::HuggingFace)
            );
            let hint = err.user_hint();
            self.lifecycles.insert(
                id,
                CheckpointLifecycle::Failed {
                    error: err.clone(),
                    hint,
                    can_switch_hf,
                    can_clean_retry: false,
                },
            );
            return Err(err);
        }

        let target_dir = self.directory(id);
        self.notices.remove(&id);
        if let Some(route) = chosen_override {
            self.route_overrides.insert(id, route);
        } else {
            self.route_overrides.remove(&id);
        }
        self.lifecycles.insert(id, CheckpointLifecycle::Queued);
        match self.manager.start_download(
            id,
            target_dir,
            effective,
            Arc::clone(credentials),
            self.options.clone(),
        ) {
            Ok(_) => Ok(()),
            Err(err) => {
                let hint = err.user_hint();
                self.lifecycles.insert(
                    id,
                    CheckpointLifecycle::Failed {
                        error: err.clone(),
                        hint,
                        can_switch_hf: false,
                        can_clean_retry: false,
                    },
                );
                Err(err)
            }
        }
    }

    pub(super) fn download_via_hf_fallback(
        &mut self,
        id: CheckpointId,
        settings: &AppSettings,
        credentials: &Arc<dyn CredentialStore>,
    ) -> Result<(), DownloadError> {
        let override_route = if !self.route_draft.mirror_url.trim().is_empty()
            && validate_http_url("自定义镜像地址", &self.route_draft.mirror_url, false).is_ok()
        {
            DownloadRoute::CustomMirror {
                base_url: self.route_draft.mirror_url.trim().to_owned(),
            }
        } else {
            DownloadRoute::HuggingFace
        };
        self.start_download(id, Some(override_route), settings, credentials)
    }

    pub(super) fn clean_and_redownload(
        &mut self,
        id: CheckpointId,
        settings: &AppSettings,
        credentials: &Arc<dyn CredentialStore>,
    ) -> Result<(), DownloadError> {
        let dir = self.directory(id);
        let _ = clean_part_files(&dir);
        self.start_download(id, None, settings, credentials)
    }

    pub(super) fn poll(
        &mut self,
        settings: &mut AppSettings,
        settings_path: &Path,
    ) -> Vec<CheckpointId> {
        if let Some(rx) = &self.probe_rx
            && let Ok(report) = rx.try_recv()
        {
            self.connectivity_testing = false;
            self.connectivity_message = report.message;
            self.probe_rx = None;
        }

        let mut newly_ready = Vec::new();
        while let Ok(event) = self.manager.events.try_recv() {
            match event {
                DownloadEvent::Queued { checkpoint } => {
                    self.lifecycles
                        .insert(checkpoint, CheckpointLifecycle::Queued);
                }
                DownloadEvent::Listing {
                    checkpoint,
                    route_label,
                } => {
                    self.lifecycles
                        .insert(checkpoint, CheckpointLifecycle::Listing { route_label });
                }
                DownloadEvent::Notice {
                    checkpoint,
                    message,
                } => {
                    self.notices.insert(checkpoint, message);
                }
                DownloadEvent::Progress(p) => {
                    self.lifecycles.insert(
                        p.checkpoint,
                        CheckpointLifecycle::Downloading {
                            file: p.current_file,
                            completed_files: p.completed_files,
                            total_files: p.total_files,
                            downloaded_bytes: p.downloaded_bytes,
                            total_bytes: p.total_bytes,
                            bytes_per_sec: p.bytes_per_sec,
                        },
                    );
                }
                DownloadEvent::Verifying { checkpoint, file } => {
                    self.lifecycles
                        .insert(checkpoint, CheckpointLifecycle::Verifying { file });
                }
                DownloadEvent::Ready {
                    checkpoint,
                    directory,
                    ..
                } => {
                    self.route_overrides.remove(&checkpoint);
                    self.directories.insert(checkpoint, directory.clone());
                    settings
                        .model_directories
                        .insert(checkpoint.slug().to_owned(), directory);
                    let _ = settings.save(settings_path);
                    self.lifecycles
                        .insert(checkpoint, CheckpointLifecycle::Ready);
                    newly_ready.push(checkpoint);
                }
                DownloadEvent::Paused { checkpoint } => {
                    let (downloaded, total) = match self.lifecycles.get(&checkpoint) {
                        Some(CheckpointLifecycle::Downloading {
                            downloaded_bytes,
                            total_bytes,
                            ..
                        }) => (*downloaded_bytes, *total_bytes),
                        _ => (0, 0),
                    };
                    self.lifecycles.insert(
                        checkpoint,
                        CheckpointLifecycle::Paused {
                            downloaded_bytes: downloaded,
                            total_bytes: total,
                        },
                    );
                }
                DownloadEvent::Cancelled { checkpoint } => {
                    self.route_overrides.remove(&checkpoint);
                    self.refresh_readiness(checkpoint);
                }
                DownloadEvent::Failed { checkpoint, error } => {
                    let can_switch_hf = matches!(
                        &error,
                        DownloadError::SourceUnavailableOnRoute {
                            available_sources,
                            ..
                        } if available_sources.contains(&DownloadSource::HuggingFace)
                    );
                    let can_clean_retry = matches!(error.category(), ErrorCategory::Verification)
                        && !matches!(error, DownloadError::TruncatedBody { .. });
                    let hint = error.user_hint();
                    self.lifecycles.insert(
                        checkpoint,
                        CheckpointLifecycle::Failed {
                            error,
                            hint,
                            can_switch_hf,
                            can_clean_retry,
                        },
                    );
                }
            }
        }
        newly_ready
    }

    pub(super) fn recovery_card(
        &self,
        id: CheckpointId,
        force_show_when_missing: bool,
        load_error: Option<&str>,
        settings: &AppSettings,
    ) -> RecoveryCardModel {
        let desc = id.descriptor();
        let lc = self.lifecycle(id);
        let effective_download = self
            .route_draft
            .to_download_settings(settings.download.effective_max_concurrency());
        let resolved_target =
            resolve_route(desc, &effective_download, &self.options.overrides).ok();
        let route_label = resolved_target
            .as_ref()
            .map(|r| r.target_display())
            .unwrap_or_else(|| effective_download.route.display_label());

        let visible = if load_error.is_some() {
            true
        } else {
            match lc {
                CheckpointLifecycle::Ready => false,
                CheckpointLifecycle::NotDownloaded { .. } => force_show_when_missing,
                _ => true,
            }
        };

        let missing_summary = if let Some(err) = load_error {
            format!("模型校验/加载失败：{err}")
        } else {
            match lc {
                CheckpointLifecycle::NotDownloaded { report } => report.summary(),
                _ => inspect_readiness(id, &self.directory(id)).summary(),
            }
        };

        let info_text = format!(
            "{}（约 {} · {}）· 当前线路：{route_label} · {missing_summary}",
            desc.display_name,
            desc.formatted_size(),
            desc.source_badge()
        );

        let (hint_text, download_button_text, download_enabled) = if !desc.is_auto_downloadable() {
            (
                format!(
                    "该模型尚未锁定自动下载版本（不可一键下载）。请从 {} 下载后点击「选择本地目录…」。",
                    desc.manual_url.unwrap_or("官方仓库")
                ),
                "暂不支持自动下载".to_owned(),
                false,
            )
        } else {
            match lc {
                CheckpointLifecycle::Downloading { .. }
                | CheckpointLifecycle::Queued
                | CheckpointLifecycle::Listing { .. }
                | CheckpointLifecycle::Verifying { .. } => {
                    let notice = self
                        .notices
                        .get(&id)
                        .map(|n| format!("{n} · "))
                        .unwrap_or_default();
                    (
                        format!("{notice}{}", lc.status_badge()),
                        "下载中…".to_owned(),
                        false,
                    )
                }
                CheckpointLifecycle::Paused { .. } => {
                    (lc.status_badge(), "继续下载".to_owned(), true)
                }
                CheckpointLifecycle::Failed {
                    hint,
                    can_switch_hf,
                    can_clean_retry,
                    ..
                } => {
                    let btn = if *can_switch_hf {
                        "改用 HF/镜像下载"
                    } else if *can_clean_retry {
                        "清理并重新下载"
                    } else {
                        "重试下载"
                    };
                    (hint.clone(), btn.to_owned(), true)
                }
                CheckpointLifecycle::NotDownloaded { .. } => {
                    if self.route_draft.route_preset == RoutePreset::ModelScope && desc.is_hf_only()
                    {
                        let fallback_note = match self.route_draft.fallback_preset {
                            FallbackPreset::Prompt => {
                                "提示：该模型仅发布于 Hugging Face，当前魔搭线路将提示切换。"
                            }
                            FallbackPreset::UseHuggingFace => {
                                "提示：该模型仅发布于 Hugging Face，将按设置自动走 HF 官方线路。"
                            }
                            FallbackPreset::UseCustomMirror => {
                                "提示：该模型仅发布于 Hugging Face，将按设置自动走自定义镜像。"
                            }
                        };
                        (fallback_note.to_owned(), "一键下载".to_owned(), true)
                    } else if let Some(resolved) = &resolved_target {
                        (
                            format!(
                                "{} · 支持断点续传与 SHA256 校验，后台下载不阻塞其他工作台。",
                                resolved.pre_download_label()
                            ),
                            "一键下载".to_owned(),
                            true,
                        )
                    } else {
                        (
                            "支持断点续传与 SHA256 校验，后台下载不阻塞其他工作台。".to_owned(),
                            "一键下载".to_owned(),
                            true,
                        )
                    }
                }
                CheckpointLifecycle::Ready => {
                    if load_error.is_some() {
                        (
                            "检测到本地文件损坏或不完整；修复文件后可点击「重试加载」，或「一键下载」覆盖恢复。".to_owned(),
                            "重新下载".to_owned(),
                            true,
                        )
                    } else {
                        (String::new(), "已就绪".to_owned(), false)
                    }
                }
            }
        };

        RecoveryCardModel {
            visible,
            info_text,
            hint_text,
            download_button_text,
            download_enabled,
            can_pause: matches!(lc, CheckpointLifecycle::Downloading { .. }),
            can_cancel: lc.is_active() || matches!(lc, CheckpointLifecycle::Paused { .. }),
        }
    }

    pub(super) fn checkpoint_row_view(
        &self,
        id: CheckpointId,
        settings: &AppSettings,
    ) -> CheckpointRowView {
        let desc = id.descriptor();
        let lc = self.lifecycle(id);
        let card = self.recovery_card(id, true, None, settings);
        let status_line = format!(
            "{} · {} · {} · {}",
            desc.panel_label,
            desc.formatted_size(),
            desc.source_badge(),
            lc.status_badge()
        );
        let show_progress = lc.is_active() || matches!(lc, CheckpointLifecycle::Paused { .. });
        let hint = match lc {
            CheckpointLifecycle::Ready => format!("目录：{}", self.directory(id).display()),
            _ => card.hint_text,
        };
        CheckpointRowView {
            status_line,
            show_progress,
            progress: lc.progress_fraction(),
            hint,
            action_label: card.download_button_text,
            action_enabled: card.download_enabled,
            can_pause: card.can_pause,
            can_cancel: card.can_cancel,
            can_choose: !lc.is_active(),
        }
    }

    pub(super) fn downloads_view(
        &self,
        settings: &AppSettings,
        credentials: &dyn CredentialStore,
    ) -> DownloadsView {
        let mirror_hint = self
            .route_draft
            .mirror_validation_hint()
            .unwrap_or_else(|| {
                "例如 https://hf-mirror.com 或自建反向代理；切换线路时输入会被保留。".to_owned()
            });
        let proxy_hint = self.route_draft.proxy_validation_hint().unwrap_or_else(|| {
            "留空则沿用系统 HTTPS_PROXY / HTTP_PROXY；支持 http:// 或 https:// 代理。".to_owned()
        });
        let save_check = self.route_draft.can_save();
        let route_status = if let Err(ref reason) = save_check {
            format!("无法保存：{reason}")
        } else if self.route_draft.dirty {
            "有未保存的线路修改 · 可先「测试连接」或「保存线路配置」".to_owned()
        } else if !self.route_feedback.is_empty() {
            self.route_feedback.clone()
        } else {
            format!("当前生效线路：{}", settings.download.route.display_label())
        };
        let token_note = if self.token_feedback.is_empty() {
            "Token 仅保存在独立 0600 凭据文件；环境变量 HF_TOKEN / MODELSCOPE_API_TOKEN 优先生效，不写入日志或下载清单。".to_owned()
        } else {
            self.token_feedback.clone()
        };
        DownloadsView {
            route_preset: self.route_draft.route_preset,
            fallback_preset: self.route_draft.fallback_preset,
            mirror_url: self.route_draft.mirror_url.clone(),
            proxy_url: self.route_draft.proxy_url.clone(),
            mirror_hint,
            proxy_hint,
            can_save: save_check.is_ok(),
            connectivity_testing: self.connectivity_testing,
            route_status,
            connectivity_message: self.connectivity_message.clone(),
            hf_token: self.hf_token.to_view(credentials, None),
            ms_token: self.ms_token.to_view(credentials, None),
            token_note,
            active_summary: self.active_download_summary(),
        }
    }

    #[cfg(test)]
    pub(super) fn route_draft(&self) -> &RouteFormDraft {
        &self.route_draft
    }

    #[cfg(test)]
    pub(super) fn connectivity_testing(&self) -> bool {
        self.connectivity_testing
    }

    #[cfg(test)]
    pub(super) fn connectivity_message(&self) -> &str {
        &self.connectivity_message
    }
}

pub(super) fn apply_token_command(
    field: &mut TokenFieldState,
    feedback: &mut String,
    cmd: TokenCommand,
    credentials: &dyn CredentialStore,
    empty_badge_override: Option<&str>,
) -> TokenView {
    match cmd {
        TokenCommand::SetDraft(text) => field.set_draft(text),
        TokenCommand::ToggleReveal => field.toggle_reveal(credentials),
        TokenCommand::Save => match field.save(credentials) {
            Ok(msg) | Err(msg) => *feedback = msg,
        },
        TokenCommand::Clear => match field.clear(credentials) {
            Ok(msg) | Err(msg) => *feedback = msg,
        },
    }
    field.to_view(credentials, empty_badge_override)
}
