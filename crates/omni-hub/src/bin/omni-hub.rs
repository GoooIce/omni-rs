//! Thin CLI frontend over `omni-hub` for listing managed checkpoints,
//! checking local weight readiness, printing effective download routes, and
//! downloading pinned checkpoints with resume, SHA-256 verification, and
//! secret redaction.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use omni_hub::catalog::{
    CheckpointCatalog, CheckpointDescriptor, CheckpointId, format_bytes, inspect_readiness,
    resolve_checkpoint_dir,
};
use omni_hub::config::{
    AppSettings, DownloadRoute, DownloadSettings, DownloadSource, HfFallbackPolicy,
    app_settings_path, credentials_path, validate_http_url,
};
use omni_hub::credentials::{
    CredentialError, CredentialKey, CredentialResolution, CredentialSource, CredentialStore,
    EnvLookup, FileCredentialStore, SecretString, SystemEnv, redact_secrets,
};
use omni_hub::download::{
    DownloadEvent, DownloadManager, DownloadOptions, EndpointOverrides, resolve_route,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CliSource {
    Auto,
    ModelScope,
    HuggingFace,
    Mirror,
}

impl CliSource {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "modelscope" => Ok(Self::ModelScope),
            "huggingface" => Ok(Self::HuggingFace),
            "mirror" => Ok(Self::Mirror),
            other => Err(format!(
                "invalid --source '{other}' (expected auto, modelscope, huggingface, or mirror)"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ModelScope => "modelscope",
            Self::HuggingFace => "huggingface",
            Self::Mirror => "mirror",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct RouteOverrides {
    source: Option<CliSource>,
    hf_endpoint: Option<String>,
    proxy: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Command {
    Help,
    List,
    Check {
        slugs: Vec<CheckpointId>,
        output_dir: Option<PathBuf>,
    },
    Download {
        targets: DownloadTargets,
        route: RouteOverrides,
        output_dir: Option<PathBuf>,
    },
    Routes {
        route: RouteOverrides,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DownloadTargets {
    All,
    Slugs(Vec<CheckpointId>),
}

#[derive(Clone, Debug)]
struct CliContext<E: EnvLookup + Clone + 'static> {
    root: PathBuf,
    settings_path: Option<PathBuf>,
    settings_from_env: bool,
    credentials_path: Option<PathBuf>,
    credentials_from_env: bool,
    env: E,
    skip_disk_check: bool,
}

impl CliContext<SystemEnv> {
    fn from_system() -> Self {
        Self {
            root: PathBuf::from("."),
            settings_path: app_settings_path(),
            settings_from_env: std::env::var_os("OMNI_SETTINGS_PATH").is_some(),
            credentials_path: credentials_path(),
            credentials_from_env: std::env::var_os("OMNI_CREDENTIALS_PATH").is_some(),
            env: SystemEnv,
            skip_disk_check: false,
        }
    }
}

struct EnvOnlyStore<E: EnvLookup> {
    env: E,
}

impl<E: EnvLookup> CredentialStore for EnvOnlyStore<E> {
    fn resolve(&self, key: &CredentialKey) -> Result<CredentialResolution, CredentialError> {
        if let Some(env_name) = key.env_var()
            && let Some(val) = self
                .env
                .get_var(env_name)
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        {
            return Ok(CredentialResolution {
                value: Some(SecretString::new(val)),
                source: CredentialSource::Environment(env_name.to_owned()),
                has_saved_file_value: false,
            });
        }
        Ok(CredentialResolution {
            value: None,
            source: CredentialSource::None,
            has_saved_file_value: false,
        })
    }

    fn save(&self, _key: &CredentialKey, _secret: &SecretString) -> Result<(), CredentialError> {
        Ok(())
    }

    fn clear(&self, _key: &CredentialKey) -> Result<(), CredentialError> {
        Ok(())
    }

    fn known_secrets(&self) -> Vec<SecretString> {
        let mut out = Vec::new();
        for key in [CredentialKey::HfToken, CredentialKey::ModelScopeToken] {
            if let Some(env_name) = key.env_var()
                && let Some(val) = self
                    .env
                    .get_var(env_name)
                    .map(|v| v.trim().to_owned())
                    .filter(|v| !v.is_empty())
            {
                out.push(SecretString::new(val));
            }
        }
        out
    }
}

fn usage_text() -> String {
    let slugs = CheckpointCatalog::all()
        .iter()
        .map(|d| d.slug)
        .collect::<Vec<_>>()
        .join(", ");
    let bundles = CheckpointCatalog::bundles()
        .iter()
        .map(|b| format!("{} ({})", b.slug, b.checkpoint_slugs().join(" + ")))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "\
Usage:
  omni-hub list
  omni-hub check [slug|bundle ...] [--output-dir DIR]
  omni-hub download <slug|bundle ... | --all> [--source auto|modelscope|huggingface|mirror] [--hf-endpoint URL] [--proxy URL] [--output-dir DIR]
  omni-hub routes [--source auto|modelscope|huggingface|mirror] [--hf-endpoint URL] [--proxy URL]

Checkpoints:
  {slugs}

Bundles:
  {bundles}
"
    )
}

fn parse_target_slugs(raw: &str) -> Result<Vec<CheckpointId>, String> {
    CheckpointCatalog::expand_target_slug(raw).ok_or_else(|| {
        let checkpoints = CheckpointCatalog::all()
            .iter()
            .map(|d| d.slug)
            .collect::<Vec<_>>()
            .join(", ");
        let bundles = CheckpointCatalog::bundles()
            .iter()
            .map(|b| b.slug)
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "unknown checkpoint or bundle slug '{raw}' (checkpoints: {checkpoints}; bundles: {bundles})"
        )
    })
}

fn next_flag_value(
    flag: &str,
    inline: Option<&str>,
    iter: &mut std::iter::Peekable<std::slice::Iter<'_, String>>,
) -> Result<String, String> {
    if let Some(val) = inline {
        if val.is_empty() {
            return Err(format!("option {flag} requires a non-empty value"));
        }
        return Ok(val.to_owned());
    }
    match iter.next() {
        Some(val) if !val.is_empty() => Ok(val.clone()),
        _ => Err(format!("option {flag} requires a value")),
    }
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((flag, value)) => (flag, Some(value)),
        None => (arg, None),
    }
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    let Some((subcommand, rest)) = args.split_first() else {
        return Err("missing subcommand (expected list, check, download, or routes)".to_owned());
    };
    match subcommand.as_str() {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "list" => {
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                return Ok(Command::Help);
            }
            if let Some(extra) = rest.first() {
                return Err(format!("unexpected argument for 'list': {extra}"));
            }
            Ok(Command::List)
        }
        "check" => parse_check_args(rest),
        "download" => parse_download_args(rest),
        "routes" => parse_routes_args(rest),
        other => Err(format!(
            "unknown subcommand '{other}' (expected list, check, download, or routes)"
        )),
    }
}

fn parse_check_args(args: &[String]) -> Result<Command, String> {
    let mut slugs = Vec::new();
    let mut output_dir = None;
    let mut iter = args.iter().peekable();
    while let Some(arg) = iter.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(Command::Help);
        }
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--output-dir" => {
                    let val = next_flag_value(flag, inline, &mut iter)?;
                    output_dir = Some(PathBuf::from(val));
                }
                _ => return Err(format!("unknown option for 'check': {flag}")),
            }
        } else {
            for id in parse_target_slugs(arg)? {
                if !slugs.contains(&id) {
                    slugs.push(id);
                }
            }
        }
    }
    Ok(Command::Check { slugs, output_dir })
}

fn parse_download_args(args: &[String]) -> Result<Command, String> {
    let mut slugs = Vec::new();
    let mut all = false;
    let mut route = RouteOverrides::default();
    let mut output_dir = None;
    let mut iter = args.iter().peekable();
    while let Some(arg) = iter.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(Command::Help);
        }
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--all" => {
                    if inline.is_some() {
                        return Err("--all does not accept a value".to_owned());
                    }
                    all = true;
                }
                "--source" => {
                    let val = next_flag_value(flag, inline, &mut iter)?;
                    route.source = Some(CliSource::parse(&val)?);
                }
                "--hf-endpoint" => {
                    let val = next_flag_value(flag, inline, &mut iter)?;
                    route.hf_endpoint = Some(val);
                }
                "--proxy" => {
                    let val = next_flag_value(flag, inline, &mut iter)?;
                    route.proxy = Some(val);
                }
                "--output-dir" => {
                    let val = next_flag_value(flag, inline, &mut iter)?;
                    output_dir = Some(PathBuf::from(val));
                }
                _ => return Err(format!("unknown option for 'download': {flag}")),
            }
        } else {
            for id in parse_target_slugs(arg)? {
                if !slugs.contains(&id) {
                    slugs.push(id);
                }
            }
        }
    }
    if all && !slugs.is_empty() {
        return Err("cannot combine --all with explicit checkpoint slugs".to_owned());
    }
    if !all && slugs.is_empty() {
        return Err("download requires at least one checkpoint slug or --all".to_owned());
    }
    let targets = if all {
        DownloadTargets::All
    } else {
        DownloadTargets::Slugs(slugs)
    };
    Ok(Command::Download {
        targets,
        route,
        output_dir,
    })
}

fn parse_routes_args(args: &[String]) -> Result<Command, String> {
    let mut route = RouteOverrides::default();
    let mut iter = args.iter().peekable();
    while let Some(arg) = iter.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(Command::Help);
        }
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--source" => {
                    let val = next_flag_value(flag, inline, &mut iter)?;
                    route.source = Some(CliSource::parse(&val)?);
                }
                "--hf-endpoint" => {
                    let val = next_flag_value(flag, inline, &mut iter)?;
                    route.hf_endpoint = Some(val);
                }
                "--proxy" => {
                    let val = next_flag_value(flag, inline, &mut iter)?;
                    route.proxy = Some(val);
                }
                _ => return Err(format!("unknown option for 'routes': {flag}")),
            }
        } else {
            return Err(format!("unexpected argument for 'routes': {arg}"));
        }
    }
    Ok(Command::Routes { route })
}

fn endpoint_overrides_from_env(
    env: &dyn EnvLookup,
) -> (EndpointOverrides, &'static str, &'static str) {
    let mut overrides = EndpointOverrides::default();
    let mut ms_src = "default";
    let mut hf_src = "default";
    if let Some(ms) = env.get_var("OMNI_HUB_MS_ENDPOINT") {
        let trimmed = ms.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            overrides.modelscope_base_url = trimmed.to_owned();
            ms_src = "env:OMNI_HUB_MS_ENDPOINT";
        }
    }
    if let Some(hf) = env.get_var("OMNI_HUB_HF_ENDPOINT") {
        let trimmed = hf.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            overrides.huggingface_base_url = trimmed.to_owned();
            hf_src = "env:OMNI_HUB_HF_ENDPOINT";
        }
    } else if let Some(hf) = env.get_var("HF_ENDPOINT") {
        let trimmed = hf.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            overrides.huggingface_base_url = trimmed.to_owned();
            hf_src = "env:HF_ENDPOINT";
        }
    }
    (overrides, ms_src, hf_src)
}

fn resolve_proxy_with_source(
    settings: &DownloadSettings,
    route: &RouteOverrides,
    env: &dyn EnvLookup,
) -> (Option<String>, &'static str) {
    if let Some(cli_proxy) = &route.proxy {
        let trimmed = cli_proxy.trim();
        if !trimmed.is_empty() {
            return (Some(trimmed.to_owned()), "cli:--proxy");
        }
    }
    let saved = settings.proxy_url.trim();
    if !saved.is_empty() {
        return (Some(saved.to_owned()), "settings");
    }
    for (key, label) in [
        ("HTTPS_PROXY", "env:HTTPS_PROXY"),
        ("https_proxy", "env:https_proxy"),
        ("HTTP_PROXY", "env:HTTP_PROXY"),
        ("http_proxy", "env:http_proxy"),
    ] {
        if let Some(val) = env.get_var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return (Some(trimmed.to_owned()), label);
            }
        }
    }
    (None, "none")
}

fn redact_proxy_url(raw: &str) -> String {
    match url::Url::parse(raw) {
        Ok(mut parsed) => {
            if parsed.password().is_some() {
                let _ = parsed.set_password(Some("[REDACTED]"));
            }
            parsed.to_string()
        }
        Err(_) => "[INVALID_URL]".to_owned(),
    }
}

struct EffectiveRouteConfig {
    settings: DownloadSettings,
    overrides: EndpointOverrides,
    route_origin: &'static str,
    ms_endpoint_origin: &'static str,
    hf_endpoint_origin: &'static str,
    proxy_display: Option<String>,
    proxy_origin: &'static str,
}

fn build_effective_route(
    app_settings: &AppSettings,
    settings_loaded_from_file: bool,
    route: &RouteOverrides,
    env: &dyn EnvLookup,
) -> Result<EffectiveRouteConfig, String> {
    let mut dl = app_settings.download.clone();
    let (mut overrides, ms_src, mut hf_src) = endpoint_overrides_from_env(env);
    let mut route_origin = if settings_loaded_from_file {
        "settings"
    } else {
        "default"
    };

    if let Some(proxy) = &route.proxy {
        dl.proxy_url = validate_http_url("--proxy", proxy, true).map_err(|e| e.to_string())?;
    }

    let validated_hf_endpoint = if let Some(ep) = &route.hf_endpoint {
        let normalized = validate_http_url("--hf-endpoint", ep, true).map_err(|e| e.to_string())?;
        overrides.huggingface_base_url = normalized.clone();
        dl.custom_mirror_url = normalized.clone();
        hf_src = "cli:--hf-endpoint";
        Some(normalized)
    } else {
        None
    };

    match route.source {
        Some(CliSource::Auto) => {
            dl.route = DownloadRoute::Auto;
            route_origin = "cli:--source";
            if validated_hf_endpoint.is_none()
                && !dl.custom_mirror_url.trim().is_empty()
                && hf_src == "default"
            {
                hf_src = "settings";
            }
        }
        Some(CliSource::ModelScope) => {
            dl.route = DownloadRoute::ModelScope;
            dl.hf_fallback = HfFallbackPolicy::Prompt;
            route_origin = "cli:--source";
        }
        Some(CliSource::HuggingFace) => {
            dl.route = DownloadRoute::HuggingFace;
            route_origin = "cli:--source";
        }
        Some(CliSource::Mirror) => {
            let mirror_url = validated_hf_endpoint
                .clone()
                .or_else(|| dl.normalized_mirror_url())
                .or_else(|| {
                    env.get_var("OMNI_HUB_HF_ENDPOINT")
                        .or_else(|| env.get_var("HF_ENDPOINT"))
                        .map(|s| s.trim().trim_end_matches('/').to_owned())
                        .filter(|s| !s.is_empty())
                })
                .ok_or_else(|| {
                    "--source mirror requires --hf-endpoint <URL> (or a configured custom mirror / HF_ENDPOINT)"
                        .to_owned()
                })?;
            let normalized = validate_http_url("自定义镜像地址", &mirror_url, true)
                .map_err(|e| e.to_string())?;
            dl.route = DownloadRoute::CustomMirror {
                base_url: normalized.clone(),
            };
            dl.custom_mirror_url = normalized;
            route_origin = "cli:--source";
            if hf_src == "default" {
                hf_src = if settings_loaded_from_file {
                    "settings"
                } else {
                    "cli:--source"
                };
            }
        }
        None => {
            if let Some(normalized) = validated_hf_endpoint {
                dl.route = DownloadRoute::CustomMirror {
                    base_url: normalized,
                };
                route_origin = "cli:--hf-endpoint";
            } else if hf_src == "default" {
                match &dl.route {
                    DownloadRoute::CustomMirror { base_url } if !base_url.trim().is_empty() => {
                        hf_src = "settings";
                    }
                    DownloadRoute::Auto if !dl.custom_mirror_url.trim().is_empty() => {
                        hf_src = "settings";
                    }
                    _ => {}
                }
            }
        }
    }

    dl.validate().map_err(|e| e.to_string())?;
    let (proxy_raw, proxy_origin) = resolve_proxy_with_source(&dl, route, env);
    let proxy_display = proxy_raw.as_deref().map(redact_proxy_url);

    Ok(EffectiveRouteConfig {
        settings: dl,
        overrides,
        route_origin,
        ms_endpoint_origin: ms_src,
        hf_endpoint_origin: hf_src,
        proxy_display,
        proxy_origin,
    })
}

fn format_sources(desc: &CheckpointDescriptor) -> String {
    let sources = desc.available_sources();
    if sources.is_empty() {
        "manual".to_owned()
    } else {
        sources
            .into_iter()
            .map(DownloadSource::as_str)
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn target_dir_for_checkpoint(
    id: CheckpointId,
    multiple: bool,
    output_dir: Option<&Path>,
    root: &Path,
    settings: &AppSettings,
    env: &dyn EnvLookup,
) -> PathBuf {
    match output_dir {
        Some(dir) if multiple => dir.join(id.descriptor().dir_name()),
        Some(dir) => dir.to_path_buf(),
        None => resolve_checkpoint_dir(id, root, settings, env, None),
    }
}

struct LoadedSettings {
    settings: AppSettings,
    from_file: bool,
}

fn load_settings<E: EnvLookup + Clone + 'static>(
    ctx: &CliContext<E>,
) -> Result<LoadedSettings, String> {
    let Some(path) = &ctx.settings_path else {
        return Ok(LoadedSettings {
            settings: AppSettings::default(),
            from_file: false,
        });
    };
    let from_file = path.is_file();
    let settings = AppSettings::load(path).map_err(|e| e.to_string())?;
    Ok(LoadedSettings {
        settings,
        from_file,
    })
}

fn build_credential_store<E: EnvLookup + Clone + 'static>(
    ctx: &CliContext<E>,
) -> Arc<dyn CredentialStore> {
    match &ctx.credentials_path {
        Some(path) => Arc::new(FileCredentialStore::with_env(path.clone(), ctx.env.clone())),
        None => Arc::new(EnvOnlyStore {
            env: ctx.env.clone(),
        }),
    }
}

fn format_credential_status(
    store: &dyn CredentialStore,
    key: &CredentialKey,
) -> Result<String, String> {
    let res = store.resolve(key).map_err(|e| e.to_string())?;
    Ok(match res.source {
        CredentialSource::Environment(var) => format!("configured (env:{var})"),
        CredentialSource::File => "configured (file:0600)".to_owned(),
        CredentialSource::None => "not configured".to_owned(),
    })
}

fn run_list<E: EnvLookup + Clone + 'static>(
    ctx: &CliContext<E>,
    settings: &AppSettings,
    out: &mut dyn Write,
) -> u8 {
    let _ = writeln!(
        out,
        "{:<22} {:<23} {:<9} {:<30} STATUS",
        "SLUG", "SOURCES", "SIZE", "DIRECTORY"
    );
    for desc in CheckpointCatalog::all() {
        let dir = resolve_checkpoint_dir(desc.id, &ctx.root, settings, &ctx.env, None);
        let report = inspect_readiness(desc.id, &dir);
        let status = if report.ready {
            "ready".to_owned()
        } else {
            format!("missing ({})", report.summary())
        };
        let _ = writeln!(
            out,
            "{:<22} {:<23} {:<9} {:<30} {}",
            desc.slug,
            format_sources(desc),
            desc.formatted_size(),
            dir.display(),
            status
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:<22} {:<44} {:<9} STATUS",
        "BUNDLE", "CHECKPOINTS", "SIZE"
    );
    for bundle in CheckpointCatalog::bundles() {
        let ready_count = bundle
            .checkpoints
            .iter()
            .filter(|id| {
                let dir = resolve_checkpoint_dir(**id, &ctx.root, settings, &ctx.env, None);
                inspect_readiness(**id, &dir).ready
            })
            .count();
        let total = bundle.checkpoints.len();
        let status = if ready_count == total {
            "ready".to_owned()
        } else {
            format!("missing ({ready_count}/{total} ready)")
        };
        let _ = writeln!(
            out,
            "{:<22} {:<44} {:<9} {}",
            bundle.slug,
            bundle.checkpoint_slugs().join(","),
            bundle.formatted_size(),
            status
        );
    }
    0
}

fn run_check<E: EnvLookup + Clone + 'static>(
    ctx: &CliContext<E>,
    settings: &AppSettings,
    slugs: &[CheckpointId],
    output_dir: Option<&Path>,
    out: &mut dyn Write,
) -> u8 {
    let targets: Vec<CheckpointId> = if slugs.is_empty() {
        CheckpointId::ALL.to_vec()
    } else {
        slugs.to_vec()
    };
    let multiple = targets.len() > 1;
    let mut all_ready = true;
    for id in targets {
        let desc = id.descriptor();
        let dir =
            target_dir_for_checkpoint(id, multiple, output_dir, &ctx.root, settings, &ctx.env);
        let report = inspect_readiness(id, &dir);
        if report.ready {
            let _ = writeln!(out, "OK      {:<22} {}", desc.slug, dir.display());
        } else {
            all_ready = false;
            let _ = writeln!(out, "MISSING {:<22} {}", desc.slug, dir.display());
            for file in &report.missing_files {
                let _ = writeln!(out, "  missing: {file}");
            }
            for reason in &report.invalid_reasons {
                let _ = writeln!(out, "  invalid: {reason}");
            }
        }
    }
    if all_ready { 0 } else { 1 }
}

fn run_routes<E: EnvLookup + Clone + 'static>(
    ctx: &CliContext<E>,
    loaded: &LoadedSettings,
    route: &RouteOverrides,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let effective = match build_effective_route(&loaded.settings, loaded.from_file, route, &ctx.env)
    {
        Ok(cfg) => cfg,
        Err(msg) => {
            let _ = writeln!(err, "error: {msg}");
            return 2;
        }
    };
    let store = build_credential_store(ctx);
    let hf_status = match format_credential_status(store.as_ref(), &CredentialKey::HfToken) {
        Ok(s) => s,
        Err(msg) => {
            let _ = writeln!(err, "error: {msg}");
            return 1;
        }
    };
    let ms_status = match format_credential_status(store.as_ref(), &CredentialKey::ModelScopeToken)
    {
        Ok(s) => s,
        Err(msg) => {
            let _ = writeln!(err, "error: {msg}");
            return 1;
        }
    };

    let settings_label = match &ctx.settings_path {
        Some(path) => {
            let src = if ctx.settings_from_env {
                "env:OMNI_SETTINGS_PATH"
            } else {
                "default"
            };
            let state = if loaded.from_file {
                "loaded"
            } else {
                "not found, defaults active"
            };
            format!("{} ({src}, {state})", path.display())
        }
        None => "none (defaults active)".to_owned(),
    };
    let creds_label = match &ctx.credentials_path {
        Some(path) => {
            let src = if ctx.credentials_from_env {
                "env:OMNI_CREDENTIALS_PATH"
            } else {
                "default"
            };
            format!("{} ({src})", path.display())
        }
        None => "none (env only)".to_owned(),
    };
    let (route_kind, hf_effective_url) = match &effective.settings.route {
        DownloadRoute::Auto => (
            "auto",
            effective
                .settings
                .normalized_mirror_url()
                .unwrap_or_else(|| effective.overrides.huggingface_base_url.clone()),
        ),
        DownloadRoute::ModelScope => (
            "modelscope",
            effective.overrides.huggingface_base_url.clone(),
        ),
        DownloadRoute::HuggingFace => (
            "huggingface",
            effective.overrides.huggingface_base_url.clone(),
        ),
        DownloadRoute::CustomMirror { base_url } => {
            ("mirror", base_url.trim_end_matches('/').to_owned())
        }
    };
    let fallback_label = match &effective.settings.hf_fallback {
        HfFallbackPolicy::Prompt => "prompt".to_owned(),
        HfFallbackPolicy::UseHuggingFace => "use_huggingface".to_owned(),
        HfFallbackPolicy::UseCustomMirror { base_url } => {
            format!("use_custom_mirror ({})", base_url.trim())
        }
    };

    let _ = writeln!(out, "settings_file:       {settings_label}");
    let _ = writeln!(
        out,
        "route:               {route_kind} — {} (source: {})",
        effective.settings.route.display_label(),
        effective.route_origin
    );
    let _ = writeln!(out, "hf_fallback:         {fallback_label}");
    let _ = writeln!(
        out,
        "modelscope_endpoint: {} (source: {})",
        effective.overrides.modelscope_base_url, effective.ms_endpoint_origin
    );
    let _ = writeln!(
        out,
        "huggingface_endpoint: {} (source: {})",
        hf_effective_url, effective.hf_endpoint_origin
    );
    let _ = writeln!(
        out,
        "proxy:               {} (source: {})",
        effective.proxy_display.as_deref().unwrap_or("none"),
        effective.proxy_origin
    );
    let _ = writeln!(
        out,
        "max_concurrency:     {}",
        effective.settings.effective_max_concurrency()
    );
    let _ = writeln!(out, "credentials_file:    {creds_label}");
    let _ = writeln!(out, "hf_token:            {hf_status}");
    let _ = writeln!(out, "modelscope_token:    {ms_status}");
    if let Some(src) = route.source {
        let _ = writeln!(out, "cli_source_override: {}", src.as_str());
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:<22} {:<18} {:<26} SIZE",
        "CHECKPOINT", "TARGET", "HOST"
    );
    for desc in CheckpointCatalog::all() {
        match resolve_route(desc, &effective.settings, &effective.overrides) {
            Ok(resolved) => {
                let _ = writeln!(
                    out,
                    "{:<22} {:<18} {:<26} {}",
                    desc.slug,
                    resolved.target_label,
                    resolved.target_host,
                    resolved.formatted_size()
                );
            }
            Err(_) => {
                let _ = writeln!(
                    out,
                    "{:<22} {:<18} {:<26} {}",
                    desc.slug,
                    "unavailable",
                    "-",
                    desc.formatted_size()
                );
            }
        }
    }
    0
}

fn run_download<E: EnvLookup + Clone + 'static>(
    ctx: &CliContext<E>,
    loaded: &LoadedSettings,
    targets: &DownloadTargets,
    route: &RouteOverrides,
    output_dir: Option<&Path>,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let effective = match build_effective_route(&loaded.settings, loaded.from_file, route, &ctx.env)
    {
        Ok(cfg) => cfg,
        Err(msg) => {
            let _ = writeln!(err, "error: {msg}");
            return 2;
        }
    };

    let ids: Vec<CheckpointId> = match targets {
        DownloadTargets::All => {
            let mut list = Vec::new();
            for desc in CheckpointCatalog::all() {
                if desc.is_auto_downloadable() {
                    list.push(desc.id);
                } else {
                    let manual = desc.manual_url.unwrap_or("upstream repository");
                    let _ = writeln!(
                        out,
                        "[skip] {}: manual-only checkpoint ({manual})",
                        desc.slug
                    );
                }
            }
            list
        }
        DownloadTargets::Slugs(slugs) => slugs.clone(),
    };

    let store = build_credential_store(ctx);
    let secrets = store.known_secrets();
    let multiple = ids.len() > 1;
    let options = DownloadOptions {
        overrides: effective.overrides.clone(),
        skip_disk_check: ctx.skip_disk_check,
        ..DownloadOptions::default()
    };

    // Preflight route resolution so configuration / source-asymmetry errors
    // fail immediately before any file transfer begins, and explicitly disclose
    // the resolved target host and estimated size for every checkpoint.
    let mut plan = Vec::with_capacity(ids.len());
    for id in ids {
        let desc = id.descriptor();
        let resolved = match resolve_route(desc, &effective.settings, &options.overrides) {
            Ok(resolved) => resolved,
            Err(dl_err) => {
                let msg = redact_secrets(&dl_err.to_string(), &secrets);
                let hint = redact_secrets(&dl_err.user_hint(), &secrets);
                let _ = writeln!(err, "[error] {}: {msg}", desc.slug);
                let _ = writeln!(err, "  hint: {hint}");
                if let Some(url) = desc.manual_url {
                    let _ = writeln!(err, "  manual_url: {url}");
                }
                return 1;
            }
        };
        let target_dir = target_dir_for_checkpoint(
            id,
            multiple,
            output_dir,
            &ctx.root,
            &loaded.settings,
            &ctx.env,
        );
        plan.push((id, target_dir, resolved));
    }

    for (id, target_dir, resolved) in &plan {
        let _ = writeln!(
            out,
            "[plan] {}: {} -> {}",
            id.slug(),
            resolved.pre_download_label(),
            target_dir.display()
        );
    }

    let manager = DownloadManager::new(|| {});
    for (id, target_dir, _) in plan {
        let slug = id.slug();
        if let Err(dl_err) = manager.start_download(
            id,
            target_dir,
            effective.settings.clone(),
            Arc::clone(&store),
            options.clone(),
        ) {
            let msg = redact_secrets(&dl_err.to_string(), &secrets);
            let _ = writeln!(err, "[error] {slug}: {msg}");
            return 1;
        }

        let mut last_file = String::new();
        while let Ok(event) = manager.events.recv() {
            match event {
                DownloadEvent::Queued { .. } => {}
                DownloadEvent::Listing { route_label, .. } => {
                    let _ = writeln!(out, "[listing] {slug} ({route_label})");
                }
                DownloadEvent::Notice { message, .. } => {
                    let _ = writeln!(
                        out,
                        "[notice] {slug}: {}",
                        redact_secrets(&message, &secrets)
                    );
                }
                DownloadEvent::Progress(p) => {
                    if p.current_file != last_file || p.completed_files == p.total_files {
                        let _ = writeln!(
                            out,
                            "[downloading] {slug}: {}/{} files ({} / {}) {}",
                            p.completed_files,
                            p.total_files,
                            format_bytes(p.downloaded_bytes),
                            format_bytes(p.total_bytes),
                            p.current_file
                        );
                        last_file = p.current_file;
                    }
                }
                DownloadEvent::Verifying { file, .. } => {
                    let _ = writeln!(out, "[verifying] {slug}: {file}");
                }
                DownloadEvent::Ready {
                    directory, route, ..
                } => {
                    let _ = writeln!(
                        out,
                        "[ready] {slug} -> {} ({}: {}@{})",
                        directory.display(),
                        route.source.as_str(),
                        route.repository,
                        route.revision
                    );
                    break;
                }
                DownloadEvent::Paused { .. } => {
                    let _ = writeln!(err, "[paused] {slug}");
                    return 1;
                }
                DownloadEvent::Cancelled { .. } => {
                    let _ = writeln!(err, "[cancelled] {slug}");
                    return 1;
                }
                DownloadEvent::Failed { error, .. } => {
                    let msg = redact_secrets(&error.to_string(), &secrets);
                    let hint = redact_secrets(&error.user_hint(), &secrets);
                    let _ = writeln!(err, "[error] {slug}: {msg}");
                    let _ = writeln!(err, "  hint: {hint}");
                    return 1;
                }
            }
        }
    }
    0
}

fn run_with<E: EnvLookup + Clone + 'static>(
    args: &[String],
    ctx: &CliContext<E>,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let command = match parse_args(args) {
        Ok(cmd) => cmd,
        Err(msg) => {
            let _ = writeln!(err, "error: {msg}");
            let _ = write!(err, "{}", usage_text());
            return 2;
        }
    };
    if matches!(command, Command::Help) {
        let _ = write!(out, "{}", usage_text());
        return 0;
    }

    let loaded = match load_settings(ctx) {
        Ok(loaded) => loaded,
        Err(msg) => {
            let _ = writeln!(err, "error: {msg}");
            return 1;
        }
    };

    match command {
        Command::Help => 0,
        Command::List => run_list(ctx, &loaded.settings, out),
        Command::Check { slugs, output_dir } => {
            run_check(ctx, &loaded.settings, &slugs, output_dir.as_deref(), out)
        }
        Command::Routes { route } => run_routes(ctx, &loaded, &route, out, err),
        Command::Download {
            targets,
            route,
            output_dir,
        } => run_download(
            ctx,
            &loaded,
            &targets,
            &route,
            output_dir.as_deref(),
            out,
            err,
        ),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ctx = CliContext::from_system();
    let mut stdout = std::io::stdout().lock();
    let mut stderr = std::io::stderr().lock();
    let code = run_with(&args, &ctx, &mut stdout, &mut stderr);
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_hub::credentials::MapEnv;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::fs;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    fn vec_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("omni-hub-cli-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_valid_subcommands_and_rejects_bad_invocations() {
        assert_eq!(parse_args(&vec_args(&["--help"])), Ok(Command::Help));
        assert_eq!(parse_args(&vec_args(&["list"])), Ok(Command::List));
        assert_eq!(
            parse_args(&vec_args(&["check"])),
            Ok(Command::Check {
                slugs: vec![],
                output_dir: None
            })
        );
        assert_eq!(
            parse_args(&vec_args(&[
                "check",
                "confucius4-r2t2",
                "--output-dir=/tmp/asr"
            ])),
            Ok(Command::Check {
                slugs: vec![CheckpointId::Confucius4R2t2],
                output_dir: Some(PathBuf::from("/tmp/asr"))
            })
        );
        assert_eq!(
            parse_args(&vec_args(&[
                "download",
                "breeze-tts-2",
                "hy-mt2-7b",
                "--source",
                "mirror",
                "--hf-endpoint=https://hf-mirror.com",
                "--proxy",
                "http://127.0.0.1:7890",
                "--output-dir",
                "/tmp/models"
            ])),
            Ok(Command::Download {
                targets: DownloadTargets::Slugs(vec![
                    CheckpointId::BreezeTts2,
                    CheckpointId::HyMt2_7b
                ]),
                route: RouteOverrides {
                    source: Some(CliSource::Mirror),
                    hf_endpoint: Some("https://hf-mirror.com".to_owned()),
                    proxy: Some("http://127.0.0.1:7890".to_owned()),
                },
                output_dir: Some(PathBuf::from("/tmp/models")),
            })
        );
        assert_eq!(
            parse_args(&vec_args(&["download", "--all"])),
            Ok(Command::Download {
                targets: DownloadTargets::All,
                route: RouteOverrides::default(),
                output_dir: None,
            })
        );
        assert_eq!(
            parse_args(&vec_args(&["routes", "--source=huggingface"])),
            Ok(Command::Routes {
                route: RouteOverrides {
                    source: Some(CliSource::HuggingFace),
                    hf_endpoint: None,
                    proxy: None,
                },
            })
        );
        assert_eq!(
            parse_args(&vec_args(&["routes", "--source=auto"])),
            Ok(Command::Routes {
                route: RouteOverrides {
                    source: Some(CliSource::Auto),
                    hf_endpoint: None,
                    proxy: None,
                },
            })
        );
        assert_eq!(
            parse_args(&vec_args(&["check", "music-generate"])),
            Ok(Command::Check {
                slugs: vec![CheckpointId::Yue2_3b, CheckpointId::Yue2Vae],
                output_dir: None,
            })
        );
        assert_eq!(
            parse_args(&vec_args(&["download", "music-all", "--source", "auto"])),
            Ok(Command::Download {
                targets: DownloadTargets::Slugs(vec![
                    CheckpointId::MertV2FullSong,
                    CheckpointId::SheetSage2,
                    CheckpointId::Yue2_3b,
                    CheckpointId::Yue2Vae,
                ]),
                route: RouteOverrides {
                    source: Some(CliSource::Auto),
                    hf_endpoint: None,
                    proxy: None,
                },
                output_dir: None,
            })
        );

        for bad in [
            vec_args(&[]),
            vec_args(&["unknown"]),
            vec_args(&["list", "extra"]),
            vec_args(&["check", "not-a-model"]),
            vec_args(&["download"]),
            vec_args(&["download", "--all", "breeze-tts-2"]),
            vec_args(&["download", "breeze-tts-2", "--source", "bogus"]),
            vec_args(&["download", "breeze-tts-2", "--proxy"]),
            vec_args(&["routes", "extra"]),
        ] {
            assert!(parse_args(&bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn list_and_check_report_readiness_missing_files_and_exit_codes() {
        let root = temp_dir("list-check");
        let settings_path = root.join("app-settings.json");
        let custom_asr = root.join("custom-asr");
        fs::create_dir_all(&custom_asr).unwrap();
        fs::write(custom_asr.join("config.json"), "{}").unwrap();
        fs::write(custom_asr.join("tokenizer.json"), "{}").unwrap();
        fs::write(custom_asr.join("model.safetensors"), b"weights").unwrap();

        let mut settings = AppSettings::default();
        settings
            .model_directories
            .insert("confucius4-r2t2".to_owned(), custom_asr.clone());
        settings.save(&settings_path).unwrap();

        let ctx = CliContext {
            root: root.clone(),
            settings_path: Some(settings_path),
            settings_from_env: true,
            credentials_path: None,
            credentials_from_env: false,
            env: MapEnv::default(),
            skip_disk_check: true,
        };

        // `list` shows all 9 checkpoints (with lfm3-omni-2b on huggingface) and named bundles.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(&vec_args(&["list"]), &ctx, &mut out, &mut err);
        assert_eq!(code, 0);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("confucius4-r2t2"));
        assert!(text.contains(&custom_asr.display().to_string()));
        assert!(text.contains("ready"));
        assert!(text.contains("breeze-tts-2"));
        assert!(text.contains("lfm3-omni-2b"));
        assert!(!text.contains("manual"));
        assert!(text.contains("music-generate"));
        assert!(text.contains("music-all"));
        assert!(text.contains("yue2-3b,yue2-vae"));

        // `check music-generate` expands to YuE2-3B + YuE2-Vae under --output-dir.
        let music_root = root.join("music-check");
        fs::create_dir_all(music_root.join("YuE2-3B")).unwrap();
        fs::create_dir_all(music_root.join("YuE2-Vae")).unwrap();
        fs::write(music_root.join("YuE2-3B/config.json"), "{}").unwrap();
        fs::write(music_root.join("YuE2-3B/qwen.tiktoken"), "tok").unwrap();
        fs::write(music_root.join("YuE2-3B/model.safetensors"), b"w").unwrap();
        fs::write(music_root.join("YuE2-Vae/config.json"), "{}").unwrap();
        fs::write(music_root.join("YuE2-Vae/model.safetensors"), b"w").unwrap();

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&[
                "check",
                "music-generate",
                "--output-dir",
                &music_root.display().to_string(),
            ]),
            &ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 0);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("yue2-3b"));
        assert!(text.contains("yue2-vae"));

        // `check music-all` fails because MERT and SheetSage2 are missing.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&[
                "check",
                "music-all",
                "--output-dir",
                &music_root.display().to_string(),
            ]),
            &ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 1);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("MISSING mert-v2-fullsong"));
        assert!(text.contains("MISSING sheetsage2"));

        // `check confucius4-r2t2` succeeds (exit 0).
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&["check", "confucius4-r2t2"]),
            &ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 0);
        assert!(String::from_utf8(out).unwrap().contains("OK"));

        // `check breeze-tts-2` fails with exit 1 and enumerates missing files.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&["check", "breeze-tts-2"]),
            &ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 1);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("MISSING"));
        assert!(text.contains("audio_tokenizer/model.safetensors"));

        // `check` with no slugs fails when any checkpoint is missing.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(&vec_args(&["check"]), &ctx, &mut out, &mut err);
        assert_eq!(code, 1);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn routes_reports_sources_and_never_leaks_credentials_or_proxy_passwords() {
        let root = temp_dir("routes");
        let settings_path = root.join("app-settings.json");
        let creds_path = root.join("credentials.json");

        let mut settings = AppSettings::default();
        settings.download.route = DownloadRoute::CustomMirror {
            base_url: "https://hf-mirror.com".to_owned(),
        };
        settings.download.custom_mirror_url = "https://hf-mirror.com".to_owned();
        settings.download.proxy_url = "http://alice:supersecretpass@127.0.0.1:7890".to_owned();
        settings.save(&settings_path).unwrap();

        let store = FileCredentialStore::with_env(creds_path.clone(), MapEnv::default());
        store
            .save(
                &CredentialKey::ModelScopeToken,
                &SecretString::new("ms_file_secret_xyz"),
            )
            .unwrap();

        let ctx = CliContext {
            root: root.clone(),
            settings_path: Some(settings_path),
            settings_from_env: true,
            credentials_path: Some(creds_path),
            credentials_from_env: true,
            env: MapEnv::new([("HF_TOKEN", "hf_env_secret_abc")]),
            skip_disk_check: true,
        };

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(&vec_args(&["routes"]), &ctx, &mut out, &mut err);
        assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&err));
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("mirror"));
        assert!(text.contains("https://hf-mirror.com"));
        assert!(text.contains("configured (env:HF_TOKEN)"));
        assert!(text.contains("configured (file:0600)"));
        assert!(!text.contains("hf_env_secret_abc"));
        assert!(!text.contains("ms_file_secret_xyz"));
        assert!(!text.contains("supersecretpass"));

        // Default `routes` (no settings file) activates `auto` and discloses per-checkpoint target hosts.
        let empty_ctx = CliContext {
            root: root.clone(),
            settings_path: Some(root.join("missing.json")),
            settings_from_env: false,
            credentials_path: None,
            credentials_from_env: false,
            env: MapEnv::default(),
            skip_disk_check: true,
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(&vec_args(&["routes"]), &empty_ctx, &mut out, &mut err);
        assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&err));
        let default_routes_text = String::from_utf8(out).unwrap();
        assert!(default_routes_text.contains("auto — 智能直达"));
        assert!(default_routes_text.contains("modelscope.cn"));
        assert!(default_routes_text.contains("huggingface.co"));
        assert!(default_routes_text.contains("lfm3-omni-2b"));

        // `--source mirror` without any configured endpoint fails with exit 2.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&["routes", "--source", "mirror"]),
            &empty_ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 2);
        assert!(String::from_utf8(err).unwrap().contains("--hf-endpoint"));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn download_enforces_source_asymmetry_and_completes_against_loopback_mock() {
        let root = temp_dir("download-mock");
        let out_dir = root.join("asr-out");
        let files: HashMap<&'static str, Vec<u8>> = HashMap::from([
            ("config.json", br#"{"model_type":"qwen3_asr"}"#.to_vec()),
            ("tokenizer.json", b"{}".to_vec()),
            ("preprocessor_config.json", b"{}".to_vec()),
            ("generation_config.json", b"{}".to_vec()),
            ("README.md", b"# test".to_vec()),
            ("model.safetensors", b"fake-weights-payload".to_vec()),
        ]);

        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|(name, body)| {
                let mut h = Sha256::new();
                h.update(body);
                let sha = format!("{:x}", h.finalize());
                serde_json::json!({
                    "rfilename": name,
                    "size": body.len(),
                    "lfs": { "sha256": sha }
                })
            })
            .collect();
        let meta_body = serde_json::json!({
            "sha": "main",
            "siblings": siblings,
        })
        .to_string()
        .into_bytes();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let server_files = files.clone();
        let handle = thread::spawn(move || {
            while !stop_srv.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).is_err() {
                            continue;
                        }
                        let path = req_line.split_whitespace().nth(1).unwrap_or("");
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).is_err()
                                || line == "\r\n"
                                || line.is_empty()
                            {
                                break;
                            }
                        }
                        let (status, body) = if path.starts_with("/api/models/") {
                            ("200 OK", meta_body.clone())
                        } else if let Some((_, fname)) = path.rsplit_once("/resolve/main/") {
                            match server_files.get(fname) {
                                Some(data) => ("200 OK", data.clone()),
                                None => ("404 Not Found", b"not found".to_vec()),
                            }
                        } else {
                            ("404 Not Found", b"not found".to_vec())
                        };
                        let resp = format!(
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(&body);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let ctx = CliContext {
            root: root.clone(),
            settings_path: Some(root.join("missing.json")),
            settings_from_env: false,
            credentials_path: None,
            credentials_from_env: false,
            env: MapEnv::new([("HF_TOKEN", "hf_cli_mock_secret")]),
            skip_disk_check: true,
        };

        // Explicit `--source modelscope` on an HF-only checkpoint (including lfm3-omni-2b) must fail cleanly.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&["download", "breeze-tts-2", "--source", "modelscope"]),
            &ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 1);
        let err_text = String::from_utf8(err).unwrap();
        assert!(err_text.contains("Hugging Face"));
        assert!(!err_text.contains("hf_cli_mock_secret"));

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&["download", "lfm3-omni-2b", "--source", "modelscope"]),
            &ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 1);
        assert!(String::from_utf8(err).unwrap().contains("Hugging Face"));

        // Full download against mock HF endpoint discloses target host/size before transfer, writes verified weights, and passes `check`.
        let endpoint = format!("http://{addr}");
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&[
                "download",
                "confucius4-r2t2",
                "--source",
                "huggingface",
                "--hf-endpoint",
                &endpoint,
                "--output-dir",
                &out_dir.display().to_string(),
            ]),
            &ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&err));
        let out_text = String::from_utf8(out).unwrap();
        assert!(
            out_text.contains("[plan] confucius4-r2t2:") && out_text.contains(&addr.to_string()),
            "expected pre-transfer target host disclosure in stdout, got:\n{out_text}"
        );
        assert!(out_text.contains("[ready] confucius4-r2t2"));
        assert!(out_dir.join("download-manifest.json").is_file());
        assert!(
            !fs::read_to_string(out_dir.join("download-manifest.json"))
                .unwrap()
                .contains("hf_cli_mock_secret")
        );

        let mut check_out = Vec::new();
        let mut check_err = Vec::new();
        let check_code = run_with(
            &vec_args(&[
                "check",
                "confucius4-r2t2",
                "--output-dir",
                &out_dir.display().to_string(),
            ]),
            &ctx,
            &mut check_out,
            &mut check_err,
        );
        assert_eq!(check_code, 0);

        stop.store(true, Ordering::Release);
        let _ = handle.join();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn download_music_generate_bundle_via_auto_route_discloses_host_verifies_and_passes_check() {
        let root = temp_dir("bundle-dl");
        let out_dir = root.join("music-models");
        let yue_rev = "8f24312f187763b9854adeec87e437e2b03bbff1";
        let vae_rev = "152733a19ad43aa67e367f9b5503ef8075bb5126";

        let yue_files: HashMap<&'static str, Vec<u8>> = HashMap::from([
            ("config.json", b"{}".to_vec()),
            ("qwen.tiktoken", b"token".to_vec()),
            ("model.safetensors", b"yue2-3b-weights".to_vec()),
        ]);
        let vae_files: HashMap<&'static str, Vec<u8>> = HashMap::from([
            ("config.json", b"{}".to_vec()),
            ("model.safetensors", b"yue2-vae-weights".to_vec()),
        ]);

        let build_meta = |rev: &str, files: &HashMap<&'static str, Vec<u8>>| {
            let siblings: Vec<serde_json::Value> = files
                .iter()
                .map(|(name, body)| {
                    let mut h = Sha256::new();
                    h.update(body);
                    let sha = format!("{:x}", h.finalize());
                    serde_json::json!({
                        "rfilename": name,
                        "size": body.len(),
                        "lfs": { "sha256": sha }
                    })
                })
                .collect();
            serde_json::json!({ "sha": rev, "siblings": siblings })
                .to_string()
                .into_bytes()
        };
        let yue_meta = build_meta(yue_rev, &yue_files);
        let vae_meta = build_meta(vae_rev, &vae_files);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            while !stop_srv.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).is_err() {
                            continue;
                        }
                        let path = req_line.split_whitespace().nth(1).unwrap_or("");
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).is_err()
                                || line == "\r\n"
                                || line.is_empty()
                            {
                                break;
                            }
                        }
                        let (status, body) = if path.starts_with("/api/models/m-a-p/YuE2-3B/") {
                            ("200 OK", yue_meta.clone())
                        } else if path.starts_with("/api/models/m-a-p/YuE2-Vae/") {
                            ("200 OK", vae_meta.clone())
                        } else if let Some(fname) =
                            path.strip_prefix(&format!("/m-a-p/YuE2-3B/resolve/{yue_rev}/"))
                        {
                            match yue_files.get(fname) {
                                Some(data) => ("200 OK", data.clone()),
                                None => ("404 Not Found", b"not found".to_vec()),
                            }
                        } else if let Some(fname) =
                            path.strip_prefix(&format!("/m-a-p/YuE2-Vae/resolve/{vae_rev}/"))
                        {
                            match vae_files.get(fname) {
                                Some(data) => ("200 OK", data.clone()),
                                None => ("404 Not Found", b"not found".to_vec()),
                            }
                        } else {
                            ("404 Not Found", b"not found".to_vec())
                        };
                        let resp = format!(
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(&body);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let endpoint = format!("http://{addr}");
        let ctx = CliContext {
            root: root.clone(),
            settings_path: Some(root.join("missing.json")),
            settings_from_env: false,
            credentials_path: None,
            credentials_from_env: false,
            env: MapEnv::new([
                ("OMNI_HUB_MS_ENDPOINT", "http://127.0.0.1:1"),
                ("OMNI_HUB_HF_ENDPOINT", endpoint.as_str()),
            ]),
            skip_disk_check: true,
        };

        // Default route is Auto: downloading HF-only bundle `music-generate` goes directly to HF without ModelScope error!
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &vec_args(&[
                "download",
                "music-generate",
                "--output-dir",
                &out_dir.display().to_string(),
            ]),
            &ctx,
            &mut out,
            &mut err,
        );
        assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&err));
        let out_text = String::from_utf8(out).unwrap();
        assert!(out_text.contains("[plan] yue2-3b:"));
        assert!(out_text.contains("[plan] yue2-vae:"));
        assert!(out_text.contains(&addr.to_string()));
        assert!(out_text.contains("[ready] yue2-3b"));
        assert!(out_text.contains("[ready] yue2-vae"));

        // `check music-generate` against the downloaded parent dir passes cleanly.
        let mut check_out = Vec::new();
        let mut check_err = Vec::new();
        let check_code = run_with(
            &vec_args(&[
                "check",
                "music-generate",
                "--output-dir",
                &out_dir.display().to_string(),
            ]),
            &ctx,
            &mut check_out,
            &mut check_err,
        );
        assert_eq!(check_code, 0);

        stop.store(true, Ordering::Release);
        let _ = handle.join();
        fs::remove_dir_all(root).unwrap();
    }
}
