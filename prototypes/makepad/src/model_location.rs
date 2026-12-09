//! Desktop checkpoint directory resolution, one-time migration from legacy
//! per-engine JSON files into `omni-hub`'s `AppSettings`, and readiness checks.
use std::path::{Path, PathBuf};

use omni_hub::catalog::{
    CheckpointId, MUSIC_CHECKPOINTS, MUSIC_MODELS_ENV, inspect_readiness, resolve_checkpoint_dir,
    resolve_music_models_dir,
};
use omni_hub::config::{AppSettings, app_settings_path};
use omni_hub::credentials::EnvLookup;

const OMNI_SETTINGS_ENV: &str = "OMNI_SETTINGS_PATH";
const LEGACY_MUSIC_ENV: &str = "MUSIC_SETTINGS_PATH";
const LEGACY_MUSIC_FILE: &str = "music.json";

const LEGACY_SINGLE_ENTRIES: [(CheckpointId, &str, &str); 5] = [
    (
        CheckpointId::Confucius4R2t2,
        "R2T2_SETTINGS_PATH",
        "settings.json",
    ),
    (
        CheckpointId::BreezeTts2,
        "BREEZE_TTS_SETTINGS_PATH",
        "breeze-tts.json",
    ),
    (CheckpointId::HyMt2_7b, "HY_MT_SETTINGS_PATH", "hy-mt.json"),
    (
        CheckpointId::QwenImage21Turbo,
        "QWEN_IMAGE_SETTINGS_PATH",
        "qwen-image.json",
    ),
    (
        CheckpointId::Lfm3Omni2b,
        "LFM3_SETTINGS_PATH",
        "lfm3-omni.json",
    ),
];

#[derive(serde::Serialize, serde::Deserialize)]
struct LegacySettings {
    model_directory: PathBuf,
}

fn non_empty_env(env: &dyn EnvLookup, name: &str) -> Option<PathBuf> {
    env.get_var(name).and_then(|raw| {
        let trimmed = raw.trim();
        (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
    })
}

fn read_legacy_directory(path: &Path) -> Option<PathBuf> {
    let bytes = std::fs::read(path).ok()?;
    let parsed: LegacySettings = serde_json::from_slice(&bytes).ok()?;
    (!parsed.model_directory.as_os_str().is_empty()).then_some(parsed.model_directory)
}

fn write_legacy_directory(settings: &Path, canonical_directory: &Path) -> Result<(), String> {
    let settings_value = LegacySettings {
        model_directory: canonical_directory.to_path_buf(),
    };
    if let Some(parent) = settings.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let bytes = serde_json::to_vec_pretty(&settings_value).map_err(|e| e.to_string())?;
    let temporary = settings.with_extension(format!("{}.tmp", std::process::id()));
    let result = (|| {
        std::fs::write(&temporary, bytes)?;
        std::fs::rename(&temporary, settings)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(temporary);
    }
    result.map_err(|e| e.to_string())
}

fn legacy_settings_env(id: CheckpointId) -> &'static str {
    for (entry_id, env_name, _) in LEGACY_SINGLE_ENTRIES {
        if entry_id == id {
            return env_name;
        }
    }
    LEGACY_MUSIC_ENV
}

fn explicit_legacy_settings_path(id: CheckpointId, env: &dyn EnvLookup) -> Option<PathBuf> {
    non_empty_env(env, legacy_settings_env(id))
}

fn explicit_music_settings_path(env: &dyn EnvLookup) -> Option<PathBuf> {
    non_empty_env(env, LEGACY_MUSIC_ENV)
}

pub fn has_any_explicit_legacy_settings_env(env: &dyn EnvLookup) -> bool {
    LEGACY_SINGLE_ENTRIES
        .iter()
        .any(|(_, env_name, _)| non_empty_env(env, env_name).is_some())
        || explicit_music_settings_path(env).is_some()
}

/// Migrate remembered model directories from the 6 legacy per-engine JSON files
/// into `AppSettings.model_directories` ONLY for slugs not already present in
/// `AppSettings`. Never overwrites existing `AppSettings` entries.
pub fn migrate_legacy_directories(
    legacy_dir: &Path,
    settings: &mut AppSettings,
    env: &dyn EnvLookup,
) -> bool {
    // When a test harness isolates engines via per-engine `*_SETTINGS_PATH`
    // without isolating `OMNI_SETTINGS_PATH`, avoid migrating/mutating the
    // host user's `app-settings.json`.
    if has_any_explicit_legacy_settings_env(env) && non_empty_env(env, OMNI_SETTINGS_ENV).is_none()
    {
        return false;
    }

    let mut migrated = false;
    for (id, env_name, file_name) in LEGACY_SINGLE_ENTRIES {
        if non_empty_env(env, env_name).is_some() {
            continue;
        }
        let slug = id.slug();
        if settings.model_directories.contains_key(slug) {
            continue;
        }
        if let Some(dir) = read_legacy_directory(&legacy_dir.join(file_name)) {
            settings.model_directories.insert(slug.to_owned(), dir);
            migrated = true;
        }
    }

    if explicit_music_settings_path(env).is_none()
        && MUSIC_CHECKPOINTS
            .iter()
            .any(|id| !settings.model_directories.contains_key(id.slug()))
        && let Some(music_root) = read_legacy_directory(&legacy_dir.join(LEGACY_MUSIC_FILE))
    {
        for id in MUSIC_CHECKPOINTS {
            let slug = id.slug();
            if !settings.model_directories.contains_key(slug) {
                settings
                    .model_directories
                    .insert(slug.to_owned(), music_root.join(id.descriptor().dir_name()));
                migrated = true;
            }
        }
    }

    migrated
}

/// Resolve a checkpoint directory using `omni-hub`'s `AppSettings` as the
/// single source of truth, while honoring explicit per-engine `*_SETTINGS_PATH`
/// env vars used by isolated validation harnesses.
pub fn resolve_directory(
    id: CheckpointId,
    root: &Path,
    settings: &AppSettings,
    env: &dyn EnvLookup,
) -> PathBuf {
    if let Some(explicit_file) = explicit_legacy_settings_path(id, env) {
        let desc = id.descriptor();
        if let Some(env_name) = desc.env_var()
            && let Some(dir) = non_empty_env(env, env_name)
        {
            return dir;
        }
        if MUSIC_CHECKPOINTS.contains(&id)
            && let Some(music_root) = non_empty_env(env, MUSIC_MODELS_ENV)
        {
            return music_root.join(desc.dir_name());
        }
        if let Some(dir) = read_legacy_directory(&explicit_file) {
            return if MUSIC_CHECKPOINTS.contains(&id) {
                dir.join(desc.dir_name())
            } else {
                dir
            };
        }
        if non_empty_env(env, OMNI_SETTINGS_ENV).is_some() {
            return resolve_checkpoint_dir(id, root, settings, env, None);
        }
        return resolve_checkpoint_dir(id, root, &AppSettings::default(), env, None);
    }

    resolve_checkpoint_dir(id, root, settings, env, None)
}

/// Resolve the parent directory for the four music checkpoints.
pub fn resolve_music_root(root: &Path, settings: &AppSettings, env: &dyn EnvLookup) -> PathBuf {
    if let Some(explicit_file) = explicit_music_settings_path(env) {
        if let Some(music_root) = non_empty_env(env, MUSIC_MODELS_ENV) {
            return music_root;
        }
        if let Some(dir) = read_legacy_directory(&explicit_file) {
            return dir;
        }
        if non_empty_env(env, OMNI_SETTINGS_ENV).is_some() {
            return resolve_music_models_dir(root, settings, env, None);
        }
        return resolve_music_models_dir(root, &AppSettings::default(), env, None);
    }

    resolve_music_models_dir(root, settings, env, None)
}

/// Persist a validated checkpoint directory after a successful load.
///
/// In normal desktop runs this writes solely to `AppSettings`. When an
/// explicit per-engine `*_SETTINGS_PATH` env var is active (isolated harness),
/// it preserves the legacy JSON contract without mutating the user's real
/// `app-settings.json` unless `OMNI_SETTINGS_PATH` is also isolated.
pub fn remember_checkpoint(
    id: CheckpointId,
    directory: &Path,
    settings: &mut AppSettings,
    settings_path: &Path,
    env: &dyn EnvLookup,
) -> Result<PathBuf, String> {
    let canonical = directory.canonicalize().map_err(|e| e.to_string())?;
    if let Some(legacy_file) = explicit_legacy_settings_path(id, env) {
        write_legacy_directory(&legacy_file, &canonical)?;
        if non_empty_env(env, OMNI_SETTINGS_ENV).is_some() {
            settings
                .model_directories
                .insert(id.slug().to_owned(), canonical.clone());
            settings.save(settings_path).map_err(|e| e.to_string())?;
        }
        return Ok(canonical);
    }

    settings
        .model_directories
        .insert(id.slug().to_owned(), canonical.clone());
    settings.save(settings_path).map_err(|e| e.to_string())?;
    Ok(canonical)
}

/// Persist a validated parent directory for the four music checkpoints.
pub fn remember_music_root(
    root: &Path,
    settings: &mut AppSettings,
    settings_path: &Path,
    env: &dyn EnvLookup,
) -> Result<PathBuf, String> {
    let canonical = root.canonicalize().map_err(|e| e.to_string())?;
    if let Some(legacy_file) = explicit_music_settings_path(env) {
        write_legacy_directory(&legacy_file, &canonical)?;
        if non_empty_env(env, OMNI_SETTINGS_ENV).is_some() {
            for id in MUSIC_CHECKPOINTS {
                settings.model_directories.insert(
                    id.slug().to_owned(),
                    canonical.join(id.descriptor().dir_name()),
                );
            }
            settings.save(settings_path).map_err(|e| e.to_string())?;
        }
        return Ok(canonical);
    }

    for id in MUSIC_CHECKPOINTS {
        settings.model_directories.insert(
            id.slug().to_owned(),
            canonical.join(id.descriptor().dir_name()),
        );
    }
    settings.save(settings_path).map_err(|e| e.to_string())?;
    Ok(canonical)
}

/// Path for Breeze-TTS prompt enhancement session history, staying isolated
/// alongside `BREEZE_TTS_SETTINGS_PATH` when test harnesses set it.
pub fn tts_enhancement_settings_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("BREEZE_TTS_SETTINGS_PATH")
        && !path.is_empty()
    {
        return Some(PathBuf::from(path).with_file_name("breeze-tts-enhancement.json"));
    }
    app_settings_path().map(|path| path.with_file_name("breeze-tts-enhancement.json"))
}

// Some native pickers also allow a file: selecting a checkpoint or its config
// is equivalent to selecting the containing directory.
pub fn selected_directory(path: &Path) -> PathBuf {
    if path.is_file() {
        path.parent().unwrap_or(path).to_owned()
    } else {
        path.to_owned()
    }
}

/// Cheap pre-load checkpoint readiness check delegated to `omni-hub`.
pub fn check_checkpoint_ready(id: CheckpointId, directory: &Path) -> Result<(), String> {
    let report = inspect_readiness(id, directory);
    if report.ready {
        Ok(())
    } else {
        Err(report.diagnostic_message())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_hub::credentials::MapEnv;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "r2t2-location-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn readiness_check_delegates_to_omni_hub_and_rejects_bad_shards() {
        let dir = temp_dir("ready");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        assert!(
            check_checkpoint_ready(CheckpointId::Confucius4R2t2, &dir)
                .unwrap_err()
                .contains("model.safetensors")
        );
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"tensor":"part-01.safetensors"}}"#,
        )
        .unwrap();
        assert!(
            check_checkpoint_ready(CheckpointId::Confucius4R2t2, &dir)
                .unwrap_err()
                .contains("part-01.safetensors")
        );
        std::fs::write(dir.join("part-01.safetensors"), []).unwrap();
        check_checkpoint_ready(CheckpointId::Confucius4R2t2, &dir).unwrap();
        assert_eq!(selected_directory(&dir.join("config.json")), dir);

        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"tensor":"../part-01.safetensors"}}"#,
        )
        .unwrap();
        assert!(
            check_checkpoint_ready(CheckpointId::Confucius4R2t2, &dir)
                .unwrap_err()
                .contains("路径无效")
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn legacy_json_migrates_once_without_overwriting_app_settings() {
        let dir = temp_dir("migrate");
        let legacy_asr = dir.join("old-asr");
        let app_asr = dir.join("new-asr-from-settings");
        let legacy_tts = dir.join("old-tts");
        let legacy_music = dir.join("old-music-root");
        std::fs::create_dir_all(&legacy_asr).unwrap();
        std::fs::create_dir_all(&app_asr).unwrap();
        std::fs::create_dir_all(&legacy_tts).unwrap();
        std::fs::create_dir_all(&legacy_music).unwrap();

        write_legacy_directory(&dir.join("settings.json"), &legacy_asr).unwrap();
        write_legacy_directory(&dir.join("breeze-tts.json"), &legacy_tts).unwrap();
        write_legacy_directory(&dir.join("music.json"), &legacy_music).unwrap();

        // AppSettings already has ASR customized; TTS and Music are absent.
        let mut settings = AppSettings::default();
        settings.model_directories.insert(
            CheckpointId::Confucius4R2t2.slug().to_owned(),
            app_asr.clone(),
        );
        let env = MapEnv::default();

        assert!(migrate_legacy_directories(&dir, &mut settings, &env));
        // Existing AppSettings slug MUST NOT be overwritten by legacy settings.json.
        assert_eq!(
            settings
                .model_directories
                .get(CheckpointId::Confucius4R2t2.slug()),
            Some(&app_asr)
        );
        // Missing slugs are migrated from legacy JSONs.
        assert_eq!(
            settings
                .model_directories
                .get(CheckpointId::BreezeTts2.slug()),
            Some(&legacy_tts)
        );
        assert_eq!(
            settings
                .model_directories
                .get(CheckpointId::MertV2FullSong.slug()),
            Some(&legacy_music.join("MERT-v2-FullSong"))
        );
        assert_eq!(
            resolve_music_root(Path::new("/repo"), &settings, &env),
            legacy_music
        );

        // Second migration pass is a no-op once slugs exist in AppSettings.
        assert!(!migrate_legacy_directories(&dir, &mut settings, &env));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn explicit_per_engine_settings_env_isolates_reads_and_writes_from_host_app_settings() {
        let dir = temp_dir("isolated");
        let host_settings_path = dir.join("host-app-settings.json");
        let isolated_asr_json = dir.join("isolated-asr.json");
        let chosen_asr = dir.join("chosen-asr");
        std::fs::create_dir_all(&chosen_asr).unwrap();

        let mut host_settings = AppSettings::default();
        host_settings.model_directories.insert(
            CheckpointId::Confucius4R2t2.slug().to_owned(),
            dir.join("host-asr"),
        );

        let env = MapEnv::new([(
            "R2T2_SETTINGS_PATH",
            isolated_asr_json.to_string_lossy().into_owned(),
        )]);

        // Before isolated file exists, resolution ignores host AppSettings and uses root default.
        assert_eq!(
            resolve_directory(
                CheckpointId::Confucius4R2t2,
                Path::new("/repo"),
                &host_settings,
                &env
            ),
            PathBuf::from("/repo/models/Confucius4-R2T2")
        );

        // Remembering writes only to the explicit R2T2_SETTINGS_PATH, not host AppSettings.
        let saved = remember_checkpoint(
            CheckpointId::Confucius4R2t2,
            &chosen_asr,
            &mut host_settings,
            &host_settings_path,
            &env,
        )
        .unwrap();
        assert_eq!(saved, chosen_asr.canonicalize().unwrap());
        assert!(isolated_asr_json.exists());
        assert!(!host_settings_path.exists());

        // Subsequent launch resolves the directory persisted to isolated R2T2_SETTINGS_PATH.
        assert_eq!(
            resolve_directory(
                CheckpointId::Confucius4R2t2,
                Path::new("/repo"),
                &host_settings,
                &env
            ),
            chosen_asr.canonicalize().unwrap()
        );

        // Model-dir env override still takes highest precedence.
        let env_with_override = MapEnv::new([
            (
                "R2T2_SETTINGS_PATH",
                isolated_asr_json.to_string_lossy().into_owned(),
            ),
            ("R2T2_MODEL_DIR", "/override/asr".to_owned()),
        ]);
        assert_eq!(
            resolve_directory(
                CheckpointId::Confucius4R2t2,
                Path::new("/repo"),
                &host_settings,
                &env_with_override
            ),
            PathBuf::from("/override/asr")
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn normal_remember_persists_to_app_settings_only() {
        let dir = temp_dir("normal-remember");
        let app_settings_file = dir.join("app-settings.json");
        let chosen = dir.join("custom-breeze");
        std::fs::create_dir_all(&chosen).unwrap();

        let mut settings = AppSettings::default();
        let env = MapEnv::default();
        let canonical = remember_checkpoint(
            CheckpointId::BreezeTts2,
            &chosen,
            &mut settings,
            &app_settings_file,
            &env,
        )
        .unwrap();
        assert_eq!(canonical, chosen.canonicalize().unwrap());

        let reloaded = AppSettings::load(&app_settings_file).unwrap();
        assert_eq!(
            reloaded
                .model_directories
                .get(CheckpointId::BreezeTts2.slug()),
            Some(&canonical)
        );
        assert!(!dir.join("breeze-tts.json").exists());

        std::fs::remove_dir_all(dir).unwrap();
    }
}
