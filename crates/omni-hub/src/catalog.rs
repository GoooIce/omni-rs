//! Pinned checkpoint catalog, source availability metadata, and structured
//! local file-readiness inspection shared by the downloader and desktop UI.

use std::collections::{BTreeSet, HashMap};
use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::{AppSettings, DownloadSource};
use crate::credentials::EnvLookup;

pub const MUSIC_MODELS_ENV: &str = "MUSIC_MODELS_DIR";
pub const MUSIC_GENERATE_CHECKPOINTS: [CheckpointId; 2] =
    [CheckpointId::Yue2_3b, CheckpointId::Yue2Vae];
pub const MUSIC_CHECKPOINTS: [CheckpointId; 4] = [
    CheckpointId::MertV2FullSong,
    CheckpointId::SheetSage2,
    CheckpointId::Yue2_3b,
    CheckpointId::Yue2Vae,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BundleId {
    MusicGenerate,
    MusicAll,
}

impl BundleId {
    pub const ALL: [Self; 2] = [Self::MusicGenerate, Self::MusicAll];

    pub fn slug(self) -> &'static str {
        self.descriptor().slug
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.slug() == slug)
    }

    pub fn descriptor(self) -> &'static CheckpointBundle {
        CheckpointCatalog::bundle(self)
    }
}

/// Named task-oriented group of checkpoints acquired together as one unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointBundle {
    pub id: BundleId,
    pub slug: &'static str,
    pub display_name: &'static str,
    pub description: &'static str,
    pub checkpoints: &'static [CheckpointId],
}

impl CheckpointBundle {
    pub fn estimated_bytes(&self) -> u64 {
        self.checkpoints
            .iter()
            .map(|id| id.descriptor().estimated_bytes)
            .sum()
    }

    pub fn formatted_size(&self) -> String {
        format_bytes(self.estimated_bytes())
    }

    pub fn checkpoint_slugs(&self) -> Vec<&'static str> {
        self.checkpoints.iter().map(|id| id.slug()).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CheckpointId {
    Confucius4R2t2,
    BreezeTts2,
    HyMt2_7b,
    QwenImage21Turbo,
    MertV2FullSong,
    SheetSage2,
    Yue2_3b,
    Yue2Vae,
    Lfm3Omni2b,
}

impl CheckpointId {
    pub const ALL: [Self; 9] = [
        Self::Confucius4R2t2,
        Self::BreezeTts2,
        Self::HyMt2_7b,
        Self::QwenImage21Turbo,
        Self::MertV2FullSong,
        Self::SheetSage2,
        Self::Yue2_3b,
        Self::Yue2Vae,
        Self::Lfm3Omni2b,
    ];

    pub fn slug(self) -> &'static str {
        self.descriptor().slug
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.slug() == slug)
    }

    pub fn descriptor(self) -> &'static CheckpointDescriptor {
        CheckpointCatalog::get(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedSource {
    pub repository: &'static str,
    pub revision: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileFilter {
    /// Only download files whose path appears in the fixed list.
    ExactList(&'static [&'static str]),
    /// Download every blob except hidden entries (`.`) and the skipped prefix.
    ExcludePrefix(&'static str),
    /// Download allowlisted filenames plus any `*.safetensors`.
    AllowListOrSafetensors(&'static [&'static str]),
    /// Music checkpoints: json/safetensors/tiktoken/py/txt/md + license files.
    MusicArtifacts,
}

impl FileFilter {
    pub fn includes(self, path: &str) -> bool {
        if path.starts_with('.') {
            return false;
        }
        match self {
            Self::ExactList(names) => names.contains(&path),
            Self::ExcludePrefix(prefix) => !path.starts_with(prefix),
            Self::AllowListOrSafetensors(names) => {
                names.contains(&path) || path.ends_with(".safetensors")
            }
            Self::MusicArtifacts => {
                path.ends_with(".json")
                    || path.ends_with(".safetensors")
                    || path.ends_with(".tiktoken")
                    || path.ends_with(".py")
                    || path.ends_with(".txt")
                    || path.ends_with(".md")
                    || matches!(path, "LICENSE" | "MODEL_LICENSE")
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointDescriptor {
    pub id: CheckpointId,
    pub slug: &'static str,
    pub display_name: &'static str,
    pub panel_label: &'static str,
    pub default_rel_dir: &'static str,
    pub estimated_bytes: u64,
    pub modelscope: Option<PinnedSource>,
    pub huggingface: Option<PinnedSource>,
    pub manual_url: Option<&'static str>,
    pub file_filter: FileFilter,
    pub expected_model_type: Option<&'static str>,
    pub pinned_file_sha256: &'static [(&'static str, &'static str)],
}

impl CheckpointDescriptor {
    pub fn source(&self, source: DownloadSource) -> Option<PinnedSource> {
        match source {
            DownloadSource::ModelScope => self.modelscope,
            DownloadSource::HuggingFace => self.huggingface,
        }
    }

    pub fn supports(&self, source: DownloadSource) -> bool {
        self.source(source).is_some()
    }

    pub fn available_sources(&self) -> Vec<DownloadSource> {
        let mut out = Vec::new();
        if self.modelscope.is_some() {
            out.push(DownloadSource::ModelScope);
        }
        if self.huggingface.is_some() {
            out.push(DownloadSource::HuggingFace);
        }
        out
    }

    pub fn is_auto_downloadable(&self) -> bool {
        self.modelscope.is_some() || self.huggingface.is_some()
    }

    pub fn is_hf_only(&self) -> bool {
        self.modelscope.is_none() && self.huggingface.is_some()
    }

    pub fn source_badge(&self) -> &'static str {
        match (self.modelscope.is_some(), self.huggingface.is_some()) {
            (true, true) => "魔搭 / Hugging Face",
            (false, true) => "仅 Hugging Face",
            (true, false) => "仅魔搭 ModelScope",
            (false, false) => "仅本地目录（未锁定版本）",
        }
    }

    pub fn formatted_size(&self) -> String {
        format_bytes(self.estimated_bytes)
    }

    /// Canonical upstream repository identifier (`org/model`) used by API
    /// model listings and documentation.
    pub fn canonical_repo_id(&self) -> &'static str {
        if let Some(hf) = self.huggingface {
            return hf.repository;
        }
        if let Some(ms) = self.modelscope {
            return ms.repository;
        }
        if let Some(url) = self.manual_url
            && let Some(repo) = url.strip_prefix("https://huggingface.co/")
        {
            return repo;
        }
        self.display_name
    }

    /// Leaf checkpoint directory name (e.g. `Confucius4-R2T2`, `MERT-v2-FullSong`).
    pub fn dir_name(&self) -> &'static str {
        self.default_rel_dir
            .rsplit('/')
            .next()
            .unwrap_or(self.default_rel_dir)
    }

    /// Conventional environment variable overriding this checkpoint's directory,
    /// matching desktop and CLI defaults. Music checkpoints share
    /// [`MUSIC_MODELS_ENV`] as their parent directory override.
    pub fn env_var(&self) -> Option<&'static str> {
        match self.id {
            CheckpointId::Confucius4R2t2 => Some("R2T2_MODEL_DIR"),
            CheckpointId::BreezeTts2 => Some("BREEZE_TTS_MODEL_DIR"),
            CheckpointId::HyMt2_7b => Some("HY_MT_MODEL_DIR"),
            CheckpointId::QwenImage21Turbo => Some("QWEN_IMAGE_MODEL_DIR"),
            CheckpointId::Lfm3Omni2b => Some("LFM3_MODEL_DIR"),
            CheckpointId::MertV2FullSong
            | CheckpointId::SheetSage2
            | CheckpointId::Yue2_3b
            | CheckpointId::Yue2Vae => None,
        }
    }
}

const CONFUCIUS_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "preprocessor_config.json",
    "generation_config.json",
    "README.md",
    "model.safetensors",
];

const HY_MT_ALLOWLIST: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "LICENSE.txt",
    "README.md",
];

const MERT_PINNED_SHA256: &[(&str, &str)] = &[(
    "model.safetensors",
    "e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d",
)];

static CATALOG: [CheckpointDescriptor; 9] = [
    CheckpointDescriptor {
        id: CheckpointId::Confucius4R2t2,
        slug: "confucius4-r2t2",
        display_name: "Confucius4-R2T2",
        panel_label: "语音转写 (ASR)",
        default_rel_dir: "models/Confucius4-R2T2",
        estimated_bytes: 5_000_000_000,
        modelscope: Some(PinnedSource {
            repository: "netease-youdao/Confucius4-R2T2",
            revision: "master",
        }),
        huggingface: Some(PinnedSource {
            repository: "netease-youdao/Confucius4-R2T2",
            revision: "main",
        }),
        manual_url: None,
        file_filter: FileFilter::ExactList(CONFUCIUS_FILES),
        expected_model_type: Some("qwen3_asr"),
        pinned_file_sha256: &[],
    },
    CheckpointDescriptor {
        id: CheckpointId::BreezeTts2,
        slug: "breeze-tts-2",
        display_name: "Breeze-TTS-2",
        panel_label: "语音合成 (TTS)",
        default_rel_dir: "models/Breeze-TTS-2",
        estimated_bytes: 7_200_000_000,
        modelscope: None,
        huggingface: Some(PinnedSource {
            repository: "BreezeBlue/Breeze-TTS-2",
            revision: "3e28c5151381a722f1d8661b4118c298caa77aa4",
        }),
        manual_url: None,
        file_filter: FileFilter::ExcludePrefix("assets/"),
        expected_model_type: None,
        pinned_file_sha256: &[],
    },
    CheckpointDescriptor {
        id: CheckpointId::HyMt2_7b,
        slug: "hy-mt2-7b",
        display_name: "Hy-MT2-7B",
        panel_label: "文本翻译",
        default_rel_dir: "models/Hy-MT2-7B",
        estimated_bytes: 15_000_000_000,
        modelscope: None,
        huggingface: Some(PinnedSource {
            repository: "tencent/Hy-MT2-7B",
            revision: "9b0eb4e8f001def3e5ff6469a0ac96fdb39ec223",
        }),
        manual_url: None,
        file_filter: FileFilter::AllowListOrSafetensors(HY_MT_ALLOWLIST),
        expected_model_type: None,
        pinned_file_sha256: &[],
    },
    CheckpointDescriptor {
        id: CheckpointId::QwenImage21Turbo,
        slug: "qwen-image-2.1-turbo",
        display_name: "Qwen-Image-2.1-Turbo",
        panel_label: "图像生成与编辑",
        default_rel_dir: "models/Qwen-Image-2.1-Turbo",
        estimated_bytes: 37_000_000_000,
        modelscope: Some(PinnedSource {
            repository: "Qwen/Qwen-Image-2.1-Turbo",
            revision: "7015dbe91fd9c8efcb95fdf5b784b59349eca6d7",
        }),
        huggingface: Some(PinnedSource {
            repository: "Qwen/Qwen-Image-2.1-Turbo",
            revision: "d65dbc9a7e8f6b5479e33dee6030eaab2a906509",
        }),
        manual_url: None,
        file_filter: FileFilter::ExcludePrefix("assets/"),
        expected_model_type: None,
        pinned_file_sha256: &[],
    },
    CheckpointDescriptor {
        id: CheckpointId::MertV2FullSong,
        slug: "mert-v2-fullsong",
        display_name: "MERT-v2-FullSong",
        panel_label: "音乐分析与转谱",
        default_rel_dir: "models/MERT-v2-FullSong",
        estimated_bytes: 2_400_000_000,
        modelscope: None,
        huggingface: Some(PinnedSource {
            repository: "m-a-p/MERT-v2-FullSong",
            revision: "d8ba1c745e733b3908ce6ad16ebeb17ac7600a42",
        }),
        manual_url: None,
        file_filter: FileFilter::MusicArtifacts,
        expected_model_type: None,
        pinned_file_sha256: MERT_PINNED_SHA256,
    },
    CheckpointDescriptor {
        id: CheckpointId::SheetSage2,
        slug: "sheetsage2",
        display_name: "SheetSage2",
        panel_label: "音乐转谱",
        default_rel_dir: "models/SheetSage2",
        estimated_bytes: 230_000_000,
        modelscope: None,
        huggingface: Some(PinnedSource {
            repository: "m-a-p/SheetSage2",
            revision: "b83c3d79a6d98bcffaf8f9ed112c90aa887887bc",
        }),
        manual_url: None,
        file_filter: FileFilter::MusicArtifacts,
        expected_model_type: None,
        pinned_file_sha256: &[],
    },
    CheckpointDescriptor {
        id: CheckpointId::Yue2_3b,
        slug: "yue2-3b",
        display_name: "YuE2-3B",
        panel_label: "音乐生成",
        default_rel_dir: "models/YuE2-3B",
        estimated_bytes: 6_800_000_000,
        modelscope: None,
        huggingface: Some(PinnedSource {
            repository: "m-a-p/YuE2-3B",
            revision: "8f24312f187763b9854adeec87e437e2b03bbff1",
        }),
        manual_url: None,
        file_filter: FileFilter::MusicArtifacts,
        expected_model_type: None,
        pinned_file_sha256: &[],
    },
    CheckpointDescriptor {
        id: CheckpointId::Yue2Vae,
        slug: "yue2-vae",
        display_name: "YuE2-Vae",
        panel_label: "音乐解码",
        default_rel_dir: "models/YuE2-Vae",
        estimated_bytes: 530_000_000,
        modelscope: None,
        huggingface: Some(PinnedSource {
            repository: "m-a-p/YuE2-Vae",
            revision: "152733a19ad43aa67e367f9b5503ef8075bb5126",
        }),
        manual_url: None,
        file_filter: FileFilter::MusicArtifacts,
        expected_model_type: None,
        pinned_file_sha256: &[],
    },
    CheckpointDescriptor {
        id: CheckpointId::Lfm3Omni2b,
        slug: "lfm3-omni-2b",
        display_name: "LFM3-Omni-2B",
        panel_label: "全能对话 (Omni)",
        default_rel_dir: "models/LFM3-Omni-2B",
        estimated_bytes: 4_500_000_000,
        modelscope: None,
        huggingface: Some(PinnedSource {
            repository: "LiquidAI/LFM3-Omni-2B",
            revision: "8a1db8d1217a2d50931d2b2e65038c9b362e2a83",
        }),
        manual_url: None,
        file_filter: FileFilter::ExcludePrefix("assets/"),
        expected_model_type: Some("lfm3_omni"),
        pinned_file_sha256: &[],
    },
];

static BUNDLES: [CheckpointBundle; 2] = [
    CheckpointBundle {
        id: BundleId::MusicGenerate,
        slug: "music-generate",
        display_name: "音乐生成包 (YuE2-3B + YuE2-Vae)",
        description: "音乐生成与音频解码所需的两份权重",
        checkpoints: &MUSIC_GENERATE_CHECKPOINTS,
    },
    CheckpointBundle {
        id: BundleId::MusicAll,
        slug: "music-all",
        display_name: "音乐全套权重 (MERT + SheetSage2 + YuE2)",
        description: "音乐分析、转谱与生成的全部四份权重",
        checkpoints: &MUSIC_CHECKPOINTS,
    },
];

pub struct CheckpointCatalog;

impl CheckpointCatalog {
    pub fn all() -> &'static [CheckpointDescriptor] {
        &CATALOG
    }

    pub fn get(id: CheckpointId) -> &'static CheckpointDescriptor {
        CATALOG
            .iter()
            .find(|desc| desc.id == id)
            .expect("all CheckpointId variants must exist in CATALOG")
    }

    pub fn find_by_slug(slug: &str) -> Option<&'static CheckpointDescriptor> {
        CATALOG.iter().find(|desc| desc.slug == slug)
    }

    pub fn bundles() -> &'static [CheckpointBundle] {
        &BUNDLES
    }

    pub fn bundle(id: BundleId) -> &'static CheckpointBundle {
        BUNDLES
            .iter()
            .find(|bundle| bundle.id == id)
            .expect("all BundleId variants must exist in BUNDLES")
    }

    pub fn find_bundle_by_slug(slug: &str) -> Option<&'static CheckpointBundle> {
        BUNDLES.iter().find(|bundle| bundle.slug == slug)
    }

    /// Resolve a CLI or UI target slug to one or more checkpoints, accepting
    /// either an individual checkpoint slug or a named checkpoint bundle slug.
    pub fn expand_target_slug(slug: &str) -> Option<Vec<CheckpointId>> {
        if let Some(id) = CheckpointId::from_slug(slug) {
            return Some(vec![id]);
        }
        Self::find_bundle_by_slug(slug).map(|bundle| bundle.checkpoints.to_vec())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ReadinessReport {
    pub checkpoint: CheckpointId,
    pub directory: PathBuf,
    pub ready: bool,
    pub missing_files: Vec<String>,
    pub invalid_reasons: Vec<String>,
}

impl ReadinessReport {
    pub fn summary(&self) -> String {
        if self.ready {
            return format!("{} 已就绪", self.checkpoint.descriptor().display_name);
        }
        let mut parts = Vec::new();
        if !self.missing_files.is_empty() {
            let shown = if self.missing_files.len() <= 3 {
                self.missing_files.join("、")
            } else {
                format!(
                    "{} 等 {} 个文件",
                    self.missing_files[..2].join("、"),
                    self.missing_files.len()
                )
            };
            parts.push(format!("缺少 {shown}"));
        }
        if !self.invalid_reasons.is_empty() {
            parts.push(self.invalid_reasons.join("；"));
        }
        parts.join("；")
    }

    /// Actionable pre-load diagnostic message referencing missing files and
    /// how to fetch or point to the checkpoint directory.
    pub fn diagnostic_message(&self) -> String {
        let desc = self.checkpoint.descriptor();
        if self.ready {
            return format!(
                "{} 已就绪（{}）",
                desc.display_name,
                self.directory.display()
            );
        }
        let hint = if desc.is_auto_downloadable() {
            format!(
                "可执行 `./scripts/cargo run --release --manifest-path crates/omni-hub/Cargo.toml -- download {}` 下载，或通过 CLI 参数 / 环境变量指定目录。",
                desc.slug
            )
        } else if let Some(url) = desc.manual_url {
            format!("请从 {url} 手动下载后通过 CLI 参数 / 环境变量指定本地目录。")
        } else {
            "请通过 CLI 参数 / 环境变量指定有效的本地权重目录。".to_owned()
        };
        format!(
            "{} 权重未就绪（{}）：{}。{hint}",
            desc.display_name,
            self.directory.display(),
            self.summary()
        )
    }
}

fn join_root(root: &Path, rel: &str) -> PathBuf {
    if root.as_os_str().is_empty() || root == Path::new(".") {
        PathBuf::from(rel)
    } else {
        root.join(rel)
    }
}

/// Resolve a checkpoint directory with precedence:
/// explicit CLI override > checkpoint env var (or `MUSIC_MODELS_DIR` for music
/// checkpoints) > `AppSettings.model_directories` > `root/default_rel_dir`.
pub fn resolve_checkpoint_dir(
    id: CheckpointId,
    root: &Path,
    settings: &AppSettings,
    env: &dyn EnvLookup,
    explicit: Option<&Path>,
) -> PathBuf {
    if let Some(path) = explicit
        && !path.as_os_str().is_empty()
    {
        return path.to_path_buf();
    }
    let desc = id.descriptor();
    if let Some(env_name) = desc.env_var()
        && let Some(raw) = env.get_var(env_name)
    {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if MUSIC_CHECKPOINTS.contains(&id)
        && let Some(raw) = env.get_var(MUSIC_MODELS_ENV)
    {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join(desc.dir_name());
        }
    }
    if let Some(remembered) = settings.model_directories.get(desc.slug)
        && !remembered.as_os_str().is_empty()
    {
        return remembered.clone();
    }
    join_root(root, desc.default_rel_dir)
}

/// Resolve the parent directory containing the four music checkpoints with
/// precedence: explicit CLI override > `MUSIC_MODELS_DIR` > parent directory of
/// a remembered music checkpoint in `AppSettings` > `root/models`.
pub fn resolve_music_models_dir(
    root: &Path,
    settings: &AppSettings,
    env: &dyn EnvLookup,
    explicit: Option<&Path>,
) -> PathBuf {
    if let Some(path) = explicit
        && !path.as_os_str().is_empty()
    {
        return path.to_path_buf();
    }
    if let Some(raw) = env.get_var(MUSIC_MODELS_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    for id in MUSIC_CHECKPOINTS {
        let desc = id.descriptor();
        if let Some(remembered) = settings.model_directories.get(desc.slug)
            && remembered.file_name() == Some(OsStr::new(desc.dir_name()))
            && let Some(parent) = remembered.parent()
            && !parent.as_os_str().is_empty()
        {
            return parent.to_path_buf();
        }
    }
    join_root(root, "models")
}

/// Inspect a local checkpoint directory and return every missing file or
/// structural validation error without allocating GPU tensors.
pub fn inspect_readiness(id: CheckpointId, directory: &Path) -> ReadinessReport {
    let mut missing = Vec::new();
    let mut invalid = Vec::new();

    match id {
        CheckpointId::Confucius4R2t2 | CheckpointId::HyMt2_7b => {
            check_required(
                directory,
                "",
                &["config.json", "tokenizer.json"],
                &mut missing,
            );
            check_weights(directory, "", "model", &mut missing, &mut invalid);
        }
        CheckpointId::BreezeTts2 => {
            check_required(
                directory,
                "",
                &[
                    "config.json",
                    "tokenizer.json",
                    "audio_tokenizer/config.json",
                    "audio_tokenizer/model.safetensors",
                ],
                &mut missing,
            );
            check_weights(directory, "", "model", &mut missing, &mut invalid);
        }
        CheckpointId::QwenImage21Turbo => {
            check_required(
                directory,
                "",
                &[
                    "processor/tokenizer.json",
                    "text_encoder/config.json",
                    "transformer/config.json",
                    "vae/config.json",
                ],
                &mut missing,
            );
            check_weights(
                &directory.join("text_encoder"),
                "text_encoder/",
                "model",
                &mut missing,
                &mut invalid,
            );
            check_weights(
                &directory.join("transformer"),
                "transformer/",
                "diffusion_pytorch_model",
                &mut missing,
                &mut invalid,
            );
            check_weights(
                &directory.join("vae"),
                "vae/",
                "diffusion_pytorch_model",
                &mut missing,
                &mut invalid,
            );
        }
        CheckpointId::MertV2FullSong | CheckpointId::SheetSage2 | CheckpointId::Yue2Vae => {
            check_required(directory, "", &["config.json"], &mut missing);
            check_weights(directory, "", "model", &mut missing, &mut invalid);
        }
        CheckpointId::Yue2_3b => {
            check_required(
                directory,
                "",
                &["config.json", "qwen.tiktoken"],
                &mut missing,
            );
            check_weights(directory, "", "model", &mut missing, &mut invalid);
        }
        CheckpointId::Lfm3Omni2b => {
            check_required(
                directory,
                "",
                &[
                    "config.json",
                    "processor_config.json",
                    "video_preprocessor_config.json",
                    "generation_config.json",
                    "chat_template.jinja",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "audio_tokenizer/config.json",
                ],
                &mut missing,
            );
            check_weights(directory, "", "model", &mut missing, &mut invalid);
            check_weights(
                &directory.join("audio_tokenizer"),
                "audio_tokenizer/",
                "model",
                &mut missing,
                &mut invalid,
            );
        }
    }

    let ready = missing.is_empty() && invalid.is_empty();
    ReadinessReport {
        checkpoint: id,
        directory: directory.to_path_buf(),
        ready,
        missing_files: missing,
        invalid_reasons: invalid,
    }
}

fn check_required(directory: &Path, prefix: &str, names: &[&str], missing: &mut Vec<String>) {
    for name in names {
        if !directory.join(name).is_file() {
            missing.push(format!("{prefix}{name}"));
        }
    }
}

fn check_weights(
    directory: &Path,
    prefix: &str,
    stem: &str,
    missing: &mut Vec<String>,
    invalid: &mut Vec<String>,
) {
    let index_name = format!("{stem}.safetensors.index.json");
    let index_path = directory.join(&index_name);
    if index_path.is_file() {
        #[derive(Deserialize)]
        struct Index {
            weight_map: HashMap<String, String>,
        }
        let Ok(bytes) = fs::read(&index_path) else {
            invalid.push(format!("无法读取 {prefix}{index_name}"));
            return;
        };
        let Ok(index) = serde_json::from_slice::<Index>(&bytes) else {
            invalid.push(format!("模型分片索引无效：{prefix}{index_name}"));
            return;
        };
        if index.weight_map.is_empty() {
            invalid.push(format!("模型分片索引为空：{prefix}{index_name}"));
            return;
        }
        let shards: BTreeSet<&String> = index.weight_map.values().collect();
        for shard in shards {
            if Path::new(shard)
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
            {
                invalid.push(format!("模型分片路径无效：{prefix}{shard}"));
                continue;
            }
            if !directory.join(shard).is_file() {
                missing.push(format!("{prefix}{shard}"));
            }
        }
    } else {
        let single = format!("{stem}.safetensors");
        if !directory.join(&single).is_file() {
            missing.push(format!("{prefix}{single}"));
        }
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_covers_all_checkpoints_and_encodes_source_asymmetry() {
        assert_eq!(CheckpointCatalog::all().len(), CheckpointId::ALL.len());
        let mut slugs = BTreeSet::new();
        for desc in CheckpointCatalog::all() {
            assert!(slugs.insert(desc.slug), "duplicate slug {}", desc.slug);
            assert_eq!(CheckpointId::from_slug(desc.slug), Some(desc.id));
        }

        // Dual-source checkpoints.
        for id in [CheckpointId::Confucius4R2t2, CheckpointId::QwenImage21Turbo] {
            let d = CheckpointCatalog::get(id);
            assert!(d.supports(DownloadSource::ModelScope));
            assert!(d.supports(DownloadSource::HuggingFace));
            assert!(!d.is_hf_only());
        }

        // HF-only checkpoints must never advertise ModelScope.
        for id in [
            CheckpointId::BreezeTts2,
            CheckpointId::HyMt2_7b,
            CheckpointId::MertV2FullSong,
            CheckpointId::SheetSage2,
            CheckpointId::Yue2_3b,
            CheckpointId::Yue2Vae,
            CheckpointId::Lfm3Omni2b,
        ] {
            let d = CheckpointCatalog::get(id);
            assert!(!d.supports(DownloadSource::ModelScope));
            assert!(d.supports(DownloadSource::HuggingFace));
            assert!(d.is_hf_only());
            assert!(d.is_auto_downloadable());
        }

        // LFM3-Omni-2B is pinned to its verified upstream Hugging Face commit.
        let omni = CheckpointCatalog::get(CheckpointId::Lfm3Omni2b);
        assert_eq!(
            omni.huggingface,
            Some(PinnedSource {
                repository: "LiquidAI/LFM3-Omni-2B",
                revision: "8a1db8d1217a2d50931d2b2e65038c9b362e2a83",
            })
        );
        assert_eq!(omni.expected_model_type, Some("lfm3_omni"));
        assert!(omni.file_filter.includes("config.json"));
        assert!(omni.file_filter.includes("video_preprocessor_config.json"));
        assert!(omni.file_filter.includes("audio_tokenizer/config.json"));
        assert!(
            omni.file_filter
                .includes("audio_tokenizer/model.safetensors")
        );
        assert!(omni.file_filter.includes("model.safetensors"));
        assert!(
            !omni
                .file_filter
                .includes("assets/lfm3-omni-architecture-light.png")
        );
        assert!(!omni.file_filter.includes(".gitattributes"));
    }

    #[test]
    fn readiness_inspection_reports_exact_missing_files_and_bad_shards() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("omni-hub-ready-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let report = inspect_readiness(CheckpointId::BreezeTts2, &dir);
        assert!(!report.ready);
        assert!(report.missing_files.contains(&"config.json".to_owned()));
        assert!(
            report
                .missing_files
                .contains(&"audio_tokenizer/model.safetensors".to_owned())
        );
        assert!(report.summary().contains("缺少"));

        fs::create_dir_all(dir.join("audio_tokenizer")).unwrap();
        fs::write(dir.join("config.json"), "{}").unwrap();
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        fs::write(dir.join("audio_tokenizer/config.json"), "{}").unwrap();
        fs::write(dir.join("audio_tokenizer/model.safetensors"), b"ok").unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"shard-1.safetensors"}}"#,
        )
        .unwrap();

        let missing_shard = inspect_readiness(CheckpointId::BreezeTts2, &dir);
        assert!(!missing_shard.ready);
        assert_eq!(missing_shard.missing_files, vec!["shard-1.safetensors"]);

        fs::write(dir.join("shard-1.safetensors"), b"ok").unwrap();
        let ready = inspect_readiness(CheckpointId::BreezeTts2, &dir);
        assert!(ready.ready);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn directory_resolution_precedence_and_canonical_repo_ids_are_consistent() {
        use crate::credentials::MapEnv;

        assert_eq!(
            CheckpointId::Confucius4R2t2
                .descriptor()
                .canonical_repo_id(),
            "netease-youdao/Confucius4-R2T2"
        );
        assert_eq!(
            CheckpointId::Lfm3Omni2b.descriptor().canonical_repo_id(),
            "LiquidAI/LFM3-Omni-2B"
        );
        assert_eq!(
            CheckpointId::MertV2FullSong.descriptor().dir_name(),
            "MERT-v2-FullSong"
        );

        let mut settings = AppSettings::default();
        settings.model_directories.insert(
            "hy-mt2-7b".to_owned(),
            PathBuf::from("/remembered/Hy-MT2-7B"),
        );
        settings.model_directories.insert(
            "mert-v2-fullsong".to_owned(),
            PathBuf::from("/remembered-music/MERT-v2-FullSong"),
        );

        let empty_env = MapEnv::default();
        // Default falls back to default_rel_dir without leading `./`.
        assert_eq!(
            resolve_checkpoint_dir(
                CheckpointId::BreezeTts2,
                Path::new("."),
                &settings,
                &empty_env,
                None,
            ),
            PathBuf::from("models/Breeze-TTS-2")
        );
        // Remembered directory from AppSettings overrides catalog default.
        assert_eq!(
            resolve_checkpoint_dir(
                CheckpointId::HyMt2_7b,
                Path::new("."),
                &settings,
                &empty_env,
                None,
            ),
            PathBuf::from("/remembered/Hy-MT2-7B")
        );
        // Music parent directory derived from remembered music checkpoint.
        assert_eq!(
            resolve_music_models_dir(Path::new("."), &settings, &empty_env, None),
            PathBuf::from("/remembered-music")
        );

        // Env overrides AppSettings, and explicit CLI overrides env.
        let env = MapEnv::new([
            ("HY_MT_MODEL_DIR", "/env/Hy-MT2-7B"),
            ("MUSIC_MODELS_DIR", "/env-music"),
        ]);
        assert_eq!(
            resolve_checkpoint_dir(
                CheckpointId::HyMt2_7b,
                Path::new("."),
                &settings,
                &env,
                None
            ),
            PathBuf::from("/env/Hy-MT2-7B")
        );
        assert_eq!(
            resolve_checkpoint_dir(
                CheckpointId::HyMt2_7b,
                Path::new("."),
                &settings,
                &env,
                Some(Path::new("/cli/Hy-MT2-7B")),
            ),
            PathBuf::from("/cli/Hy-MT2-7B")
        );
        assert_eq!(
            resolve_checkpoint_dir(
                CheckpointId::SheetSage2,
                Path::new("."),
                &settings,
                &env,
                None,
            ),
            PathBuf::from("/env-music/SheetSage2")
        );
        assert_eq!(
            resolve_music_models_dir(Path::new("."), &settings, &env, None),
            PathBuf::from("/env-music")
        );
        assert_eq!(
            resolve_music_models_dir(
                Path::new("."),
                &settings,
                &env,
                Some(Path::new("/cli-music")),
            ),
            PathBuf::from("/cli-music")
        );

        let missing_report = inspect_readiness(CheckpointId::BreezeTts2, Path::new("/nonexistent"));
        let msg = missing_report.diagnostic_message();
        assert!(msg.contains("Breeze-TTS-2"));
        assert!(msg.contains("download breeze-tts-2"));

        let omni_report = inspect_readiness(CheckpointId::Lfm3Omni2b, Path::new("/nonexistent"));
        let omni_msg = omni_report.diagnostic_message();
        assert!(omni_msg.contains("LFM3-Omni-2B"));
        assert!(omni_msg.contains("download lfm3-omni-2b"));
    }

    #[test]
    fn lfm3_omni_readiness_requires_video_preprocessor_and_audio_tokenizer_weights() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "omni-hub-lfm3-ready-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(dir.join("audio_tokenizer")).unwrap();

        let empty = inspect_readiness(CheckpointId::Lfm3Omni2b, &dir);
        assert!(!empty.ready);
        for required in [
            "config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "generation_config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "audio_tokenizer/config.json",
            "model.safetensors",
            "audio_tokenizer/model.safetensors",
        ] {
            assert!(
                empty.missing_files.contains(&required.to_owned()),
                "expected missing {required}, got {:?}",
                empty.missing_files
            );
        }

        for name in [
            "config.json",
            "processor_config.json",
            "generation_config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "audio_tokenizer/config.json",
            "model.safetensors",
            "audio_tokenizer/model.safetensors",
        ] {
            fs::write(dir.join(name), b"{}").unwrap();
        }

        let missing_video = inspect_readiness(CheckpointId::Lfm3Omni2b, &dir);
        assert!(!missing_video.ready);
        assert_eq!(
            missing_video.missing_files,
            vec!["video_preprocessor_config.json"]
        );

        fs::write(dir.join("video_preprocessor_config.json"), b"{}").unwrap();
        let ready = inspect_readiness(CheckpointId::Lfm3Omni2b, &dir);
        assert!(ready.ready, "expected ready, got {ready:?}");

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checkpoint_bundles_define_music_generate_and_music_all_without_slug_collisions() {
        assert_eq!(CheckpointCatalog::bundles().len(), BundleId::ALL.len());
        let mut bundle_slugs = BTreeSet::new();
        for bundle in CheckpointCatalog::bundles() {
            assert!(
                bundle_slugs.insert(bundle.slug),
                "duplicate bundle slug {}",
                bundle.slug
            );
            assert!(
                CheckpointId::from_slug(bundle.slug).is_none(),
                "bundle slug {} must not collide with checkpoint slug",
                bundle.slug
            );
            assert_eq!(BundleId::from_slug(bundle.slug), Some(bundle.id));
            assert_eq!(
                CheckpointCatalog::find_bundle_by_slug(bundle.slug),
                Some(bundle)
            );
        }

        let gen_bundle = BundleId::MusicGenerate.descriptor();
        assert_eq!(gen_bundle.slug, "music-generate");
        assert_eq!(
            gen_bundle.checkpoints,
            &[CheckpointId::Yue2_3b, CheckpointId::Yue2Vae]
        );
        assert_eq!(gen_bundle.estimated_bytes(), 6_800_000_000 + 530_000_000);

        let all_bundle = BundleId::MusicAll.descriptor();
        assert_eq!(all_bundle.slug, "music-all");
        assert_eq!(all_bundle.checkpoints, &MUSIC_CHECKPOINTS);
        assert_eq!(
            all_bundle.estimated_bytes(),
            2_400_000_000 + 230_000_000 + 6_800_000_000 + 530_000_000
        );

        assert_eq!(
            CheckpointCatalog::expand_target_slug("music-generate"),
            Some(vec![CheckpointId::Yue2_3b, CheckpointId::Yue2Vae])
        );
        assert_eq!(
            CheckpointCatalog::expand_target_slug("music-all"),
            Some(MUSIC_CHECKPOINTS.to_vec())
        );
        assert_eq!(
            CheckpointCatalog::expand_target_slug("lfm3-omni-2b"),
            Some(vec![CheckpointId::Lfm3Omni2b])
        );
        assert_eq!(CheckpointCatalog::expand_target_slug("nonexistent"), None);
    }
}
