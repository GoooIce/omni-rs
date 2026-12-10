use crate::jobs::{Context, Executor, Output};
use omni_hub::catalog::{
    CheckpointId, ReadinessReport, inspect_readiness, resolve_checkpoint_dir,
    resolve_music_models_dir,
};
use omni_hub::config::AppSettings;
use omni_hub::credentials::EnvLookup;
use omni_hub::residency::{
    ResidencyBudget, ResidencyPolicy, estimated_bytes_for_checkpoint,
    estimated_bytes_for_checkpoints,
};
use omni_r2t2::{Precision, StreamConfig};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

pub(super) fn device() -> burn::tensor::Device {
    #[cfg(feature = "metal")]
    {
        omni_r2t2::metal_device()
    }
    #[cfg(all(not(feature = "metal"), feature = "wgpu"))]
    {
        burn::tensor::Device::wgpu(Default::default())
    }
    #[cfg(all(not(any(feature = "metal", feature = "wgpu")), feature = "cpu"))]
    {
        burn::tensor::Device::flex()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ModelPathOverrides<'a> {
    pub lfm3: Option<&'a Path>,
    pub asr: Option<&'a Path>,
    pub tts: Option<&'a Path>,
    pub translation: Option<&'a Path>,
    pub image: Option<&'a Path>,
    pub music: Option<&'a Path>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedModelDirs {
    pub lfm3: PathBuf,
    pub asr: PathBuf,
    pub tts: PathBuf,
    pub translation: PathBuf,
    pub image: PathBuf,
    pub music: PathBuf,
}

impl ResolvedModelDirs {
    /// Resolve local checkpoint directories using `omni-hub` catalog metadata
    /// with precedence: explicit CLI override > env var > `AppSettings` > catalog default.
    pub fn resolve(
        root: &Path,
        settings: &AppSettings,
        env: &dyn EnvLookup,
        overrides: ModelPathOverrides<'_>,
    ) -> Self {
        Self {
            lfm3: resolve_checkpoint_dir(
                CheckpointId::Lfm3Omni2b,
                root,
                settings,
                env,
                overrides.lfm3,
            ),
            asr: resolve_checkpoint_dir(
                CheckpointId::Confucius4R2t2,
                root,
                settings,
                env,
                overrides.asr,
            ),
            tts: resolve_checkpoint_dir(
                CheckpointId::BreezeTts2,
                root,
                settings,
                env,
                overrides.tts,
            ),
            translation: resolve_checkpoint_dir(
                CheckpointId::HyMt2_7b,
                root,
                settings,
                env,
                overrides.translation,
            ),
            image: resolve_checkpoint_dir(
                CheckpointId::QwenImage21Turbo,
                root,
                settings,
                env,
                overrides.image,
            ),
            music: resolve_music_models_dir(root, settings, env, overrides.music),
        }
    }
}

#[derive(Clone)]
pub struct ModelPaths {
    pub lfm3: PathBuf,
    pub asr: PathBuf,
    pub tts: PathBuf,
    pub translation: PathBuf,
    pub image: PathBuf,
    pub music: PathBuf,
    pub output: PathBuf,
    pub precision: Precision,
    pub cache_tokens: usize,
    pub translation_batch: omni_hy_mt::BatchConfig,
    pub asr_batch_size: usize,
    pub tts_batch_size: usize,
    pub image_batch_size: usize,
    pub asr_paged_attention: bool,
    pub tts_paged_attention: bool,
}

impl ModelPaths {
    pub fn directory_for(&self, id: CheckpointId) -> PathBuf {
        match id {
            CheckpointId::Confucius4R2t2 => self.asr.clone(),
            CheckpointId::BreezeTts2 => self.tts.clone(),
            CheckpointId::HyMt2_7b => self.translation.clone(),
            CheckpointId::QwenImage21Turbo => self.image.clone(),
            CheckpointId::Lfm3Omni2b => self.lfm3.clone(),
            CheckpointId::MertV2FullSong
            | CheckpointId::SheetSage2
            | CheckpointId::Yue2_3b
            | CheckpointId::Yue2Vae => self.music.join(id.descriptor().dir_name()),
        }
    }

    pub fn inspect(&self, id: CheckpointId) -> ReadinessReport {
        let dir = self.directory_for(id);
        inspect_readiness(id, &dir)
    }

    pub fn check_ready(&self, id: CheckpointId) -> Result<(), Failure> {
        let report = self.inspect(id);
        if report.ready {
            Ok(())
        } else {
            Err(Failure::Error(report.diagnostic_message()))
        }
    }

    pub fn readiness_catalog(&self) -> Vec<ReadinessReport> {
        CheckpointId::ALL
            .into_iter()
            .map(|id| self.inspect(id))
            .collect()
    }
}
pub enum Command {
    Omni(omni::Job),
    OmniLive(omni::LiveJob),
    OmniForget(String),
    Translate(omni_hy_mt::Request),
    Transcribe {
        audio: Vec<u8>,
        config: StreamConfig,
    },
    Speech(Speech),
    Image(Image),
    Music(omni_music::pipeline::Request),
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Speech {
    pub text: String,
    pub instruction: String,
    pub seed: u64,
    pub max_frames: usize,
    pub guidance_scale: f32,
}
impl Default for Speech {
    fn default() -> Self {
        Self {
            text: String::new(),
            instruction: String::new(),
            seed: 42,
            max_frames: omni_breeze_tts::MAX_NEW_TOKENS,
            guidance_scale: 1.0,
        }
    }
}
impl Speech {
    /// Frame ceiling of each speech text. Upstream clamps `max_new_tokens`
    /// into `1..=MAX_NEW_TOKENS` instead of rejecting the request.
    pub fn ceiling(&self) -> usize {
        self.max_frames.clamp(1, omni_breeze_tts::MAX_NEW_TOKENS)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.text.trim().is_empty()
            || self.text.len() > 32768
            || self.instruction.len() > 8192
            || !self.guidance_scale.is_finite()
            || !(1.0..=10.0).contains(&self.guidance_scale)
        {
            return Err("invalid speech text or generation limits".into());
        }
        Ok(())
    }
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Image {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub true_cfg_scale: f32,
}
impl Default for Image {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: None,
            width: 512,
            height: 512,
            seed: 42,
            true_cfg_scale: 1.0,
        }
    }
}
impl Image {
    pub fn options(&self) -> omni_qwen_image::Options {
        omni_qwen_image::Options {
            prompt: self.prompt.clone(),
            negative_prompt: self.negative_prompt.clone(),
            width: self.width,
            height: self.height,
            seed: self.seed,
            true_cfg_scale: self.true_cfg_scale,
            ..Default::default()
        }
    }
}
#[derive(Debug)]
pub enum Failure {
    Cancelled,
    Error(String),
}
impl From<omni_r2t2::Error> for Failure {
    fn from(e: omni_r2t2::Error) -> Self {
        match e {
            omni_r2t2::Error::Interrupted => Self::Cancelled,
            _ => Self::Error(e.to_string()),
        }
    }
}
impl From<omni_qwen_image::Error> for Failure {
    fn from(e: omni_qwen_image::Error) -> Self {
        match e {
            omni_qwen_image::Error::Cancelled => Self::Cancelled,
            _ => Self::Error(e.to_string()),
        }
    }
}
impl From<std::io::Error> for Failure {
    fn from(e: std::io::Error) -> Self {
        Self::Error(e.to_string())
    }
}

mod driver;
mod music;
pub(crate) mod omni;
mod speech;
use driver::{Driver, NativeDriver, Step, Update};

impl driver::Progress {
    pub fn value(self) -> serde_json::Value {
        use serde_json::json;
        match self {
            Self::Loading { progress, message } => {
                json!({"stage":"loading","progress":progress,"message":message})
            }
            Self::Tensors { current, total } => {
                json!({"stage":"loading","current":current,"total":total})
            }
            Self::Translation(e) => {
                json!({"stage":"translation","text":e.text,"generated_tokens":e.generated_tokens})
            }
            Self::Transcription(e) => {
                json!({"stage":"transcription","text":e.event.text,"audio_seconds":e.event.audio_seconds})
            }
            Self::SpeechAudio { audio_seconds } => {
                json!({"stage":"speech","audio_seconds":audio_seconds})
            }
            Self::Image(e) => json!(e),
            Self::Music(e) => json!(e),
        }
    }
}

impl driver::Event {
    pub fn value(self) -> serde_json::Value {
        use serde_json::json;
        match self {
            Self::Speech {
                speech_text,
                speech_texts,
            } => json!({"stage":"speech","speech_text":speech_text,"speech_texts":speech_texts}),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kind {
    Omni,
    Translation,
    Transcription,
    Speech,
    Image,
    Music,
}
impl Kind {
    fn estimated_bytes(self) -> u64 {
        match self {
            Self::Omni => estimated_bytes_for_checkpoint(CheckpointId::Lfm3Omni2b),
            Self::Translation => estimated_bytes_for_checkpoint(CheckpointId::HyMt2_7b),
            Self::Transcription => estimated_bytes_for_checkpoint(CheckpointId::Confucius4R2t2),
            Self::Speech => estimated_bytes_for_checkpoint(CheckpointId::BreezeTts2),
            Self::Image => estimated_bytes_for_checkpoint(CheckpointId::QwenImage21Turbo),
            Self::Music => {
                estimated_bytes_for_checkpoints(&[CheckpointId::Yue2_3b, CheckpointId::Yue2Vae])
            }
        }
    }
}
impl Command {
    fn kind(&self) -> Kind {
        match self {
            Self::Omni(_) | Self::OmniLive(_) | Self::OmniForget(_) => Kind::Omni,
            Self::Translate(_) => Kind::Translation,
            Self::Transcribe { .. } => Kind::Transcription,
            Self::Speech(_) => Kind::Speech,
            Self::Image(_) => Kind::Image,
            Self::Music(_) => Kind::Music,
        }
    }
}
struct Active {
    kind: Kind,
    members: BTreeMap<u64, Context>,
    failure: Option<String>,
}
/// Resident weights survive modality switches within the residency budget;
/// only one modality owns active jobs. The driver receives cancellation and
/// typed messages, never a job Context.
pub(crate) struct Models<D: Driver = NativeDriver> {
    driver: D,
    resident: BTreeMap<Kind, D::Loaded>,
    residency: ResidencyBudget<Kind>,
    active: Option<Active>,
}
impl Models {
    pub fn new_with_residency(paths: ModelPaths, residency: ResidencyPolicy) -> Self {
        Self::with_driver_and_residency(NativeDriver::new(paths), residency)
    }
}
impl<D: Driver> Models<D> {
    fn with_driver_and_residency(driver: D, residency: ResidencyPolicy) -> Self {
        Self {
            driver,
            resident: BTreeMap::new(),
            residency: ResidencyBudget::from_policy(residency),
            active: None,
        }
    }
    fn evict_kind(&mut self, kind: Kind) {
        if kind == Kind::Omni {
            self.driver.unload_omni();
        } else {
            self.resident.remove(&kind);
        }
        self.residency.record_unloaded(kind);
    }
    fn evict_for(&mut self, kind: Kind) {
        let victims = self.residency.plan_evictions(kind, kind.estimated_bytes());
        for victim in victims {
            self.evict_kind(victim);
        }
    }
    pub fn unload(&mut self) {
        self.resident.clear();
        self.driver.unload_omni();
        self.residency.clear();
        self.active = None;
    }
    fn fail_active(&mut self, message: String) -> Vec<(String, Result<Output, Failure>)> {
        let active = self.active.take();
        // Drop every engine before returning terminal results, including retained
        // weights whose state may have been invalidated by a protocol failure.
        self.resident.clear();
        self.driver.unload_omni();
        self.residency.clear();
        active
            .into_iter()
            .flat_map(|active| active.members.into_values())
            .map(|context| (context.id(), Err(Failure::Error(message.clone()))))
            .collect()
    }
    fn apply(&mut self, step: Step) -> Vec<(String, Result<Output, Failure>)> {
        let Some(active) = self.active.as_ref() else {
            return Vec::new();
        };
        // Validate the entire step before emitting progress or preparing files.
        // A duplicate/unknown completion must never strand another running job.
        let mut seen = std::collections::BTreeSet::new();
        let invalid = step.updates.iter().any(|(id, update)| {
            !active.members.contains_key(id) || update.kind() != Some(active.kind)
        }) || step.completed.iter().any(|(id, product)| {
            !active.members.contains_key(id)
                || !seen.insert(*id)
                || product.as_ref().is_ok_and(|p| p.kind() != active.kind)
        });
        if invalid {
            return self.fail_active(
                "model driver protocol error: unknown, duplicate, or mismatched request event"
                    .into(),
            );
        }
        let active = self.active.as_mut().unwrap();
        for (id, update) in step.updates {
            let context = active.members.get(&id).unwrap();
            match update {
                Update::Progress(progress) => context.progress(progress.value()),
                Update::Event(event) => {
                    context.event(event.value());
                }
            }
        }
        let completed = step
            .completed
            .into_iter()
            .map(|(id, result)| {
                let context = active.members.remove(&id).unwrap();
                let result = result.and_then(|product| product.render(&context));
                (context.id(), result)
            })
            .collect();
        if active.members.is_empty() {
            let finished = active.kind;
            self.active = None;
            self.residency.set_active(finished, false);
            if finished == Kind::Music {
                // Music pipelines drop their weights at request completion.
                self.resident.remove(&Kind::Music);
                self.residency.record_unloaded(Kind::Music);
            }
        }
        completed
    }
}
impl<D: Driver> Executor for Models<D> {
    type Command = Command;
    fn recover(&mut self) {
        self.unload();
        self.driver.recover();
    }
    fn batchable(&self, command: &Command) -> bool {
        if matches!(
            command,
            Command::Omni(_) | Command::OmniLive(_) | Command::OmniForget(_)
        ) {
            return false;
        }
        self.active
            .as_ref()
            .is_none_or(|active| active.kind == command.kind())
    }
    fn try_start(&mut self, command: &Command, context: &Context) -> Result<bool, Failure> {
        // Enforce the invariant here too: callers need not preflight batchable.
        if !self.batchable(command) {
            return Ok(false);
        }
        if let Some(message) = self.active.as_ref().and_then(|a| a.failure.as_ref()) {
            return Err(Failure::Error(message.clone()));
        }
        let kind = command.kind();
        if !self.resident.contains_key(&kind) {
            self.evict_for(kind);
            let loaded = self
                .driver
                .load(kind, context.cancel(), &|p| context.progress(p.value()))?;
            self.resident.insert(kind, loaded);
            self.residency.record_loaded(kind, kind.estimated_bytes());
        } else {
            self.residency.touch(kind);
        }
        let engine = self.resident.get_mut(&kind).unwrap();
        let Some(id) = self
            .driver
            .admit(engine, command, context.cancel().clone(), &|p| {
                context.progress(p.value())
            })?
        else {
            return Ok(false);
        };
        let active = self.active.get_or_insert_with(|| Active {
            kind,
            members: BTreeMap::new(),
            failure: None,
        });
        if active.members.contains_key(&id) {
            let message = "model driver protocol error: duplicate admitted request ID".to_string();
            active.failure = Some(message.clone());
            // The failed admission may already own engine resources. Release
            // them before Jobs can publish this new request's error; the next
            // step returns the retained older jobs' failures.
            self.resident.clear();
            self.driver.unload_omni();
            self.residency.clear();
            return Err(Failure::Error(message));
        }
        active.members.insert(id, context.clone());
        self.residency.set_active(kind, true);
        Ok(true)
    }
    fn step(&mut self) -> Vec<(String, Result<Output, Failure>)> {
        let Some(active) = &mut self.active else {
            return Vec::new();
        };
        if let Some(message) = active.failure.take() {
            return self.fail_active(message);
        }
        let Some(engine) = self.resident.get_mut(&active.kind) else {
            return self
                .fail_active("model driver protocol error: active model is not resident".into());
        };
        // End the engine borrow before applying owned progress, PCM and outputs.
        let step = self.driver.step(engine);
        self.apply(step)
    }
    fn run(&mut self, command: Command, context: &Context) -> Result<Output, Failure> {
        match command {
            Command::Omni(job) => {
                self.evict_for(Kind::Omni);
                self.residency.set_active(Kind::Omni, true);
                let result = self.driver.run_omni(job, context);
                if self.driver.is_omni_loaded() {
                    self.residency
                        .record_loaded(Kind::Omni, Kind::Omni.estimated_bytes());
                    self.residency.set_active(Kind::Omni, false);
                } else {
                    self.residency.record_unloaded(Kind::Omni);
                }
                result
            }
            Command::OmniLive(job) => {
                self.evict_for(Kind::Omni);
                self.residency.set_active(Kind::Omni, true);
                let result = self.driver.run_omni_live(job, context);
                if self.driver.is_omni_loaded() {
                    self.residency
                        .record_loaded(Kind::Omni, Kind::Omni.estimated_bytes());
                    self.residency.set_active(Kind::Omni, false);
                } else {
                    self.residency.record_unloaded(Kind::Omni);
                }
                result
            }
            Command::OmniForget(id) => Ok(Output::new(
                json!({"removed":self.driver.forget_omni(&id)}),
                false,
            )),
            _ => Err(Failure::Error("request requires batch admission".into())),
        }
    }
}

fn image_output(
    job: &Context,
    encode: driver::Png,
    batch: omni_qwen_image::BatchStats,
) -> Result<Output, Failure> {
    let filename = format!("{}.png", job.id());
    let mut report = None;
    let file = job.file("png", |path| {
        report = Some(encode(path)?);
        Ok(())
    })?;
    let mut output = Output::new(
        json!({"image_url":format!("/v1/files/{filename}"),"report":report,"batch":batch}),
        false,
    );
    output.file = Some(file);
    Ok(output)
}

fn music_output(job: &Context, product: omni_music::pipeline::Product) -> Result<Output, Failure> {
    use omni_music::pipeline::Product;
    let url = |ext: &str| format!("/v1/files/{}.{ext}", job.id());
    let mut value = match &product {
        Product::Analysis(report) => json!(report),
        Product::Score(score) => {
            let mut value = json!(score);
            value["midi_url"] = json!(url("mid"));
            if score.abc.is_some() {
                value["abc_url"] = json!(url("abc"));
            }
            value
        }
        Product::Song {
            audio,
            semantic,
            elapsed_seconds,
        } => {
            let mut value = json!({"model":"m-a-p/YuE2-3B","sample_rate":48000,"channels":2,
                "audio_seconds":audio.len() as f64/96000.0,"audio_url":url("wav"),
                "abc":semantic.plan.abc,"semantic_tokens":semantic.tokens,
                "request":semantic.plan.request,"compute_seconds":elapsed_seconds,
                "truncated":semantic.truncated||semantic.plan.truncated,
                "score_truncated":semantic.plan.truncated,"music_truncated":semantic.truncated,
                "backend":"burn"});
            if semantic.plan.abc.is_some() {
                value["abc_url"] = json!(url("abc"));
            }
            value
        }
    };
    value["result_url"] = json!(url("json"));
    let file = job.file("json", |path| {
        match &product {
            Product::Analysis(_) => {}
            Product::Score(score) => {
                std::fs::write(path.with_extension("mid"), score.midi())?;
                if let Some(abc) = &score.abc {
                    std::fs::write(path.with_extension("abc"), abc)?;
                }
            }
            Product::Song {
                audio, semantic, ..
            } => {
                omni_music::audio::write_wav(&path.with_extension("wav"), audio, 48000, 2)?;
                if let Some(abc) = &semantic.plan.abc {
                    std::fs::write(path.with_extension("abc"), abc)?;
                }
            }
        }
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&value).map_err(|e| Failure::Error(e.to_string()))?,
        )?;
        Ok(())
    })?;
    let mut output = Output::new(value, false);
    output.file = Some(file);
    Ok(output)
}

fn speech_output(
    job: &Context,
    samples: Vec<f32>,
    report: omni_breeze_tts::ScriptReport,
    batch: omni_breeze_tts::BatchStats,
) -> Result<Output, Failure> {
    let filename = format!("{}.wav", job.id());
    // A job cancelled before its first delivered sample publishes no WAV at
    // all: there is nothing to listen to, and an empty file would claim there
    // is. A non-empty cancellation keeps every delivered sample.
    let file = if samples.is_empty() && report.stopped {
        None
    } else {
        Some(job.file("wav", |path| {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: omni_breeze_tts::SAMPLE_RATE,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer =
                hound::WavWriter::create(path, spec).map_err(|e| Failure::Error(e.to_string()))?;
            for value in samples {
                writer
                    .write_sample((value.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16)
                    .map_err(|e| Failure::Error(e.to_string()))?;
            }
            writer
                .finalize()
                .map_err(|e| Failure::Error(e.to_string()))?;
            Ok(())
        })?)
    };
    // The codes of each speech text stay out of the response; the WAV carries them.
    let speech_texts: Vec<_> = report
        .speech_texts
        .iter()
        .map(|text| {
            json!({"frames":text.frames,"audio_seconds":text.audio_seconds,"elapsed_seconds":text.elapsed_seconds,
                "first_audio_seconds":text.first_audio_seconds,"stopped":text.stopped,"reached_limit":text.reached_limit})
        })
        .collect();
    let audio_url = if file.is_some() {
        json!(format!("/v1/files/{filename}"))
    } else {
        json!(null)
    };
    let mut output = Output::new(
        json!({"audio_url":audio_url,"audio_seconds":report.audio_seconds,
        "cancelled":report.stopped,"reached_limit":report.reached_limit.is_some(),"reached_limit_speech_text":report.reached_limit,
        "compute_seconds":report.elapsed_seconds,"first_audio_seconds":report.first_audio_seconds,
        "speech_texts":speech_texts,"anchor":report.anchor,"anchor_speech_texts":report.anchor_speech_texts,"batch":batch}),
        report.stopped,
    );
    output.file = file;
    Ok(output)
}

impl driver::Product {
    pub(crate) fn translation(
        report: omni_hy_mt::Translation,
        batch: omni_hy_mt::BatchStats,
    ) -> Self {
        Self::new(Kind::Translation, move |_context| {
            let cancelled = report.finish_reason == "cancelled";
            let mut value = json!(report);
            value["batch"] = json!(batch);
            Ok(Output::new(value, cancelled))
        })
    }
    pub(crate) fn transcription(
        report: omni_r2t2::stream::BatchReport,
        batch: omni_r2t2::stream::BatchStats,
    ) -> Self {
        Self::new(Kind::Transcription, move |_context| {
            let cancelled = report.cancelled;
            let mut value = json!(report);
            value["batch"] = json!(batch);
            Ok(Output::new(value, cancelled))
        })
    }
    pub(crate) fn speech(
        audio: Vec<f32>,
        report: omni_breeze_tts::ScriptReport,
        batch: omni_breeze_tts::BatchStats,
    ) -> Self {
        Self::new(Kind::Speech, move |context| {
            speech_output(context, audio, report, batch)
        })
    }
    pub(crate) fn image(encode: driver::Png, batch: omni_qwen_image::BatchStats) -> Self {
        Self::new(Kind::Image, move |context| {
            image_output(context, encode, batch)
        })
    }
    pub(crate) fn music(product: omni_music::pipeline::Product) -> Self {
        Self::new(Kind::Music, move |context| music_output(context, product))
    }
}

#[cfg(test)]
mod tests;
