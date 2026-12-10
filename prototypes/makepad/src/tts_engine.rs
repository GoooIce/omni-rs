use crate::engine_harness::Failure;
use crate::{
    gpu, model_location,
    playback::{DeviceAudio, Playback, PlaybackStats},
    playback_buffer::DurationHistory,
    resampler::NativeResampler,
    speech_enhancer::ExternalSpeechEnhancer,
    tts_script_schedule::{ScriptNotice, ScriptPlayback, duration_voice, estimate_script_segments},
};
use omni_breeze_tts::{
    Model, ReferenceAudio, SAMPLE_RATE, ScriptBudget, ScriptOptions, SynthesisOptions,
    enhancement::{self, CompleteError, Pair, Source},
    reference::{self, ReferenceEncoder},
};
use omni_hub::catalog::CheckpointId;
use omni_hub::providers::{
    DEFAULT_TTS_FORMAT, DEFAULT_TTS_VOICE, ExternalProviderTarget, ProviderError,
    SpeechSynthesisRequest,
};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

pub enum Command {
    Load(PathBuf),
    Synthesize {
        options: SynthesisOptions,
        reference: Option<ReferenceInput>,
        design: bool,
    },
    SynthesizeExternal {
        text: String,
        target: ExternalProviderTarget,
    },
    EnhanceExternal {
        source: Source,
        prompt: String,
        seed: u64,
        target: ExternalProviderTarget,
    },
    Replay(Arc<[f32]>),
    UseDesign,
}
#[derive(Clone)]
pub enum ReferenceInput {
    File { path: PathBuf, text: String },
    Designed,
}
struct Design {
    text: String,
    seed: u64,
}
#[derive(serde::Serialize)]
pub struct Update {
    pub kind: &'static str,
    pub message: String,
    pub progress: f64,
    pub audio_seconds: f64,
    pub elapsed: f64,
    pub first_audio: Option<f64>,
    pub reusable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub design_seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub playback: Option<PlaybackStats>,
    /// How the opening speech text played, once a script moves on to the rest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opening_playback: Option<PlaybackStats>,
    #[serde(skip)]
    pub audio: Option<Arc<[f32]>>,
    #[serde(skip)]
    pub enhanced_pair: Option<Pair>,
}
impl Update {
    fn status(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            progress: 0.0,
            audio_seconds: 0.0,
            elapsed: 0.0,
            first_audio: None,
            reusable: false,
            design_seed: None,
            reference_text: None,
            playback: None,
            opening_playback: None,
            audio: None,
            enhanced_pair: None,
        }
    }
}
impl crate::engine_harness::Event for Update {
    fn lifecycle(kind: crate::engine_harness::Lifecycle, message: String, progress: f64) -> Self {
        let mut update = Self::status(kind.as_str(), message);
        update.progress = progress;
        update
    }
    fn trace(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}
fn script_notice_to_update(notice: ScriptNotice) -> Update {
    match notice {
        ScriptNotice::Audio {
            message,
            audio_seconds,
            elapsed,
            first_audio,
            playback,
        } => {
            let mut update = Update::status("audio", message);
            update.audio_seconds = audio_seconds;
            update.elapsed = elapsed;
            update.first_audio = first_audio;
            update.playback = playback;
            update
        }
        ScriptNotice::Notice(message) => Update::status("notice", message),
    }
}

pub fn check_files(directory: &Path) -> Result<(), String> {
    model_location::check_checkpoint_ready(CheckpointId::BreezeTts2, directory)
}

pub type Engine = crate::engine_harness::Engine<Worker>;

pub struct Worker {
    device: Option<gpu::Device>,
    model: Option<Model>,
    model_path: PathBuf,
    reference_encoder: Option<ReferenceEncoder>,
    reference_cache: Option<(Vec<f32>, Vec<[u32; 16]>)>,
    pcm: Vec<f32>,
    completed_design: Option<Design>,
    designed_reference: Option<ReferenceAudio>,
    duration_history: DurationHistory,
}

impl Worker {
    fn prepare_for_load(&mut self, path: &Path) {
        self.pcm.clear();
        self.completed_design = None;
        if !self.model_path.as_os_str().is_empty() && self.model_path != path {
            self.designed_reference = None;
        }
        self.model_path = path.to_owned();
    }
}

impl crate::engine_harness::Adapter for Worker {
    type Command = Command;
    type Update = Update;
    type Error = Failure;
    fn is_cancelled(error: &Failure) -> bool {
        matches!(error, Failure::Cancelled)
    }
    const NAME: &'static str = "breeze";

    fn uses_model(command: &Command) -> bool {
        !matches!(command, Command::Replay(_))
    }
    fn new() -> Self {
        Self {
            device: None,
            model: None,
            model_path: PathBuf::new(),
            reference_encoder: None,
            reference_cache: None,
            pcm: Vec::new(),
            completed_design: None,
            designed_reference: None,
            duration_history: DurationHistory::default(),
        }
    }
    fn unload(&mut self) {
        self.model = None;
        self.reference_encoder = None;
        self.reference_cache = None;
        // Retain lightweight CPU-only `designed_reference` across LRU eviction so
        // reloading the same Breeze checkpoint (e.g. after local text_encoder runs)
        // keeps the active designed voice usable.
        self.duration_history = DurationHistory::default();
    }
    fn load_path(command: &Command) -> Option<&Path> {
        if let Command::Load(path) = command {
            Some(path)
        } else {
            None
        }
    }
    fn check_files(path: &Path) -> Result<(), String> {
        check_files(path)
    }

    fn load(
        &mut self,
        path: &Path,
        context: &crate::engine_harness::Context<Update>,
    ) -> Result<Update, Failure> {
        self.prepare_for_load(path);
        let Self { device, model, .. } = self;
        let start = Instant::now();
        let dev = device.get_or_insert_with(gpu::device);
        *model = Some(
            Model::load_cancellable(
                &path,
                gpu::default_precision(),
                dev,
                &context.stop,
                |progress, message| {
                    context.loading(progress, message);
                },
            )
            .map_err(|err| match Failure::from(err) {
                Failure::Cancelled => Failure::Cancelled,
                Failure::Error(msg) => {
                    Failure::Error(crate::ui_feedback::format_checkpoint_io_error(
                        CheckpointId::BreezeTts2,
                        path,
                        &msg,
                    ))
                }
            })?,
        );
        let mut ready = Update::status(
            "ready",
            format!(
                "Breeze-TTS-2 已就绪 · {} · 载入 {:.1} s",
                gpu::backend_label(),
                start.elapsed().as_secs_f64()
            ),
        );
        ready.progress = 1.0;
        Ok(ready)
    }

    fn run(
        &mut self,
        command: Command,
        context: &crate::engine_harness::Context<Update>,
    ) -> Result<Update, Failure> {
        let Self {
            device,
            model,
            model_path,
            reference_encoder,
            reference_cache,
            pcm,
            completed_design,
            designed_reference,
            duration_history,
        } = self;
        let stop = &context.stop;
        let sender = &context.updates;
        match command {
            Command::Load(_) => unreachable!("load is handled by the harness"),
            Command::EnhanceExternal {
                source,
                prompt,
                seed,
                target,
            } => {
                let model = model.as_ref().ok_or("语音合成模型尚未就绪")?;
                sender.publish(Update::status(
                    "progress",
                    format!("正在通过 {} 增强朗读提示…", target.display_badge()),
                ));
                let mut external = ExternalSpeechEnhancer::from_target(&target)?;
                let pair = enhancement::enhance(
                    &mut external,
                    &prompt,
                    &source,
                    seed,
                    stop,
                    |speech, instruction| model.enhancement_within_budget(speech, instruction),
                )
                .map_err(|err| match err {
                    CompleteError::Cancelled => Failure::Cancelled,
                    CompleteError::Failed(reason) => Failure::Error(reason),
                })?;
                let mut update = Update::status("enhanced", "提示词增强完成，开始合成");
                update.enhanced_pair = Some(pair);
                Ok(update)
            }
            Command::SynthesizeExternal { text, target } => {
                pcm.clear();
                *completed_design = None;
                let start = Instant::now();
                sender.publish(Update::status(
                    "progress",
                    format!("正在请求 {} 合成语音…", target.display_badge()),
                ));
                let client = target.client().map_err(|e| Failure::Error(e.to_string()))?;
                let voice = target
                    .voice
                    .clone()
                    .unwrap_or_else(|| DEFAULT_TTS_VOICE.to_owned());
                let response_format = target
                    .response_format
                    .clone()
                    .unwrap_or_else(|| DEFAULT_TTS_FORMAT.to_owned());
                let decoded = client
                    .synthesize_speech(
                        &SpeechSynthesisRequest {
                            model: target.model.clone(),
                            input: text,
                            voice,
                            response_format,
                            speed: target.speed,
                        },
                        stop,
                    )
                    .map_err(|err| match err {
                        ProviderError::Cancelled => Failure::Cancelled,
                        other => Failure::Error(other.to_string()),
                    })?;
                let samples_24k = resample_to_24k(&decoded.samples, decoded.sample_rate)
                    .map_err(Failure::Error)?;
                *pcm = samples_24k;
                let elapsed = start.elapsed().as_secs_f64();
                let audio_seconds = pcm.len() as f64 / SAMPLE_RATE as f64;
                let audio_arc: Arc<[f32]> = Arc::from(pcm.as_slice());

                let mut generated = Update::status("generated", "外部音频已解码 · 开始播放");
                generated.audio = Some(audio_arc.clone());
                generated.audio_seconds = audio_seconds;
                context.release_inference();
                sender.publish(generated);

                let playback_stats = if stop.load(Ordering::Acquire) {
                    None
                } else {
                    match Playback::open(stop.clone(), None) {
                        Ok(mut output) => {
                            for chunk in audio_arc.chunks(3840) {
                                if stop.load(Ordering::Acquire) {
                                    break;
                                }
                                let _ = output.push(chunk);
                            }
                            let _ = output.drain();
                            let stats = output.stats();
                            drop(output);
                            stats
                        }
                        Err(_) => None,
                    }
                };
                let mut u = Update::status(
                    "done",
                    if stop.load(Ordering::Acquire) {
                        format!(
                            "已停止播放 · 可试听或保存 WAV（{}）",
                            target.display_badge()
                        )
                    } else {
                        format!("外部合成完成 · 可保存 WAV（{}）", target.display_badge())
                    },
                );
                u.audio_seconds = audio_seconds;
                u.elapsed = elapsed;
                u.first_audio = Some(elapsed);
                u.playback = playback_stats;
                Ok(u)
            }
            Command::Synthesize {
                mut options,
                reference,
                design,
            } => {
                let model = model.as_ref().ok_or("语音合成模型尚未就绪")?;
                pcm.clear();
                *completed_design = None;
                if design
                    && (options.instruction.trim().is_empty()
                        || reference.is_some()
                        || options.reference.is_some())
                {
                    return Err("音色设计需要声音描述，请使用无参考音频的设计模式".into());
                }
                let start = Instant::now();
                if matches!(&reference, Some(ReferenceInput::Designed)) {
                    options.reference =
                        Some(designed_reference.clone().ok_or("请先设计并选用一个音色")?);
                    sender.publish(Update::status(
                        "reference_cached",
                        "使用已设计音色 · 正在生成首段音频",
                    ));
                } else if !design {
                    // User explicitly cleared or replaced the designed voice with a WAV file.
                    *designed_reference = None;
                }
                if let Some(ReferenceInput::File { path, text }) = reference {
                    sender.publish(Update::status("reference", "读取参考 WAV…"));
                    let samples =
                        reference::read_wav(&path).map_err(|err| match Failure::from(err) {
                            Failure::Cancelled => Failure::Cancelled,
                            Failure::Error(msg) => Failure::Error(
                                crate::ui_feedback::format_file_io_error("参考 WAV", &path, &msg),
                            ),
                        })?;
                    let codes = if let Some((cached, codes)) = reference_cache.as_ref() {
                        (cached == &samples).then(|| codes.clone())
                    } else {
                        None
                    };
                    let codes = if let Some(codes) = codes {
                        sender.publish(Update::status(
                            "reference_cached",
                            "参考声音已缓存 · 正在生成首段音频",
                        ));
                        Some(codes)
                    } else if stop.load(Ordering::Acquire) {
                        None
                    } else {
                        if reference_encoder.is_none() {
                            sender.publish(Update::status("reference", "首次加载参考音频编码器…"));
                            let dev = device.get_or_insert_with(gpu::device);
                            *reference_encoder = Some(
                                ReferenceEncoder::load_cancellable(
                                    &model_path.join("audio_tokenizer"),
                                    dev,
                                    &stop,
                                )
                                .map_err(
                                    |err| match Failure::from(err) {
                                        Failure::Cancelled => Failure::Cancelled,
                                        Failure::Error(msg) => Failure::Error(
                                            crate::ui_feedback::format_checkpoint_io_error(
                                                CheckpointId::BreezeTts2,
                                                model_path,
                                                &msg,
                                            ),
                                        ),
                                    },
                                )?,
                            );
                        }
                        let encoded = reference_encoder
                            .as_ref()
                            .unwrap()
                            .encode(&samples, &stop, |p| {
                                let mut update = Update::status(
                                    "reference",
                                    format!("正在编码参考声音 · {:.0}%", p * 100.0),
                                );
                                update.progress = p;
                                sender.publish(update);
                            })
                            .map_err(Failure::from)?;
                        encoded.map(|encoded| {
                            *reference_cache = Some((samples, encoded.codes.clone()));
                            encoded.codes
                        })
                    };
                    if let Some(codes) = codes {
                        options.reference = Some(ReferenceAudio { text, codes });
                    } else {
                        return Ok(Update::status("done", "已停止 · 尚未生成音频"));
                    }
                }
                // A long script is spoken as several speech texts, prepared
                // once: the estimate below and the synthesis share this split.
                // Without a reference recording they would each pick their own
                // voice, so the encoder that records the opening as their
                // shared reference is loaded before the first audio.
                let script = ScriptOptions {
                    synthesis: options.clone(),
                    budget: ScriptBudget::default(),
                };
                let prepared = model.prepare_script(&script).map_err(Failure::from)?;
                let speech_texts = prepared.texts.len();
                if prepared.needs_voice_anchor && reference_encoder.is_none() {
                    sender.publish(Update::status("reference", "首次加载参考音频编码器…"));
                    let dev = device.get_or_insert_with(gpu::device);
                    *reference_encoder = Some(
                        ReferenceEncoder::load_cancellable(
                            &model_path.join("audio_tokenizer"),
                            dev,
                            stop,
                        )
                        .map_err(|err| match Failure::from(err) {
                            Failure::Cancelled => Failure::Cancelled,
                            Failure::Error(msg) => {
                                Failure::Error(crate::ui_feedback::format_checkpoint_io_error(
                                    CheckpointId::BreezeTts2,
                                    model_path,
                                    &msg,
                                ))
                            }
                        })?,
                    );
                }
                // Keep synthesis/save usable on machines with no audio output.
                let voice = duration_voice(&options);
                let estimates = estimate_script_segments(
                    duration_history,
                    voice,
                    &options.text,
                    &prepared.texts[0].text,
                    speech_texts,
                    options.max_frames,
                );
                // The opening speech text plays as it arrives. The rest waits on
                // its own stream until enough is banked to play without stopping.
                let mut playback = ScriptPlayback::open(
                    DeviceAudio,
                    stop.clone(),
                    speech_texts,
                    false,
                    start,
                    estimates,
                    &mut |notice| sender.publish(script_notice_to_update(notice)),
                );
                let report = model
                    .speak_prepared(prepared, &stop, reference_encoder.as_ref(), |event| {
                        playback.on_event(event, &mut |notice| {
                            sender.publish(script_notice_to_update(notice))
                        })
                    })
                    .map_err(Failure::from)?;
                let elapsed = start.elapsed().as_secs_f64();
                let first = playback.first_audio();
                let audio_seconds = playback.audio_seconds();
                *pcm = playback.take_pcm();
                let pcm_empty = pcm.is_empty();
                let mut generated = Update::status("generated", "生成完成 · 可保存音频");
                if !pcm_empty {
                    generated.audio = Some(Arc::from(pcm.as_slice()));
                }
                generated.audio_seconds = report.audio_seconds;
                context.release_inference();
                sender.publish(generated);
                if !report.stopped && report.reached_limit.is_none() {
                    duration_history.observe(voice, &options.text, report.audio_seconds);
                }
                playback.drain(|stats| {
                    let mut u =
                        Update::status("draining", "生成完成 · 正在播放剩余音频 · 可以随时停止");
                    u.audio_seconds = audio_seconds;
                    u.elapsed = elapsed;
                    u.first_audio = first;
                    u.playback = Some(stats);
                    sender.publish(u);
                })?;
                let mut u = Update::status(
                    "done",
                    if stop.load(Ordering::Acquire) || report.stopped {
                        if pcm_empty {
                            "已停止 · 尚未生成音频".into()
                        } else {
                            "已停止 · 可保存已生成音频".into()
                        }
                    } else if let Some(index) = report.reached_limit {
                        // A speech text that reaches the ceiling leaves its unread
                        // words unlocatable, so the script stops there.
                        let seconds = options.max_frames * 8 / 100;
                        if speech_texts > 1 {
                            format!(
                                "第 {} 段达到单段 {seconds} 秒生成上限 · 其后 {} 段未合成 · 可保存已生成音频",
                                index + 1,
                                speech_texts - index - 1
                            )
                        } else {
                            format!("已达到单段 {seconds} 秒生成上限 · 请缩短文本后重试")
                        }
                    } else {
                        "合成完成 · 可保存 WAV".into()
                    },
                );
                u.audio_seconds = audio_seconds;
                // Include reference preparation in the user-visible latency.
                u.elapsed = elapsed;
                u.first_audio = first;
                u.playback = playback.stats();
                u.opening_playback = playback.opening_playback();
                if design
                    && !stop.load(Ordering::Acquire)
                    && !report.stopped
                    && report.reached_limit.is_none()
                    && !pcm_empty
                {
                    // Snapshot the text used for this waveform, rather than
                    // reading inputs that the user may have edited meanwhile.
                    *completed_design = Some(Design {
                        text: options.text.clone(),
                        seed: options.sampling.seed,
                    });
                    u.reusable = true;
                    u.design_seed = Some(options.sampling.seed);
                    u.message = "音色设计完成 · 可再次试听，或使用此音色朗读新文字".into();
                }
                // Close the old device stream before admitting the next job.
                drop(playback);
                Ok(u)
            }
            Command::Replay(pcm) => {
                if pcm.is_empty() {
                    return Err("还没有可试听的音频".into());
                }
                let mut output = Playback::open(stop.clone(), None)?;
                sender.publish(Update::status(
                    "replaying",
                    "正在试听已有音频 · 可以随时停止",
                ));
                for chunk in pcm.chunks(3840) {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    output.push(chunk)?;
                }
                output.drain()?;
                let mut u = Update::status(
                    "replayed",
                    if stop.load(Ordering::Acquire) {
                        "试听已停止"
                    } else {
                        "试听结束"
                    },
                );
                u.playback = output.stats();
                drop(output);
                Ok(u)
            }
            Command::UseDesign => {
                let design = completed_design
                    .as_ref()
                    .ok_or("请先完整生成一个音色候选，再使用此音色")?;
                sender.publish(Update::status("reference", "正在准备已设计音色…"));
                if reference_encoder.is_none() && !stop.load(Ordering::Acquire) {
                    let dev = device.get_or_insert_with(gpu::device);
                    *reference_encoder = Some(
                        ReferenceEncoder::load_cancellable(
                            &model_path.join("audio_tokenizer"),
                            dev,
                            &stop,
                        )
                        .map_err(|err| match Failure::from(err) {
                            Failure::Cancelled => Failure::Cancelled,
                            Failure::Error(msg) => {
                                Failure::Error(crate::ui_feedback::format_checkpoint_io_error(
                                    CheckpointId::BreezeTts2,
                                    model_path,
                                    &msg,
                                ))
                            }
                        })?,
                    );
                }
                let encoded = if stop.load(Ordering::Acquire) {
                    None
                } else {
                    reference_encoder
                        .as_ref()
                        .unwrap()
                        .encode(&pcm, &stop, |p| {
                            let mut u = Update::status(
                                "reference",
                                format!("正在准备已设计音色 · {:.0}%", p * 100.0),
                            );
                            u.progress = p;
                            sender.publish(u);
                        })
                        .map_err(Failure::from)?
                };
                if let Some(encoded) = encoded {
                    *designed_reference = Some(ReferenceAudio {
                        text: design.text.clone(),
                        codes: encoded.codes,
                    });
                    let mut u =
                        Update::status("voice_ready", "已选用设计音色 · 修改朗读文字后即可合成");
                    u.reference_text = Some(design.text.clone());
                    u.design_seed = Some(design.seed);
                    Ok(u)
                } else {
                    Ok(Update::status(
                        "voice_cancelled",
                        "已取消准备音色 · 仍可试听或重新选用",
                    ))
                }
            }
        }
    }
}

pub fn resample_to_24k(samples: &[f32], sample_rate: u32) -> Result<Vec<f32>, String> {
    if sample_rate == SAMPLE_RATE {
        return Ok(samples.to_vec());
    }
    NativeResampler::new(sample_rate, SAMPLE_RATE)
        .and_then(|mut r| r.push(samples, true))
        .map_err(|e| format!("外部 TTS 重采样至 24 kHz 失败：{e}"))
}

#[cfg(test)]
mod external_tts_tests {
    use super::*;

    #[test]
    fn resample_external_speech_converts_16k_to_24k_length() {
        let input = vec![0.1f32; 1600]; // 100ms at 16 kHz
        let out = resample_to_24k(&input, 16_000).unwrap();
        assert!((out.len() as isize - 2400).abs() <= 48, "got {}", out.len());
    }

    #[test]
    fn designed_reference_survives_lru_unload_for_same_checkpoint_reload() {
        use crate::engine_harness::Adapter;

        let mut worker = Worker::new();
        worker.model_path = PathBuf::from("/models/Breeze-TTS-2");
        worker.designed_reference = Some(ReferenceAudio {
            text: "你好，这是设计好的音色参考文本。".to_owned(),
            codes: vec![[1u32; 16]; 8],
        });

        // Simulated LRU eviction by local Qwen-Image/text_encoder must NOT drop designed_reference.
        worker.unload();
        assert!(
            worker.designed_reference.is_some(),
            "designed_reference must survive LRU unload so Breeze reload can synthesize with it"
        );

        // Reloading the same checkpoint path preserves designed_reference.
        worker.prepare_for_load(Path::new("/models/Breeze-TTS-2"));
        assert!(
            worker.designed_reference.is_some(),
            "reloading the same checkpoint path must preserve designed_reference"
        );

        // Loading a different checkpoint path clears designed_reference.
        worker.prepare_for_load(Path::new("/models/Breeze-TTS-2-other"));
        assert!(
            worker.designed_reference.is_none(),
            "loading a different checkpoint path must clear stale designed_reference"
        );
    }
}
