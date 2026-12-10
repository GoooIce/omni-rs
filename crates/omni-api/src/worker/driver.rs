//! The sole execution seam: production engines and scripted tests both return
//! owned events. Job ownership and result publication stay in Models / Jobs.
use super::{Command, Failure, Kind, ModelPaths};
use std::{
    io::Cursor,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

pub(crate) enum Progress {
    Loading {
        progress: f64,
        message: String,
    },
    Tensors {
        current: usize,
        total: usize,
    },
    Translation(omni_hy_mt::TranslationEvent),
    Transcription(omni_r2t2::TranscriptionEvent),
    /// Cumulative delivered audio duration for a running speech script.
    SpeechAudio {
        audio_seconds: f64,
    },
    Image(omni_qwen_image::Progress),
    Music(omni_music::Progress),
}

pub(crate) enum Event {
    /// A speech script moved on to its next speech text.
    Speech {
        speech_text: usize,
        speech_texts: usize,
    },
}
impl Event {
    pub fn kind(&self) -> Kind {
        match self {
            Self::Speech { .. } => Kind::Speech,
        }
    }
}

pub(crate) enum Update {
    Progress(Progress),
    Event(Event),
}
impl Update {
    pub fn kind(&self) -> Option<Kind> {
        Some(match self {
            Self::Progress(Progress::SpeechAudio { .. }) => Kind::Speech,
            Self::Event(event) => event.kind(),
            Self::Progress(Progress::Translation(_)) => Kind::Translation,
            Self::Progress(Progress::Transcription(_)) => Kind::Transcription,
            Self::Progress(Progress::Image(_)) => Kind::Image,
            Self::Progress(Progress::Music(_)) => Kind::Music,
            // Loading progress is emitted synchronously, never by a step.
            Self::Progress(Progress::Loading { .. } | Progress::Tensors { .. }) => return None,
        })
    }
}
// Encoding consumes the image only after its engine borrow has ended. Returning
// the report keeps GeneratedImage's source-path protection inside save_png.
pub(crate) type Png = Box<dyn FnOnce(&Path) -> Result<omni_qwen_image::Report, Failure> + Send>;
type Render = Box<dyn FnOnce(&crate::jobs::Context) -> Result<crate::jobs::Output, Failure> + Send>;
/// A finished request's value and file writes. The driver builds this and does
/// not mark the inference job terminal; Jobs publishes that once.
pub(crate) struct Product {
    kind: Kind,
    render: Render,
}
impl Product {
    pub(super) fn new(
        kind: Kind,
        render: impl FnOnce(&crate::jobs::Context) -> Result<crate::jobs::Output, Failure>
        + Send
        + 'static,
    ) -> Self {
        Self {
            kind,
            render: Box::new(render),
        }
    }
    pub fn kind(&self) -> Kind {
        self.kind
    }
    pub fn render(self, context: &crate::jobs::Context) -> Result<crate::jobs::Output, Failure> {
        (self.render)(context)
    }
}
#[derive(Default)]
pub(crate) struct Step {
    pub updates: Vec<(u64, Update)>,
    pub completed: Vec<(u64, Result<Product, Failure>)>,
}
pub(crate) trait Driver: 'static {
    type Loaded;
    fn recover(&mut self) {}
    fn unload_omni(&mut self) {}
    fn is_omni_loaded(&self) -> bool {
        false
    }
    fn forget_omni(&mut self, _id: &str) -> bool {
        false
    }
    fn run_omni_live(
        &mut self,
        _job: super::omni::LiveJob,
        _context: &crate::jobs::Context,
    ) -> Result<crate::jobs::Output, Failure> {
        Err(Failure::Error(
            "live Omni transcription is unavailable in this driver".into(),
        ))
    }
    fn run_omni(
        &mut self,
        _job: super::omni::Job,
        _context: &crate::jobs::Context,
    ) -> Result<crate::jobs::Output, Failure> {
        Err(Failure::Error(
            "Omni inference is unavailable in this driver".into(),
        ))
    }
    fn load(
        &mut self,
        kind: Kind,
        cancel: &AtomicBool,
        progress: &dyn Fn(Progress),
    ) -> Result<Self::Loaded, Failure>;
    fn admit(
        &mut self,
        engine: &mut Self::Loaded,
        command: &Command,
        cancel: Arc<AtomicBool>,
        progress: &dyn Fn(Progress),
    ) -> Result<Option<u64>, Failure>;
    fn step(&mut self, engine: &mut Self::Loaded) -> Step;
}
pub(crate) struct NativeDriver {
    paths: ModelPaths,
    omni: Option<Box<omni_lfm3::model::OmniModel>>,
    omni_sessions: std::collections::HashMap<String, omni_lfm3::model::Conversation>,
}
pub(crate) enum NativeLoaded {
    Music(Box<super::music::Music>),
    Translation(Box<omni_hy_mt::Translator>),
    Transcription(Box<omni_r2t2::stream::TranscriptionBatch>),
    Speech(Box<super::speech::Speech>),
    Image(Box<omni_qwen_image::ImageBatch>),
}
impl NativeDriver {
    pub fn new(paths: ModelPaths) -> Self {
        Self {
            paths,
            omni: None,
            omni_sessions: Default::default(),
        }
    }
}
impl Driver for NativeDriver {
    type Loaded = NativeLoaded;
    fn recover(&mut self) {
        self.unload_omni();
    }
    fn unload_omni(&mut self) {
        self.omni_sessions.clear();
        self.omni = None;
    }
    fn is_omni_loaded(&self) -> bool {
        self.omni.is_some()
    }
    fn forget_omni(&mut self, id: &str) -> bool {
        self.omni_sessions.remove(id).is_some()
    }
    fn run_omni_live(
        &mut self,
        job: super::omni::LiveJob,
        context: &crate::jobs::Context,
    ) -> Result<crate::jobs::Output, Failure> {
        if self.omni.is_none() {
            self.omni = Some(Box::new(super::omni::load(&self.paths, context)?));
        }
        super::omni::run_live(self.omni.as_ref().expect("loaded Omni model"), job, context)
    }
    fn run_omni(
        &mut self,
        job: super::omni::Job,
        context: &crate::jobs::Context,
    ) -> Result<crate::jobs::Output, Failure> {
        if self.omni.is_none() {
            self.omni = Some(Box::new(super::omni::load(&self.paths, context)?));
        }
        super::omni::run(
            self.omni.as_ref().expect("loaded Omni model"),
            job,
            context,
            &mut self.omni_sessions,
        )
    }
    fn load(
        &mut self,
        kind: Kind,
        cancel: &AtomicBool,
        progress: &dyn Fn(Progress),
    ) -> Result<NativeLoaded, Failure> {
        let paths = &self.paths;
        let device = super::device();
        Ok(match kind {
            Kind::Omni => return Err(Failure::Error("Omni requests use direct execution".into())),
            Kind::Music => NativeLoaded::Music(Box::new(super::music::Music::new(paths.clone()))),
            Kind::Translation => {
                paths.check_ready(omni_hub::catalog::CheckpointId::HyMt2_7b)?;
                let model = omni_hy_mt::Model::from_directory(
                    &paths.translation,
                    paths.precision,
                    &device,
                    cancel,
                    |current, total| progress(Progress::Tensors { current, total }),
                )?;
                NativeLoaded::Translation(Box::new(omni_hy_mt::Translator::with_config(
                    model,
                    paths.cache_tokens,
                    paths.translation_batch,
                )?))
            }
            Kind::Transcription => {
                paths.check_ready(omni_hub::catalog::CheckpointId::Confucius4R2t2)?;
                let model = omni_r2t2::Model::from_directory_cancellable(
                    &paths.asr,
                    paths.precision,
                    &device,
                    cancel,
                    |value, message| {
                        progress(Progress::Loading {
                            progress: value,
                            message: message.into(),
                        })
                    },
                )?;
                NativeLoaded::Transcription(Box::new(omni_r2t2::stream::TranscriptionBatch::new(
                    Arc::new(model),
                    paths.asr_batch_size,
                )?))
            }
            Kind::Speech => {
                paths.check_ready(omni_hub::catalog::CheckpointId::BreezeTts2)?;
                let model = omni_breeze_tts::Model::load_cancellable(
                    &paths.tts,
                    paths.precision,
                    &device,
                    cancel,
                    |value, message| {
                        progress(Progress::Loading {
                            progress: value,
                            message: message.into(),
                        })
                    },
                )?;
                NativeLoaded::Speech(Box::new(super::speech::Speech::new(
                    model,
                    paths.tts.clone(),
                    paths.tts_batch_size,
                )?))
            }
            Kind::Image => {
                paths.check_ready(omni_hub::catalog::CheckpointId::QwenImage21Turbo)?;
                let model = omni_qwen_image::Model::load(
                    &paths.image,
                    paths.precision,
                    &device,
                    cancel,
                    |event| progress(Progress::Image(event)),
                )?;
                NativeLoaded::Image(Box::new(omni_qwen_image::ImageBatch::new(
                    model,
                    paths.image_batch_size,
                )?))
            }
        })
    }
    fn admit(
        &mut self,
        engine: &mut NativeLoaded,
        command: &Command,
        cancel: Arc<AtomicBool>,
        progress: &dyn Fn(Progress),
    ) -> Result<Option<u64>, Failure> {
        Ok(match (engine, command) {
            (NativeLoaded::Music(engine), Command::Music(request)) => {
                engine.admit(request, cancel)?
            }
            (NativeLoaded::Translation(engine), Command::Translate(request)) => {
                let id = engine.try_submit(request, cancel)?;
                if id.is_some() {
                    progress(Progress::Translation(omni_hy_mt::TranslationEvent {
                        delta: String::new(),
                        text: String::new(),
                        generated_tokens: 0,
                    }));
                }
                id
            }
            (NativeLoaded::Transcription(engine), Command::Transcribe { audio, config }) => {
                let source = omni_r2t2::input::WavSource::new(Cursor::new(audio.clone()))?;
                let mut config = config.clone();
                config.paged_attention = self.paths.asr_paged_attention;
                engine.try_submit(config, source, cancel)?
            }
            (NativeLoaded::Speech(engine), Command::Speech(request)) => {
                let mut options = omni_breeze_tts::SynthesisOptions {
                    text: request.text.clone(),
                    instruction: request.instruction.clone(),
                    max_frames: request.ceiling(),
                    guidance_scale: request.guidance_scale,
                    paged_attention: self.paths.tts_paged_attention,
                    ..Default::default()
                };
                options.sampling.seed = request.seed;
                engine.admit(
                    options,
                    omni_breeze_tts::ScriptBudget::default(),
                    cancel,
                    progress,
                )?
            }
            (NativeLoaded::Image(engine), Command::Image(request)) => {
                engine.try_submit(&request.options(), cancel, |event| {
                    progress(Progress::Image(event))
                })?
            }
            _ => {
                return Err(Failure::Error(
                    "model driver protocol error: wrong resident model".into(),
                ));
            }
        })
    }
    fn step(&mut self, engine: &mut NativeLoaded) -> Step {
        let mut step = Step::default();
        match engine {
            NativeLoaded::Music(engine) => return engine.step(),
            NativeLoaded::Translation(engine) => {
                let results = pollster::block_on(engine.step(|id, event| {
                    step.updates
                        .push((id, Update::Progress(Progress::Translation(event))));
                }));
                let batch = engine.batch_stats();
                step.completed = results
                    .into_iter()
                    .map(|(id, result)| {
                        (
                            id,
                            result
                                .map(|report| Product::translation(report, batch))
                                .map_err(Failure::from),
                        )
                    })
                    .collect();
            }
            NativeLoaded::Transcription(engine) => {
                let results = engine.step(|id, event| {
                    step.updates
                        .push((id, Update::Progress(Progress::Transcription(event))));
                    Ok(())
                });
                let batch = engine.stats();
                step.completed = results
                    .into_iter()
                    .map(|(id, result)| {
                        (
                            id,
                            result
                                .map(|report| Product::transcription(report, batch))
                                .map_err(Failure::from),
                        )
                    })
                    .collect();
            }
            NativeLoaded::Speech(engine) => return engine.step(),
            NativeLoaded::Image(engine) => {
                let results = engine.step(|id, event| {
                    step.updates
                        .push((id, Update::Progress(Progress::Image(event))))
                });
                let batch = engine.stats();
                step.completed = results
                    .into_iter()
                    .map(|(id, result)| {
                        (
                            id,
                            result
                                .map(|image| {
                                    Product::image(
                                        Box::new(move |path| {
                                            image.save_png(path)?;
                                            Ok(image.report)
                                        }),
                                        batch,
                                    )
                                })
                                .map_err(Failure::from),
                        )
                    })
                    .collect();
            }
        }
        step
    }
}
