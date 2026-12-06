use clap::{Parser, Subcommand};
use omni_breeze_tts::{
    CODEBOOKS, MAX_NEW_TOKENS, Model, Precision, ReferenceAudio, Result, SAMPLE_RATE, Sampling,
    ScriptBudget, ScriptEvent, ScriptOptions, SynthesisBatch, SynthesisOptions,
    codec::Codec,
    reference::{self, ReferenceEncoder},
    script::TEXT_TOKENS,
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "models/Breeze-TTS-2")]
    model: PathBuf,
    #[arg(long)]
    fp32: bool,
    /// Compare depth kernels without changing model precision (default: gemv_norm).
    #[arg(long, alias = "depth-linear", value_parser = ["stock", "gemv", "norm", "gemv_norm"])]
    depth_kernels: Option<String>,
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Synthesize {
        /// The speech script to speak. A long script is split into speech texts.
        #[arg(long)]
        text: Option<String>,
        /// Read the speech script from a UTF-8 file instead of `--text`.
        #[arg(long, conflicts_with = "text")]
        text_file: Option<PathBuf>,
        #[arg(long, default_value = "")]
        instruction: String,
        #[arg(long, default_value = "4")]
        guidance: f32,
        #[arg(long, default_value = "0.9")]
        temperature: f32,
        #[arg(long, default_value = "42")]
        seed: u64,
        /// Frame ceiling of each speech text. Above 1500 the speech synthesis
        /// leaves upstream's limits and only the model's own context applies.
        #[arg(long, default_value_t = MAX_NEW_TOKENS)]
        max_frames: usize,
        /// Text tokens each speech text of a split script may hold.
        #[arg(long, default_value_t = TEXT_TOKENS)]
        segment_tokens: usize,
        #[arg(long, default_value = "2")]
        chunk_frames: usize,
        #[arg(long)]
        cpu_depth_sampling: bool,
        /// Opt in to Metal page storage for the autoregressive backbone.
        #[arg(long)]
        paged_attention: bool,
        #[command(flatten)]
        reference: ReferenceArgs,
        #[arg(long, default_value = "breeze.wav")]
        output: PathBuf,
    },
    Codec {
        #[arg(long)]
        codes: PathBuf,
        #[arg(long, default_value = "2")]
        chunk_frames: usize,
        #[arg(long)]
        output: PathBuf,
    },
    Trace {
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "")]
        instruction: String,
        #[arg(long, default_value = "0")]
        first_codebook: u32,
        #[command(flatten)]
        reference: ReferenceArgs,
        #[arg(long)]
        output: PathBuf,
    },
    /// Diagnostic reference encoder trace and 16-codebook codes.
    Encode {
        #[arg(long)]
        audio: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Synthesize many lines from a JSONL manifest using one loaded model and continuous GPU batching.
    Batch {
        /// JSONL manifest; each line has {"id","text","output", optional "seed","instruction","reference_codes","reference_text","max_frames"}.
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, default_value = "")]
        instruction: String,
        #[arg(long, default_value = "4")]
        guidance: f32,
        #[arg(long, default_value = "0.65")]
        temperature: f32,
        #[arg(long, default_value_t = 350)]
        max_frames: usize,
        #[arg(long, default_value = "4")]
        batch_size: usize,
        #[arg(long, default_value = "4")]
        chunk_frames: usize,
        #[arg(long)]
        cpu_depth_sampling: bool,
        #[arg(long)]
        paged_attention: bool,
        #[arg(long)]
        skip_existing: bool,
        #[command(flatten)]
        reference: ReferenceArgs,
    },
}

#[derive(Deserialize)]
struct BatchItem {
    id: String,
    text: String,
    output: PathBuf,
    seed: Option<u64>,
    instruction: Option<String>,
    reference_codes: Option<PathBuf>,
    reference_text: Option<String>,
    max_frames: Option<usize>,
}

#[derive(clap::Args)]
struct ReferenceArgs {
    #[arg(
        long,
        requires = "reference_text",
        conflicts_with = "reference_codes",
        group = "reference_source"
    )]
    reference_audio: Option<PathBuf>,
    /// Precomputed codes for numerical validation.
    #[arg(
        long,
        requires = "reference_text",
        conflicts_with = "reference_audio",
        group = "reference_source"
    )]
    reference_codes: Option<PathBuf>,
    #[arg(long, requires = "reference_source")]
    reference_text: Option<String>,
}

fn load_reference<B: burn::tensor::backend::Backend>(
    args: &ReferenceArgs,
    model: &std::path::Path,
    device: &B::Device,
    cancel: &AtomicBool,
) -> Result<Option<ReferenceAudio>> {
    let Some(text) = &args.reference_text else {
        return Ok(None);
    };
    let codes = if let Some(path) = &args.reference_audio {
        let pcm = reference::read_wav(path)?;
        eprintln!("[reference] 加载参考音频编码器");
        let encoder = ReferenceEncoder::<B>::load(&model.join("audio_tokenizer"), device)?;
        let Some(encoded) =
            encoder.encode(&pcm, cancel, |p| eprintln!("[reference] {:.0}%", p * 100.0))?
        else {
            return Ok(None);
        };
        encoded.codes
    } else if let Some(path) = &args.reference_codes {
        serde_json::from_slice(&std::fs::read(path)?)?
    } else {
        return Err(omni_breeze_tts::Error::Config(
            "参考文字需要配套参考 WAV".into(),
        ));
    };
    let reference = ReferenceAudio {
        text: text.clone(),
        codes,
    };
    reference.validate()?;
    Ok(Some(reference))
}

fn write_wav(path: &std::path::Path, samples: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| omni_breeze_tts::Error::Audio(e.to_string()))?;
    for &sample in samples {
        writer
            .write_sample(sample)
            .map_err(|e| omni_breeze_tts::Error::Audio(e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| omni_breeze_tts::Error::Audio(e.to_string()))
}

fn run<B: burn::tensor::backend::Backend>(args: Args, device: B::Device) -> Result<()> {
    if let Command::Encode { audio, output } = &args.command {
        let pcm = reference::read_wav(audio)?;
        let encoder = ReferenceEncoder::<B>::load(&args.model.join("audio_tokenizer"), &device)?;
        let start = Instant::now();
        let encoded = encoder.trace(&pcm)?;
        std::fs::write(
            output,
            serde_json::to_vec(
                &serde_json::json!({"ids":encoded.codes,"tensors":encoded.tensors,"samples":pcm.len(),"elapsed_seconds":start.elapsed().as_secs_f64()}),
            )?,
        )?;
        return Ok(());
    }
    if let Command::Codec {
        codes,
        chunk_frames,
        output,
    } = &args.command
    {
        if *chunk_frames == 0 {
            return Err(omni_breeze_tts::Error::Config(
                "chunk_frames must be positive".into(),
            ));
        }
        let codes: Vec<[u32; CODEBOOKS]> = serde_json::from_slice(&std::fs::read(codes)?)?;
        let codec = Codec::<B>::load(&args.model.join("audio_tokenizer"), &device)?;
        let mut state = codec.state();
        let mut pcm = Vec::new();
        let start = Instant::now();
        for frames in codes.chunks(*chunk_frames) {
            pcm.extend(codec.decode(frames, &mut state)?);
        }
        write_wav(output, &pcm)?;
        println!(
            "{}",
            serde_json::json!({"frames":codes.len(),"samples":pcm.len(),"elapsed_seconds":start.elapsed().as_secs_f64()})
        );
        return Ok(());
    }
    let precision = if args.fp32
        || cfg!(all(
            feature = "cpu",
            not(any(feature = "wgpu", feature = "metal"))
        )) {
        Precision::F32
    } else {
        Precision::F16
    };
    let mut model = Model::<B>::load(&args.model, precision, &device, |p, message| {
        eprintln!("[{:.0}%] {message}", p * 100.0)
    })?;
    if let Some(mode) = args.depth_kernels.as_deref() {
        use omni_breeze_tts::DepthKernelMode;
        model.set_depth_kernel_mode(match mode {
            "gemv" => DepthKernelMode::Gemv,
            "norm" => DepthKernelMode::Norm,
            "gemv_norm" => DepthKernelMode::GemvNorm,
            _ => DepthKernelMode::Stock,
        });
    }
    match args.command {
        Command::Trace {
            text,
            instruction,
            first_codebook,
            reference,
            output,
        } => {
            let reference =
                load_reference::<B>(&reference, &args.model, &device, &AtomicBool::new(false))?;
            let (ids, trace) =
                model.trace_conditioned(&text, &instruction, reference.as_ref(), first_codebook)?;
            std::fs::write(
                output,
                serde_json::to_vec(&serde_json::json!({"ids":ids,"tensors":trace}))?,
            )?;
        }
        Command::Synthesize {
            text,
            text_file,
            instruction,
            guidance,
            temperature,
            seed,
            max_frames,
            segment_tokens,
            chunk_frames,
            cpu_depth_sampling,
            paged_attention,
            reference,
            output,
        } => {
            let script = match (text, text_file) {
                (Some(text), None) => text,
                (None, Some(path)) => std::fs::read_to_string(&path)?,
                _ => {
                    return Err(omni_breeze_tts::Error::Config(
                        "请用 --text 或 --text-file 之一提供要合成的文本".into(),
                    ));
                }
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let stop = cancel.clone();
            ctrlc::set_handler(move || stop.store(true, std::sync::atomic::Ordering::Release))
                .map_err(|e| omni_breeze_tts::Error::Inference(e.to_string()))?;
            let reference = load_reference::<B>(&reference, &args.model, &device, &cancel)?;
            let options = ScriptOptions {
                synthesis: SynthesisOptions {
                    text: script,
                    instruction,
                    guidance_scale: guidance,
                    sampling: Sampling {
                        temperature,
                        seed,
                        ..Default::default()
                    },
                    max_frames,
                    chunk_frames,
                    cpu_depth_sampling,
                    paged_attention,
                    reference,
                },
                budget: ScriptBudget {
                    rest: segment_tokens,
                    ..Default::default()
                },
            };
            let prepared = model.prepare_script(&options)?;
            let encoder = if prepared.needs_voice_anchor {
                eprintln!("[anchor] 加载参考音频编码器");
                Some(ReferenceEncoder::<B>::load(
                    &args.model.join("audio_tokenizer"),
                    &device,
                )?)
            } else {
                None
            };
            let mut pcm = Vec::new();
            let start = Instant::now();
            let report = model.speak_prepared(prepared, &cancel, encoder.as_ref(), |event| {
                match event {
                    ScriptEvent::Audio(chunk) => {
                        eprintln!(
                            "[audio] {:.3}s +{} samples",
                            start.elapsed().as_secs_f64(),
                            chunk.len()
                        );
                        pcm.extend_from_slice(chunk);
                    }
                    ScriptEvent::SpeechText(index, report, _) => eprintln!(
                        "[speech text {index}] {} frames, {:.3}s",
                        report.frames, report.audio_seconds
                    ),
                    ScriptEvent::Anchor(count) => {
                        eprintln!("[anchor] recorded from {count} speech texts")
                    }
                }
                Ok(())
            })?;
            write_wav(&output, &pcm)?;
            std::fs::write(
                output.with_extension("json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            println!(
                "{}",
                serde_json::json!({"audio_seconds":pcm.len() as f64/SAMPLE_RATE as f64,"speech_texts":report.speech_texts.len(),"first_audio_seconds":report.first_audio_seconds,"elapsed_seconds":report.elapsed_seconds,"rtf":report.elapsed_seconds/report.audio_seconds.max(0.001),"stopped":report.stopped,"reached_limit":report.reached_limit.is_some(),"reached_limit_speech_text":report.reached_limit,"anchor":report.anchor})
            );
        }
        Command::Batch {
            manifest,
            instruction,
            guidance,
            temperature,
            max_frames,
            batch_size,
            chunk_frames,
            cpu_depth_sampling,
            paged_attention,
            skip_existing,
            reference,
        } => {
            let cancel = Arc::new(AtomicBool::new(false));
            let stop = cancel.clone();
            ctrlc::set_handler(move || stop.store(true, std::sync::atomic::Ordering::Release))
                .map_err(|e| omni_breeze_tts::Error::Inference(e.to_string()))?;
            let default_ref = load_reference::<B>(&reference, &args.model, &device, &cancel)?;
            let raw = std::fs::read_to_string(&manifest)?;
            let mut queue: VecDeque<BatchItem> = VecDeque::new();
            let mut skipped = 0usize;
            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let item: BatchItem = serde_json::from_str(line)?;
                if skip_existing && item.output.is_file() {
                    skipped += 1;
                    continue;
                }
                queue.push_back(item);
            }
            let total = queue.len();
            eprintln!("[batch] queued={total}, skipped={skipped}, batch_size={batch_size}");
            let mut ref_cache: HashMap<(PathBuf, String), ReferenceAudio> = HashMap::new();
            let mut done = 0usize;
            let mut failed = 0usize;
            let mut total_audio_sec = 0.0f64;
            let start = Instant::now();

            if batch_size <= 1 {
                for item in queue {
                    if cancel.load(std::sync::atomic::Ordering::Acquire) {
                        break;
                    }
                    let item_ref = match (&item.reference_codes, &item.reference_text) {
                        (Some(codes_path), Some(ref_text)) => {
                            let key = (codes_path.clone(), ref_text.clone());
                            if !ref_cache.contains_key(&key) {
                                let codes: Vec<[u32; CODEBOOKS]> =
                                    serde_json::from_slice(&std::fs::read(codes_path)?)?;
                                let r = ReferenceAudio {
                                    text: ref_text.clone(),
                                    codes,
                                };
                                r.validate()?;
                                ref_cache.insert(key.clone(), r);
                            }
                            ref_cache.get(&key).cloned()
                        }
                        _ => default_ref.clone(),
                    };
                    let opts = SynthesisOptions {
                        text: item.text.clone(),
                        instruction: item
                            .instruction
                            .clone()
                            .unwrap_or_else(|| instruction.clone()),
                        guidance_scale: guidance,
                        sampling: Sampling {
                            temperature,
                            seed: item.seed.unwrap_or(42),
                            ..Default::default()
                        },
                        max_frames: item.max_frames.unwrap_or(max_frames),
                        chunk_frames,
                        cpu_depth_sampling,
                        paged_attention,
                        reference: item_ref,
                    };
                    let mut pcm = Vec::new();
                    match model.synthesize(&opts, &cancel, |samples| {
                        pcm.extend_from_slice(samples);
                        Ok(())
                    }) {
                        Ok(report) => {
                            if let Some(parent) = item.output.parent()
                                && !parent.as_os_str().is_empty()
                            {
                                std::fs::create_dir_all(parent)?;
                            }
                            let tmp = item.output.with_extension("tmp.wav");
                            write_wav(&tmp, &pcm)?;
                            std::fs::rename(&tmp, &item.output)?;
                            done += 1;
                            let dur = pcm.len() as f64 / SAMPLE_RATE as f64;
                            total_audio_sec += dur;
                            if done.is_multiple_of(10) || done == total || done <= 6 {
                                let dt = start.elapsed().as_secs_f64();
                                eprintln!(
                                    "[serial {done:4}/{total}] {} | frames={} dur={:.2}s | elapsed={:.1}s ({:.1} clips/min)",
                                    item.id,
                                    report.frames,
                                    dur,
                                    dt,
                                    (done as f64) / (dt / 60.0).max(1e-6),
                                );
                            }
                        }
                        Err(err) => {
                            eprintln!("[serial ERR] {}: {err}", item.id);
                            failed += 1;
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                println!(
                    "{}",
                    serde_json::json!({
                        "done": done,
                        "skipped": skipped,
                        "failed": failed,
                        "total_audio_seconds": total_audio_sec,
                        "elapsed_seconds": elapsed,
                        "clips_per_min": (done as f64) / (elapsed / 60.0).max(1e-6),
                        "mode": "serial",
                    })
                );
                return Ok(());
            }

            let mut engine = SynthesisBatch::new(model, batch_size)?;
            let mut active_items: BTreeMap<u64, (BatchItem, Vec<f32>)> = BTreeMap::new();

            while (!queue.is_empty() || !engine.is_idle())
                && !cancel.load(std::sync::atomic::Ordering::Acquire)
            {
                while !engine.is_full() {
                    let Some(item) = queue.pop_front() else {
                        break;
                    };
                    let item_ref = match (&item.reference_codes, &item.reference_text) {
                        (Some(codes_path), Some(ref_text)) => {
                            let key = (codes_path.clone(), ref_text.clone());
                            if !ref_cache.contains_key(&key) {
                                let codes: Vec<[u32; CODEBOOKS]> =
                                    serde_json::from_slice(&std::fs::read(codes_path)?)?;
                                let r = ReferenceAudio {
                                    text: ref_text.clone(),
                                    codes,
                                };
                                r.validate()?;
                                ref_cache.insert(key.clone(), r);
                            }
                            ref_cache.get(&key).cloned()
                        }
                        _ => default_ref.clone(),
                    };
                    let opts = SynthesisOptions {
                        text: item.text.clone(),
                        instruction: item
                            .instruction
                            .clone()
                            .unwrap_or_else(|| instruction.clone()),
                        guidance_scale: guidance,
                        sampling: Sampling {
                            temperature,
                            seed: item.seed.unwrap_or(42),
                            ..Default::default()
                        },
                        max_frames: item.max_frames.unwrap_or(max_frames),
                        chunk_frames,
                        cpu_depth_sampling,
                        paged_attention,
                        reference: item_ref,
                    };
                    match engine.try_submit(&opts, cancel.clone()) {
                        Ok(Some(req_id)) => {
                            active_items.insert(req_id, (item, Vec::new()));
                        }
                        Ok(None) => {
                            queue.push_front(item);
                            break;
                        }
                        Err(err) => {
                            eprintln!("[batch ERR submit] {}: {err}", item.id);
                            failed += 1;
                        }
                    }
                }
                if engine.is_idle() {
                    break;
                }
                for (req_id, outcome) in engine.step(|id, samples| {
                    if let Some((_, buf)) = active_items.get_mut(&id) {
                        buf.extend_from_slice(samples);
                    }
                    Ok(())
                }) {
                    let Some((item, pcm)) = active_items.remove(&req_id) else {
                        continue;
                    };
                    match outcome {
                        Ok(report) => {
                            if let Some(parent) = item.output.parent()
                                && !parent.as_os_str().is_empty()
                            {
                                std::fs::create_dir_all(parent)?;
                            }
                            let tmp = item.output.with_extension("tmp.wav");
                            write_wav(&tmp, &pcm)?;
                            std::fs::rename(&tmp, &item.output)?;
                            done += 1;
                            let dur = pcm.len() as f64 / SAMPLE_RATE as f64;
                            total_audio_sec += dur;
                            if done.is_multiple_of(10) || done == total || done <= 5 {
                                let dt = start.elapsed().as_secs_f64();
                                eprintln!(
                                    "[batch {done:4}/{total}] {} | frames={} dur={:.2}s | elapsed={:.1}s ({:.1} clips/min)",
                                    item.id,
                                    report.frames,
                                    dur,
                                    dt,
                                    (done as f64) / (dt / 60.0).max(1e-6),
                                );
                            }
                        }
                        Err(err) => {
                            eprintln!("[batch ERR run] {}: {err}", item.id);
                            failed += 1;
                        }
                    }
                }
            }
            let elapsed = start.elapsed().as_secs_f64();
            println!(
                "{}",
                serde_json::json!({
                    "done": done,
                    "skipped": skipped,
                    "failed": failed,
                    "total_audio_seconds": total_audio_sec,
                    "elapsed_seconds": elapsed,
                    "clips_per_min": (done as f64) / (elapsed / 60.0).max(1e-6),
                    "batch_stats": engine.stats(),
                })
            );
        }
        Command::Codec { .. } | Command::Encode { .. } => unreachable!(),
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    #[cfg(feature = "metal")]
    {
        use burn::backend::wgpu::{Metal, WgpuDevice, graphics, init_setup};
        let device = WgpuDevice::default();
        let setup = init_setup::<graphics::Metal>(&device, Default::default());
        eprintln!("{:?}", setup.adapter.get_info());
        run::<Metal>(args, device)
    }
    #[cfg(all(not(feature = "metal"), feature = "wgpu"))]
    {
        use burn::backend::wgpu::{Wgpu, WgpuDevice, graphics, init_setup};
        let device = WgpuDevice::default();
        let setup = init_setup::<graphics::AutoGraphicsApi>(&device, Default::default());
        eprintln!("{:?}", setup.adapter.get_info());
        run::<Wgpu>(args, device)
    }
    #[cfg(all(not(any(feature = "metal", feature = "wgpu")), feature = "cpu"))]
    {
        run::<burn::backend::NdArray>(args, Default::default())
    }
}
