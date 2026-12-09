use burn::tensor::{Device, Tensor, TensorData};
use clap::{Parser, Subcommand, ValueEnum};
#[cfg(feature = "microphone")]
use omni_r2t2::input::AudioSource;
use omni_r2t2::{
    Model, ModelConfig, Precision, StreamConfig, TextPostprocess, TranscriptionEvent,
    input::{self, PcmSource, RunOptions, WavSource},
};
use std::{io::Write, path::PathBuf, sync::Arc, time::Instant};

#[derive(Parser)]
#[command(version, about = "Confucius4-R2T2 streaming ASR using Burn")]
struct Args {
    #[arg(long, value_enum, default_value = "auto", global = true)]
    backend: DeviceKind,
    #[arg(long, value_enum, default_value = "f16", global = true)]
    precision: FloatKind,
    #[command(subcommand)]
    command: Command,
}
#[derive(Clone, Copy, ValueEnum)]
enum DeviceKind {
    Auto,
    Metal,
    Wgpu,
    Cpu,
}
#[derive(Clone, Copy, ValueEnum)]
enum FloatKind {
    F16,
    F32,
}

#[derive(Subcommand)]
enum Command {
    /// Check backend initialization, matrix multiplication, and GPU readback.
    Doctor,
    /// Show the checkpoint architecture without loading GPU weights.
    Inspect {
        #[arg(long)]
        model: PathBuf,
    },
    /// Stream WAV, stdin s16le PCM, or microphone input.
    Transcribe(Transcribe),
}

#[derive(clap::Args)]
struct Transcribe {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, group = "input")]
    audio: Option<PathBuf>,
    /// Read mono, 16 kHz, signed 16-bit little-endian PCM until EOF.
    #[arg(long, group = "input")]
    stdin_pcm: bool,
    /// Live input from the system default microphone (requires microphone feature).
    #[arg(long, group = "input")]
    microphone: bool,
    /// Set "auto" to detect language.
    #[arg(long, default_value = "Chinese")]
    language: String,
    #[arg(long, default_value = "")]
    context: String,
    #[arg(long, default_value_t = 160)]
    chunk_ms: usize,
    #[arg(long, default_value_t = 160)]
    lookahead_ms: usize,
    #[arg(long, default_value_t = 1)]
    unfixed_tokens: usize,
    #[arg(long, default_value_t = 4)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = 128)]
    final_max_tokens: usize,
    #[arg(long, default_value_t = 16)]
    window_seconds: usize,
    #[arg(long, default_value_t = 4096)]
    max_context_tokens: usize,
    /// Text cleanup policy (legacy or official R2T2 streaming helpers).
    #[arg(long, default_value = "legacy", value_parser = ["legacy", "official"])]
    text_postprocess: String,
    /// Confirm an unchanged rollback tail after this many ms (0 disables).
    #[arg(long, default_value_t = 0)]
    stable_tail_ms: usize,
    /// Minimum digital silence supplied virtually at EOF (0..1000 ms).
    #[arg(long, default_value_t = 0)]
    final_padding_ms: usize,
    /// Emit one JSON event per decoding step instead of plain transcript deltas.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value = "false", require_equals = true)]
    json: bool,
    /// Pace WAV packets against a monotonic clock for a real-time playback simulation.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value = "false", require_equals = true)]
    realtime: bool,
    /// Run the WAV once silently to compile/tune kernels before measuring it.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value = "false", require_equals = true)]
    warmup: bool,
    /// Recompute the model prefix for cache parity debugging.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value = "false", require_equals = true)]
    no_cache: bool,
}

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

fn parse_args<I, T>(arguments: I) -> Result<Args, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let args = Args::try_parse_from(arguments)?;
    if let Command::Transcribe(options) = &args.command
        && options.warmup
        && options.audio.is_none()
    {
        return Err(clap::Error::raw(
            clap::error::ErrorKind::MissingRequiredArgument,
            "--warmup=true requires --audio",
        ));
    }
    Ok(args)
}

fn main() -> AnyResult<()> {
    let args = parse_args(std::env::args_os()).unwrap_or_else(|error| error.exit());
    if let Command::Inspect { model } = &args.command {
        let config = ModelConfig::from_json(&std::fs::read(model.join("config.json"))?)?;
        println!("{}", serde_json::to_string_pretty(&config)?);
        return Ok(());
    }
    let precision = match args.precision {
        FloatKind::F16 => Precision::F16,
        FloatKind::F32 => Precision::F32,
    };
    let backend = match args.backend {
        DeviceKind::Auto if cfg!(all(target_os = "macos", feature = "metal")) => DeviceKind::Metal,
        DeviceKind::Auto if cfg!(feature = "wgpu") => DeviceKind::Wgpu,
        DeviceKind::Auto if cfg!(feature = "cpu") => DeviceKind::Cpu,
        DeviceKind::Auto => {
            return Err(
                "No backend enabled. Build with metal or wgpu; cpu is for reference diagnostics."
                    .into(),
            );
        }
        selected => selected,
    };
    match backend {
        DeviceKind::Metal => {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                let device = Device::metal(Default::default());
                run(&args.command, precision, &device)
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            Err("Metal needs macOS and the metal feature".into())
        }
        DeviceKind::Wgpu => {
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            {
                let device = Device::wgpu(Default::default());
                run(&args.command, precision, &device)
            }
            #[cfg(not(any(feature = "wgpu", feature = "metal")))]
            Err("WGPU needs the wgpu feature".into())
        }
        DeviceKind::Cpu => {
            #[cfg(feature = "cpu")]
            {
                if precision != Precision::F32 {
                    eprintln!("CPU reference backend uses FP32 precision.");
                }
                run(&args.command, Precision::F32, &Device::flex())
            }
            #[cfg(not(feature = "cpu"))]
            Err("Build with --no-default-features --features native,cpu".into())
        }
        DeviceKind::Auto => unreachable!(),
    }
}

fn run(command: &Command, precision: Precision, device: &Device) -> AnyResult<()> {
    precision.validate_device(device)?;
    match command {
        Command::Doctor => {
            let a = Tensor::<2>::from_data(
                TensorData::new(vec![0.125_f32; 128 * 512], [128, 512]),
                device,
            )
            .cast(precision.dtype());
            let b = Tensor::<2>::from_data(
                TensorData::new(vec![0.25_f32; 512 * 512], [512, 512]),
                device,
            )
            .cast(precision.dtype());
            let start = Instant::now();
            let data = pollster::block_on(a.matmul(b).into_data_async())
                .map_err(|e| format!("backend execution failed: {e:?}"))?
                .convert::<f32>();
            let values = data
                .as_slice::<f32>()
                .map_err(|e| format!("readback failed: {e:?}"))?;
            if values.len() != 128 * 512
                || values
                    .iter()
                    .any(|&v| !v.is_finite() || (v - 16.0).abs() > 0.01)
            {
                return Err("matrix multiplication returned an incorrect result".into());
            }
            println!(
                "Backend OK: {precision:?}, [128,512] x [512,512] matmul/readback {:.2} ms (includes cold compilation)",
                start.elapsed().as_secs_f64() * 1000.0
            );
            Ok(())
        }
        Command::Transcribe(options) => {
            if options.audio.is_none() && !options.stdin_pcm && !options.microphone {
                return Err("choose --audio FILE, --stdin-pcm, or --microphone".into());
            }
            let load_start = Instant::now();
            eprintln!("Loading {} ({precision:?})", options.model.display());
            let loaded = Model::from_directory(&options.model, precision, device)?;
            device
                .sync()
                .map_err(|e| format!("weight initialization failed: {e:?}"))?;
            eprintln!("Burn backend: {device:?}");
            let model = Arc::new(loaded);
            eprintln!(
                "Weights loaded in {:.2}s",
                load_start.elapsed().as_secs_f64()
            );
            let config = StreamConfig {
                chunk_ms: options.chunk_ms,
                lookahead_ms: options.lookahead_ms,
                language: if options.language.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(options.language.clone())
                },
                context: options.context.clone(),
                unfixed_tokens: options.unfixed_tokens,
                max_new_tokens: options.max_new_tokens,
                final_max_tokens: options.final_max_tokens,
                window_seconds: options.window_seconds,
                max_context_tokens: options.max_context_tokens,
                paged_attention: false,
                reuse_cache: !options.no_cache,
                text_postprocess: if options.text_postprocess == "official" {
                    TextPostprocess::Official
                } else {
                    TextPostprocess::Legacy
                },
                stable_tail_ms: options.stable_tail_ms,
                final_padding_ms: options.final_padding_ms,
            };
            if options.warmup {
                eprintln!("Warming kernels with one full WAV pass...");
                input::transcribe(
                    model.clone(),
                    config.clone(),
                    WavSource::open(options.audio.as_ref().unwrap())?,
                    RunOptions::default(),
                    |_| Ok(()),
                )?;
            }
            let emit = |event| emit_event(event, options.json);
            let statistics = if let Some(path) = &options.audio {
                input::transcribe(
                    model,
                    config,
                    WavSource::open(path)?,
                    RunOptions {
                        realtime: options.realtime,
                        ..Default::default()
                    },
                    emit,
                )?
            } else if options.stdin_pcm {
                input::transcribe(
                    model,
                    config,
                    PcmSource::new(std::io::stdin().lock()),
                    RunOptions::default(),
                    emit,
                )?
            } else {
                #[cfg(feature = "microphone")]
                {
                    let source = input::Microphone::open()?;
                    eprintln!(
                        "Listening on {} at {} Hz. Ctrl-C stops decoding and keeps committed text.",
                        source.name(),
                        source.sample_rate()
                    );
                    let run = RunOptions::default();
                    let stop = run.stop.clone();
                    ctrlc::set_handler(move || {
                        stop.store(true, std::sync::atomic::Ordering::Release)
                    })?;
                    input::transcribe(model, config, source, run, emit)?
                }
                #[cfg(not(feature = "microphone"))]
                return Err("microphone support needs --features microphone".into());
            };
            if !options.json {
                println!();
            }
            eprintln!(
                "audio={:.3}s compute={:.3}s RTF={:.3} p95_step={:.1}ms (excludes model loading; use --warmup to exclude first-use compilation)",
                statistics.audio_seconds,
                statistics.total_compute_ms / 1000.0,
                statistics.rtf,
                statistics.p95_step_ms,
            );
            Ok(())
        }
        Command::Inspect { .. } => unreachable!(),
    }
}

fn emit_event(event: TranscriptionEvent, json: bool) -> omni_r2t2::Result<()> {
    if json {
        println!("{}", serde_json::to_string(&event)?);
    } else {
        print!("{}", event.event.delta);
        std::io::stdout().flush()?;
    }
    if event.event.is_final && event.event.token_limit_reached {
        eprintln!(
            "Final token limit reached; raise --final-max-tokens if the transcript is incomplete."
        );
    }
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn transcription_boolean_options_accept_explicit_values_and_legacy_flags() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["r2t2", "transcribe", "--model", "model", "--audio", "x.wav"];
            args.extend_from_slice(flags);
            match parse_args(args).unwrap().command {
                Command::Transcribe(options) => options,
                _ => unreachable!(),
            }
        };
        let explicit = parse(&[
            "--json=true",
            "--realtime=false",
            "--warmup=false",
            "--no-cache=false",
        ]);
        assert!(explicit.json);
        assert!(!explicit.realtime && !explicit.warmup && !explicit.no_cache);
        let legacy = parse(&["--json", "--realtime", "--warmup", "--no-cache"]);
        assert!(legacy.json && legacy.realtime && legacy.warmup && legacy.no_cache);
    }

    #[test]
    fn warmup_requires_audio_only_when_true() {
        let base = ["r2t2", "transcribe", "--model", "model", "--stdin-pcm"];
        assert!(parse_args(base).is_ok());
        assert!(parse_args(base.into_iter().chain(["--warmup=false"])).is_ok());
        assert!(parse_args(base.into_iter().chain(["--warmup=true"])).is_err());
        assert!(parse_args(base.into_iter().chain(["--warmup"])).is_err());
        let mic = ["r2t2", "transcribe", "--model", "model", "--microphone"];
        assert!(parse_args(mic).is_ok());
        assert!(parse_args(mic.into_iter().chain(["--warmup=false"])).is_ok());
        assert!(parse_args(mic.into_iter().chain(["--warmup=true"])).is_err());
    }
}
