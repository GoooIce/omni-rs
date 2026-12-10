use clap::Parser;
use omni_api::{Jobs, ModelPathOverrides, ModelPaths, ResolvedModelDirs, router};
use omni_hub::residency::ResidencyPolicy;
use std::path::{Path, PathBuf};
#[derive(Parser)]
#[command(about = "Local Burn inference HTTP API and browser interface")]
struct Args {
    #[arg(long, default_value_t = 8848)]
    port: u16,
    /// Directory containing Confucius4-R2T2 (defaults to R2T2_MODEL_DIR / omni-hub settings / models/Confucius4-R2T2).
    #[arg(long)]
    asr_model: Option<PathBuf>,
    /// Directory containing the LFM3 Omni checkpoint and audio tokenizer (defaults to LFM3_MODEL_DIR / omni-hub settings / models/LFM3-Omni-2B).
    #[arg(long)]
    lfm3_model: Option<PathBuf>,
    /// Directory containing Breeze-TTS-2 (defaults to BREEZE_TTS_MODEL_DIR / omni-hub settings / models/Breeze-TTS-2).
    #[arg(long)]
    tts_model: Option<PathBuf>,
    /// Directory containing Hy-MT2-7B (defaults to HY_MT_MODEL_DIR / omni-hub settings / models/Hy-MT2-7B).
    #[arg(long)]
    translation_model: Option<PathBuf>,
    /// Directory containing Qwen-Image-2.1-Turbo (defaults to QWEN_IMAGE_MODEL_DIR / omni-hub settings / models/Qwen-Image-2.1-Turbo).
    #[arg(long)]
    image_model: Option<PathBuf>,
    /// Parent directory containing the four pinned music checkpoints (defaults to MUSIC_MODELS_DIR / omni-hub settings / models).
    #[arg(long)]
    music_models: Option<PathBuf>,
    #[arg(long, default_value = "artifacts/api-output")]
    output: PathBuf,
    #[arg(long, default_value_t = 4096)]
    cache_tokens: usize,
    #[arg(long, default_value_t = 4)]
    max_batch_size: usize,
    #[arg(long, default_value_t = 4)]
    asr_batch_size: usize,
    #[arg(long, default_value_t = 4)]
    tts_batch_size: usize,
    #[arg(long, default_value_t = 1)]
    image_batch_size: usize,
    /// Opt in to private paged decoder histories on supported Metal devices.
    #[arg(long)]
    asr_paged_attention: bool,
    /// Opt in to paged speech backbone histories; depth and codec stay dense.
    #[arg(long)]
    tts_paged_attention: bool,
    #[arg(long, default_value_t = 256)]
    max_step_tokens: usize,
    #[arg(long, default_value_t = 16384)]
    kv_pool_tokens: usize,
    #[arg(long, default_value = "f16")]
    precision: String,
    /// Residency memory budget in MiB for keeping idle models loaded across modalities.
    /// Defaults to ~55% of host physical memory (16–36 GB Apple Silicon baseline).
    #[arg(long, conflicts_with = "keep_resident")]
    memory_budget_mb: Option<u64>,
    /// Keep loaded models resident without automatic LRU eviction (for large-RAM hosts).
    #[arg(long)]
    keep_resident: bool,
}

fn resolve_residency_policy(memory_budget_mb: Option<u64>, keep_resident: bool) -> ResidencyPolicy {
    if keep_resident {
        ResidencyPolicy::Unlimited
    } else if let Some(mb) = memory_budget_mb {
        ResidencyPolicy::from_budget_mb(mb)
    } else {
        ResidencyPolicy::Auto
    }
}
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let precision = match args.precision.as_str() {
        "f16" => omni_r2t2::Precision::F16,
        "f32" => omni_r2t2::Precision::F32,
        _ => return Err("precision must be f16 or f32".into()),
    };
    let translation_batch = omni_hy_mt::BatchConfig {
        max_batch_size: args.max_batch_size,
        max_step_tokens: args.max_step_tokens,
        kv_pool_tokens: args.kv_pool_tokens,
    };
    translation_batch.validate()?;
    if !(1..=16).contains(&args.asr_batch_size) || !(1..=16).contains(&args.tts_batch_size) {
        return Err("ASR/TTS batch sizes must be 1..16".into());
    }
    if !(1..=4).contains(&args.image_batch_size) {
        return Err("image batch size must be 1..4".into());
    }
    let settings = match omni_hub::config::app_settings_path() {
        Some(path) => match omni_hub::config::AppSettings::load(&path) {
            Ok(loaded) => loaded,
            Err(err) => {
                eprintln!(
                    "Warning: failed to load omni-hub settings ({err}); falling back to defaults"
                );
                omni_hub::config::AppSettings::default()
            }
        },
        None => omni_hub::config::AppSettings::default(),
    };
    let dirs = ResolvedModelDirs::resolve(
        Path::new("."),
        &settings,
        &omni_hub::credentials::SystemEnv,
        ModelPathOverrides {
            lfm3: args.lfm3_model.as_deref(),
            asr: args.asr_model.as_deref(),
            tts: args.tts_model.as_deref(),
            translation: args.translation_model.as_deref(),
            image: args.image_model.as_deref(),
            music: args.music_models.as_deref(),
        },
    );
    std::fs::create_dir_all(&args.output)?;
    let paths = ModelPaths {
        lfm3: dirs.lfm3,
        asr: dirs.asr,
        tts: dirs.tts,
        translation: dirs.translation,
        image: dirs.image,
        music: dirs.music,
        output: args.output.clone(),
        precision,
        cache_tokens: args.cache_tokens,
        translation_batch,
        asr_batch_size: args.asr_batch_size,
        tts_batch_size: args.tts_batch_size,
        image_batch_size: args.image_batch_size,
        asr_paged_attention: args.asr_paged_attention,
        tts_paged_attention: args.tts_paged_attention,
    };
    let residency = resolve_residency_policy(args.memory_budget_mb, args.keep_resident);
    let jobs = Jobs::spawn_with_residency(paths, residency);
    let app = router(jobs.clone());
    let listener =
        tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, args.port)).await?;
    eprintln!("Omni API: http://{}", listener.local_addr()?);
    let closing_jobs = jobs.clone();
    let served = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            closing_jobs.close();
        })
        .await;
    tokio::task::spawn_blocking(move || jobs.shutdown()).await?;
    served?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_residency_flags_select_auto_budget_mb_or_keep_resident() {
        let default_args = Args::try_parse_from(["omni-api"]).unwrap();
        assert_eq!(
            resolve_residency_policy(default_args.memory_budget_mb, default_args.keep_resident),
            ResidencyPolicy::Auto
        );

        let budget_args =
            Args::try_parse_from(["omni-api", "--memory-budget-mb", "20480"]).unwrap();
        assert_eq!(
            resolve_residency_policy(budget_args.memory_budget_mb, budget_args.keep_resident),
            ResidencyPolicy::BudgetBytes(20_480 * 1024 * 1024)
        );

        let keep_args = Args::try_parse_from(["omni-api", "--keep-resident"]).unwrap();
        assert_eq!(
            resolve_residency_policy(keep_args.memory_budget_mb, keep_args.keep_resident),
            ResidencyPolicy::Unlimited
        );

        assert!(
            Args::try_parse_from(["omni-api", "--memory-budget-mb", "8192", "--keep-resident"])
                .is_err()
        );
    }
}
