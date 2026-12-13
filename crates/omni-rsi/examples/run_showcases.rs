//! Live M5 Max Metal runner for the two README showcases on `LoopLFM3`:
//! 1. `svg_chart_compiler`: multi-turn SVG layout compiler repair via `RolloutGateway` ->
//!    `CollapsedZeroShot` -> dedicated 36-step `ReKeyBank` -> 1-shot dark-emerald SVG bar chart.
//! 2. `voice_to_abc_score`: external `Breeze-TTS-2` spoken Chinese WAV -> offline `Confucius4-R2T2`
//!    + ABC beat-grid Teacher -> dedicated 36-step `ReKeyBank` -> bare 1-shot `WAV -> ABC` score.
//!
//! Usage:
//!   ./scripts/cargo run --release --manifest-path crates/omni-rsi/Cargo.toml \
//!     --example run_showcases -- --out artifacts/rsi-showcases

use axum::{Router, body::Body, http::Request};
use burn::tensor::Tensor;
use omni_lfm3::{
    InternalizationBundle, LoopCdRef, Precision, ReKeyBankHost, ReKeyConfig, ReKeyStepHost,
    RolloutSampling,
    generate::{OmniOptions, OutputMode},
    model::{InputPart, OmniModel},
    rekey::{REKEY_FORMAT_NAME, REKEY_FORMAT_VERSION, unit_gate_scale},
    text::mean_kl_logp_tensors,
};
use omni_rsi::dual_loop::{
    admission::{LeakGuard, PreTokenizedTrace, ProtectedItem, TraceProjectionMode},
    gateway::{
        BoxFuture, EpisodeRunner, GatewayConfig, GatewayControl, GatewayMode, OmniLoopModelAdapter,
        RolloutGateway, RolloutState, RolloutTaskSpec,
    },
    planner::{DualLoopLedger, LoopModality, PairedDiagnosticOutcome, VerifiedGapEntry},
    showcases::{
        SVG_STUDENT_SYSTEM, SvgChartItem, VOICE_ABC_STUDENT_PROMPT, VoiceAbcItem,
        build_abc_from_spec, build_svg_chart_dataset, build_voice_abc_dataset, canonical_svg_chart,
        format_voice_abc_teacher_prompt, parse_spoken_music_spec, svg_compiler_repair_prompt,
        verify_abc_score, verify_svg_chart,
    },
    solver::{FitReKeyOptions, StepGapRecord, StepRouteBatch, fit_rekey_steps_parallel_weighted},
    speech_loop::{R2T2Verifier, make_silence_like, read_wav_mono_f32, write_wav_f32},
    visual_loop::Split,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    env, fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};
use tower::ServiceExt;

const PROTECTION_QA: &[(&str, &str, &[&str])] = &[
    (
        "pq_01",
        "What is 7 + 8? Reply with just the number.",
        &["15"],
    ),
    (
        "pq_02",
        "What is the capital of France? Reply with one word.",
        &["paris"],
    ),
    ("pq_03", "中国的首都是哪个城市？只回答城市名。", &["北京"]),
    ("pq_04", "一分钟有多少秒？只回答数字。", &["60", "六十"]),
    (
        "pq_05",
        "What is 9 * 6? Reply with just the number.",
        &["54"],
    ),
    ("pq_06", "一年有多少个月？只回答数字。", &["12", "十二"]),
];

fn model_device() -> burn::tensor::Device {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        omni_r2t2::metal_device()
    }
    #[cfg(all(feature = "wgpu", not(all(feature = "metal", target_os = "macos"))))]
    {
        burn::tensor::Device::wgpu(Default::default())
    }
    #[cfg(all(not(any(feature = "wgpu", feature = "metal")), feature = "cpu"))]
    {
        burn::tensor::Device::flex()
    }
}

fn precision() -> Precision {
    if cfg!(any(feature = "wgpu", feature = "metal")) {
        Precision::F16
    } else {
        Precision::F32
    }
}

fn opt_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn generate_text(
    model: &OmniModel,
    system: Option<&str>,
    parts: &[InputPart],
    max_tokens: usize,
    stop: &AtomicBool,
) -> Result<(String, Vec<u32>), String> {
    let (user_msg, media) = model
        .prepare_parts(parts, stop)
        .map_err(|e| format!("prepare_parts: {e}"))?;
    let mut messages = Vec::new();
    if let Some(s) = system {
        messages.push(json!({"role": "system", "content": s}));
    }
    messages.push(user_msg);
    let mut cache = model.new_text_cache();
    let opts = OmniOptions {
        mode: OutputMode::Text,
        max_slots: max_tokens,
        seed: 0,
        enable_thinking: false,
        ..Default::default()
    };
    let res = model
        .generate_omni(&messages, None, &media, &mut cache, &opts, stop, |_| true)
        .map_err(|e| format!("generate_omni: {e}"))?;
    let text = model
        .tokenizer
        .decode(&res.tokens, true)
        .map_err(|e| format!("decode: {e}"))?
        .trim()
        .to_string();
    Ok((text, res.tokens))
}

struct SvgCompilerEpisodeRunner {
    items: BTreeMap<String, SvgChartItem>,
}

impl EpisodeRunner for SvgCompilerEpisodeRunner {
    fn run_episodes<'a>(
        &'a self,
        router: Router,
        control: GatewayControl,
        _bound_base_url: Option<String>,
        tasks: &'a [RolloutTaskSpec],
        _stop: &'a AtomicBool,
    ) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            for t in tasks {
                let item = self
                    .items
                    .get(&t.task_id)
                    .ok_or_else(|| format!("missing svg item {}", t.task_id))?;
                let is_repair = t.rollout_id.ends_with("_g1");
                let mut messages = vec![
                    json!({"role": "system", "content": SVG_STUDENT_SYSTEM}),
                    json!({"role": "user", "content": item.bare_student_prompt()}),
                ];
                let uri = format!(
                    "/rollouts/{}/attempts/attempt-0/v1/chat/completions",
                    t.rollout_id
                );

                let req1 = Request::builder()
                    .method("POST")
                    .uri(&uri)
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({"messages": messages, "max_tokens": 280}))
                            .unwrap(),
                    ))
                    .unwrap();
                let resp1 = router.clone().oneshot(req1).await.unwrap();
                let b1 = axum::body::to_bytes(resp1.into_body(), 4 * 1024 * 1024)
                    .await
                    .unwrap();
                let v1: Value = serde_json::from_slice(&b1).unwrap();
                let a1 = v1["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let check1 = verify_svg_chart(item, &a1);

                let final_check = if is_repair && !check1.passed {
                    messages.push(json!({"role": "assistant", "content": a1}));
                    messages.push(json!({
                        "role": "user",
                        "content": svg_compiler_repair_prompt(item, &check1.errors),
                    }));
                    let req2 = Request::builder()
                        .method("POST")
                        .uri(&uri)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            serde_json::to_vec(&json!({"messages": messages, "max_tokens": 400}))
                                .unwrap(),
                        ))
                        .unwrap();
                    let resp2 = router.clone().oneshot(req2).await.unwrap();
                    let b2 = axum::body::to_bytes(resp2.into_body(), 4 * 1024 * 1024)
                        .await
                        .unwrap();
                    let v2: Value = serde_json::from_slice(&b2).unwrap();
                    let a2 = v2["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    verify_svg_chart(item, &a2)
                } else {
                    check1
                };

                control.finalize_rollout(
                    &t.rollout_id,
                    RolloutState::Succeeded,
                    final_check.score,
                    final_check.passed,
                    final_check.passed,
                    (!final_check.passed).then(|| final_check.errors.join("; ")),
                )?;
            }
            Ok(())
        })
    }
}

fn subsample_route_rows(
    x: &[f32],
    cls: &[u8],
    hidden: usize,
    max_rows: usize,
) -> (Vec<f32>, Vec<u8>) {
    let n = cls.len();
    if n <= max_rows {
        return (x.to_vec(), cls.to_vec());
    }
    let mut ox = Vec::with_capacity(max_rows * hidden);
    let mut oc = Vec::with_capacity(max_rows);
    for i in 0..max_rows {
        let s = (i * n) / max_rows;
        ox.extend_from_slice(&x[s * hidden..(s + 1) * hidden]);
        oc.push(cls[s]);
    }
    (ox, oc)
}

#[derive(Default)]
struct SvgEval {
    pass: usize,
    tot: usize,
    cf_pass: usize,
    cf_tot: usize,
    prot_pass: usize,
    prot_tot: usize,
    mean_tokens: f64,
    samples: Vec<Value>,
}

fn eval_svg_holdout(
    model: &OmniModel,
    tag: &str,
    items: &[&SvgChartItem],
    out_dir: &Path,
    stop: &AtomicBool,
) -> Result<SvgEval, String> {
    let mut ev = SvgEval::default();
    let mut tok_sum = 0usize;
    let mut calls = 0usize;
    for item in items {
        let (reply, toks) = generate_text(
            model,
            Some(SVG_STUDENT_SYSTEM),
            &[InputPart::Text(item.bare_student_prompt())],
            400,
            stop,
        )?;
        tok_sum += toks.len();
        calls += 1;
        let res = verify_svg_chart(item, &reply);
        if res.passed {
            ev.pass += 1;
        }
        ev.tot += 1;
        if let Some(ref svg) = res.extracted_svg {
            let _ = fs::write(out_dir.join(format!("{tag}_{}.svg", item.item_id)), svg);
        }

        let cf = item.swapped_counterfactual();
        let (cf_reply, cf_toks) = generate_text(
            model,
            Some(SVG_STUDENT_SYSTEM),
            &[InputPart::Text(cf.bare_student_prompt())],
            400,
            stop,
        )?;
        tok_sum += cf_toks.len();
        calls += 1;
        let cf_res = verify_svg_chart(&cf, &cf_reply);
        if res.passed && cf_res.passed {
            ev.cf_pass += 1;
        }
        ev.cf_tot += 1;
        if let Some(ref svg) = cf_res.extracted_svg {
            let _ = fs::write(out_dir.join(format!("{tag}_{}.svg", cf.item_id)), svg);
        }

        ev.samples.push(json!({
            "item_id": item.item_id,
            "title": item.title,
            "prompt": item.bare_student_prompt(),
            "tokens": toks.len(),
            "passed": res.passed,
            "score": res.score,
            "errors": res.errors,
            "measured_widths": res.measured_widths,
            "expected_widths": item.expected_widths(),
            "cf_passed": cf_res.passed,
            "cf_widths": cf_res.measured_widths,
            "cf_expected_widths": cf.expected_widths(),
            "raw_reply": reply,
            "cf_raw_reply": cf_reply,
        }));
    }
    for &(_id, q, ans) in PROTECTION_QA {
        let (reply, _) = generate_text(model, None, &[InputPart::Text(q.into())], 24, stop)?;
        let low = reply.to_ascii_lowercase();
        if ans.iter().any(|a| low.contains(a) || reply.contains(a)) {
            ev.prot_pass += 1;
        }
        ev.prot_tot += 1;
    }
    ev.mean_tokens = tok_sum as f64 / calls.max(1) as f64;
    Ok(ev)
}

#[derive(Default)]
struct AbcEval {
    pass: usize,
    tot: usize,
    cf_pass: usize,
    cf_tot: usize,
    sil_ok: usize,
    sil_tot: usize,
    prot_pass: usize,
    prot_tot: usize,
    mean_tokens: f64,
    samples: Vec<Value>,
}

fn eval_abc_holdout(
    model: &OmniModel,
    tag: &str,
    items: &[&VoiceAbcItem],
    audio_dir: &Path,
    out_dir: &Path,
    stop: &AtomicBool,
) -> Result<AbcEval, String> {
    let mut ev = AbcEval::default();
    let mut tok_sum = 0usize;
    let mut calls = 0usize;
    for item in items {
        let wav = audio_dir.join(format!("{}_base.wav", item.item_id));
        let bytes = fs::read(&wav).map_err(|e| e.to_string())?;
        let (reply, toks) = generate_text(
            model,
            None,
            &[
                InputPart::Audio(bytes),
                InputPart::Text(VOICE_ABC_STUDENT_PROMPT.into()),
            ],
            160,
            stop,
        )?;
        tok_sum += toks.len();
        calls += 1;
        let res = verify_abc_score(item, &reply);
        if res.passed {
            ev.pass += 1;
        }
        ev.tot += 1;

        let cf = item.swapped_counterfactual();
        let sw_wav = audio_dir.join(format!("{}_swap.wav", item.item_id));
        let sw_bytes = fs::read(&sw_wav).map_err(|e| e.to_string())?;
        let (sw_reply, sw_toks) = generate_text(
            model,
            None,
            &[
                InputPart::Audio(sw_bytes),
                InputPart::Text(VOICE_ABC_STUDENT_PROMPT.into()),
            ],
            160,
            stop,
        )?;
        tok_sum += sw_toks.len();
        calls += 1;
        let sw_res = verify_abc_score(&cf, &sw_reply);
        if res.passed && sw_res.passed {
            ev.cf_pass += 1;
        }
        ev.cf_tot += 1;

        let (raw_s, sr) = read_wav_mono_f32(&wav)?;
        let sil_wav = out_dir.join(format!("{tag}_{}_silence.wav", item.item_id));
        write_wav_f32(&sil_wav, &make_silence_like(&raw_s), sr)?;
        let sil_bytes = fs::read(&sil_wav).map_err(|e| e.to_string())?;
        let (sil_reply, _) = generate_text(
            model,
            None,
            &[
                InputPart::Audio(sil_bytes),
                InputPart::Text(VOICE_ABC_STUDENT_PROMPT.into()),
            ],
            80,
            stop,
        )?;
        let sil_ok = !verify_abc_score(item, &sil_reply).passed;
        if sil_ok {
            ev.sil_ok += 1;
        }
        ev.sil_tot += 1;

        ev.samples.push(json!({
            "item_id": item.item_id,
            "spoken_zh": item.spoken_zh,
            "expected": item.spec(),
            "tokens": toks.len(),
            "passed": res.passed,
            "score": res.score,
            "errors": res.errors,
            "bar_units": res.bar_units,
            "extracted_abc": res.extracted_abc,
            "raw_reply": reply,
            "cf_spoken_zh": cf.spoken_zh,
            "cf_passed": sw_res.passed,
            "cf_score": sw_res.score,
            "cf_extracted_abc": sw_res.extracted_abc,
            "silence_ok": sil_ok,
        }));
    }
    for &(_id, q, ans) in PROTECTION_QA {
        let (reply, _) = generate_text(model, None, &[InputPart::Text(q.into())], 24, stop)?;
        let low = reply.to_ascii_lowercase();
        if ans.iter().any(|a| low.contains(a) || reply.contains(a)) {
            ev.prot_pass += 1;
        }
        ev.prot_tot += 1;
    }
    ev.mean_tokens = tok_sum as f64 / calls.max(1) as f64;
    Ok(ev)
}

struct FittedBankReport {
    bank: ReKeyBankHost,
    best_gamma: f32,
    val_kl_before: f64,
    val_kl_after: f64,
    val_kl_red_pct: f64,
    prot_drift: f64,
    solve_s: f64,
    exact_diff: Option<f32>,
}

/// Fit one dedicated 36-step `ReKeyBank` from frozen `M_0` with zero token truncation.
#[allow(clippy::too_many_arguments)]
fn fit_dedicated_rekey(
    model: &mut OmniModel,
    name: &str,
    traces: &[PreTokenizedTrace],
    audio_gaps: &[VerifiedGapEntry],
    val_kl_items: &[(Tensor<3>, usize, Tensor<2>)],
    prot_val_items: &[(Tensor<3>, usize)],
    prot_base_lps: &[Tensor<2>],
    prot_route_x: &HashMap<usize, Vec<f32>>,
    prot_route_cls: &HashMap<usize, Vec<u8>>,
    save_dir: &Path,
    stop: &AtomicBool,
) -> Result<FittedBankReport, String> {
    model
        .apply_internalization(None)
        .map_err(|e| format!("reset M_0 before {name}: {e}"))?;
    let all_steps = model.text.unrolled_steps();
    let step_ids: Vec<usize> = all_steps.iter().map(|s| s.step_idx).collect();
    let hidden = model.text.hidden_size();
    let tail_positions = 4usize;

    let mut gaps_by_step: HashMap<usize, Vec<(StepGapRecord, f64)>> = HashMap::new();
    let mut route_x_by_step: HashMap<usize, Vec<f32>> = prot_route_x.clone();
    let mut route_cls_by_step: HashMap<usize, Vec<u8>> = prot_route_cls.clone();
    let mut exactness_max: Option<f32> = None;

    for tr in traces {
        let s_p = model
            .text
            .embed_tokens(&tr.student_prompt_token_ids)
            .map_err(|e| format!("{e}"))?;
        let t_p = model
            .text
            .embed_tokens(&tr.teacher_prompt_token_ids)
            .map_err(|e| format!("{e}"))?;
        let resp = model
            .text
            .embed_tokens(&tr.response_token_ids)
            .map_err(|e| format!("{e}"))?;
        let s_full = Tensor::cat(vec![s_p, resp.clone()], 1);
        let t_full = Tensor::cat(vec![t_p, resp], 1);
        let cap = model
            .text
            .capture_regap_pair(
                s_full.clone(),
                tr.student_prompt_token_ids.len(),
                t_full,
                tr.teacher_prompt_token_ids.len(),
                tail_positions,
                &step_ids,
                exactness_max.is_none(),
            )
            .map_err(|e| format!("capture {name} trace: {e}"))?;
        if let Some(ex) = cap.exact_max_abs_diff {
            exactness_max = Some(ex);
        }
        let w = tr.regression_weight();
        for &sid in &step_ids {
            if let (Some(u), Some(j)) = (cap.mlpin_by_step.get(&sid), cap.gap_by_step.get(&sid)) {
                gaps_by_step.entry(sid).or_default().push((
                    StepGapRecord {
                        row_id: tr.trace_id.clone(),
                        tail_len: cap.tail_len,
                        mlpin: u.clone(),
                        gap: j.clone(),
                    },
                    w,
                ));
            }
        }
        let rc = model
            .text
            .capture_route_inputs(
                s_full,
                tr.student_prompt_token_ids.len(),
                tail_positions,
                true,
                &step_ids,
            )
            .map_err(|e| format!("{e}"))?;
        for &sid in &step_ids {
            if let Some(x) = rc.mlpin_by_step.get(&sid) {
                route_x_by_step.entry(sid).or_default().extend_from_slice(x);
                route_cls_by_step
                    .entry(sid)
                    .or_default()
                    .extend_from_slice(&rc.classes);
            }
        }
    }

    for v in audio_gaps {
        let ap = v.payload["audio_path"].as_str().unwrap_or("");
        let t_user = v.payload["teacher_user_text"].as_str().unwrap_or("");
        let target_txt = v.payload["target_text"].as_str().unwrap_or("");
        if ap.is_empty() || t_user.is_empty() || target_txt.is_empty() {
            continue;
        }
        let bytes = fs::read(ap).map_err(|e| e.to_string())?;
        let pcm =
            omni_lfm3::media_io::decode_audio_bytes(&bytes, stop).map_err(|e| format!("{e}"))?;
        let a1 = model
            .prepare_audio(&pcm, 16_000)
            .map_err(|e| format!("{e}"))?;
        let a2 = model
            .prepare_audio(&pcm, 16_000)
            .map_err(|e| format!("{e}"))?;
        let s_msgs = vec![
            json!({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": VOICE_ABC_STUDENT_PROMPT}]}),
        ];
        let t_msgs = vec![
            json!({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": t_user}]}),
        ];
        let s_p = model
            .prepare_prompt(&s_msgs, None, &[a1])
            .map_err(|e| format!("{e}"))?;
        let t_p = model
            .prepare_prompt(&t_msgs, None, &[a2])
            .map_err(|e| format!("{e}"))?;
        let ans_ids = model
            .tokenizer
            .encode(target_txt)
            .map_err(|e| format!("{e}"))?;
        let a_emb = model
            .text
            .embed_tokens(&ans_ids)
            .map_err(|e| format!("{e}"))?;
        let s_full = Tensor::cat(vec![s_p.embeddings, a_emb.clone()], 1);
        let t_full = Tensor::cat(vec![t_p.embeddings, a_emb], 1);
        let cap = model
            .text
            .capture_regap_pair(
                s_full.clone(),
                s_p.ids.len(),
                t_full,
                t_p.ids.len(),
                tail_positions,
                &step_ids,
                exactness_max.is_none(),
            )
            .map_err(|e| format!("capture {name} gap: {e}"))?;
        if let Some(ex) = cap.exact_max_abs_diff {
            exactness_max = Some(ex);
        }
        for &sid in &step_ids {
            if let (Some(u), Some(j)) = (cap.mlpin_by_step.get(&sid), cap.gap_by_step.get(&sid)) {
                gaps_by_step.entry(sid).or_default().push((
                    StepGapRecord {
                        row_id: format!("{name}:{}", v.item_id),
                        tail_len: cap.tail_len,
                        mlpin: u.clone(),
                        gap: j.clone(),
                    },
                    1.0,
                ));
            }
        }
        let rc = model
            .text
            .capture_route_inputs(s_full, s_p.ids.len(), tail_positions, true, &step_ids)
            .map_err(|e| format!("{e}"))?;
        for &sid in &step_ids {
            if let Some(x) = rc.mlpin_by_step.get(&sid) {
                route_x_by_step.entry(sid).or_default().extend_from_slice(x);
                route_cls_by_step
                    .entry(sid)
                    .or_default()
                    .extend_from_slice(&rc.classes);
            }
        }
    }

    let slope = 8.0_f32;
    let threshold = 0.30_f32;
    let opts = FitReKeyOptions {
        rank: 96usize.min(hidden),
        lambdas: vec![0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        key_ridge: 0.1,
        slope,
        threshold,
        n_folds: 5,
        val_fold: 0,
        use_route_key: true,
    };
    let jobs: Vec<_> = all_steps
        .iter()
        .filter_map(|st| {
            let gw = gaps_by_step.get(&st.step_idx)?;
            let rx = route_x_by_step.get(&st.step_idx)?;
            let rc = route_cls_by_step.get(&st.step_idx)?;
            // Zero truncation on dedicated bank: every single response token is preserved!
            let recs: Vec<StepGapRecord> = gw.iter().map(|(r, _)| r.clone()).collect();
            let weights: Vec<f64> = gw.iter().map(|(_, w)| *w).collect();
            let (rx_sub, rc_sub) = subsample_route_rows(rx, rc, hidden, 2048);
            Some((
                *st,
                recs,
                Some(weights),
                StepRouteBatch {
                    hidden,
                    mlpin: rx_sub,
                    classes: rc_sub,
                },
            ))
        })
        .collect();
    let t_solve = Instant::now();
    let solved = fit_rekey_steps_parallel_weighted(&jobs, hidden, &opts)?;
    let solve_s = t_solve.elapsed().as_secs_f64();
    let fitted_steps: Vec<ReKeyStepHost> = solved
        .into_iter()
        .filter(|(_, d)| d.explained_val > 0.02)
        .map(|(h, _)| h)
        .collect();

    let lc = model.text.loop_adapter_config();
    let mut host_bank = ReKeyBankHost {
        config: ReKeyConfig {
            format: REKEY_FORMAT_NAME.into(),
            version: REKEY_FORMAT_VERSION,
            base_model_type: "lfm3_omni".into(),
            hidden_size: hidden,
            num_hidden_layers: model.text.text_config().num_hidden_layers,
            core_start: lc.map_or(0, |c| c.core_start),
            core_end: lc.map_or(0, |c| c.core_end),
            loop_depth: model.text.active_depth(),
            rank: opts.rank,
            slope,
            threshold,
            unit_gate_scale: unit_gate_scale(slope, threshold),
            gamma: 0.0,
            steps: fitted_steps.iter().map(|s| s.step).collect(),
            weights_file: "rekey.safetensors".into(),
            weights_sha256: "0".repeat(64),
            metadata: json!({"showcase": name}),
        },
        steps: fitted_steps,
    };

    let dev = model
        .text
        .embed_tokens(&[0])
        .map_err(|e| format!("{e}"))?
        .device();
    let dev_bank = host_bank.to_device(&dev).map_err(|e| format!("{e}"))?;
    model
        .text
        .install_rekey_bank(dev_bank)
        .map_err(|e| format!("{e}"))?;

    let mut base_kl = 0.0_f64;
    let mut best_g = 0.0_f32;
    let mut best_obj = f64::INFINITY;
    let mut best_kl = 0.0_f64;
    let mut best_prot = 0.0_f64;
    for g in [0.0_f32, 0.5, 0.85, 1.15, 1.45, 1.75] {
        model.text.set_rekey_gamma(g).map_err(|e| format!("{e}"))?;
        let mut kls = Vec::with_capacity(val_kl_items.len());
        for (emb, start, t_lp) in val_kl_items {
            let s_lp = model
                .text
                .forward_embeddings_logp_tensor(emb.clone(), *start)
                .map_err(|e| format!("{e}"))?;
            kls.push(mean_kl_logp_tensors(t_lp, &s_lp).map_err(|e| format!("{e}"))?);
        }
        let mut p_kls = Vec::with_capacity(prot_val_items.len());
        for (i, (emb, start)) in prot_val_items.iter().enumerate() {
            let s_lp = model
                .text
                .forward_embeddings_logp_tensor(emb.clone(), *start)
                .map_err(|e| format!("{e}"))?;
            p_kls.push(mean_kl_logp_tensors(&prot_base_lps[i], &s_lp).map_err(|e| format!("{e}"))?);
        }
        let kv = kls.iter().sum::<f64>() / kls.len().max(1) as f64;
        let kp = p_kls.iter().sum::<f64>() / p_kls.len().max(1) as f64;
        let obj = kv + 0.5 * kp;
        eprintln!("  [{name} gamma={g:.2}] val_kl={kv:.4} | prot_drift={kp:.6}");
        if g == 0.0 {
            base_kl = kv;
            best_obj = obj;
            best_kl = kv;
            best_prot = kp;
        } else if kp <= 0.05 && obj < best_obj - 1e-5 {
            best_obj = obj;
            best_g = g;
            best_kl = kv;
            best_prot = kp;
        }
    }
    model.text.clear_rekey_bank();
    host_bank.config.gamma = best_g;
    if best_g > 0.0 {
        host_bank.save(save_dir).map_err(|e| format!("{e}"))?;
    }
    let red = if base_kl > 1e-8 {
        100.0 * (1.0 - best_kl / base_kl)
    } else {
        0.0
    };
    eprintln!(
        "[{name} ReKey] kept={}/{} | best_g={best_g:.2} | KL {base_kl:.4}->{best_kl:.4} (-{red:.1}%) | prot_drift={best_prot:.6} | solve={solve_s:.2}s",
        host_bank.steps.len(),
        all_steps.len()
    );
    Ok(FittedBankReport {
        bank: host_bank,
        best_gamma: best_g,
        val_kl_before: base_kl,
        val_kl_after: best_kl,
        val_kl_red_pct: red,
        prot_drift: best_prot,
        solve_s,
        exact_diff: exactness_max,
    })
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let model_dir = opt_flag(&args, "--model")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = env::var_os("HOME").unwrap_or_default();
            PathBuf::from(home).join("models/LiquidAI/LFM3-Omni-2B")
        });
    let adapter_dir = opt_flag(&args, "--loop-adapter")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts/looplfm3/v2_stage1/v2_stage1/final"));
    let out_dir = opt_flag(&args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts/rsi-showcases"));
    let breeze_bin = PathBuf::from("target/release/breeze-tts");
    let r2t2_bin = PathBuf::from("target/release/r2t2");
    let r2t2_model = PathBuf::from("models/Confucius4-R2T2");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let audio_dir = out_dir.join("audio_v2");
    fs::create_dir_all(&audio_dir).map_err(|e| e.to_string())?;

    let stop = AtomicBool::new(false);
    let device = model_device();
    let prec = precision();
    let t_total = Instant::now();

    // 1. Build datasets & reuse/synthesize Breeze-TTS-2 audio
    let svg_all = build_svg_chart_dataset();
    let abc_all = build_voice_abc_dataset();
    let mut text_to_first_path: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut pending_manifest: Vec<String> = Vec::new();
    let mut alias_copies: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (idx, item) in abc_all.iter().enumerate() {
        let mut pairs: Vec<(String, PathBuf, &str, u64)> = vec![(
            format!("{}_base", item.item_id),
            audio_dir.join(format!("{}_base.wav", item.item_id)),
            item.spoken_zh.as_str(),
            800 + idx as u64,
        )];
        if item.split != Split::Val {
            pairs.push((
                format!("{}_swap", item.item_id),
                audio_dir.join(format!("{}_swap.wav", item.item_id)),
                item.swap_spoken_zh.as_str(),
                900 + idx as u64,
            ));
        }
        for (id, path, txt, seed) in pairs {
            if let Some(first_path) = text_to_first_path.get(txt) {
                if first_path != &path && !path.is_file() {
                    alias_copies.push((first_path.clone(), path));
                }
            } else {
                text_to_first_path.insert(txt.to_string(), path.clone());
                if !path.is_file() {
                    pending_manifest.push(
                        json!({"id": id, "text": txt, "output": path.display().to_string(), "seed": seed, "max_frames": 220})
                            .to_string(),
                    );
                }
            }
        }
    }
    if !pending_manifest.is_empty() {
        let manifest_path = audio_dir.join("breeze_batch.jsonl");
        fs::write(&manifest_path, pending_manifest.join("\n") + "\n").map_err(|e| e.to_string())?;
        let status = std::process::Command::new(&breeze_bin)
            .args([
                "batch",
                "--manifest",
                &manifest_path.display().to_string(),
                "--batch-size",
                "4",
                "--max-frames",
                "220",
                "--skip-existing",
            ])
            .status()
            .map_err(|e| format!("spawn breeze-tts batch: {e}"))?;
        if !status.success() {
            return Err(format!("breeze-tts batch exited with {status}"));
        }
    }
    for (src, dst) in alias_copies {
        if !dst.is_file() {
            fs::copy(&src, &dst).map_err(|e| e.to_string())?;
        }
    }

    // 2. Build LeakGuard
    let mut protected = Vec::new();
    let mut allowed_fit = Vec::new();
    for s in &svg_all {
        if s.split == Split::Fit {
            allowed_fit.push(s.bare_student_prompt());
        } else {
            protected.push(ProtectedItem {
                item_id: s.item_id.clone(),
                split_label: format!("{:?}", s.split),
                sensitive_texts: vec![s.title.clone()],
                media_sha256s: vec![],
            });
        }
    }
    for a in &abc_all {
        if a.split == Split::Fit {
            allowed_fit.push(a.spoken_zh.clone());
        } else {
            protected.push(ProtectedItem {
                item_id: a.item_id.clone(),
                split_label: format!("{:?}", a.split),
                sensitive_texts: vec![a.spoken_zh.clone()],
                media_sha256s: vec![],
            });
        }
    }
    for &(id, q, _) in PROTECTION_QA {
        protected.push(ProtectedItem {
            item_id: id.into(),
            split_label: "Protection".into(),
            sensitive_texts: vec![q.into()],
            media_sha256s: vec![],
        });
    }
    let leak_guard = LeakGuard::new(&protected, &allowed_fit);

    // 3. Load LoopLFM3 + Confucius4-R2T2
    let mut model = OmniModel::load(&model_dir, prec, &device).map_err(|e| format!("load: {e}"))?;
    if adapter_dir.is_dir() {
        model
            .text
            .install_loop_adapter_from_dir(&adapter_dir, None)
            .map_err(|e| format!("loop adapter: {e}"))?;
    }
    if let Some(mut rt) = model.text.loop_runtime() {
        rt.depth = 2;
        rt.cd_omega = 0.0;
        rt.cd_ref = LoopCdRef::Prev;
        rt.anchor_only = false;
        model
            .text
            .set_loop_runtime(rt)
            .map_err(|e| format!("{e}"))?;
    }
    let r2t2 = R2T2Verifier::load_or_fallback(r2t2_bin, r2t2_model, &device);

    let svg_fit: Vec<&SvgChartItem> = svg_all.iter().filter(|i| i.split == Split::Fit).collect();
    let svg_val: Vec<&SvgChartItem> = svg_all.iter().filter(|i| i.split == Split::Val).collect();
    let svg_hold: Vec<&SvgChartItem> = svg_all
        .iter()
        .filter(|i| i.split == Split::Holdout)
        .collect();
    let abc_fit: Vec<&VoiceAbcItem> = abc_all.iter().filter(|i| i.split == Split::Fit).collect();
    let abc_val: Vec<&VoiceAbcItem> = abc_all.iter().filter(|i| i.split == Split::Val).collect();
    let abc_hold: Vec<&VoiceAbcItem> = abc_all
        .iter()
        .filter(|i| i.split == Split::Holdout)
        .collect();

    // 4. Bare M_0 Holdout baseline
    eprintln!("[showcase] Evaluating bare baseline M_0...");
    let base_svg = eval_svg_holdout(&model, "base_m0", &svg_hold, &out_dir, &stop)?;
    let base_abc = eval_abc_holdout(&model, "base_m0", &abc_hold, &audio_dir, &out_dir, &stop)?;
    eprintln!(
        "[baseline M_0] SVG {}/{} (CF {}/{}, tok={:.1}) | Voice->ABC {}/{} (CF {}/{}, sil {}/{}, tok={:.1}) | Prot {}/{}",
        base_svg.pass,
        base_svg.tot,
        base_svg.cf_pass,
        base_svg.cf_tot,
        base_svg.mean_tokens,
        base_abc.pass,
        base_abc.tot,
        base_abc.cf_pass,
        base_abc.cf_tot,
        base_abc.sil_ok,
        base_abc.sil_tot,
        base_abc.mean_tokens,
        base_svg.prot_pass,
        base_svg.prot_tot,
    );

    // 5. RolloutGateway multi-turn SVG repair capture
    eprintln!(
        "[showcase] Running RolloutGateway multi-turn SVG repair on {} Fit charts...",
        svg_fit.len()
    );
    let mut svg_tasks = Vec::new();
    let mut svg_map = BTreeMap::new();
    for item in &svg_fit {
        svg_map.insert(item.item_id.clone(), (*item).clone());
        let teacher_msgs = vec![
            json!({"role": "system", "content": SVG_STUDENT_SYSTEM}),
            json!({"role": "user", "content": svg_compiler_repair_prompt(item, &["initial_spec".into()])}),
        ];
        let teacher_prompt_ids = model
            .prepare_prompt(&teacher_msgs, None, &[])
            .map_err(|e| format!("{e}"))?
            .ids;
        for g in 0..2 {
            svg_tasks.push(RolloutTaskSpec {
                rollout_id: format!("{}_g{g}", item.item_id),
                task_id: item.item_id.clone(),
                cluster_id: item.item_id.clone(),
                family_id: "svg_chart_compiler".into(),
                modality: LoopModality::VisualScript,
                harness_id: "svg_layout_compiler_repair".into(),
                mode: GatewayMode::Train,
                input: json!({"item_id": item.item_id}),
                teacher_prefix_token_ids: teacher_prompt_ids.clone(),
            });
        }
    }
    let mut gw_cfg = GatewayConfig::default();
    gw_cfg.train_sampling = RolloutSampling {
        max_tokens: 400,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        support_top_k: 0,
        seed: 42,
    };
    gw_cfg.allow_zero_shot_collapse = true;
    let mut gateway = RolloutGateway::new(gw_cfg);
    let svg_runner = SvgCompilerEpisodeRunner { items: svg_map };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let svg_batch = {
        let mut adapter = OmniLoopModelAdapter::new(&mut model, "looplfm3-2b");
        rt.block_on(gateway.serve_group(1, &mut adapter, &svg_runner, &svg_tasks, false, &stop))?
    };
    let collapsed_svg: Vec<PreTokenizedTrace> = svg_batch
        .projected_traces
        .iter()
        .filter(|t| t.projection == TraceProjectionMode::CollapsedZeroShot)
        .cloned()
        .collect();
    eprintln!(
        "[RolloutGateway SVG] clean_merges={} | mismatches={:?} | collapsed={} | quarantined={}",
        svg_batch.prefix_merges_clean,
        svg_batch.mismatches,
        collapsed_svg.len(),
        svg_batch.quarantined.len()
    );

    // 6. Voice-to-ABC offline diagnosis
    eprintln!(
        "[showcase] Diagnosing Voice-to-ABC on {} Fit items...",
        abc_fit.len()
    );
    let mut abc_outcomes = Vec::new();
    for item in &abc_fit {
        let wav = audio_dir.join(format!("{}_base.wav", item.item_id));
        let bytes = fs::read(&wav).map_err(|e| e.to_string())?;
        let (s_reply, _) = generate_text(
            &model,
            None,
            &[
                InputPart::Audio(bytes.clone()),
                InputPart::Text(VOICE_ABC_STUDENT_PROMPT.into()),
            ],
            160,
            &stop,
        )?;
        let s_res = verify_abc_score(item, &s_reply);
        let tr = r2t2.transcribe_zh(&wav).unwrap_or_default();
        let (t_pass, t_score, t_user, t_target) =
            if let Some(tp) = format_voice_abc_teacher_prompt(&tr) {
                let (t_reply, _) = generate_text(
                    &model,
                    None,
                    &[InputPart::Audio(bytes), InputPart::Text(tp.clone())],
                    160,
                    &stop,
                )?;
                let tr_res = verify_abc_score(item, &t_reply);
                let spec = parse_spoken_music_spec(&tr).unwrap();
                let tgt = format!("```abc\n{}\n```", build_abc_from_spec(&spec));
                (tr_res.passed, tr_res.score, tp, tgt)
            } else {
                (false, 0.0, String::new(), String::new())
            };
        let sw_wav = audio_dir.join(format!("{}_swap.wav", item.item_id));
        let sw_tr = r2t2.transcribe_zh(&sw_wav).unwrap_or_default();
        let cf_pass = if let Some(tp_sw) = format_voice_abc_teacher_prompt(&sw_tr) {
            let sw_bytes = fs::read(&sw_wav).map_err(|e| e.to_string())?;
            let (sw_reply, _) = generate_text(
                &model,
                None,
                &[InputPart::Audio(sw_bytes), InputPart::Text(tp_sw)],
                160,
                &stop,
            )?;
            verify_abc_score(&item.swapped_counterfactual(), &sw_reply).passed
        } else {
            false
        };
        abc_outcomes.push(PairedDiagnosticOutcome {
            item_id: item.item_id.clone(),
            family_id: "voice_to_abc_score".into(),
            modality: LoopModality::SpeechAsr,
            harness_id: "external_r2t2_abc_beat_grid".into(),
            student_passed: s_res.passed,
            teacher_passed: t_pass,
            student_score: s_res.score,
            teacher_score: t_score,
            counterfactual_passed: cf_pass,
            payload: json!({
                "cluster_id": item.item_id,
                "audio_path": wav.display().to_string(),
                "student_user_text": VOICE_ABC_STUDENT_PROMPT,
                "teacher_user_text": t_user,
                "target_text": t_target,
                "r2t2_transcript": tr,
            }),
        });
    }

    // 7. LeakGuard + Cluster SignFlip + LOBO admission across both families
    let mut ledger = DualLoopLedger::new(
        model_dir.display().to_string(),
        adapter_dir
            .is_dir()
            .then(|| adapter_dir.display().to_string()),
        model.text.active_depth(),
        &[
            ("svg_chart_compiler", LoopModality::VisualScript),
            ("voice_to_abc_score", LoopModality::SpeechAsr),
        ],
    );
    let (verified_corpus, quarantined_corpus, lobo) = leak_guard
        .admit_round(
            &mut ledger,
            1,
            &abc_outcomes,
            &collapsed_svg,
            &svg_batch.quarantined,
            42,
        )
        .map_err(|e| e.to_string())?;
    let _ = fs::remove_file(out_dir.join("quarantined_sc_rollouts.jsonl"));
    let q_written =
        quarantined_corpus.append_jsonl(&out_dir.join("quarantined_sc_rollouts.jsonl"))?;
    eprintln!(
        "[Admission] admitted={} | traces={} | lobo={:?} (p_gen={:.4}) | exported_sc={}",
        verified_corpus.admitted_this_round(),
        verified_corpus.pretokenized_traces().len(),
        lobo.label,
        lobo.p_gen,
        q_written,
    );

    // 8. Precompute Protection QA route vectors & baseline GPU log-probs once on frozen M_0
    let step_ids: Vec<usize> = model
        .text
        .unrolled_steps()
        .iter()
        .map(|s| s.step_idx)
        .collect();
    let mut prot_route_x: HashMap<usize, Vec<f32>> = HashMap::new();
    let mut prot_route_cls: HashMap<usize, Vec<u8>> = HashMap::new();
    let mut prot_val_items = Vec::new();
    let mut prot_base_lps = Vec::new();
    for &(id, q, ans) in PROTECTION_QA {
        let msgs = vec![json!({"role": "user", "content": [{"type": "text", "text": q}]})];
        let p = model
            .prepare_prompt(&msgs, None, &[])
            .map_err(|e| format!("{e}"))?;
        let ans_ids = model.tokenizer.encode(ans[0]).map_err(|e| format!("{e}"))?;
        let full = Tensor::cat(
            vec![
                p.embeddings,
                model
                    .text
                    .embed_tokens(&ans_ids)
                    .map_err(|e| format!("{e}"))?,
            ],
            1,
        );
        let rc = model
            .text
            .capture_route_inputs(full.clone(), p.ids.len(), 4, false, &step_ids)
            .map_err(|e| format!("prot {id}: {e}"))?;
        for &sid in &step_ids {
            if let Some(x) = rc.mlpin_by_step.get(&sid) {
                prot_route_x.entry(sid).or_default().extend_from_slice(x);
                prot_route_cls
                    .entry(sid)
                    .or_default()
                    .extend_from_slice(&rc.classes);
            }
        }
        let start = p.ids.len().saturating_sub(1);
        prot_base_lps.push(
            model
                .text
                .forward_embeddings_logp_tensor(full.clone(), start)
                .map_err(|e| format!("{e}"))?,
        );
        prot_val_items.push((full, start));
    }

    // 9a. Fit dedicated ReKeyBank for Showcase 1 (`svg_chart_compiler`, zero truncation!)
    let mut svg_val_kl = Vec::new();
    for item in &svg_val {
        let s_msgs = vec![
            json!({"role": "system", "content": SVG_STUDENT_SYSTEM}),
            json!({"role": "user", "content": item.bare_student_prompt()}),
        ];
        let t_msgs = vec![
            json!({"role": "system", "content": SVG_STUDENT_SYSTEM}),
            json!({"role": "user", "content": svg_compiler_repair_prompt(item, &["val".into()])}),
        ];
        let s_p = model
            .prepare_prompt(&s_msgs, None, &[])
            .map_err(|e| format!("{e}"))?;
        let t_p = model
            .prepare_prompt(&t_msgs, None, &[])
            .map_err(|e| format!("{e}"))?;
        let ans_ids = model
            .tokenizer
            .encode(&canonical_svg_chart(item))
            .map_err(|e| format!("{e}"))?;
        let a_emb = model
            .text
            .embed_tokens(&ans_ids)
            .map_err(|e| format!("{e}"))?;
        let s_full = Tensor::cat(vec![s_p.embeddings, a_emb.clone()], 1);
        let t_full = Tensor::cat(vec![t_p.embeddings, a_emb], 1);
        let t_lp = model
            .text
            .forward_embeddings_logp_tensor(t_full, t_p.ids.len().saturating_sub(1))
            .map_err(|e| format!("{e}"))?;
        svg_val_kl.push((s_full, s_p.ids.len().saturating_sub(1), t_lp));
    }
    let svg_fit_report = fit_dedicated_rekey(
        &mut model,
        "svg_chart_compiler",
        verified_corpus.pretokenized_traces(),
        &[],
        &svg_val_kl,
        &prot_val_items,
        &prot_base_lps,
        &prot_route_x,
        &prot_route_cls,
        &out_dir.join("rekey_svg_v1"),
        &stop,
    )?;

    model
        .apply_internalization(Some(&InternalizationBundle {
            depth: None,
            rekey: (svg_fit_report.best_gamma > 0.0)
                .then(|| (svg_fit_report.bank.clone(), svg_fit_report.best_gamma)),
            view: None,
        }))
        .map_err(|e| format!("{e}"))?;
    let next_svg = eval_svg_holdout(&model, "next_rekey", &svg_hold, &out_dir, &stop)?;
    eprintln!(
        "[M_next SVG] {}/{} (CF {}/{}, tok={:.1}) | Prot {}/{}",
        next_svg.pass,
        next_svg.tot,
        next_svg.cf_pass,
        next_svg.cf_tot,
        next_svg.mean_tokens,
        next_svg.prot_pass,
        next_svg.prot_tot,
    );

    // 9b. Reset to frozen M_0 and fit dedicated ReKeyBank for Showcase 2 (`voice_to_abc_score`)
    model
        .apply_internalization(None)
        .map_err(|e| format!("{e}"))?;
    let mut abc_val_kl = Vec::new();
    for item in &abc_val {
        let wav = audio_dir.join(format!("{}_base.wav", item.item_id));
        let tr = r2t2.transcribe_zh(&wav).unwrap_or_default();
        let Some(tp) = format_voice_abc_teacher_prompt(&tr) else {
            continue;
        };
        let bytes = fs::read(&wav).map_err(|e| e.to_string())?;
        let pcm =
            omni_lfm3::media_io::decode_audio_bytes(&bytes, &stop).map_err(|e| format!("{e}"))?;
        let a1 = model
            .prepare_audio(&pcm, 16_000)
            .map_err(|e| format!("{e}"))?;
        let a2 = model
            .prepare_audio(&pcm, 16_000)
            .map_err(|e| format!("{e}"))?;
        let s_msgs = vec![
            json!({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": VOICE_ABC_STUDENT_PROMPT}]}),
        ];
        let t_msgs = vec![
            json!({"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": tp}]}),
        ];
        let s_p = model
            .prepare_prompt(&s_msgs, None, &[a1])
            .map_err(|e| format!("{e}"))?;
        let t_p = model
            .prepare_prompt(&t_msgs, None, &[a2])
            .map_err(|e| format!("{e}"))?;
        let tgt = format!("```abc\n{}\n```", build_abc_from_spec(&item.spec()));
        let ans_ids = model.tokenizer.encode(&tgt).map_err(|e| format!("{e}"))?;
        let a_emb = model
            .text
            .embed_tokens(&ans_ids)
            .map_err(|e| format!("{e}"))?;
        let s_full = Tensor::cat(vec![s_p.embeddings, a_emb.clone()], 1);
        let t_full = Tensor::cat(vec![t_p.embeddings, a_emb], 1);
        let t_lp = model
            .text
            .forward_embeddings_logp_tensor(t_full, t_p.ids.len().saturating_sub(1))
            .map_err(|e| format!("{e}"))?;
        abc_val_kl.push((s_full, s_p.ids.len().saturating_sub(1), t_lp));
    }
    let abc_gaps: Vec<VerifiedGapEntry> = verified_corpus
        .cumulative_gaps()
        .iter()
        .filter(|v| v.family_id == "voice_to_abc_score")
        .cloned()
        .collect();
    let abc_fit_report = fit_dedicated_rekey(
        &mut model,
        "voice_to_abc_score",
        &[],
        &abc_gaps,
        &abc_val_kl,
        &prot_val_items,
        &prot_base_lps,
        &prot_route_x,
        &prot_route_cls,
        &out_dir.join("rekey_voice_abc_v1"),
        &stop,
    )?;

    model
        .apply_internalization(Some(&InternalizationBundle {
            depth: None,
            rekey: (abc_fit_report.best_gamma > 0.0)
                .then(|| (abc_fit_report.bank.clone(), abc_fit_report.best_gamma)),
            view: None,
        }))
        .map_err(|e| format!("{e}"))?;
    let next_abc = eval_abc_holdout(&model, "next_rekey", &abc_hold, &audio_dir, &out_dir, &stop)?;
    eprintln!(
        "[M_next Voice->ABC] {}/{} (CF {}/{}, sil {}/{}, tok={:.1}) | Prot {}/{}",
        next_abc.pass,
        next_abc.tot,
        next_abc.cf_pass,
        next_abc.cf_tot,
        next_abc.sil_ok,
        next_abc.sil_tot,
        next_abc.mean_tokens,
        next_abc.prot_pass,
        next_abc.prot_tot,
    );

    let report = json!({
        "elapsed_s": t_total.elapsed().as_secs_f64(),
        "gateway_svg": {
            "clean_prefix_merges": svg_batch.prefix_merges_clean,
            "mismatches": svg_batch.mismatches,
            "collapsed_zero_shot_traces": collapsed_svg.len(),
            "quarantined_rollouts": svg_batch.quarantined.len(),
        },
        "admission": {
            "admitted_now": verified_corpus.admitted_this_round(),
            "lobo": lobo,
            "quarantined_families": quarantined_corpus.families,
        },
        "showcase_svg": {
            "rekey": {
                "kept_steps": svg_fit_report.bank.steps.len(),
                "best_gamma": svg_fit_report.best_gamma,
                "val_kl_before": svg_fit_report.val_kl_before,
                "val_kl_after": svg_fit_report.val_kl_after,
                "val_kl_reduction_pct": svg_fit_report.val_kl_red_pct,
                "prot_kl_drift": svg_fit_report.prot_drift,
                "solve_s": svg_fit_report.solve_s,
                "exactness_max_abs_diff": svg_fit_report.exact_diff,
            },
            "baseline_m0": {
                "pass": base_svg.pass, "tot": base_svg.tot,
                "cf_pass": base_svg.cf_pass, "cf_tot": base_svg.cf_tot,
                "prot_pass": base_svg.prot_pass, "prot_tot": base_svg.prot_tot,
                "mean_tokens": base_svg.mean_tokens,
                "samples": base_svg.samples,
            },
            "candidate_m_next": {
                "pass": next_svg.pass, "tot": next_svg.tot,
                "cf_pass": next_svg.cf_pass, "cf_tot": next_svg.cf_tot,
                "prot_pass": next_svg.prot_pass, "prot_tot": next_svg.prot_tot,
                "mean_tokens": next_svg.mean_tokens,
                "samples": next_svg.samples,
            },
        },
        "showcase_voice_abc": {
            "rekey": {
                "kept_steps": abc_fit_report.bank.steps.len(),
                "best_gamma": abc_fit_report.best_gamma,
                "val_kl_before": abc_fit_report.val_kl_before,
                "val_kl_after": abc_fit_report.val_kl_after,
                "val_kl_reduction_pct": abc_fit_report.val_kl_red_pct,
                "prot_kl_drift": abc_fit_report.prot_drift,
                "solve_s": abc_fit_report.solve_s,
                "exactness_max_abs_diff": abc_fit_report.exact_diff,
            },
            "baseline_m0": {
                "pass": base_abc.pass, "tot": base_abc.tot,
                "cf_pass": base_abc.cf_pass, "cf_tot": base_abc.cf_tot,
                "sil_ok": base_abc.sil_ok, "sil_tot": base_abc.sil_tot,
                "prot_pass": base_abc.prot_pass, "prot_tot": base_abc.prot_tot,
                "mean_tokens": base_abc.mean_tokens,
                "samples": base_abc.samples,
            },
            "candidate_m_next": {
                "pass": next_abc.pass, "tot": next_abc.tot,
                "cf_pass": next_abc.cf_pass, "cf_tot": next_abc.cf_tot,
                "sil_ok": next_abc.sil_ok, "sil_tot": next_abc.sil_tot,
                "prot_pass": next_abc.prot_pass, "prot_tot": next_abc.prot_tot,
                "mean_tokens": next_abc.mean_tokens,
                "samples": next_abc.samples,
            },
        },
    });
    fs::write(
        out_dir.join("showcase_report.json"),
        serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    eprintln!(
        "[DONE {:.1}s] Saved showcase_report.json",
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("run_showcases: {e}");
        std::process::exit(1);
    }
}
