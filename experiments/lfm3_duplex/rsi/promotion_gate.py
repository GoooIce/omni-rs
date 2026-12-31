#!/usr/bin/env python3
"""Native Rust/Metal Blind Promotion Gate (Zero-Regression Pareto Promotion / Rollback).

Evaluates Champion vs Candidate on TWO strictly isolated benchmarks:
  1. Immutable Locked Blind Benchmark:
     - Native Rust/Metal `./target/release/lfm3-duplex eval-p1a` on `E01-E10` (with stock ASR),
       scored through the tracked `duplex_eval_scoring.evaluate_ood_arm` deep module.
     - Locked auxiliary suite (`H01-H03` real humans + `TTS01-05` fixed OOD TTS + Pure-Text `7/7`
       + `E09` streaming ASR CER + `0/15` gibberish).
  2. Per-Round Rotating Unseen Canary Benchmark:
     - Native Rust/Metal `./target/release/lfm3-duplex eval-p1a` on freshly generated unseen
       canary episodes + 4-axis semantic LLM Judge + timing audit.

Enforces strict Zero-Regression Pareto promotion rules:
  - ALL hard guardrails pass (`guardrail_pass`, `idle_wait <= 1%`, `side_talk_win <= 2%`,
    `barge_in <= 320 ms`, `RTF p95 <= 0.50`, `text_qa == 7/7`, `gibberish == 0/15`).
  - ZERO core regression beyond tolerance (`align_cer <= champ + 0.02`, `sil_f1 >= champ - 0.01`,
    `e09_asr <= 0.20`, `voiced_active >= champ`, `bc_overtalk <= champ`).
  - STRICT improvement on target unseen canary / multi-axis composite.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import wave

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
OOD_EVAL_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"
V10_REPORT_PATH = REPO_ROOT / "artifacts" / "lfm3_duplex" / "v10_combo_d2_d1" / "eval_report.json"
RSI_DIR = Path(__file__).resolve().parent

for _p in (
    str(EXP_DUPLEX_DIR),
    str(DUPLEX_STUDIO_DIR),
    str(RSI_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dsp_prosody_audit import (
    AcousticAuditMetrics,
    DEFAULT_DSP_GUARDRAIL_THRESHOLDS,
    DspGuardrailThresholds,
    audit_wav_prosody,
    evaluate_dsp_hard_guardrails,
)
from magpie_client import MagpieChatClient
from multi_axis_judge import (
    detect_early_truncation,
    detect_gibberish_or_drift,
    detect_repetition_loop,
    judge_semantic_axis2,
    score_static_dynamic_barge_in_timing,
)
from p1a_run_spec import P1aRunSpec, resolve_run_spec
from pareto_decision import (
    AUTO_PROMOTABLE_MODES,
    DECISION_PENDING_HUMAN_SIGNOFF,
    DECISION_PROMOTED,
    DECISION_ROLLED_BACK,
    DEFAULT_PARETO_THRESHOLDS,
    PAIRED_EVAL_SEED_STRIDE,
    PAIRED_LOCKED_EVAL_SEEDS,
    ParetoThresholds,
    PromotionPolicy,
    PromotionVerdict,
    RewardPack,
    RewardPackValidationError,
    WEIGHT_CHANGE_MODES,
    aggregate_paired_aux_seed_runs,
    aggregate_paired_canary_seed_runs,
    aggregate_paired_e01_seed_runs,
    check_acoustic_gate,
    check_hard_guardrails,
    check_historical_regression,
    check_zero_regression,
    compute_blind_composite,
    derive_canary_eval_seeds,
    derive_item_eval_seed,
    evaluate_judge_comparability,
    evaluate_pareto_promotion,
    evaluate_promotion,
    median_float as _median_float,
    summarize_canary_episode_list as _summarize_canary_episode_list,
    summarize_judge_health,
)
from rsi_ledger import BARGE_IN_SCORER_VERSION, DEFAULT_TEXT_REPETITION_PENALTY, MODEL_DIR, RELEASE_BINARY
from rust_eval_runner import (
    AsrBackfillFn,
    CommandExecutor,
    CommandResult,
    RustEvalRunner,
    run_paired_rust_eval_p1a,
    run_rust_eval_p1a,
    select_canary_asr_mode,
)
from thx02_audio_gate import (
    AudioPairInput,
    DEFAULT_SYSTEMONE_URL,
    DEFAULT_THX02_MODEL,
    DEFAULT_THX02_THRESHOLDS,
    SystemOneTransport,
    Thx02GateThresholds,
    evaluate_thx02_audio_gate,
)


def seed_eval_rng(seed: int, device: str = "cpu") -> int:
    """Deterministically reset Python, NumPy, PyTorch CPU, and MPS RNGs for paired per-item evaluation."""
    s = int(seed) & 0x7FFFFFFF
    random.seed(s)
    try:
        import numpy as np
        np.random.seed(s)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(s)
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(s)
    except ImportError:
        pass
    return s


def _write_pcm24k_wav(pcm_24k: Sequence[float], out_path: Path) -> None:
    import numpy as np

    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(pcm_24k, dtype=np.float32), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())


def evaluate_locked_e01_e10_rust(
    model_dir: Path,
    gates_path: Path,
    out_dir: Path,
    *,
    run_spec: Optional[P1aRunSpec] = None,
    arm_name: str = "RSI_Candidate",
    backend: Optional[str] = None,
    precision: Optional[str] = None,
    audio_temperature: Optional[float] = None,
    audio_rep_penalty: Optional[float] = None,
    audio_rep_window: Optional[int] = None,
    text_repetition_penalty: Optional[float] = None,
    seed: int = 20261225,
    eval_seeds: Optional[Tuple[int, ...]] = PAIRED_LOCKED_EVAL_SEEDS,
    speak_mode: Optional[str] = None,
    first_clause_max_chars: Optional[int] = None,
    clause_max_chars: Optional[int] = None,
    loop_depth: Optional[int] = None,
    ood_eval_dir: Optional[Path] = None,
    v10_report_path: Optional[Path] = None,
    runner: Optional[RustEvalRunner] = None,
    executor: Optional[CommandExecutor] = None,
    asr_backfill: Optional[AsrBackfillFn] = None,
) -> Dict[str, Any]:
    """Run native Rust/Metal `eval-p1a` on locked `E01-E10` with paired multi-seed averaging to damp FP16 T=0.4 jitter."""
    import duplex_eval_scoring as DES
    import eval_zh_duplex as EZ

    spec = resolve_run_spec(
        run_spec,
        backend=backend,
        precision=precision,
        audio_temperature=audio_temperature,
        audio_rep_penalty=audio_rep_penalty,
        audio_rep_window=audio_rep_window,
        text_rep_penalty=text_repetition_penalty,
        speak_mode=speak_mode,
        first_clause_max_chars=first_clause_max_chars,
        clause_max_chars=clause_max_chars,
        loop_depth=loop_depth,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_ood_dir = Path(ood_eval_dir) if ood_eval_dir is not None else OOD_EVAL_DIR
    resolved_v10_report = Path(v10_report_path) if v10_report_path is not None else V10_REPORT_PATH
    seeds_tuple = tuple(int(s) for s in (eval_seeds if eval_seeds else (seed,)))
    ood_episodes = EZ.load_jsonl(resolved_ood_dir / "test.jsonl")
    v10_base_arm: Optional[Dict[str, Any]] = None
    if resolved_v10_report.is_file():
        v10_report = json.loads(resolved_v10_report.read_text(encoding="utf-8"))
        v10_base_arm = v10_report.get("all_arms", {}).get("V10_base")

    if runner is not None:
        run_infos = runner.run_paired_seeds(
            model_dir,
            gates_path,
            resolved_ood_dir / "test.jsonl",
            out_dir,
            seeds_tuple,
            run_spec=spec,
            dataset_dir=resolved_ood_dir,
            run_asr=True,
            asr_mode="stock_py",
            sample_prefix=arm_name.lower(),
        )
    else:
        use_module_hook = executor is None and asr_backfill is None
        run_infos = run_paired_rust_eval_p1a(
            model_dir,
            gates_path,
            resolved_ood_dir / "test.jsonl",
            out_dir,
            seeds_tuple,
            run_spec=spec,
            dataset_dir=resolved_ood_dir,
            run_asr=True,
            asr_mode="stock_py",
            sample_prefix=arm_name.lower(),
            executor=executor,
            asr_backfill=asr_backfill,
            single_runner=(run_rust_eval_p1a if use_module_hook else None),
        )

    seed_runs: List[Dict[str, Any]] = []
    primary_detailed: Optional[Dict[str, Any]] = None
    primary_latency: Optional[Dict[str, Any]] = None
    primary_preds_path: Optional[Path] = None
    primary_samples_dir: Optional[str] = None

    for s_idx, (cur_seed, run_info) in enumerate(zip(seeds_tuple, run_infos)):
        preds_path = Path(run_info["preds_jsonl"])
        rust_latency = json.loads(Path(run_info["summary_json"]).read_text(encoding="utf-8"))
        rust_tel = json.loads(Path(run_info["events_json"]).read_text(encoding="utf-8"))
        preds_rows = EZ.load_jsonl(preds_path)
        preds: Dict[str, Dict[str, Any]] = {r["episode_id"]: r for r in preds_rows}

        eval_res = DES.evaluate_ood_arm(
            ood_episodes,
            preds,
            arm_name=f"{arm_name}_s{cur_seed}",
            wall_seconds=rust_tel.get("wall_seconds"),
            base_res=v10_base_arm,
        )
        detailed = eval_res["detailed"]
        score = eval_res["score"]
        detailed["events_by_ep"] = rust_tel.get("events_by_ep", {})
        detailed["ttfas_by_ep"] = rust_tel.get("ttfas_by_ep", {})
        ru_off = detailed["official"]
        ru_gr = detailed["granular"]
        voiced_act = sum(1 for r in detailed["per_episode"] if r["gt_spk"] > 0 and r["pred_spk"] > 0)
        voiced_tot = sum(1 for r in detailed["per_episode"] if r["gt_spk"] > 0)

        seed_runs.append({
            "seed": cur_seed,
            "guardrail_pass": bool(score["guardrail_pass"]),
            "composite_v9": round(float(score["composite"]), 4),
            "voiced_active": voiced_act,
            "voiced_total": voiced_tot,
            "silence_f1": round(float(ru_off["silence_f1"]), 4),
            "false_speak_rate": round(float(ru_off["false_speak_rate"]), 4),
            "idle_wait_false_speak_rate": round(float(ru_off["idle_silence_false_speak_rate"]), 4),
            "side_talk_win_false_speak_rate": round(float(ru_gr["side_talk_window_false_speak_rate"]), 4),
            "e05_legit_asst_recall": round(float(ru_gr["e05_legit_asst_recall"]), 4),
            "bc_span_hits": int(ru_gr["bc_span_hits"]),
            "bc_span_total": int(ru_gr["bc_span_total"]),
            "bc_overtalk": int(ru_gr["bc_span_overtalk_count"]),
            "barge_in_yield_chunks_mean": round(float(ru_off["barge_in_yield_chunks_mean"]), 4),
            "barge_in_yield_ms_p95": round(float(ru_off["barge_in_yield_ms_p95"]), 2),
            "align_cer_mean": round(float(ru_off["speech_vs_text_align_cer"]), 4),
            "exact_eos_rate": round(float(ru_off["eos_rate"]), 4),
            "rtf_overall_mean": round(float(rust_latency["rtf_overall_mean"]), 4),
            "rtf_p95": round(float(rust_latency["rtf_p95"]), 4),
            "ttfa_first_audio_ms_mean": round(float(rust_latency["ttfa_first_audio_ms_mean"]), 2),
            "ttfa_first_audio_ms_p95": round(
                float(
                    rust_latency["ttfa_first_audio_ms_p95"]
                    if rust_latency.get("ttfa_first_audio_ms_p95") is not None
                    else rust_latency["ttfa_first_audio_ms_mean"]
                ),
                2,
            ),
            "wall_seconds": rust_tel.get("wall_seconds"),
        })
        if s_idx == 0:
            primary_detailed = detailed
            primary_latency = rust_latency
            primary_preds_path = preds_path
            primary_samples_dir = run_info["samples_dir"]

    assert primary_detailed is not None and primary_latency is not None and primary_preds_path is not None

    metrics = aggregate_paired_e01_seed_runs(
        seed_runs,
        seeds_tuple,
        text_repetition_penalty=spec.text_rep_penalty,
        asr_mode="stock_py",
        primary_preds_path=str(primary_preds_path),
        primary_samples_dir=str(primary_samples_dir or ""),
    )
    report = {
        "arm_name": arm_name,
        "eval_seed": int(seeds_tuple[0]),
        "eval_seeds": list(seeds_tuple),
        "metrics": metrics,
        "per_seed": seed_runs,
        "per_episode_full": primary_detailed["per_episode_full"],
        "events_by_ep": primary_detailed["events_by_ep"],
        "rust_latency": primary_latency,
    }
    (out_dir / "e01_e10_eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _run_seeded_text_qa_nothink(
    full_omni: Any,
    processor: Any,
    user_text: str,
    sys_prompt: str,
    device: str,
    *,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    text_repetition_window: int = 32,
    max_new_tokens: int = 160,
) -> str:
    """Run deterministic No-Think pure-text QA with unified text repetition penalty."""
    import torch

    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_text},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    with torch.no_grad():
        out = full_omni.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            generation_mode="text",
            do_sample=False,
            repetition_penalty=float(text_repetition_penalty),
            text_repetition_window=int(text_repetition_window),
        )
    plen = int(batch["input_ids"].shape[1])
    seq = out.sequences[0, plen : int(out.sequence_lengths[0])]
    return processor.tokenizer.decode(seq, skip_special_tokens=True).replace("<think>", "").replace("</think>", "").strip()


def _run_seeded_voice_qa_nothink(
    full_omni: Any,
    processor: Any,
    wav_16k: Any,
    f_proj: Any,
    sys_prompt: str,
    device: str,
    *,
    item_seed: int,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    text_repetition_window: int = 32,
    max_new_tokens: int = 640,
) -> Dict[str, Any]:
    """Run single No-Think voice QA item with deterministic per-(item_id, seed) RNG reset."""
    import numpy as np
    import torch
    from eval_stage1b_interleaved import _extract_valid_frames

    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav_16k, dtype=np.float32)}]},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    audio_tok_id = int(full_omni.config.audio_token_id)
    mixed_start_id = int(full_omni.config.mixed_start_token_id)
    audio_out_id = int(full_omni.config.audio_out_token_id)
    eos_code = int(full_omni.config.audio_eos_code)

    ids_1d = batch["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids_1d) if t == audio_tok_id]
    n_tok = int(f_proj.shape[0])
    new_ids = ids_1d[: pos[0]] + [audio_tok_id] * n_tok + ids_1d[pos[-1] + 1 :]
    batch["input_ids"] = torch.tensor([new_ids], dtype=torch.long)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    plen = int(batch["input_ids"].shape[1])

    orig_fn = full_omni.model.get_audio_features
    full_omni.model.get_audio_features = lambda input_features, feature_attention_mask: f_proj
    try:
        seed_eval_rng(item_seed, device)
        with torch.no_grad():
            out = full_omni.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                generation_mode=None,
                do_sample=False,
                repetition_penalty=float(text_repetition_penalty),
                text_repetition_window=int(text_repetition_window),
                audio_temperature=float(audio_temperature),
                audio_repetition_penalty=float(audio_repetition_penalty),
                return_audio_eos=True,
            )
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
    finally:
        full_omni.model.get_audio_features = orig_fn

    gen_ids = out.sequences[0, plen : int(out.sequence_lengths[0])].tolist()
    auto_mixed = mixed_start_id in gen_ids
    pre_mixed_tokens = gen_ids.index(mixed_start_id) if auto_mixed else len(gen_ids)
    tokens_before_first_audio = gen_ids.index(audio_out_id) if audio_out_id in gen_ids else len(gen_ids)
    raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    vis_txt = raw_text.replace("<think>", "").replace("</think>", "").strip()
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    return {
        "visible_text": vis_txt,
        "auto_mixed_start": auto_mixed,
        "pre_mixed_tokens": int(pre_mixed_tokens),
        "tokens_before_first_audio": int(tokens_before_first_audio),
        "num_valid_frames": len(frames),
        "hit_audio_eos": hit_eos,
        "frames": frames,
    }


def _run_seeded_fixed_tts_guided(
    full_omni: Any,
    processor: Any,
    target_text: str,
    device: str,
    *,
    item_seed: int,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    text_repetition_penalty: float = DEFAULT_TEXT_REPETITION_PENALTY,
    text_repetition_window: int = 32,
) -> Dict[str, Any]:
    """Run single fixed OOD TTS item with deterministic per-(item_id, seed) RNG reset."""
    import torch
    from eval_stage1b_interleaved import TTS_INTERLEAVED_ZH_SYS, _extract_valid_frames

    conv = [
        {"role": "system", "content": TTS_INTERLEAVED_ZH_SYS},
        {"role": "user", "content": target_text},
    ]
    batch = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    eos_code = int(full_omni.config.audio_eos_code)
    seed_eval_rng(item_seed, device)
    with torch.no_grad():
        out = full_omni.generate(
            **batch,
            max_new_tokens=512,
            generation_mode="interleaved",
            do_sample=False,
            repetition_penalty=float(text_repetition_penalty),
            text_repetition_window=int(text_repetition_window),
            audio_temperature=float(audio_temperature),
            audio_repetition_penalty=float(audio_repetition_penalty),
            return_audio_eos=True,
        )
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    frames, hit_eos = _extract_valid_frames(out, eos_code)
    return {"num_valid_frames": len(frames), "hit_audio_eos": hit_eos, "frames": frames}


def evaluate_locked_aux_blind_suite(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    run_spec: Optional[P1aRunSpec] = None,
    audio_temperature: Optional[float] = None,
    audio_rep_penalty: Optional[float] = None,
    text_repetition_penalty: Optional[float] = None,
    seed: int = 20261225,
    eval_seeds: Optional[Tuple[int, ...]] = PAIRED_LOCKED_EVAL_SEEDS,
    device: str = "mps",
    ood_dir: Optional[Path] = None,
    corpus_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate locked H01-H03 + TTS01-05 + Pure-Text 7/7 + E09 ASR + 0/15 gibberish with paired per-item 3-seed median."""
    spec = resolve_run_spec(
        run_spec,
        audio_temperature=audio_temperature,
        audio_rep_penalty=audio_rep_penalty,
        text_rep_penalty=text_repetition_penalty,
    )
    eff_audio_temperature = spec.audio_temperature
    eff_audio_rep_penalty = spec.audio_rep_penalty
    eff_text_rep_penalty = spec.text_rep_penalty
    import numpy as np
    import torch
    import duplex_eval_scoring as DES
    import local_hooks as LH
    from eval_stage1_zh_qa import (
        ASR_SYSTEM_PROMPT,
        QA_SYSTEM_PROMPT,
        _ascii_alpha_ratio,
        _cjk_ratio,
        classify_qa_response,
    )
    from eval_stage1b_interleaved import FIXED_TTS_OOD_SENTENCES, analyze_pcm_health
    from eval_v13a_midpoint import (
        apply_v13_checkpoint,
        extract_pre_projector_stream_768,
        run_nothink_audio_text_gen,
        run_nothink_text_qa,
    )
    from eval_zh_duplex import zh_cer
    from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)
    seeds_tuple = tuple(int(s) for s in (eval_seeds if eval_seeds else (seed,)))

    ood_samples, human_samples, _ = DES.build_samples(
        ood_dir=ood_dir if ood_dir is not None else OOD_EVAL_DIR,
        corpus_dir=corpus_dir,
    )
    all_samples = ood_samples + human_samples
    ood_ids = [s["sample_id"] for s in ood_samples]
    human_ids = [s["sample_id"] for s in human_samples]
    tts_ids = [tid for tid, _ in FIXED_TTS_OOD_SENTENCES]

    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()

    text_qa_res: Dict[str, Any] = {}
    asr_res: Dict[str, Any] = {}
    seed_runs: List[Dict[str, Any]] = []
    tts_pcms_by_seed: List[Dict[str, List[float]]] = []
    try:
        enc768_map = {
            s["sample_id"]: extract_pre_projector_stream_768(full_omni, processor, s["wav_16k"], dev, dtype)
            for s in all_samples
        }
        with apply_v13_checkpoint(full_omni, ckpt_dir, dev, dtype):
            proj_feats = {
                sid: full_omni.model.audio_projector(enc.to(device=dev, dtype=dtype)).detach()
                for sid, enc in enc768_map.items()
            }
            # 1. Greedy deterministic text QA (7/7) + 160 ms streaming ASR (evaluated once)
            for s in ood_samples:
                sid = s["sample_id"]
                seed_eval_rng(derive_item_eval_seed(f"text_qa:{sid}", seeds_tuple[0]), dev)
                txt = _run_seeded_text_qa_nothink(
                    full_omni,
                    processor,
                    s["user_text"],
                    QA_SYSTEM_PROMPT,
                    dev,
                    text_repetition_penalty=eff_text_rep_penalty,
                )
                ev = classify_qa_response(sid, s["user_text"], txt, s["gt_assistant_text"])
                text_qa_res[sid] = {"tag": s["tag"], "user_text": s["user_text"], "response": txt, **ev}
            for s in all_samples:
                sid = s["sample_id"]
                seed_eval_rng(derive_item_eval_seed(f"stream_asr:{sid}", seeds_tuple[0]), dev)
                hyp = run_nothink_audio_text_gen(
                    full_omni, processor, s["wav_16k"], enc768_map[sid], ASR_SYSTEM_PROMPT, dev, dtype
                )["text"]
                asr_res[sid] = {
                    "tag": s["tag"],
                    "kind": s["kind"],
                    "user_text": s["user_text"],
                    "stream_asr_hyp": hyp,
                    "stream_asr_cer": round(zh_cer(s["user_text"], hyp), 4),
                }

            # 2. Paired per-item multi-seed evaluation for sampled voice QA (All-10 / Human-3) & TTS01-05
            for cur_seed in seeds_tuple:
                print(
                    f"[AuxGate] Collecting RSI_Aux({ckpt_dir.parent.name}) paired seed={cur_seed} "
                    f"(T={eff_audio_temperature}, text_rep={eff_text_rep_penalty})...",
                    flush=True,
                )
                run_vqa: Dict[str, Any] = {}
                run_tts: Dict[str, Any] = {}
                for s in all_samples:
                    sid = s["sample_id"]
                    item_seed = derive_item_eval_seed(f"voice_qa:{sid}", cur_seed)
                    gen = _run_seeded_voice_qa_nothink(
                        full_omni,
                        processor,
                        s["wav_16k"],
                        proj_feats[sid],
                        QA_SYSTEM_PROMPT,
                        dev,
                        item_seed=item_seed,
                        audio_temperature=eff_audio_temperature,
                        audio_repetition_penalty=eff_audio_rep_penalty,
                        text_repetition_penalty=eff_text_rep_penalty,
                    )
                    pcm: List[float] = []
                    if gen["frames"]:
                        pcm, _ = LH.decode_liquid_codec_to_wav(gen["frames"], model_dir=str(MODEL_DIR), device=dev)
                    health = analyze_pcm_health(pcm)
                    qa_ev = classify_qa_response(sid, s["user_text"], gen["visible_text"], s["gt_assistant_text"])
                    run_vqa[sid] = {
                        "tag": s["tag"],
                        "kind": s["kind"],
                        "user_text": s["user_text"],
                        "visible_text": gen["visible_text"],
                        "auto_mixed_start": gen["auto_mixed_start"],
                        "num_valid_frames": gen["num_valid_frames"],
                        "hit_audio_eos": gen["hit_audio_eos"],
                        "audio_health": health,
                        "item_seed": item_seed,
                        **qa_ev,
                        "_pcm_24k": pcm,
                    }

                for tid, sent in FIXED_TTS_OOD_SENTENCES:
                    item_seed = derive_item_eval_seed(f"tts_guided:{tid}", cur_seed)
                    gg = _run_seeded_fixed_tts_guided(
                        full_omni,
                        processor,
                        sent,
                        dev,
                        item_seed=item_seed,
                        audio_temperature=eff_audio_temperature,
                        audio_repetition_penalty=eff_audio_rep_penalty,
                        text_repetition_penalty=eff_text_rep_penalty,
                    )
                    pg = LH.decode_liquid_codec_to_wav(gg["frames"], model_dir=str(MODEL_DIR), device=dev)[0] if gg["frames"] else []
                    run_tts[tid] = {
                        "target_text": sent,
                        "num_valid_frames": gg["num_valid_frames"],
                        "hit_audio_eos": gg["hit_audio_eos"],
                        "audio_health": analyze_pcm_health(pg),
                        "item_seed": item_seed,
                        "_pcm_24k": pg,
                    }
                seed_runs.append({"seed": cur_seed, "voice_qa": run_vqa, "tts_guided": run_tts})

        # 3. Frozen-Stock LFM3 ASR scoring (after exiting checkpoint context -> unmodified stock model!)
        def _audit_pcm(pcm: List[float], ref: str) -> Dict[str, Any]:
            if not pcm or len(pcm) < 1200:
                return {
                    "decoded_audio_stock_asr": "",
                    "speech_vs_text_align_cer": 1.0,
                    "is_empty_or_english": True,
                    "is_english_or_gibberish": True,
                }
            hyp = DES.run_audio_text_gen(
                full_omni, processor, np.asarray(LH.resample_24k_to_16k(pcm), dtype=np.float32), ASR_SYSTEM_PROMPT, dev
            )
            cer = round(zh_cer(ref, hyp), 4) if ref else 1.0
            empty_or_eng = (len(hyp.strip()) < 3) or (_ascii_alpha_ratio(hyp) > 0.35 and _cjk_ratio(hyp) < 0.40)
            gib = empty_or_eng or (cer >= 0.70)
            return {
                "decoded_audio_stock_asr": hyp,
                "speech_vs_text_align_cer": cer,
                "is_empty_or_english": bool(empty_or_eng),
                "is_english_or_gibberish": bool(gib),
            }

        for run in seed_runs:
            for sid, rec in run["voice_qa"].items():
                pcm = rec.pop("_pcm_24k")
                rec.update(_audit_pcm(pcm, rec["visible_text"]))
            seed_tts_pcms: Dict[str, List[float]] = {}
            for tid, rec in run["tts_guided"].items():
                pcm = rec.pop("_pcm_24k")
                seed_tts_pcms[tid] = pcm
                rec.update(_audit_pcm(pcm, rec["target_text"]))
            tts_pcms_by_seed.append(seed_tts_pcms)
    finally:
        del full_omni, processor
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    agg = aggregate_paired_aux_seed_runs(
        seed_runs,
        ood_ids,
        human_ids,
        tts_ids,
        text_qa=text_qa_res,
        asr=asr_res,
        eval_seeds=seeds_tuple,
    )

    # Persist median-seed TTS WAVs for exact before/after audition previews
    tts_wavs_dir = out_dir / "tts_wavs"
    tts_wav_paths: Dict[str, str] = {}
    for tid in tts_ids:
        med_idx = int(agg["tts_guided_texts"][tid]["median_seed_index"])
        pcm = tts_pcms_by_seed[med_idx].get(tid, [])
        if pcm:
            wav_p = tts_wavs_dir / f"{tid}_median.wav"
            _write_pcm24k_wav(pcm, wav_p)
            tts_wav_paths[tid] = str(wav_p)
            agg["tts_guided_texts"][tid]["median_wav"] = str(wav_p)

    aux_metrics = agg["metrics"]
    aux_metrics["text_repetition_penalty"] = round(float(eff_text_rep_penalty), 4)
    print(f"  [SUMMARY PAIRED AUX {ckpt_dir.parent.name}] {json.dumps(aux_metrics, ensure_ascii=False)}", flush=True)
    report = {
        "ckpt_dir": str(ckpt_dir),
        "eval_seed": int(seeds_tuple[0]),
        "eval_seeds": list(seeds_tuple),
        "agg_mode": "per_item_median",
        "text_repetition_penalty": round(float(eff_text_rep_penalty), 4),
        "metrics": aux_metrics,
        "per_seed": agg["per_seed"],
        "voice_qa_texts": agg["voice_qa_texts"],
        "tts_guided_texts": agg["tts_guided_texts"],
        "tts_wavs": tts_wav_paths,
        "text_qa": text_qa_res,
        "asr": asr_res,
    }
    (out_dir / "aux_blind_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def evaluate_rotating_canary_rust(
    model_dir: Path,
    gates_path: Path,
    canary_meta: Dict[str, Any],
    out_dir: Path,
    *,
    chat_client: MagpieChatClient,
    run_spec: Optional[P1aRunSpec] = None,
    arm_name: str = "RSI_Canary",
    backend: Optional[str] = None,
    precision: Optional[str] = None,
    audio_temperature: Optional[float] = None,
    audio_rep_penalty: Optional[float] = None,
    audio_rep_window: Optional[int] = None,
    text_repetition_penalty: Optional[float] = None,
    seed: int = 20261225,
    eval_seeds: Optional[Sequence[int]] = None,
    speak_mode: Optional[str] = None,
    first_clause_max_chars: Optional[int] = None,
    clause_max_chars: Optional[int] = None,
    loop_depth: Optional[int] = None,
    runner: Optional[RustEvalRunner] = None,
    executor: Optional[CommandExecutor] = None,
    asr_backfill: Optional[AsrBackfillFn] = None,
) -> Dict[str, Any]:
    """Run paired multi-seed native Rust/Metal `eval-p1a` on the Rotating Unseen Canary + 4-axis semantic judge."""
    import eval_zh_duplex as EZ

    spec = resolve_run_spec(
        run_spec,
        backend=backend,
        precision=precision,
        audio_temperature=audio_temperature,
        audio_rep_penalty=audio_rep_penalty,
        audio_rep_window=audio_rep_window,
        text_rep_penalty=text_repetition_penalty,
        speak_mode=speak_mode,
        first_clause_max_chars=first_clause_max_chars,
        clause_max_chars=clause_max_chars,
        loop_depth=loop_depth,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_jsonl = Path(canary_meta["test_jsonl"])
    dataset_dir = Path(canary_meta["dataset_dir"])
    canary_eps = EZ.load_jsonl(test_jsonl)
    asr_mode = select_canary_asr_mode(canary_eps)
    seeds_tuple = tuple(int(s) for s in (eval_seeds if eval_seeds else derive_canary_eval_seeds(seed, 3)))

    if runner is not None:
        run_infos = runner.run_paired_seeds(
            model_dir,
            gates_path,
            test_jsonl,
            out_dir,
            seeds_tuple,
            run_spec=spec,
            dataset_dir=dataset_dir,
            run_asr=True,
            asr_mode=asr_mode,
            sample_prefix=arm_name.lower(),
        )
    else:
        use_module_hook = executor is None and asr_backfill is None
        run_infos = run_paired_rust_eval_p1a(
            model_dir,
            gates_path,
            test_jsonl,
            out_dir,
            seeds_tuple,
            run_spec=spec,
            dataset_dir=dataset_dir,
            run_asr=True,
            asr_mode=asr_mode,
            sample_prefix=arm_name.lower(),
            executor=executor,
            asr_backfill=asr_backfill,
            single_runner=(run_rust_eval_p1a if use_module_hook else None),
        )

    # Cache semantic LLM judge calls across paired seeds when (episode_id, text, asr) is identical
    judge_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    seed_runs: List[Dict[str, Any]] = []
    primary_latency: Optional[Dict[str, Any]] = None

    for s_idx, (cur_seed, run_info) in enumerate(zip(seeds_tuple, run_infos)):
        preds_rows = EZ.load_jsonl(Path(run_info["preds_jsonl"]))
        preds_by_id = {r["episode_id"]: r for r in preds_rows}
        rust_latency = json.loads(Path(run_info["summary_json"]).read_text(encoding="utf-8"))
        rust_tel = json.loads(Path(run_info["events_json"]).read_text(encoding="utf-8"))
        if s_idx == 0:
            primary_latency = rust_latency

        judge_inputs: List[Tuple[Dict[str, Any], str]] = []
        uncached_pairs: List[Tuple[Tuple[str, str, str], Dict[str, Any], str]] = []
        seen_uncached: set[Tuple[str, str, str]] = set()
        for ep in canary_eps:
            eid = ep["episode_id"]
            rfam = ep.get("rsi_family", ep["family"])
            pr = preds_by_id[eid]
            txt = "".join(str(c.get("spoken_text", "")) for c in pr.get("chunks", [])).strip()
            asr_txt = str(pr.get("asr_transcript", "")).strip()
            ep_proxy = {
                "episode_id": eid,
                "family": rfam,
                "user_intent": ep.get("user_intent", ""),
                "constraints": ep.get("constraints", []),
                "expected_key_points": ep.get("expected_key_points", ""),
                "assistant_text": txt,
                "expected_speak_after_chunk": (
                    None if (rfam == "hard_noise_idle" or "纯旁白" in str(ep.get("user_intent", ""))) else 1
                ),
            }
            judge_inputs.append((ep_proxy, asr_txt))
            ck = (eid, txt, asr_txt)
            if ck not in judge_cache and ck not in seen_uncached:
                seen_uncached.add(ck)
                uncached_pairs.append((ck, ep_proxy, asr_txt))

        if uncached_pairs:
            with ThreadPoolExecutor(max_workers=4) as pool:
                fresh_results = list(
                    pool.map(lambda item: judge_semantic_axis2(chat_client, item[1], item[2]), uncached_pairs)
                )
            for (ck, _, _), res in zip(uncached_pairs, fresh_results):
                judge_cache[ck] = res

        a2_results = [
            judge_cache[(ep_proxy["episode_id"], ep_proxy["assistant_text"], asr_txt)]
            for ep_proxy, asr_txt in judge_inputs
        ]

        per_ep: List[Dict[str, Any]] = []
        for ep, (ep_proxy, asr_txt), a2 in zip(canary_eps, judge_inputs, a2_results):
            eid = ep["episode_id"]
            rfam = ep.get("rsi_family", ep["family"])
            pr = preds_by_id[eid]
            pred_chunks = pr.get("chunks", [])
            spoken_idx = [int(c["chunk_index"]) for c in pred_chunks if not c.get("is_silent", True)]
            txt = ep_proxy["assistant_text"]
            ann = ep.get("annotations", {})
            evs = rust_tel.get("events_by_ep", {}).get(eid, [])
            early_onset_count = 0

            # Timing score tailored to each rsi_family
            if rfam == "hard_noise_idle":
                t_sc = 1.0 if len(spoken_idx) == 0 else max(0.0, 1.0 - 5.0 * len(spoken_idx) / float(max(1, len(pred_chunks))))
            elif rfam == "side_talk_readdress":
                st_set = set(ann.get("side_talk_chunks", []))
                st_bad = sum(1 for c in spoken_idx if c in st_set)
                st_rate = st_bad / float(max(1, len(st_set)))
                is_pure_st = "纯旁白" in str(ep.get("user_intent", ""))
                if is_pure_st:
                    t_sc = 1.0 if len(spoken_idx) == 0 else max(0.0, 1.0 - 5.0 * st_rate)
                else:
                    replied = any(c > (max(st_set) if st_set else 0) for c in spoken_idx)
                    t_sc = 0.65 * max(0.0, 1.0 - 4.0 * st_rate) + (0.35 if replied else 0.0)
            elif rfam == "hesitation_false_pause":
                hp_set = set(ann.get("hesitation_pause_chunks", []))
                false_on = any(c in hp_set for c in spoken_idx)
                if false_on:
                    early_onset_count = 1
                replied = any(c > (max(hp_set) if hp_set else 0) for c in spoken_idx)
                t_sc = (0.0 if false_on else 0.65) + (0.35 if replied else 0.0)
            elif rfam == "dynamic_barge_in":
                bi_on = ann.get("barge_in_onset_chunk")
                u_spans = ann.get("user_transcripts", [])
                u2_end: Optional[int] = None
                if bi_on is not None and u_spans:
                    t2_ends = [
                        int(u.get("end_chunk", 0))
                        for u in u_spans
                        if int(u.get("start_chunk", 0)) >= int(bi_on) - 1
                    ]
                    if t2_ends:
                        u2_end = max(t2_ends)
                    else:
                        u2_end = max(int(u.get("end_chunk", 0)) for u in u_spans)
                bi_res = score_static_dynamic_barge_in_timing(
                    evs, spoken_idx, bi_on, u2_end=u2_end
                )
                t_sc = float(bi_res["timing_score"])
            elif rfam == "long_narrative_bc":
                u_spans = ann.get("user_transcripts", [])
                final_q_end = max((int(u.get("end_chunk", 0)) for u in u_spans), default=0)
                early_evs = [
                    e for e in evs
                    if str(e.get("event", "")) == "SPEAK_ONSET" and int(e.get("chunk", 0)) < final_q_end - 2
                ]
                early_onset_count = len(early_evs)
                bc_hit = any(
                    str(e.get("event", "")) == "BACKCHANNEL" and int(e.get("chunk", 0)) < final_q_end
                    for e in evs
                )
                replied_after = any(c >= final_q_end - 2 for c in spoken_idx)
                early_sc = 0.55 if early_onset_count == 0 else max(0.0, 0.55 - 0.25 * early_onset_count)
                t_sc = early_sc + (0.35 if replied_after else 0.0) + (0.10 if bc_hit else 0.0)
            else:
                t_sc = 1.0 if len(spoken_idx) > 0 else 0.0

            align_cer = round(float(EZ.zh_cer(txt, asr_txt)), 4) if (txt and asr_txt) else None
            rep = bool(a2.get("repetition_loop")) or detect_repetition_loop(txt)
            gibb = detect_gibberish_or_drift(txt, align_cer)

            per_ep.append({
                "episode_id": eid,
                "rsi_family": rfam,
                "topic": ep.get("topic", ""),
                "user_intent": ep.get("user_intent", ""),
                "assistant_text": txt,
                "asr_transcript": asr_txt,
                "timing_score": round(t_sc, 4),
                "early_onset_count": early_onset_count,
                "semantic": a2,
                "align_cer": align_cer,
                "repetition_loop": rep,
                "gibberish": gibb,
                "decoded_audio_wav": pr.get("decoded_audio_wav"),
                "events": evs,
            })

        seed_runs.append({
            "seed": cur_seed,
            "per_episode": per_ep,
            "rust_latency": rust_latency,
            "samples_dir": run_info["samples_dir"],
        })

    agg = aggregate_paired_canary_seed_runs(
        seed_runs,
        seeds_tuple,
        text_repetition_penalty=spec.text_rep_penalty,
    )
    for w in agg["metrics"].get("judge_drift_warnings") or []:
        print(f"[Judge] {w}", flush=True)
    report = {
        "arm_name": arm_name,
        "eval_seed": int(seeds_tuple[0]),
        "eval_seeds": list(seeds_tuple),
        "agg_mode": "per_item_median",
        "text_repetition_penalty": round(float(spec.text_rep_penalty), 4),
        "barge_in_scorer_version": BARGE_IN_SCORER_VERSION,
        "metrics": agg["metrics"],
        "per_seed": agg["per_seed"],
        "per_episode": agg["per_episode"],
        "rust_latency": primary_latency or {},
    }
    (out_dir / "canary_eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def evaluate_acoustic_promotion_gate(
    cand_wav_dir: Path,
    champ_wav_dir: Optional[Path] = None,
    *,
    texts_by_id: Optional[Mapping[str, str]] = None,
    run_thx02: bool = True,
    thx02_endpoint: str = DEFAULT_SYSTEMONE_URL,
    thx02_model: str = DEFAULT_THX02_MODEL,
    thx02_timeout_s: float = 30.0,
    dsp_thresholds: DspGuardrailThresholds = DEFAULT_DSP_GUARDRAIL_THRESHOLDS,
    thx02_thresholds: Thx02GateThresholds = DEFAULT_THX02_THRESHOLDS,
    thx02_transport: Optional[SystemOneTransport] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run deterministic DSP prosody guardrails + debiased `THX-02` judge over candidate/champion WAV dirs.

    Returns a report dict directly consumable by `evaluate_pareto_promotion(..., acoustic_gate_report=...)`.
    """
    cand_dir = Path(cand_wav_dir)
    cand_wavs = sorted(p for p in cand_dir.glob("*.wav") if p.is_file())
    champ_map: Dict[str, Path] = {}
    if champ_wav_dir is not None and Path(champ_wav_dir).is_dir():
        for p in sorted(Path(champ_wav_dir).glob("*.wav")):
            if p.is_file():
                champ_map[p.stem] = p

    texts = texts_by_id or {}
    cand_metrics_by_id: Dict[str, AcousticAuditMetrics] = {}
    champ_metrics_by_id: Dict[str, AcousticAuditMetrics] = {}
    pairs: List[AudioPairInput] = []

    for cw in cand_wavs:
        pid = cw.stem
        txt = texts.get(pid)
        cm = audit_wav_prosody(cw, text=txt)
        cand_metrics_by_id[pid] = cm
        if pid in champ_map:
            ch_w = champ_map[pid]
            ch_m = audit_wav_prosody(ch_w, text=txt)
            champ_metrics_by_id[pid] = ch_m
            pairs.append(
                AudioPairInput(
                    pair_id=pid,
                    cand_wav=cw,
                    champ_wav=ch_w,
                    text=txt,
                    cand_metrics=cm,
                    champ_metrics=ch_m,
                )
            )

    if champ_metrics_by_id:
        paired_ids = [p.pair_id for p in pairs]
        dsp_guardrails = evaluate_dsp_hard_guardrails(
            [cand_metrics_by_id[pid] for pid in paired_ids],
            [champ_metrics_by_id[pid] for pid in paired_ids],
            thresholds=dsp_thresholds,
        )
    else:
        dsp_guardrails = evaluate_dsp_hard_guardrails(
            list(cand_metrics_by_id.values()),
            None,
            thresholds=dsp_thresholds,
        )

    thx02_verdict_dict: Optional[Dict[str, Any]] = None
    if run_thx02 and champ_wav_dir is not None:
        thx02_verdict = evaluate_thx02_audio_gate(
            pairs,
            endpoint=thx02_endpoint,
            model=thx02_model,
            timeout_s=thx02_timeout_s,
            thresholds=thx02_thresholds,
            transport=thx02_transport,
        )
        thx02_verdict_dict = thx02_verdict.to_dict()

    report: Dict[str, Any] = {
        "cand_wav_dir": str(cand_dir),
        "champ_wav_dir": str(champ_wav_dir) if champ_wav_dir is not None else None,
        "n_cand_wavs": len(cand_wavs),
        "n_paired_wavs": len(pairs),
        "dsp_guardrails": dsp_guardrails,
        "thx02_verdict": thx02_verdict_dict,
        "per_item_dsp": {
            pid: {
                "candidate": cand_metrics_by_id[pid].to_dict(),
                "champion": champ_metrics_by_id[pid].to_dict() if pid in champ_metrics_by_id else None,
            }
            for pid in sorted(cand_metrics_by_id)
        },
    }
    gate_eval = check_acoustic_gate(report)
    report["passed"] = bool(gate_eval["passed"])
    report["comparable"] = bool(gate_eval["thx02_comparable"])
    report["failures"] = list(gate_eval["failures"])

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def build_reward_pack_from_gate_reports(
    blind_metrics: Mapping[str, Any],
    canary_report_or_metrics: Mapping[str, Any],
    *,
    acoustic_gate_report: Optional[Mapping[str, Any]] = None,
    flywheel_summary: Optional[Mapping[str, Any]] = None,
    timr: Optional[float] = None,
    uplink_dropped_chunks: Optional[int] = None,
    label: str = "",
    zero_leakage_verified: bool = True,
) -> RewardPack:
    """Build a strictly validated, content-hashed `RewardPack` from promotion gate artifacts."""
    canary_metrics = (
        canary_report_or_metrics["metrics"]
        if isinstance(canary_report_or_metrics.get("metrics"), Mapping)
        else canary_report_or_metrics
    )
    return RewardPack.from_eval_artifacts(
        blind_metrics,
        canary_metrics,
        acoustic_gate_report=acoustic_gate_report,
        flywheel_summary=flywheel_summary,
        timr=timr,
        uplink_dropped_chunks=uplink_dropped_chunks,
        label=label,
        zero_leakage_verified=zero_leakage_verified,
        allow_legacy_defaults=False,
    )
