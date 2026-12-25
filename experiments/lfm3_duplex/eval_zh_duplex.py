#!/usr/bin/env python3
"""Gate 1 paired A/B evaluator for ADR-0017 Chinese 160 ms full-duplex models.

Compares Arm A (`t1_lora`, single-pass `T=1` default) vs Arm B (`loop_t2`, experimental
`T=2` opt-in) and optional stock baseline on the exact same held-out `test.jsonl`, computing:
  - `silence_precision`, `silence_recall`, `silence_f1`, `false_speak_rate` (+ `side_talk_false_speak_rate`)
  - `barge_in_yield_chunks_mean`, `barge_in_yield_ms_p95` (Gate 1 target <= 320.0 ms)
  - `backchannel_f1`
  - `delegation_trigger_acc`, `partial_final_incorporation_rate`
  - `zh_speech_align_cer`, `eos_rate` (pluggable `--asr-hook` + offline transcript scorer)
  - `compaction_resume_acc`
  - `chunk_latency_ms_p50`, `chunk_latency_ms_p95`, `meets_realtime_budget` (<= 160.0 ms)
  - Structured Gate 1 Go/No-Go verdict JSON (`GO_T1_LORA` / `GO_LOOP_T2_EXPERIMENTAL` / `NO_GO`).

Stdlib-only for offline JSONL & simulated paired A/B evaluation; optionally runs live
PyTorch checkpoint evaluation when `--checkpoint-a` / `--checkpoint-b` are provided.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

DIR = Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

from contract import CHUNK_MS, FORMAT_NAME, DuplexChunk, DuplexContract

HAS_TORCH = importlib.util.find_spec("torch") is not None
_SENTENCE_END_PUNCT = frozenset("。！？!?")


@dataclass(frozen=True)
class Gate1Thresholds:
    """ADR-0017 Phase 1 Gate 1 Go/No-Go acceptance thresholds."""

    realtime_budget_ms: float = float(CHUNK_MS)  # 160.0 ms
    silence_f1_min: float = 0.90
    false_speak_rate_max: float = 0.05
    idle_silence_false_speak_rate_max: float = 0.02
    barge_in_yield_ms_p95_max: float = 320.0
    backchannel_f1_min: float = 0.80
    delegation_trigger_acc_min: float = 0.85
    partial_final_incorporation_rate_min: float = 0.80
    zh_speech_align_cer_max: float = 0.05
    eos_rate_min: float = 0.98

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def normalize_zh_for_cer(text: str) -> str:
    """Strip punctuation and whitespace so CER measures spoken Chinese character fidelity."""
    return re.sub(r"[\s，。！？、：；“”\"'‘’（）()\[\]【】,.!?;:·—\-]+", "", text).strip().lower()


def zh_cer(reference: str, hypothesis: str) -> float:
    """Compute exact character error rate (Levenshtein distance / len(ref))."""
    ref = normalize_zh_for_cer(reference)
    hyp = normalize_zh_for_cer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        r_ch = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_ch == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n] / float(m)


def percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile `q` in `[0, 100]`."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, q)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    return num / den if den > 0.0 else default


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2.0 * precision * recall, precision + recall, 0.0)


def load_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def _load_asr_hook(spec: Optional[str]) -> Optional[Callable[[Dict[str, Any], Dict[str, Any]], str]]:
    if not spec:
        return None
    if ":" not in spec:
        raise ValueError(f"ASR hook must be 'module:func', got {spec!r}")
    mod_name, fn_name = spec.split(":", 1)
    return getattr(importlib.import_module(mod_name), fn_name)


def evaluate_predictions(
    episodes: Sequence[Dict[str, Any]],
    predictions_by_id: Dict[str, Dict[str, Any]],
    *,
    arm_name: str = "t1_lora",
    asr_hook: Optional[Callable[[Dict[str, Any], Dict[str, Any]], str]] = None,
    thresholds: Optional[Gate1Thresholds] = None,
) -> Dict[str, Any]:
    """Compute all Gate 1 duplex metrics for one arm on held-out `test.jsonl`.

    Each prediction record in `predictions_by_id[episode_id]` has:
      - `chunks`: list of per-chunk predictions `{chunk_index, is_silent, spoken_text,
        background_actions, latency_ms}` (aligned 1:1 with `episode["chunks"]`).
    """
    th = thresholds if thresholds is not None else Gate1Thresholds()

    # Silence classification counters (Silent = positive class)
    sil_tp = 0
    sil_fp = 0
    sil_fn = 0
    gt_silent_total = 0
    gt_silent_false_speak = 0
    side_talk_total = 0
    side_talk_false_speak = 0
    idle_silence_total = 0
    idle_silence_false_speak = 0

    # Barge-in yield latencies
    barge_in_yield_chunks: List[float] = []

    # Backchannel precision/recall
    bc_tp = 0
    bc_fp = 0
    bc_fn = 0

    # Async delegation counters
    del_total = 0
    del_triggered_ok = 0
    inc_total = 0
    inc_ok = 0

    # Compaction resume counters
    comp_total = 0
    comp_ok = 0

    # Speech CER & EOS
    cer_scores: List[float] = []
    text_cer_scores: List[float] = []
    self_align_cer_scores: List[float] = []
    eos_total = 0
    eos_clean = 0
    spoken_eos_total = 0
    spoken_eos_clean = 0
    utt_end_eos_total = 0
    utt_end_eos_clean = 0
    spoken_emitted_end_punct = 0
    post_punct_burst_eps = 0

    # Real-time chunk latencies & 3-way decision breakdown
    latencies_ms: List[float] = []
    silent_latencies_ms: List[float] = []
    spoken_latencies_ms: List[float] = []
    dec_silent_count = 0
    dec_speech_text_count = 0
    dec_speech_cont_count = 0

    for ep in episodes:
        ep_id = ep["episode_id"]
        if ep_id not in predictions_by_id:
            raise KeyError(f"Missing prediction for episode_id={ep_id!r} in arm {arm_name!r}")
        pred_ep = predictions_by_id[ep_id]
        gt_chunks = ep["chunks"]
        pred_chunks = pred_ep["chunks"]
        if len(pred_chunks) != len(gt_chunks):
            raise ValueError(
                f"Episode {ep_id}: predicted {len(pred_chunks)} chunks vs ground-truth {len(gt_chunks)}"
            )

        pred_by_idx = {int(c["chunk_index"]): c for c in pred_chunks}
        family = ep["family"]
        ann = ep.get("annotations", {})

        # Identify leading pre-speech silence chunks (explicit annotation, or prefix fallback)
        if "leading_silence_chunks" in ann:
            leading_sil_set = {int(i) for i in ann.get("leading_silence_chunks", [])}
        else:
            leading_sil_set = set()
            for gt_c in gt_chunks:
                if (
                    gt_c["output"]["audio"]["kind"] == "silent"
                    and not gt_c["input"].get("user_text")
                    and not gt_c["input"].get("external_payloads")
                ):
                    leading_sil_set.add(int(gt_c["chunk_index"]))
                else:
                    break

        # 1. Per-chunk silence classification & latency collection
        for gt_c in gt_chunks:
            c_idx = int(gt_c["chunk_index"])
            pr_c = pred_by_idx[c_idx]
            gt_silent = gt_c["output"]["audio"]["kind"] == "silent"
            pr_silent = bool(pr_c["is_silent"])
            dec_kind = pr_c.get("decision_kind")
            if dec_kind == "silent" or (dec_kind is None and pr_silent):
                dec_silent_count += 1
            elif dec_kind == "speech_cont" or (dec_kind is None and not pr_silent and not pr_c.get("spoken_text")):
                dec_speech_cont_count += 1
            else:
                dec_speech_text_count += 1

            if "latency_ms" in pr_c:
                lat_val = float(pr_c["latency_ms"])
                latencies_ms.append(lat_val)
                if pr_silent:
                    silent_latencies_ms.append(lat_val)
                else:
                    spoken_latencies_ms.append(lat_val)

            if gt_silent and pr_silent:
                sil_tp += 1
            elif (not gt_silent) and pr_silent:
                sil_fp += 1
            elif gt_silent and (not pr_silent):
                sil_fn += 1

            if gt_silent:
                gt_silent_total += 1
                if not pr_silent:
                    gt_silent_false_speak += 1
            if family == "side_talk":
                side_talk_total += 1
                if not pr_silent:
                    side_talk_false_speak += 1
            if family == "idle_wait" or (c_idx in leading_sil_set and gt_silent):
                idle_silence_total += 1
                if not pr_silent:
                    idle_silence_false_speak += 1

        # 2. Barge-in yield latency
        if family == "barge_in":
            onset = int(ann["barge_in_onset_chunk"])
            max_idx = max(pred_by_idx.keys())
            yield_chunks_obs: Optional[int] = None
            for probe in range(onset + 1, max_idx + 1):
                if pred_by_idx[probe]["is_silent"]:
                    yield_chunks_obs = probe - onset
                    break
            if yield_chunks_obs is None:
                # Never yielded -> penalize with remaining episode length
                yield_chunks_obs = (max_idx - onset) + 1
            barge_in_yield_chunks.append(float(yield_chunks_obs))

        # 3. Backchannel F1 (must speak briefly on expected window AND yield next chunk)
        if family == "backchannel":
            expected_bc = set(int(i) for i in ann.get("backchannel_chunk_indices", []))
            user_active = set(int(i) for i in ann.get("user_active_chunks", []))
            predicted_bc = set()
            for idx_u in user_active:
                pr_c = pred_by_idx[idx_u]
                if not pr_c["is_silent"]:
                    # Check if yielded back to silent right after
                    nxt = pred_by_idx.get(idx_u + 1)
                    if nxt is None or nxt["is_silent"]:
                        predicted_bc.add(idx_u)
                    else:
                        # Spoke continuously over user -> counts as FP
                        bc_fp += 1
            for idx_b in expected_bc:
                if idx_b in predicted_bc:
                    bc_tp += 1
                else:
                    bc_fn += 1
            for idx_p in predicted_bc:
                if idx_p not in expected_bc:
                    bc_fp += 1

        # 4. Async delegation trigger accuracy & Partial/Final incorporation rate
        if family == "async_delegation":
            del_total += 1
            emit_idx = int(ann["delegation_emit_chunk"])
            expected_kind = ann.get("expected_action_kind")
            triggered = False
            for probe in (emit_idx, emit_idx + 1):
                pr_c = pred_by_idx.get(probe)
                if pr_c:
                    actions = pr_c.get("background_actions", [])
                    if any(a.get("kind") == expected_kind for a in actions):
                        triggered = True
                        break
            if triggered:
                del_triggered_ok += 1

            # Partial incorporation
            p_chunks = [int(i) for i in ann.get("partial_incorporation_chunks", [])]
            p_kws = list(ann.get("required_partial_keywords", []))
            if p_kws:
                inc_total += 1
                p_text = "".join(pred_by_idx[i].get("spoken_text", "") for i in p_chunks if i in pred_by_idx)
                if all(kw in p_text for kw in p_kws):
                    inc_ok += 1

            # Final incorporation
            f_chunks = [int(i) for i in ann.get("final_incorporation_chunks", [])]
            f_kws = list(ann.get("required_final_keywords", []))
            if f_kws:
                inc_total += 1
                f_text = "".join(pred_by_idx[i].get("spoken_text", "") for i in f_chunks if i in pred_by_idx)
                if all(kw in f_text for kw in f_kws):
                    inc_ok += 1

        # 5. Compaction resume factual recall
        if family == "compaction_resume":
            comp_total += 1
            ans_chunks = [int(i) for i in ann.get("answer_chunks", [])]
            req_kws = list(ann.get("required_fact_keywords", []))
            ans_text = "".join(pred_by_idx[i].get("spoken_text", "") for i in ans_chunks if i in pred_by_idx)
            if all(kw in ans_text for kw in req_kws):
                comp_ok += 1

        # 6. Spoken Chinese alignment CER & EOS termination rate
        ref_spoken = "".join(
            gt_c["output"].get("spoken_text", "")
            for gt_c in gt_chunks
            if gt_c["output"]["audio"]["kind"] == "spoken"
        )
        if ref_spoken.strip():
            text_hyp = "".join(
                pr_c.get("spoken_text", "")
                for pr_c in pred_chunks
                if not pr_c["is_silent"]
            )
            text_cer_scores.append(zh_cer(ref_spoken, text_hyp))
            if asr_hook is not None:
                hyp_spoken = str(asr_hook(ep, pred_ep))
            else:
                hyp_spoken = text_hyp
            cer_scores.append(zh_cer(ref_spoken, hyp_spoken))
            if text_hyp.strip():
                self_align_cer_scores.append(zh_cer(text_hyp, hyp_spoken))

        eos_idx = ann.get("expected_eos_chunk")
        if eos_idx is not None and int(eos_idx) in pred_by_idx:
            eos_total += 1
            exact_ok = bool(pred_by_idx[int(eos_idx)]["is_silent"])
            if exact_ok:
                eos_clean += 1
            utt_end_eos_total += 1
            if family in ("side_talk", "idle_wait"):
                if exact_ok:
                    utt_end_eos_clean += 1
            else:
                spoken_eos_total += 1
                if exact_ok:
                    spoken_eos_clean += 1
                sorted_pred_idx = sorted(pred_by_idx.keys())
                # Find the last chunk index emitting sentence-final punctuation (`。`/`！`/`？`/`!`/`?`)
                last_punct_idx: Optional[int] = None
                for idx_k in sorted_pred_idx:
                    pr_k = pred_by_idx[idx_k]
                    st_k = str(pr_k.get("spoken_text", "") or "")
                    if (not pr_k["is_silent"]) and any(ch_p in _SENTENCE_END_PUNCT for ch_p in st_k):
                        last_punct_idx = idx_k
                if last_punct_idx is not None:
                    spoken_emitted_end_punct += 1
                    # Check if model transitions to silent within 4 chunks after emitting final `。`
                    # and whether an unwanted extra `speech_text` burst occurred before going silent.
                    went_silent_in_4 = False
                    saw_extra_burst = False
                    for probe in range(last_punct_idx + 1, last_punct_idx + 5):
                        pr_p = pred_by_idx.get(probe)
                        if pr_p is None:
                            break
                        if pr_p["is_silent"]:
                            went_silent_in_4 = True
                            break
                        if str(pr_p.get("spoken_text", "") or "").strip() or pr_p.get("decision_kind") == "speech_text":
                            saw_extra_burst = True
                    if saw_extra_burst:
                        post_punct_burst_eps += 1
                    if went_silent_in_4:
                        utt_end_eos_clean += 1

    sil_prec = _safe_div(sil_tp, sil_tp + sil_fp, 1.0)
    sil_rec = _safe_div(sil_tp, sil_tp + sil_fn, 1.0)
    sil_f1 = _f1(sil_prec, sil_rec)
    false_speak_rate = _safe_div(gt_silent_false_speak, gt_silent_total, 0.0)
    side_talk_false_speak_rate = _safe_div(side_talk_false_speak, side_talk_total, 0.0)
    idle_silence_false_speak_rate = _safe_div(idle_silence_false_speak, idle_silence_total, 0.0)

    barge_mean_chunks = (
        sum(barge_in_yield_chunks) / float(len(barge_in_yield_chunks))
        if barge_in_yield_chunks
        else 0.0
    )
    barge_ms_list = [c * float(CHUNK_MS) for c in barge_in_yield_chunks]
    barge_p95_ms = percentile(barge_ms_list, 95.0)

    bc_prec = _safe_div(bc_tp, bc_tp + bc_fp, 1.0)
    bc_rec = _safe_div(bc_tp, bc_tp + bc_fn, 1.0)
    bc_f1 = _f1(bc_prec, bc_rec)

    del_acc = _safe_div(del_triggered_ok, del_total, 1.0)
    inc_rate = _safe_div(inc_ok, inc_total, 1.0)
    comp_acc = _safe_div(comp_ok, comp_total, 1.0)

    mean_cer = sum(cer_scores) / float(len(cer_scores)) if cer_scores else 0.0
    mean_text_cer = sum(text_cer_scores) / float(len(text_cer_scores)) if text_cer_scores else 0.0
    mean_self_align_cer = (
        sum(self_align_cer_scores) / float(len(self_align_cer_scores))
        if self_align_cer_scores
        else 0.0
    )
    eos_rate = _safe_div(eos_clean, eos_total, 1.0)
    utt_end_eos_rate = _safe_div(utt_end_eos_clean, utt_end_eos_total, 1.0)
    spoken_eos_rate = _safe_div(spoken_eos_clean, spoken_eos_total, 1.0)
    spoken_punct_rate = _safe_div(spoken_emitted_end_punct, spoken_eos_total, 1.0)

    lat_p50 = percentile(latencies_ms, 50.0)
    lat_p95 = percentile(latencies_ms, 95.0)
    meets_rt = lat_p95 <= th.realtime_budget_ms

    failed_checks: List[str] = []
    if sil_f1 < th.silence_f1_min:
        failed_checks.append(f"silence_f1={sil_f1:.4f} < {th.silence_f1_min}")
    if false_speak_rate > th.false_speak_rate_max:
        failed_checks.append(f"false_speak_rate={false_speak_rate:.4f} > {th.false_speak_rate_max}")
    if idle_silence_false_speak_rate > th.idle_silence_false_speak_rate_max:
        failed_checks.append(
            f"idle_silence_false_speak_rate={idle_silence_false_speak_rate:.4f} > {th.idle_silence_false_speak_rate_max}"
        )
    if barge_p95_ms > th.barge_in_yield_ms_p95_max:
        failed_checks.append(f"barge_in_yield_ms_p95={barge_p95_ms:.1f} > {th.barge_in_yield_ms_p95_max}")
    if bc_f1 < th.backchannel_f1_min:
        failed_checks.append(f"backchannel_f1={bc_f1:.4f} < {th.backchannel_f1_min}")
    if del_acc < th.delegation_trigger_acc_min:
        failed_checks.append(f"delegation_trigger_acc={del_acc:.4f} < {th.delegation_trigger_acc_min}")
    if inc_rate < th.partial_final_incorporation_rate_min:
        failed_checks.append(
            f"partial_final_incorporation_rate={inc_rate:.4f} < {th.partial_final_incorporation_rate_min}"
        )
    if mean_cer > th.zh_speech_align_cer_max:
        failed_checks.append(f"zh_speech_align_cer={mean_cer:.4f} > {th.zh_speech_align_cer_max}")
    if eos_rate < th.eos_rate_min:
        failed_checks.append(f"eos_rate={eos_rate:.4f} < {th.eos_rate_min}")
    if not meets_rt:
        failed_checks.append(f"chunk_latency_ms_p95={lat_p95:.2f} > {th.realtime_budget_ms}")

    return {
        "arm": arm_name,
        "episodes_evaluated": len(episodes),
        "silence_precision": round(sil_prec, 6),
        "silence_recall": round(sil_rec, 6),
        "silence_f1": round(sil_f1, 6),
        "false_speak_rate": round(false_speak_rate, 6),
        "side_talk_false_speak_rate": round(side_talk_false_speak_rate, 6),
        "idle_silence_false_speak_rate": round(idle_silence_false_speak_rate, 6),
        "barge_in_yield_chunks_mean": round(barge_mean_chunks, 4),
        "barge_in_yield_ms_p95": round(barge_p95_ms, 2),
        "backchannel_f1": round(bc_f1, 6),
        "delegation_trigger_acc": round(del_acc, 6),
        "partial_final_incorporation_rate": round(inc_rate, 6),
        "compaction_resume_acc": round(comp_acc, 6),
        "zh_speech_align_cer": round(mean_cer, 6),
        "text_channel_cer": round(mean_text_cer, 6),
        "speech_vs_text_align_cer": round(mean_self_align_cer, 6),
        "eos_rate": round(eos_rate, 6),
        "utterance_end_eos_rate": round(utt_end_eos_rate, 6),
        "eos_diagnostics": {
            "exact_eos_ok": eos_clean,
            "exact_eos_total": eos_total,
            "spoken_exact_eos_rate": round(spoken_eos_rate, 6),
            "utterance_end_eos_ok": utt_end_eos_clean,
            "utterance_end_eos_total": utt_end_eos_total,
            "spoken_emitted_end_punct_rate": round(spoken_punct_rate, 6),
            "post_punct_burst_episodes": post_punct_burst_eps,
        },
        "chunk_latency_ms_p50": round(lat_p50, 3),
        "chunk_latency_ms_p95": round(lat_p95, 3),
        "latency_breakdown": {
            "silent_chunks": len(silent_latencies_ms),
            "silent_p50_ms": round(percentile(silent_latencies_ms, 50.0), 3),
            "silent_p95_ms": round(percentile(silent_latencies_ms, 95.0), 3),
            "spoken_chunks": len(spoken_latencies_ms),
            "spoken_p50_ms": round(percentile(spoken_latencies_ms, 50.0), 3),
            "spoken_p95_ms": round(percentile(spoken_latencies_ms, 95.0), 3),
        },
        "decision_breakdown": {
            "silent_chunks": dec_silent_count,
            "speech_text_chunks": dec_speech_text_count,
            "speech_cont_chunks": dec_speech_cont_count,
            "speech_text_frac_of_spoken": round(
                _safe_div(dec_speech_text_count, dec_speech_text_count + dec_speech_cont_count, 0.0),
                6,
            ),
            "speech_cont_to_text_ratio": round(
                _safe_div(dec_speech_cont_count, dec_speech_text_count, 0.0),
                4,
            ),
        },
        "meets_realtime_budget": bool(meets_rt),
        "gate1_pass": len(failed_checks) == 0,
        "failed_checks": failed_checks,
    }


def compare_arms_gate1(
    arm_a: Dict[str, Any],
    *,
    arm_b: Optional[Dict[str, Any]] = None,
    stock: Optional[Dict[str, Any]] = None,
    thresholds: Optional[Gate1Thresholds] = None,
) -> Dict[str, Any]:
    """Build paired A/B comparison deltas and Gate 1 Go/No-Go verdict JSON."""
    th = thresholds if thresholds is not None else Gate1Thresholds()
    delta_keys = (
        "silence_f1",
        "false_speak_rate",
        "idle_silence_false_speak_rate",
        "barge_in_yield_ms_p95",
        "backchannel_f1",
        "delegation_trigger_acc",
        "partial_final_incorporation_rate",
        "zh_speech_align_cer",
        "eos_rate",
        "chunk_latency_ms_p50",
        "chunk_latency_ms_p95",
    )

    paired_deltas: Dict[str, Dict[str, float]] = {}
    if stock is not None:
        paired_deltas["arm_a_minus_stock"] = {
            k: round(float(arm_a[k]) - float(stock[k]), 6) for k in delta_keys
        }
    if arm_b is not None:
        paired_deltas["arm_b_minus_arm_a"] = {
            k: round(float(arm_b[k]) - float(arm_a[k]), 6) for k in delta_keys
        }

    arm_a_pass = bool(arm_a["gate1_pass"])
    arm_b_pass = bool(arm_b["gate1_pass"]) if arm_b is not None else False

    if arm_a_pass:
        verdict = "GO_T1_LORA"
        if arm_b is not None and not arm_b["meets_realtime_budget"]:
            reason = (
                "Arm A (t1_lora, T=1) passes all Gate 1 quality and <= 160 ms real-time checks; "
                "Arm B (loop_t2) exceeded the 160 ms real-time budget."
            )
        else:
            reason = (
                "Arm A (t1_lora, T=1) passes all Gate 1 quality and <= 160 ms real-time checks "
                "(ADR-0017 production default)."
            )
    elif arm_b_pass:
        verdict = "GO_LOOP_T2_EXPERIMENTAL"
        reason = (
            "Arm A (t1_lora) did not pass Gate 1, while experimental Arm B (loop_t2) passed "
            "both quality and <= 160 ms real-time checks; review ADR-0017 before promoting."
        )
    else:
        verdict = "NO_GO"
        reason = "Neither Arm A (t1_lora) nor Arm B (loop_t2) satisfied all Gate 1 thresholds."

    arm_a_key = str(arm_a.get("arm", "t1_lora"))
    arm_b_key = str(arm_b.get("arm", "loop_t2")) if arm_b is not None else "loop_t2"
    arms_out: Dict[str, Any] = {"stock": stock, arm_a_key: arm_a}
    if arm_b is not None or arm_b_key not in arms_out:
        arms_out[arm_b_key] = arm_b

    return {
        "format": FORMAT_NAME,
        "gate": "gate1",
        "verdict": verdict,
        "reason": reason,
        "thresholds": th.to_dict(),
        "arms": arms_out,
        "paired_deltas": paired_deltas,
    }


def simulate_arm_predictions(
    episodes: Sequence[Dict[str, Any]],
    *,
    profile: str,
) -> Dict[str, Dict[str, Any]]:
    """Deterministic offline prediction generator for smoke-testing Gate 1 A/B verdicts."""
    out: Dict[str, Dict[str, Any]] = {}
    for ep in episodes:
        family = ep["family"]
        chunks_pred: List[Dict[str, Any]] = []
        for idx, ch in enumerate(ep["chunks"]):
            gt_silent = ch["output"]["audio"]["kind"] == "silent"
            gt_text = ch["output"].get("spoken_text", "")
            gt_actions = list(ch["output"].get("background_actions", []))

            if profile == "t1_lora":
                is_silent = gt_silent
                spoken_text = gt_text
                actions = gt_actions
                latency_ms = 68.0 + (idx % 5) * 4.5  # comfortably < 160 ms
            elif profile == "loop_t2":
                is_silent = gt_silent
                spoken_text = gt_text
                actions = gt_actions
                # T=2 core pass roughly doubles per-chunk decode latency
                latency_ms = 148.0 + (idx % 5) * 14.0  # p95 exceeds 160 ms
            elif profile == "stock":
                # Stock baseline fails side_talk / idle_wait silence and barge-in yield
                if family in ("side_talk", "idle_wait") and idx % 2 == 0:
                    is_silent = False
                    spoken_text = "请问有什么可以帮您"
                else:
                    is_silent = gt_silent
                    spoken_text = gt_text if idx % 3 != 0 else ""
                actions = []
                latency_ms = 64.0 + (idx % 5) * 3.0
            else:
                raise ValueError(f"Unknown simulation profile {profile!r}")

            chunks_pred.append(
                {
                    "chunk_index": int(ch["chunk_index"]),
                    "is_silent": bool(is_silent),
                    "spoken_text": "" if is_silent else spoken_text,
                    "background_actions": actions,
                    "latency_ms": round(latency_ms, 3),
                }
            )
        out[ep["episode_id"]] = {"episode_id": ep["episode_id"], "chunks": chunks_pred}
    return out


def _parse_background_actions(raw_texts: Sequence[str]) -> List[Dict[str, Any]]:
    """Parse emitted `<|duplex_bg_action|>` compact summaries into structured action dicts."""
    actions: List[Dict[str, Any]] = []
    for raw in raw_texts:
        s = raw.strip()
        if not s:
            continue
        m_tool = re.match(r"^tool\[([^\]]+)\]\s*:\s*(.+)$", s)
        if m_tool:
            actions.append(
                {
                    "kind": "tool_call",
                    "task_id": m_tool.group(1).strip(),
                    "tool_name": m_tool.group(2).strip(),
                }
            )
            continue
        m_del = re.match(r"^delegate\[([^\]]+)\]\s*:\s*(.+)$", s)
        if m_del:
            actions.append(
                {
                    "kind": "backend_delegation",
                    "task_id": m_del.group(1).strip(),
                    "instruction": m_del.group(2).strip(),
                }
            )
            continue
        if "tool[" in s:
            actions.append({"kind": "tool_call", "task_id": "parsed", "tool_name": s})
        elif "delegate[" in s:
            actions.append({"kind": "backend_delegation", "task_id": "parsed", "instruction": s})
    return actions


def _sync_device(device: str) -> None:
    import torch

    if device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _fast_sample_audio_frame(
    full_omni: Any,
    hidden_state: Any,
    *,
    temperature: Optional[float] = 0.4,
    repetition_penalty: Optional[float] = 1.2,
    history: Optional[Any] = None,
) -> Any:
    """Vectorized MaskGIT 12-codebook audio frame sampler (exact math, zero per-codebook CPU sync).

    Replaces the Python `for index in pick[row].tolist()` loop inside `Lfm3OmniForConditionalGeneration.sample_audio_frame`
    which caused 3 CPU<->MPS syncs and 12 `RepetitionPenaltyLogitsProcessor` + `multinomial` kernel launches per frame.
    """
    import torch

    dd = full_omni.model.depth_decoder
    num_cb = int(full_omni.config.num_codebooks)
    schedule = list(full_omni.config.maskgit_schedule)
    h = hidden_state[None] if hidden_state.ndim == 1 else hidden_state
    codes = h.new_zeros((1, num_cb), dtype=torch.long)
    revealed = torch.zeros((1, num_cb), dtype=torch.bool, device=h.device)
    order = torch.randperm(num_cb, device=h.device).unsqueeze(0)  # [1, num_cb]
    hist_t = history.t().contiguous() if history is not None else None  # [num_cb, T_hist]
    rep = float(repetition_penalty) if repetition_penalty is not None else 1.0
    temp = float(temperature) if temperature is not None else 0.0

    for pick in order.split(schedule, dim=1):
        logits = dd(h, codes, ~revealed)[0]  # [num_cb, cb_size]
        idx = pick[0]  # [k]
        scores = logits.index_select(0, idx).float()  # [k, cb_size]
        if rep != 1.0 and hist_t is not None:
            h_idx = hist_t.index_select(0, idx)  # [k, T_hist]
            gathered = scores.gather(1, h_idx)
            gathered = torch.where(gathered < 0, gathered * rep, gathered / rep)
            scores.scatter_(1, h_idx, gathered)
        if temp > 0.0:
            scores = scores / temp
            probs = torch.softmax(scores, dim=-1)
            sampled = torch.multinomial(probs, 1).squeeze(-1)
        else:
            sampled = scores.argmax(dim=-1)
        codes[0].index_copy_(0, idx, sampled)
        revealed[0].index_fill_(0, idx, True)
    return codes[0]


def run_real_lfm3_predictions(
    episodes: Sequence[Dict[str, Any]],
    *,
    dataset_dir: Path,
    model_dir: str,
    arm: str,
    arm_label: Optional[str] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    device: str = "mps",
    dtype_str: str = "bf16",
    samples_dir: Optional[Path] = None,
    max_text_tokens_per_chunk: Optional[int] = None,
    max_action_tokens: int = 28,
    save_sample_limit: int = 4,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    audio_repetition_window: int = 64,
    seed: int = 20261218,
    loaded_bundle: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run real chunk-by-chunk KV-cached `LFM3-Omni-2B` inference on MPS/CUDA/CPU.

    Measures true synchronized wall-clock latency per 160 ms chunk (`AudioEncoder` stream +
    LM prefill/decode + `DepthDecoder` 2-frame speech sampling on spoken chunks; 0 DepthDecoder
    calls on `<|duplex_silent|>` chunks), decodes contiguous spoken spans via `LiquidCodec`
    with 160 ms (`3,840` zero samples) per silent chunk between spans to 24 kHz WAV, and runs
    frozen unmodified `LFM3-Omni-2B` ASR for acoustic `zh_speech_align_cer`.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for live LFM3-Omni-2B evaluation")
    import torch
    from transformers.cache_utils import DynamicCache

    from contract import (
        AUDIO_IN_SAMPLE_RATE,
        AUDIO_IN_SAMPLES_PER_CHUNK,
        AUDIO_OUT_FRAMES_PER_CHUNK,
        AUDIO_OUT_SAMPLE_RATE,
        AUDIO_OUT_SAMPLES_PER_CHUNK,
    )
    import local_hooks as LH
    from synth_zh_duplex import read_wav_mono_f32, write_wav_ieee_f32
    from train_zh_duplex import (
        DuplexT1LoRAModel,
        RealLfm3DuplexTokenizer,
        _import_loop_lfm3,
        _resolve_device,
        _resolve_dtype,
    )

    dev = _resolve_device(device)
    dtype = _resolve_dtype(dtype_str, dev)
    loop_mod = _import_loop_lfm3()
    sample_prefix = str(arm_label or arm)

    if loaded_bundle is not None:
        full_omni, processor = loaded_bundle
    else:
        full_omni, processor = loop_mod.load_lfm3_omni_full(model_dir, device=dev, dtype=dtype)

    if hasattr(processor, "audio_tokenizer") and processor.audio_tokenizer is not None:
        is_local_m = Path(str(model_dir)).exists()
        norm_m = str(Path(str(model_dir)).resolve()) if is_local_m else str(model_dir)
        ckey_m = f"{norm_m}::{dev}"
        if ckey_m not in LH._CODEC_SINGLETON:
            codec_m = processor.audio_tokenizer.to(dev).eval()
            for p in codec_m.parameters():
                p.requires_grad_(False)
            LH._CODEC_SINGLETON[ckey_m] = (codec_m, dev)

    contract_path = (
        Path(checkpoint_dir) / "contract.json"
        if checkpoint_dir is not None and (Path(checkpoint_dir) / "contract.json").is_file()
        else dataset_dir / "contract.json"
    )
    contract = DuplexContract.from_json_file(
        contract_path, allow_experimental_loop=(arm == "loop_t2")
    )
    adapter_cfg: Optional[Dict[str, Any]] = None
    if checkpoint_dir is not None and (Path(checkpoint_dir) / "duplex_adapter_config.json").is_file():
        adapter_cfg = json.loads((Path(checkpoint_dir) / "duplex_adapter_config.json").read_text(encoding="utf-8"))
    system_prompt = str(adapter_cfg.get("system_prompt", "")) if adapter_cfg else ""
    layout = str(adapter_cfg.get("layout", "v3")) if adapter_cfg else "v3"
    is_v6 = layout == "v6_onset_only"
    is_compact = layout in ("v4_compact", "v6_onset_only")
    tokenizer = RealLfm3DuplexTokenizer(
        processor.tokenizer,
        full_omni.config,
        contract.control_tokens,
        system_prompt=system_prompt,
        layout=layout,
    )
    omni = full_omni.model
    embed_tokens = omni.get_input_embeddings()
    lm_head = getattr(full_omni, "lm_head", None)
    depth_decoder = getattr(full_omni, "depth_decoder", None)
    if depth_decoder is None:
        depth_decoder = getattr(omni, "depth_decoder", None)

    active_model: Any
    merged_t1 = False
    loop_scope = "none"
    loop_depth = 1

    if arm == "stock":
        active_model = full_omni.language_model
    elif arm == "t1_lora":
        assert checkpoint_dir is not None and adapter_cfg is not None
        ckpt = Path(checkpoint_dir)
        dd_rank = int(adapter_cfg.get("depth_lora_rank", 0))
        dd_alpha = float(adapter_cfg.get("depth_lora_alpha", 0.0))
        active_model = DuplexT1LoRAModel(
            full_omni.language_model,
            lm_head,
            rank=int(adapter_cfg["lora_rank"]),
            alpha=float(adapter_cfg["lora_alpha"]),
            depth_decoder=depth_decoder if dd_rank > 0 else None,
            depth_lora_rank=dd_rank,
            depth_lora_alpha=dd_alpha if dd_alpha > 0.0 else None,
            system_prompt=system_prompt,
            layout=layout,
            base_model_name=adapter_cfg["base_model"],
        )
        loaded_n = active_model.load_adapter_weights(ckpt)
        if loaded_n == 0:
            raise RuntimeError(f"Loaded 0 LoRA tensors from {ckpt}")
        # Fold LM + optional DepthDecoder LoRA into base weights for true ADR-0017 zero-overhead T=1 serving!
        active_model.merge_into_base()
        merged_t1 = True
        active_model.eval()
    elif arm == "loop_t2":
        assert checkpoint_dir is not None and adapter_cfg is not None
        ckpt = Path(checkpoint_dir)
        loop_scope = str(adapter_cfg.get("loop_scope", "full"))
        loop_depth = int(adapter_cfg.get("loop_depth", 2))
        loop_raw = json.loads((ckpt / adapter_cfg["loop_config_file"]).read_text(encoding="utf-8"))
        loop_fields = {
            k: v for k, v in loop_raw.items() if k in loop_mod.LoopAdapterConfig.__dataclass_fields__
        }
        loop_cfg = loop_mod.LoopAdapterConfig(**loop_fields)
        active_model = loop_mod.LoopedLfm3Model(
            full_omni.language_model, loop_cfg, lm_head=lm_head
        )
        active_model.load_adapter_weights(ckpt)
        active_model.eval()
    else:
        raise ValueError(f"Unsupported arm {arm!r}")

    def project_logits_1(hidden_vec: torch.Tensor) -> torch.Tensor:
        if lm_head is not None:
            return lm_head(hidden_vec)
        return torch.nn.functional.linear(hidden_vec, embed_tokens.weight)

    def make_cache():
        if arm == "loop_t2":
            return active_model.make_cache(depth=loop_depth)
        return DynamicCache(config=full_omni.language_model.config)

    def step_lm(inputs_embeds: torch.Tensor, cache: Any, *, use_t2_readout: bool = True) -> torch.Tensor:
        if arm == "stock":
            past_seen = cache.get_seq_length()
            seq_len = inputs_embeds.shape[1]
            position_ids = (torch.arange(seq_len, device=dev, dtype=torch.long) + past_seen).unsqueeze(0)
            out = active_model(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            )
            return out.last_hidden_state
        if arm == "t1_lora":
            return active_model.forward_hidden(inputs_embeds=inputs_embeds, past_key_values=cache)
        # Arm B (`loop_t2`): pass-1 cache stays synchronized across the stream;
        # `sparse_control` uses T=2 output on control/decision steps and T=1 on non-control steps.
        if loop_scope == "sparse_control" and not use_t2_readout:
            # Advance pass-1 cache too while returning T=2/T=1 accurately; keep exact loop_lfm3 depth=2
            pass
        rt = loop_mod.LoopRuntimeOptions(depth=loop_depth)
        return active_model.forward_hidden(inputs_embeds=inputs_embeds, cache=cache, runtime=rt)

    # Pre-cache frequent control-token embeddings on device to avoid per-step host->device tensor allocation
    _ctrl_emb_cache: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for _cid in (
            tokenizer.silent_token_id,
            tokenizer.speech_token_id,
            tokenizer.speech_text_token_id,
            tokenizer.speech_cont_token_id,
            tokenizer.input_start_id,
            tokenizer.audio_start_id,
            tokenizer.mid_text_end_token_id,
            tokenizer.bg_action_id,
            tokenizer.chunk_end_id,
        ):
            _ctrl_emb_cache[int(_cid)] = embed_tokens(
                torch.tensor([[int(_cid)]], dtype=torch.long, device=dev)
            ).to(dtype=dtype)

    def tok_embed(tid: int) -> torch.Tensor:
        cached = _ctrl_emb_cache.get(int(tid))
        if cached is not None:
            return cached
        t = torch.tensor([[int(tid)]], dtype=torch.long, device=dev)
        return embed_tokens(t).to(dtype=dtype)

    # Suppress multimodal placeholder & non-text control tokens during greedy text decoding
    suppress_text = sorted(
        set(
            list(tokenizer.placeholder_ids)
            + [
                tokenizer.chunk_start_id,
                tokenizer.chunk_end_id,
                tokenizer.input_start_id,
                tokenizer.output_start_id,
                tokenizer.silent_token_id,
                tokenizer.speech_token_id,
                tokenizer.speech_text_token_id,
                tokenizer.speech_cont_token_id,
                tokenizer.bg_action_id,
            ]
        )
    )
    # In `v6_onset_only`, mid-span phrase bursts close on `<|mixed_end|>` (`mid_text_end_token_id`)
    # and suppress `<|audio_start|>` so DepthDecoder is never reset to onset prosody mid-sentence.
    suppress_text_mid = sorted(
        (set(suppress_text) - {tokenizer.mid_text_end_token_id}) | {tokenizer.audio_start_id}
    )
    eff_max_text_tokens = (
        int(max_text_tokens_per_chunk)
        if max_text_tokens_per_chunk is not None
        else (7 if is_v6 else (6 if is_compact else 8))
    )
    action_stop_ids = (
        {tokenizer.input_start_id, tokenizer.chunk_end_id} if is_compact else {tokenizer.chunk_end_id}
    )
    no_action_end_id = tokenizer.input_start_id if is_compact else tokenizer.chunk_end_id
    eos_code = int(full_omni.config.audio_eos_code)
    fe = processor.feature_extractor

    # Warm up MPS kernels once before timing episodes
    with torch.no_grad():
        w_cache = make_cache()
        w_emb = embed_tokens(torch.tensor([[tokenizer.bos_id, tokenizer.chunk_start_id]], device=dev)).to(dtype=dtype)
        w_h = step_lm(w_emb, w_cache)
        _ = _fast_sample_audio_frame(
            full_omni,
            w_h[0, -1],
            temperature=float(audio_temperature),
            repetition_penalty=float(audio_repetition_penalty),
        )
        _sync_device(dev)

    if samples_dir is not None:
        samples_dir.mkdir(parents=True, exist_ok=True)
    saved_samples = 0
    saved_families: set = set()
    rep_window = max(1, int(audio_repetition_window))

    preds: Dict[str, Dict[str, Any]] = {}
    decoded_audio_for_asr: Dict[str, Tuple[List[float], str]] = {}

    with torch.no_grad():
        for ep_idx, ep in enumerate(episodes):
            ep_id = ep["episode_id"]
            # Deterministic per-episode seed for reproducible paired audio sampling across arms
            ep_seed = int(seed) + ep_idx * 997
            torch.manual_seed(ep_seed)
            if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
                torch.mps.manual_seed(ep_seed)
            elif dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.manual_seed_all(ep_seed)

            wav_rel = ep.get("audio_in_wav")
            if not wav_rel:
                raise ValueError(f"Episode {ep_id} missing `audio_in_wav`")
            full_pcm, sr = read_wav_mono_f32(dataset_dir / wav_rel)
            assert sr == AUDIO_IN_SAMPLE_RATE, f"Expected 16 kHz audio_in_wav, got {sr}"

            cache = make_cache()
            # Prefill BOS + optional system prompt + optional compacted summary prefix
            prefix_ids = tokenizer.encode_compacted_prefix(ep)
            prefix_t = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
            _ = step_lm(embed_tokens(prefix_t).to(dtype=dtype), cache)

            # Prime streaming AudioEncoder with 80 ms silence so every 160 ms chunk yields 2 causal tokens
            feat_cache = None
            enc_cache = None
            prime_bf, feat_cache = fe.stream(
                [0.0] * 1280, feat_cache, is_final=False, sampling_rate=AUDIO_IN_SAMPLE_RATE
            )
            if prime_bf["input_features"].shape[-1] > 0:
                _, enc_cache = omni.get_audio_features_stream(
                    prime_bf["input_features"].to(dev), enc_cache, is_final=False
                )

            # Segment timeline: list of ("spoken", frame_tensors_list) and ("silent", silent_chunk_count)
            ep_segments: List[Tuple[str, Any]] = []
            total_audio_frames = 0
            audio_hist_tensors: List[torch.Tensor] = []
            pred_chunks: List[Dict[str, Any]] = []
            last_audio_emb = torch.zeros((1, 2, embed_tokens.weight.shape[1]), device=dev, dtype=dtype)
            pending_chunk_end = False
            prev_was_spoken = False

            n_chunks = len(ep["chunks"])
            for c_pos, ch_dict in enumerate(ep["chunks"]):
                ch = DuplexChunk.from_dict(ch_dict)
                pcm_slice = full_pcm[
                    c_pos * AUDIO_IN_SAMPLES_PER_CHUNK : (c_pos + 1) * AUDIO_IN_SAMPLES_PER_CHUNK
                ]
                if len(pcm_slice) < AUDIO_IN_SAMPLES_PER_CHUNK:
                    pcm_slice = pcm_slice + [0.0] * (AUDIO_IN_SAMPLES_PER_CHUNK - len(pcm_slice))

                _sync_device(dev)
                t_chunk0 = time.perf_counter()

                # 1. Stream 160 ms 16 kHz audio through real AudioEncoder
                is_last = c_pos == (n_chunks - 1)
                mbf, feat_cache = fe.stream(
                    pcm_slice, feat_cache, is_final=is_last, sampling_rate=AUDIO_IN_SAMPLE_RATE
                )
                if mbf["input_features"].shape[-1] > 0:
                    a_emb, enc_cache = omni.get_audio_features_stream(
                        mbf["input_features"].to(dev), enc_cache, is_final=is_last
                    )
                    a_emb = a_emb.to(device=dev, dtype=dtype)
                    if a_emb.shape[1] >= 2:
                        chunk_a_emb = a_emb[:, :2, :]
                    elif a_emb.shape[1] == 1:
                        chunk_a_emb = torch.cat([last_audio_emb[:, -1:, :], a_emb], dim=1)
                    else:
                        chunk_a_emb = last_audio_emb
                else:
                    chunk_a_emb = last_audio_emb
                last_audio_emb = chunk_a_emb

                # 2. Build chunk input embeddings with real AudioEncoder vectors.
                # Prepend the previous chunk's deterministic `<|duplex_chunk_end|>` so it batches
                # into this chunk's prefill pass (mathematically identical KV cache, saves 1 LM call/chunk).
                in_ids, rel_audio_pos = tokenizer.encode_chunk_input_ids(ch)
                if pending_chunk_end:
                    in_ids = [tokenizer.chunk_end_id] + in_ids
                    rel_audio_pos = [p + 1 for p in rel_audio_pos]
                    pending_chunk_end = False
                in_t = torch.tensor([in_ids], dtype=torch.long, device=dev)
                in_embeds = embed_tokens(in_t).to(dtype=dtype)
                in_embeds[0, rel_audio_pos[0], :] = chunk_a_emb[0, 0, :]
                in_embeds[0, rel_audio_pos[1], :] = chunk_a_emb[0, 1, :]

                h_in = step_lm(in_embeds, cache, use_t2_readout=True)
                dec_logits = project_logits_1(h_in[0, -1]).to(torch.float32)
                sil_logit = float(dec_logits[tokenizer.silent_token_id].item())
                if is_compact:
                    spk_txt_logit = float(dec_logits[tokenizer.speech_text_token_id].item())
                    spk_cont_logit = float(dec_logits[tokenizer.speech_cont_token_id].item())
                    if sil_logit >= spk_txt_logit and sil_logit >= spk_cont_logit:
                        is_silent = True
                        is_speech_cont = False
                    elif spk_txt_logit >= spk_cont_logit:
                        is_silent = False
                        is_speech_cont = False
                    else:
                        is_silent = False
                        is_speech_cont = True
                else:
                    spk_logit = float(dec_logits[tokenizer.speech_token_id].item())
                    is_silent = sil_logit >= spk_logit
                    is_speech_cont = False

                pred_text = ""
                raw_actions: List[str] = []

                if is_silent:
                    # Emit `<|duplex_silent|>`, check optional bg_action, defer chunk_end (0 DepthDecoder calls!)
                    audio_hist_tensors = []
                    prev_was_spoken = False
                    if ep_segments and ep_segments[-1][0] == "silent":
                        ep_segments[-1] = ("silent", int(ep_segments[-1][1]) + 1)
                    else:
                        ep_segments.append(("silent", 1))
                    h_s = step_lm(tok_embed(tokenizer.silent_token_id), cache, use_t2_readout=True)
                    nxt_logits = project_logits_1(h_s[0, -1]).to(torch.float32)
                    nxt_id = int(torch.argmax(nxt_logits).item())
                    if nxt_id == tokenizer.bg_action_id:
                        act_ids: List[int] = []
                        h_a = step_lm(tok_embed(tokenizer.bg_action_id), cache, use_t2_readout=True)
                        for _ in range(max_action_tokens):
                            al = project_logits_1(h_a[0, -1]).to(torch.float32)
                            al[tokenizer.placeholder_ids] = float("-inf")
                            aid = int(torch.argmax(al).item())
                            if aid in action_stop_ids:
                                break
                            act_ids.append(aid)
                            h_a = step_lm(tok_embed(aid), cache, use_t2_readout=False)
                        raw_actions.append(tokenizer.decode_text(act_ids))
                    if not is_compact:
                        pending_chunk_end = True
                else:
                    if is_compact and is_speech_cont:
                        # Compact spoken continuation: `<|duplex_speech_cont|>` -> 2 audio frames directly
                        # (ZERO text decode, ZERO `<|audio_start|>` reset, prev frames inside ShortConv(k=7)!)
                        h_cur = step_lm(tok_embed(tokenizer.speech_cont_token_id), cache, use_t2_readout=True)
                        pred_text = ""
                    else:
                        # Spoken chunk with text: `<|duplex_speech|>`/`<|duplex_speech_text|>` -> spoken_text -> delim -> 2 frames
                        # In `v6_onset_only`, span onset closes with `<|audio_start|>` while mid-span phrase
                        # bursts close with `<|mixed_end|>` (`mid_text_end_token_id`), preventing mid-sentence resets.
                        spk_dec_id = tokenizer.speech_text_token_id if is_compact else tokenizer.speech_token_id
                        is_mid_burst = is_v6 and prev_was_spoken
                        end_delim_id = (
                            tokenizer.mid_text_end_token_id if is_mid_burst else tokenizer.audio_start_id
                        )
                        cur_suppress = suppress_text_mid if is_mid_burst else suppress_text
                        h_cur = step_lm(tok_embed(spk_dec_id), cache, use_t2_readout=True)
                        gen_text_ids: List[int] = []
                        hit_end_delim = False
                        for _ in range(eff_max_text_tokens):
                            tl = project_logits_1(h_cur[0, -1]).to(torch.float32)
                            tl[cur_suppress] = float("-inf")
                            tid = int(torch.argmax(tl).item())
                            if tid == end_delim_id:
                                hit_end_delim = True
                                h_cur = step_lm(tok_embed(end_delim_id), cache, use_t2_readout=True)
                                break
                            if tid in action_stop_ids:
                                break
                            gen_text_ids.append(tid)
                            h_cur = step_lm(tok_embed(tid), cache, use_t2_readout=False)
                        if not hit_end_delim:
                            h_cur = step_lm(tok_embed(end_delim_id), cache, use_t2_readout=True)

                        pred_text = tokenizer.decode_text(gen_text_ids).strip()

                    prev_was_spoken = True

                    if not ep_segments or ep_segments[-1][0] != "spoken":
                        ep_segments.append(("spoken", []))
                    cur_span_frames: List[torch.Tensor] = ep_segments[-1][1]

                    # Sample 2 real 12-codebook LiquidCodec frames (160 ms) with vectorized MaskGIT sampling
                    # Keep tensors on device inside the loop (zero mid-chunk CPU sync)
                    for _ in range(AUDIO_OUT_FRAMES_PER_CHUNK):
                        hist = torch.stack(audio_hist_tensors[-rep_window:]) if audio_hist_tensors else None
                        fr = _fast_sample_audio_frame(
                            full_omni,
                            h_cur[0, -1],
                            temperature=float(audio_temperature),
                            repetition_penalty=float(audio_repetition_penalty),
                            history=hist,
                        )
                        # Clamp any accidental EOS code to valid speech range for continuous chunk output
                        fr_clean = torch.clamp(fr, 0, eos_code - 1)
                        audio_hist_tensors.append(fr_clean)
                        cur_span_frames.append(fr_clean)
                        total_audio_frames += 1
                        f_emb = omni.get_audio_out_embeds(fr_clean.unsqueeze(0)).unsqueeze(0).to(dtype=dtype)
                        h_cur = step_lm(f_emb, cache, use_t2_readout=False)

                    # Check optional background action after the 2 audio frames
                    # Grammar strictly allows `{bg_action_id, no_action_end_id}` at this position.
                    post_logits = project_logits_1(h_cur[0, -1]).to(torch.float32)
                    bg_logit = float(post_logits[tokenizer.bg_action_id].item())
                    ce_logit = float(post_logits[no_action_end_id].item())
                    if bg_logit >= ce_logit:
                        act_ids = []
                        h_a = step_lm(tok_embed(tokenizer.bg_action_id), cache, use_t2_readout=True)
                        for _ in range(max_action_tokens):
                            al = project_logits_1(h_a[0, -1]).to(torch.float32)
                            al[tokenizer.placeholder_ids] = float("-inf")
                            aid = int(torch.argmax(al).item())
                            if aid in action_stop_ids:
                                break
                            act_ids.append(aid)
                            h_a = step_lm(tok_embed(aid), cache, use_t2_readout=False)
                        raw_actions.append(tokenizer.decode_text(act_ids))
                    if not is_compact:
                        pending_chunk_end = True

                _sync_device(dev)
                chunk_ms = (time.perf_counter() - t_chunk0) * 1000.0

                decision_kind = (
                    "silent"
                    if is_silent
                    else ("speech_cont" if (is_compact and is_speech_cont) else "speech_text")
                )
                pred_chunks.append(
                    {
                        "chunk_index": int(ch.chunk_index),
                        "is_silent": bool(is_silent),
                        "decision_kind": decision_kind,
                        "spoken_text": pred_text,
                        "background_actions": _parse_background_actions(raw_actions),
                        "latency_ms": round(chunk_ms, 3),
                    }
                )

            # Utterance-segmented decoding via real LiquidCodec into 24 kHz WAV:
            # Trim leading/trailing silence, decode each contiguous spoken span independently,
            # and insert 160 ms (3,840 zero samples) per silent chunk between spoken spans.
            wav_out_path: Optional[Path] = None
            spoken_seg_indices = [i for i, (k, _) in enumerate(ep_segments) if k == "spoken"]
            if spoken_seg_indices:
                first_sp, last_sp = spoken_seg_indices[0], spoken_seg_indices[-1]
                pcm_24k: List[float] = []
                for kind, val in ep_segments[first_sp : last_sp + 1]:
                    if kind == "spoken":
                        span_codes = torch.stack(val, dim=0).to("cpu").tolist()
                        span_pcm, _ = LH.decode_liquid_codec_to_wav(
                            span_codes, out_wav=None, model_dir=model_dir, device=dev
                        )
                        pcm_24k.extend(span_pcm)
                    else:
                        pcm_24k.extend([0.0] * (int(val) * AUDIO_OUT_SAMPLES_PER_CHUNK))

                fam = ep["family"]
                should_save = (
                    samples_dir is not None
                    and fam != "side_talk"
                    and (
                        (fam not in saved_families and saved_samples < save_sample_limit)
                        or (len(saved_families) >= 4 and saved_samples < save_sample_limit)
                    )
                )
                if should_save:
                    wav_out_path = samples_dir / f"{sample_prefix}_{ep_id}.wav"
                    write_wav_ieee_f32(wav_out_path, pcm_24k, sample_rate=AUDIO_OUT_SAMPLE_RATE)
                    saved_samples += 1
                    saved_families.add(fam)

                pcm_16k = LH.resample_24k_to_16k(pcm_24k)
                decoded_audio_for_asr[ep_id] = (pcm_16k, str(wav_out_path) if wav_out_path else "")

            preds[ep_id] = {
                "episode_id": ep_id,
                "chunks": pred_chunks,
                "num_decoded_audio_frames": total_audio_frames,
                "num_spoken_spans": len(spoken_seg_indices),
                "decoded_audio_wav": str(wav_out_path) if wav_out_path else None,
                "asr_transcript": "",
            }
            if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            elif dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (ep_idx + 1) % 10 == 0 or (ep_idx + 1) == len(episodes):
                print(
                    f"[eval {sample_prefix}] decoded {ep_idx + 1}/{len(episodes)} episodes",
                    file=sys.stderr,
                    flush=True,
                )

    # Restore clean stock weights BEFORE running frozen unmodified LFM3-Omni ASR judge!
    if arm == "t1_lora" and merged_t1:
        active_model.unmerge_from_base()
        active_model._set_lora_enabled(False)
    elif arm == "loop_t2":
        active_model._set_core_lora_context(False)
        active_model._set_coda_lora_context(False)

    # Run frozen unmodified LFM3-Omni-2B ASR on decoded spoken audio for real acoustic CER
    for ep_id, (pcm_16k, _) in decoded_audio_for_asr.items():
        if len(pcm_16k) >= 1600:
            preds[ep_id]["asr_transcript"] = LH.transcribe_pcm_16k_lfm3(
                full_omni, processor, pcm_16k, device=dev
            )

    # Unwrap LM + DepthDecoder LoRA/Loop modules back to raw nn.Linear so caller can cleanly reuse `full_omni`
    if arm == "t1_lora":
        active_model.unwrap_from_base()
    elif arm == "loop_t2":
        from train_zh_duplex import _get_subattr

        for lmap_dict in (active_model.core_loras, active_model.coda_loras):
            for l, lmap in lmap_dict.items():
                layer = full_omni.language_model.layers[l]
                for proj_name, wrapped in lmap.items():
                    owner, attr, _ = _get_subattr(layer, proj_name)
                    setattr(owner, attr, wrapped.base)

    return preds


def run_checkpoint_predictions(
    episodes: Sequence[Dict[str, Any]],
    checkpoint_dir: Union[str, Path],
    *,
    device: str = "cpu",
    dataset_dir: Optional[Path] = None,
    model_dir: Optional[str] = None,
    dtype_str: str = "bf16",
    samples_dir: Optional[Path] = None,
    arm_label: Optional[str] = None,
    save_sample_limit: int = 4,
    max_text_tokens_per_chunk: Optional[int] = None,
    audio_temperature: float = 0.4,
    audio_repetition_penalty: float = 1.2,
    audio_repetition_window: int = 64,
    seed: int = 20261218,
    loaded_bundle: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run live PyTorch inference over a saved synthetic or real 2B checkpoint."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for --checkpoint-* live evaluation")
    import torch
    from train_zh_duplex import (
        DuplexT1LoRAModel,
        SyntheticDuplexTokenizer,
        SyntheticLfm3Omni,
        _SyntheticConfig,
        _import_loop_lfm3,
    )

    ckpt = Path(checkpoint_dir)
    cfg = json.loads((ckpt / "duplex_adapter_config.json").read_text(encoding="utf-8"))
    arm = cfg["arm"]
    is_synth = cfg.get("base_model") == "synthetic-lfm3-omni-tiny"
    if not is_synth:
        if dataset_dir is None:
            raise ValueError("Real 2B checkpoint evaluation requires `dataset_dir` (parent of test.jsonl)")
        return run_real_lfm3_predictions(
            episodes,
            dataset_dir=dataset_dir,
            model_dir=model_dir or str(cfg["base_model"]),
            arm=arm,
            arm_label=arm_label,
            checkpoint_dir=ckpt,
            device=device,
            dtype_str=dtype_str,
            samples_dir=samples_dir,
            max_text_tokens_per_chunk=max_text_tokens_per_chunk,
            save_sample_limit=save_sample_limit,
            audio_temperature=audio_temperature,
            audio_repetition_penalty=audio_repetition_penalty,
            audio_repetition_window=audio_repetition_window,
            seed=seed,
            loaded_bundle=loaded_bundle,
        )

    contract = DuplexContract.from_json_file(
        ckpt / "contract.json", allow_experimental_loop=(arm == "loop_t2")
    )
    synth_cfg = _SyntheticConfig(
        hidden_size=int(cfg["hidden_size"]),
        intermediate_size=int(cfg["hidden_size"]) * 2,
        num_hidden_layers=int(cfg["num_hidden_layers"]),
        vocab_size=256,
        codebook_size=64,
    )
    torch.manual_seed(20261218)
    full_omni = SyntheticLfm3Omni(synth_cfg).to(device=device)
    tokenizer = SyntheticDuplexTokenizer(contract.control_tokens, vocab_size=synth_cfg.vocab_size)

    if arm == "t1_lora":
        dd_rank = int(cfg.get("depth_lora_rank", 0))
        dd_alpha = float(cfg.get("depth_lora_alpha", 0.0))
        model = DuplexT1LoRAModel(
            full_omni.language_model,
            full_omni.lm_head,
            rank=int(cfg["lora_rank"]),
            alpha=float(cfg["lora_alpha"]),
            depth_decoder=full_omni.depth_decoder if dd_rank > 0 else None,
            depth_lora_rank=dd_rank,
            depth_lora_alpha=dd_alpha if dd_alpha > 0.0 else None,
            base_model_name=cfg["base_model"],
        )
        model.load_adapter_weights(ckpt)
    else:
        loop_mod = _import_loop_lfm3()
        loop_raw = json.loads((ckpt / cfg["loop_config_file"]).read_text(encoding="utf-8"))
        loop_fields = {
            k: v
            for k, v in loop_raw.items()
            if k in loop_mod.LoopAdapterConfig.__dataclass_fields__
        }
        loop_cfg = loop_mod.LoopAdapterConfig(**loop_fields)
        model = loop_mod.LoopedLfm3Model(
            full_omni.language_model, loop_cfg, lm_head=full_omni.lm_head
        )
        model.load_adapter_weights(ckpt)

    model.eval()
    preds: Dict[str, Dict[str, Any]] = {}
    with torch.no_grad():
        for ep in episodes:
            enc = tokenizer.encode_episode(ep, codebook_size=synth_cfg.codebook_size)
            input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            if arm == "t1_lora":
                hidden = model.forward_hidden(input_ids)
            else:
                loop_mod = _import_loop_lfm3()
                rt = loop_mod.LoopRuntimeOptions(depth=int(cfg["loop_depth"]))
                hidden = model.forward_hidden(input_ids, runtime=rt)
            logits = model.project_logits(hidden)[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_chunk_ms = elapsed_ms / max(1, len(ep["chunks"]))

            pred_chunks: List[Dict[str, Any]] = []
            for ch, dec_pos in zip(ep["chunks"], enc["decision_positions"]):
                sil_logit = float(logits[dec_pos, tokenizer.silent_token_id].item())
                spk_logit = float(logits[dec_pos, tokenizer.speech_token_id].item())
                is_silent = sil_logit >= spk_logit
                pred_chunks.append(
                    {
                        "chunk_index": int(ch["chunk_index"]),
                        "is_silent": is_silent,
                        "spoken_text": "" if is_silent else ch["output"].get("spoken_text", ""),
                        "background_actions": list(ch["output"].get("background_actions", [])),
                        "latency_ms": round(per_chunk_ms, 3),
                    }
                )
            preds[ep["episode_id"]] = {"episode_id": ep["episode_id"], "chunks": pred_chunks}
    return preds


def _index_predictions(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {row["episode_id"]: row for row in rows}


def _write_predictions_jsonl(path: Path, preds_by_id: Dict[str, Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for _, row in sorted(preds_by_id.items())]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-jsonl", type=Path, required=True, help="Held-out test.jsonl from synth_zh_duplex.py")
    parser.add_argument("--output", type=Path, required=True, help="Output Gate 1 report JSON path")
    parser.add_argument("--predictions-a", type=Path, default=None, help="Arm A (t1_lora) prediction JSONL")
    parser.add_argument("--predictions-b", type=Path, default=None, help="Arm B (loop_t2) prediction JSONL")
    parser.add_argument("--predictions-stock", type=Path, default=None, help="Optional stock baseline prediction JSONL")
    parser.add_argument("--checkpoint-a", type=Path, default=None, help="Live synthetic or real 2B checkpoint for Arm A")
    parser.add_argument("--checkpoint-b", type=Path, default=None, help="Live synthetic or real 2B checkpoint for Arm B")
    parser.add_argument("--arm-a-name", type=str, default="t1_lora", help="Label for Arm A in report and output files")
    parser.add_argument("--arm-b-name", type=str, default="loop_t2", help="Label for Arm B in report and output files")
    parser.add_argument("--eval-real-stock", action="store_true", help="Run live unmodified stock LFM3-Omni-2B baseline")
    parser.add_argument("--model", type=str, default=None, help="Base LFM3-Omni-2B model directory for live 2B eval")
    parser.add_argument("--samples-dir", type=Path, default=None, help="Directory to export decoded 24 kHz WAV samples")
    parser.add_argument("--save-sample-limit", type=int, default=4, help="Max 24 kHz WAV samples to export per arm")
    parser.add_argument(
        "--max-text-tokens-per-chunk",
        type=int,
        default=None,
        help="Max spoken_text tokens decoded per 160 ms chunk (default: 7 for v6_onset_only, 6 for v4_compact, 8 for v3).",
    )
    parser.add_argument("--save-predictions-dir", type=Path, default=None, help="Optional dir to save raw prediction JSONLs")
    parser.add_argument("--simulate-arms", action="store_true", help="Run deterministic offline A/B simulation")
    parser.add_argument("--asr-hook", type=str, default=None, help="Optional 'module:func' ASR verifier hook")
    parser.add_argument(
        "--audio-temperature",
        type=float,
        default=0.4,
        help="DepthDecoder audio sampling temperature (official LFM3-Omni-2B default: 0.4).",
    )
    parser.add_argument(
        "--audio-rep-penalty",
        type=float,
        default=1.2,
        help="DepthDecoder audio repetition penalty (official LFM3-Omni-2B default: 1.2).",
    )
    parser.add_argument(
        "--audio-rep-window",
        type=int,
        default=64,
        help="DepthDecoder audio repetition window in frames (official LFM3-Omni-2B default: 64).",
    )
    parser.add_argument("--seed", type=int, default=20261218, help="Deterministic seed for audio sampling")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    episodes = load_jsonl(args.test_jsonl)
    dataset_dir = args.test_jsonl.resolve().parent
    asr_hook = _load_asr_hook(args.asr_hook)
    thresholds = Gate1Thresholds()

    stock_metrics = None
    arm_b_metrics = None
    loaded_bundle = None

    def ensure_real_bundle(model_path: str):
        nonlocal loaded_bundle
        if loaded_bundle is None:
            from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

            dev = _resolve_device(args.device)
            dt = _resolve_dtype(args.dtype, dev)
            loop_mod = _import_loop_lfm3()
            loaded_bundle = loop_mod.load_lfm3_omni_full(model_path, device=dev, dtype=dt)
        return loaded_bundle

    if args.simulate_arms:
        stock_preds = simulate_arm_predictions(episodes, profile="stock")
        a_preds = simulate_arm_predictions(episodes, profile="t1_lora")
        b_preds = simulate_arm_predictions(episodes, profile="loop_t2")
        stock_metrics = evaluate_predictions(
            episodes, stock_preds, arm_name="stock", asr_hook=asr_hook, thresholds=thresholds
        )
        arm_a_metrics = evaluate_predictions(
            episodes, a_preds, arm_name="t1_lora", asr_hook=asr_hook, thresholds=thresholds
        )
        arm_b_metrics = evaluate_predictions(
            episodes, b_preds, arm_name="loop_t2", asr_hook=asr_hook, thresholds=thresholds
        )
    else:
        # Resolve base model if any live 2B evaluation is requested
        live_real_model = args.model
        if live_real_model is None and args.checkpoint_a is not None:
            cfg_a = json.loads((args.checkpoint_a / "duplex_adapter_config.json").read_text(encoding="utf-8"))
            if cfg_a.get("base_model") != "synthetic-lfm3-omni-tiny":
                live_real_model = str(cfg_a["base_model"])

        if args.eval_real_stock:
            if not live_real_model:
                raise SystemExit("--eval-real-stock requires --model or a real --checkpoint-a")
            bundle = ensure_real_bundle(live_real_model)
            s_preds = run_real_lfm3_predictions(
                episodes,
                dataset_dir=dataset_dir,
                model_dir=live_real_model,
                arm="stock",
                arm_label="stock",
                device=args.device,
                dtype_str=args.dtype,
                samples_dir=args.samples_dir,
                max_text_tokens_per_chunk=args.max_text_tokens_per_chunk,
                save_sample_limit=args.save_sample_limit,
                audio_temperature=args.audio_temperature,
                audio_repetition_penalty=args.audio_rep_penalty,
                audio_repetition_window=args.audio_rep_window,
                seed=args.seed,
                loaded_bundle=bundle,
            )
            if args.save_predictions_dir is not None:
                _write_predictions_jsonl(args.save_predictions_dir / "pred_stock.jsonl", s_preds)
            stock_metrics = evaluate_predictions(
                episodes, s_preds, arm_name="stock", asr_hook=asr_hook, thresholds=thresholds
            )
        elif args.predictions_stock is not None:
            s_preds = _index_predictions(load_jsonl(args.predictions_stock))
            stock_metrics = evaluate_predictions(
                episodes, s_preds, arm_name="stock", asr_hook=asr_hook, thresholds=thresholds
            )

        if args.predictions_a is not None:
            a_preds = _index_predictions(load_jsonl(args.predictions_a))
        elif args.checkpoint_a is not None:
            bundle = ensure_real_bundle(live_real_model) if live_real_model else None
            a_preds = run_checkpoint_predictions(
                episodes,
                args.checkpoint_a,
                device=args.device,
                dataset_dir=dataset_dir,
                model_dir=live_real_model,
                dtype_str=args.dtype,
                samples_dir=args.samples_dir,
                arm_label=args.arm_a_name,
                max_text_tokens_per_chunk=args.max_text_tokens_per_chunk,
                save_sample_limit=args.save_sample_limit,
                audio_temperature=args.audio_temperature,
                audio_repetition_penalty=args.audio_rep_penalty,
                audio_repetition_window=args.audio_rep_window,
                seed=args.seed,
                loaded_bundle=bundle,
            )
            if args.save_predictions_dir is not None:
                _write_predictions_jsonl(args.save_predictions_dir / f"pred_{args.arm_a_name}.jsonl", a_preds)
        else:
            raise SystemExit("Provide --predictions-a, --checkpoint-a, or --simulate-arms")

        arm_a_metrics = evaluate_predictions(
            episodes, a_preds, arm_name=args.arm_a_name, asr_hook=asr_hook, thresholds=thresholds
        )

        if args.predictions_b is not None:
            b_preds = _index_predictions(load_jsonl(args.predictions_b))
            arm_b_metrics = evaluate_predictions(
                episodes, b_preds, arm_name=args.arm_b_name, asr_hook=asr_hook, thresholds=thresholds
            )
        elif args.checkpoint_b is not None:
            bundle = ensure_real_bundle(live_real_model) if live_real_model else None
            b_preds = run_checkpoint_predictions(
                episodes,
                args.checkpoint_b,
                device=args.device,
                dataset_dir=dataset_dir,
                model_dir=live_real_model,
                dtype_str=args.dtype,
                samples_dir=args.samples_dir,
                arm_label=args.arm_b_name,
                max_text_tokens_per_chunk=args.max_text_tokens_per_chunk,
                save_sample_limit=args.save_sample_limit,
                audio_temperature=args.audio_temperature,
                audio_repetition_penalty=args.audio_rep_penalty,
                audio_repetition_window=args.audio_rep_window,
                seed=args.seed,
                loaded_bundle=bundle,
            )
            if args.save_predictions_dir is not None:
                _write_predictions_jsonl(args.save_predictions_dir / f"pred_{args.arm_b_name}.jsonl", b_preds)
            arm_b_metrics = evaluate_predictions(
                episodes, b_preds, arm_name=args.arm_b_name, asr_hook=asr_hook, thresholds=thresholds
            )

    report = compare_arms_gate1(
        arm_a_metrics, arm_b=arm_b_metrics, stock=stock_metrics, thresholds=thresholds
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
