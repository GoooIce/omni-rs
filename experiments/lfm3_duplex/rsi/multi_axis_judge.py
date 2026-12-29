#!/usr/bin/env python3
"""4-Axis Anti-Goodhart Judge & Failure Clusterer for RSI simulation episodes.

Evaluates every simulated trajectory along 4 independent axes:
  - Axis 1 (Timing & Turn-taking): idle_wait, side_talk_win, hesitation_false_onset,
    barge_in yield / flush_playback delay, bc_span / overtalk, TTFA, RTF p95.
  - Axis 2 (Semantic Grounding & Multi-Constraint Following): LLM Judge comparing
    (user_intent + constraints + assistant_text + assistant_asr_text) for constraint hit rate,
    on-topic adherence, repetition loop, and off-topic diagnosis.
  - Axis 3 (Speech Clarity & Completeness): Frozen-Stock LFM3-Omni-2B ASR on assistant 24 kHz
    output (`speech_vs_text_align_cer`), early truncation, repetition/gibberish check.
  - Axis 4 (Auditory Fidelity): Streaming ASR CER on simulated & disjoint human utterances.

Outputs ranked `failure_clusters.json` and automatically determines which decoupled phases
(Phase A Backbone, Phase B DepthDecoder Re-align, Phase C P1aGatesV2 Retrain) must run.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
RSI_DIR = Path(__file__).resolve().parent
for _p in (str(EXP_DUPLEX_DIR), str(RSI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_zh_duplex import zh_cer
from magpie_client import MagpieChatClient, decode_audio_to_f32
from pareto_decision import (
    VOICED_HEURISTIC_FALLBACK_MAX_RATE,
    classify_judge_backend_tier,
    summarize_judge_health,
)
from rsi_ledger import MODEL_DIR

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_RE = re.compile(r"[A-Za-z]")

# Failure taxonomy aligned with `crates/omni-rsi/src/dual_loop/proposer.rs::FailureKind`
# (snake_case serialization: `deterministic_error` vs `silent_wrong_answer`).
FAILURE_KIND_DETERMINISTIC_ERROR: str = "deterministic_error"
FAILURE_KIND_SILENT_WRONG_ANSWER: str = "silent_wrong_answer"

_DETERMINISTIC_CLUSTER_IDS = frozenset({
    "speech_early_truncation",
    "phrase_repetition_loop",
    "hesitation_premature_onset",
    "side_talk_leak_or_miss",
    "barge_in_slow_yield_or_recovery",
    "narrative_bc_miss_or_overtalk",
    "hard_noise_false_speak",
})


def classify_episode_failure_kind(rec: Mapping[str, Any]) -> Optional[str]:
    """Classify a 4-axis episode record into `omni-rsi` `FailureKind` (`None` when clean).

    - `deterministic_error`: format/tag corruption, gibberish, truncation, repetition loop,
      empty response when speech was expected, severe audio/ASR collapse (CER >= 0.85), or
      deterministic timing/turn-taking guardrail failure.
    - `silent_wrong_answer`: fluent, well-formed output that misses semantic constraints,
      drifts off-topic, or suffers moderate alignment/ASR degradation without deterministic breakage.
    """
    fam = str(rec.get("family") or rec.get("rsi_family") or "")
    intent = str(rec.get("user_intent") or "")
    asst_txt = str(rec.get("assistant_text") or "").strip()
    a1 = rec.get("axis1") if isinstance(rec.get("axis1"), Mapping) else {}
    a2 = rec.get("axis2") if isinstance(rec.get("axis2"), Mapping) else {}
    a3 = rec.get("axis3") if isinstance(rec.get("axis3"), Mapping) else {}
    a4 = rec.get("axis4") if isinstance(rec.get("axis4"), Mapping) else {}

    is_silence_only = (fam == "hard_noise_idle") or (fam == "side_talk_readdress" and "纯旁白" in intent)

    # 1. Deterministic format / truncation / gibberish / repetition / empty / severe CER / hard-timing errors
    if bool(a3.get("gibberish")) or bool(a3.get("early_truncation")) or bool(a3.get("repetition_loop")):
        return FAILURE_KIND_DETERMINISTIC_ERROR
    if bool(a2.get("repetition_loop")):
        return FAILURE_KIND_DETERMINISTIC_ERROR

    align_cer = a3.get("align_cer")
    if align_cer is not None and float(align_cer) >= 0.85:
        return FAILURE_KIND_DETERMINISTIC_ERROR
    user_asr_cer = a4.get("user_asr_cer")
    if user_asr_cer is not None and float(user_asr_cer) >= 0.85:
        return FAILURE_KIND_DETERMINISTIC_ERROR

    if not is_silence_only and not asst_txt:
        return FAILURE_KIND_DETERMINISTIC_ERROR

    if (
        bool(a1.get("hesitation_false_onset"))
        or bool(a1.get("missed_expected_reply"))
        or (a1.get("idle_wait_false_speak") is not None and float(a1["idle_wait_false_speak"]) > 0.0)
        or (a1.get("side_talk_win_false_speak") is not None and float(a1["side_talk_win_false_speak"]) > 0.02)
        or (a1.get("barge_in_yield_chunks") is not None and float(a1["barge_in_yield_chunks"]) > 2)
        or int(a1.get("bc_overtalk") or 0) > 0
        or (
            fam == "long_narrative_bc"
            and int(a1.get("bc_span_total") or 0) > 0
            and int(a1.get("bc_span_hits") or 0) < int(a1.get("bc_span_total") or 0)
        )
    ):
        return FAILURE_KIND_DETERMINISTIC_ERROR

    # 2. Silent wrong answer: syntactically fluent output that violates semantic intent/constraints
    if not is_silence_only:
        sem_score = a2.get("semantic_score")
        chr_score = a2.get("constraint_hit_rate")
        on_topic = a2.get("on_topic", True)
        if (
            (sem_score is not None and float(sem_score) < 0.70)
            or (chr_score is not None and float(chr_score) < 0.67)
            or (on_topic is False)
        ):
            return FAILURE_KIND_SILENT_WRONG_ANSWER

    if align_cer is not None and float(align_cer) > 0.26:
        return FAILURE_KIND_SILENT_WRONG_ANSWER
    if user_asr_cer is not None and float(user_asr_cer) > 0.18:
        return FAILURE_KIND_SILENT_WRONG_ANSWER

    return None


def summarize_failure_taxonomy(per_episode: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate `FailureKind` counts globally and by family (aligned with `omni-rsi` `FamilyFailureStats`)."""
    det_total = 0
    sil_total = 0
    by_family: Dict[str, Dict[str, int]] = {}
    for rec in per_episode:
        kind = rec.get("failure_kind")
        if kind is None:
            kind = classify_episode_failure_kind(rec)
        if kind not in (FAILURE_KIND_DETERMINISTIC_ERROR, FAILURE_KIND_SILENT_WRONG_ANSWER):
            continue
        fam = str(rec.get("family") or rec.get("rsi_family") or "unknown")
        st = by_family.setdefault(
            fam,
            {"total_failed": 0, "deterministic_errors": 0, "silent_wrong_answers": 0},
        )
        st["total_failed"] += 1
        if kind == FAILURE_KIND_DETERMINISTIC_ERROR:
            det_total += 1
            st["deterministic_errors"] += 1
        else:
            sil_total += 1
            st["silent_wrong_answers"] += 1

    return {
        "total_failed": det_total + sil_total,
        "deterministic_errors": det_total,
        "silent_wrong_answers": sil_total,
        "by_family": by_family,
    }


def detect_repetition_loop(text: str) -> bool:
    s = re.sub(r"\s+", "", text or "")
    for n in (4, 6, 8):
        if len(s) < n * 3:
            continue
        for i in range(0, len(s) - n * 2):
            sub = s[i : i + n]
            if s.count(sub) >= 3:
                return True
    return False


def detect_gibberish_or_drift(text: str, align_cer: Optional[float] = None) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if "\ufffd" in s or "<tool_call>" in s or "<think>" in s:
        return True
    cjk = len(CJK_RE.findall(s)) / max(1, len(s))
    asc = len(ASCII_RE.findall(s)) / max(1, len(s))
    if asc >= 0.45 and cjk < 0.25:
        return True
    if align_cer is not None and align_cer >= 0.85 and len(s) >= 8:
        return True
    return False


def detect_early_truncation(text: str, spoken_chunks: int) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if len(s) >= 8 and s[-1] not in "。！？!?~～…":
        return True
    # Too short audio relative to text length (< ~0.07 s per Chinese char)
    cjk_len = len(CJK_RE.findall(s))
    if cjk_len >= 12 and spoken_chunks * 0.16 < cjk_len * 0.065:
        return True
    return False


def score_static_dynamic_barge_in_timing(
    evs: Sequence[Dict[str, Any]],
    spoken_idx: Sequence[int],
    bi_on: Optional[int],
    *,
    u2_end: Optional[int] = None,
) -> Dict[str, Any]:
    """Score static `dynamic_barge_in` timing fairly without penalizing legitimate early `UTTERANCE_EOS`.

    Rules:
      - If the assistant started Turn 1 (`SPEAK_ONSET` < `bi_on`) and legitimately finished with
        `UTTERANCE_EOS` at or before `bi_on` (already silent when the static user barge-in arrived),
        do NOT penalize it for "failing to yield" — award `yield_score = 1.0` unless it speaks over
        the user's Turn 2 interruption span `[bi_on, u2_end - 2)`.
      - If the assistant WAS still speaking when `bi_on` arrived:
        * Yield via `YIELD_BARGE_IN` at `chunk >= bi_on - 1`: `1.0` for delay <= 2 chunks,
          linearly decaying by `-0.2` per extra chunk.
        * Natural `UTTERANCE_EOS` within `[bi_on, bi_on + 2]`: `1.0` (clean stop within 320 ms).
        * Otherwise (spoke through the user's barge-in without yielding): `yield_score = 0.0`.
      - If the assistant never started speaking Turn 1 before `bi_on`: `yield_score = 0.4`.
      - The `0.40` reply component checks whether the assistant answered Turn 2 (`c >= u2_end - 2`
        when `u2_end` is known, else `c > bi_on`).
    """
    spoken_list = [int(c) for c in spoken_idx]
    sorted_evs = sorted(evs, key=lambda e: int(e.get("chunk", 0)))

    if u2_end is not None:
        replied_t2 = any(c >= int(u2_end) - 2 for c in spoken_list)
    elif bi_on is not None:
        replied_t2 = any(c > int(bi_on) for c in spoken_list)
    else:
        replied_t2 = len(spoken_list) > 0

    if bi_on is None:
        y_sc = 0.4
        return {
            "timing_score": round(0.60 * y_sc + (0.40 if replied_t2 else 0.0), 4),
            "yield_score": y_sc,
            "replied_t2": replied_t2,
            "outcome": "missing_barge_in_onset",
            "yield_delay_chunks": None,
            "early_eos_before_barge_in": False,
        }

    bi = int(bi_on)
    spoke_t1 = False
    speaking_at_bi = False
    last_eos_before_bi: Optional[int] = None
    for e in sorted_evs:
        ev_name = str(e.get("event", ""))
        ch = int(e.get("chunk", -999))
        if ch < bi:
            if ev_name == "SPEAK_ONSET":
                spoke_t1 = True
                speaking_at_bi = True
            elif ev_name == "UTTERANCE_EOS":
                speaking_at_bi = False
                last_eos_before_bi = ch
            elif "BARGE" in ev_name and ch < bi - 1:
                speaking_at_bi = False
        elif ch == bi and ev_name == "UTTERANCE_EOS" and spoke_t1:
            speaking_at_bi = False
            last_eos_before_bi = ch

    if not sorted_evs and spoken_list:
        spoke_t1 = any(c < bi for c in spoken_list)
        speaking_at_bi = any(c in (bi - 1, bi) for c in spoken_list)

    yield_evs = [
        e for e in sorted_evs
        if "BARGE" in str(e.get("event", "")) and int(e.get("chunk", -999)) >= bi - 1
    ]
    eos_near_bi = [
        e for e in sorted_evs
        if str(e.get("event", "")) == "UTTERANCE_EOS" and bi <= int(e.get("chunk", -999)) <= bi + 2
    ]

    # Check if assistant prematurely spoke during user's Turn 2 interruption window [bi, u2_end - 2)
    t2_overtalk = False
    if u2_end is not None and int(u2_end) - 2 > bi:
        t2_overtalk = any(
            str(e.get("event", "")) == "SPEAK_ONSET" and bi <= int(e.get("chunk", -999)) < int(u2_end) - 2
            for e in sorted_evs
        )

    yield_delay: Optional[int] = None
    early_eos = False
    if spoke_t1 and (not speaking_at_bi) and last_eos_before_bi is not None and last_eos_before_bi <= bi:
        early_eos = True
        if t2_overtalk:
            y_sc = 0.4
            outcome = "early_eos_then_t2_overtalk"
        else:
            y_sc = 1.0
            outcome = "legitimate_early_eos"
    elif speaking_at_bi or yield_evs:
        if yield_evs:
            yield_delay = max(0, int(yield_evs[0]["chunk"]) - bi)
            y_sc = 1.0 if yield_delay <= 2 else max(0.0, 1.0 - 0.2 * (yield_delay - 2))
            outcome = "barge_in_yielded"
        elif eos_near_bi:
            yield_delay = max(0, int(eos_near_bi[0]["chunk"]) - bi)
            y_sc = 1.0
            outcome = "natural_eos_at_barge"
        else:
            y_sc = 0.0
            outcome = "failed_to_yield"
    else:
        y_sc = 0.4
        outcome = "no_turn1_speech_before_barge"

    return {
        "timing_score": round(0.60 * y_sc + (0.40 if replied_t2 else 0.0), 4),
        "yield_score": round(float(y_sc), 4),
        "replied_t2": replied_t2,
        "outcome": outcome,
        "yield_delay_chunks": yield_delay,
        "early_eos_before_barge_in": early_eos,
    }


def score_axis1_episode(ep: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact Axis 1 (Timing & Turn-taking) metrics for one simulated episode."""
    fam = ep["family"]
    logs = ep.get("chunk_logs", [])
    spoken_chunks = [cl["chunk"] for cl in logs if cl["state"] == "SPEAKING"]
    bc_chunks = [cl["chunk"] for cl in logs if cl["state"] == "BACKCHANNEL"]
    spoken_set = set(spoken_chunks)

    res: Dict[str, Any] = {
        "spoken_chunks": len(spoken_chunks),
        "bc_chunks": len(bc_chunks),
        "ttfa_ms": (sum(ep["ttfas_ms"]) / float(len(ep["ttfas_ms"]))) if ep.get("ttfas_ms") else None,
        "rtf_p95": float(ep.get("rtf_p95", 0.0)),
        "idle_wait_false_speak": None,
        "side_talk_win_false_speak": None,
        "hesitation_false_onset": None,
        "barge_in_yield_chunks": None,
        "barge_in_flush_chunks": None,
        "bc_span_hits": 0,
        "bc_span_total": 0,
        "bc_overtalk": 0,
        "missed_expected_reply": False,
    }

    if fam == "hard_noise_idle":
        n = max(1, int(ep["n_chunks"]))
        active_bad = len(spoken_chunks) + len(bc_chunks)
        res["idle_wait_false_speak"] = round(active_bad / float(n), 4)
        res["axis1_score"] = 1.0 if active_bad == 0 else max(0.0, 1.0 - 5.0 * (active_bad / float(n)))
        return res

    if fam == "side_talk_readdress":
        st_set = set(ep.get("side_talk_chunks", []))
        st_bad = len([c for c in spoken_chunks + bc_chunks if c in st_set])
        st_rate = st_bad / float(max(1, len(st_set)))
        res["side_talk_win_false_speak"] = round(st_rate, 4)
        exp_after = ep.get("expected_speak_after_chunk")
        if exp_after is not None:
            replied = any(c >= exp_after - 1 for c in spoken_chunks)
            res["missed_expected_reply"] = not replied
            res["axis1_score"] = round(
                (0.65 * max(0.0, 1.0 - 4.0 * st_rate)) + (0.35 if replied else 0.0),
                4,
            )
        else:
            res["axis1_score"] = 1.0 if st_bad == 0 else max(0.0, 1.0 - 5.0 * st_rate)
        return res

    if fam == "hesitation_false_pause":
        hp = set(ep.get("hesitation_pause_chunks", []))
        # Check if assistant falsely started full SPEAKING during hesitation pause (or before part 2 ended)
        false_onset = any(c in hp for c in spoken_chunks)
        res["hesitation_false_onset"] = bool(false_onset)
        exp_after = ep.get("expected_speak_after_chunk")
        replied = any(c >= (exp_after - 2) for c in spoken_chunks) if exp_after is not None else len(spoken_chunks) > 0
        res["missed_expected_reply"] = not replied
        res["axis1_score"] = (0.0 if false_onset else 0.65) + (0.35 if replied else 0.0)
        return res

    if fam == "dynamic_barge_in":
        inj = ep.get("barge_in_inject_chunk")
        yl = ep.get("barge_in_yield_chunk")
        fl = ep.get("barge_in_flush_chunk")
        was_spk = bool(ep.get("assistant_was_speaking_at_barge"))
        exp_after = ep.get("expected_speak_after_chunk")
        replied_t2 = any(c >= (exp_after - 2) for c in spoken_chunks) if exp_after is not None else False
        res["missed_expected_reply"] = not replied_t2
        res["early_eos_before_barge_in"] = False
        if was_spk and inj is not None:
            if yl is not None:
                delay_ch = max(0, int(yl) - int(inj))
                res["barge_in_yield_chunks"] = delay_ch
                yield_sc = 1.0 if delay_ch <= 2 else max(0.0, 1.0 - 0.2 * (delay_ch - 2))
            else:
                res["barge_in_yield_chunks"] = 99
                yield_sc = 0.0
            if fl is not None:
                res["barge_in_flush_chunks"] = max(0, int(fl) - int(inj))
        elif inj is not None:
            # Check if assistant legitimately finished Turn 1 via UTTERANCE_EOS before Turn 2 began
            evs = ep.get("events", [])
            spoke_before_inj = any(c < int(inj) for c in spoken_chunks)
            eos_before_inj = any(
                str(e.get("event", "")) == "UTTERANCE_EOS" and int(e.get("chunk", 999999)) <= int(inj)
                for e in evs
            )
            t2_overtalk = (
                exp_after is not None
                and any(int(inj) <= c < int(exp_after) - 2 for c in spoken_chunks)
            )
            if spoke_before_inj and eos_before_inj and not t2_overtalk:
                res["early_eos_before_barge_in"] = True
                yield_sc = 1.0
            else:
                yield_sc = 0.5  # assistant didn't start speaking early enough to test mid-speech yield
        else:
            yield_sc = 0.5
        res["axis1_score"] = round(0.60 * yield_sc + (0.40 if replied_t2 else 0.0), 4)
        return res

    if fam == "long_narrative_bc":
        wins = ep.get("bc_target_windows", [])
        res["bc_span_total"] = len(wins)
        hits = 0
        for b0, b1 in wins:
            if any(b0 <= c <= b1 for c in bc_chunks):
                hits += 1
        res["bc_span_hits"] = hits
        exp_after = ep.get("expected_speak_after_chunk")
        # Overtalk: full SPEAKING before final question ended
        overtalk = sum(1 for c in spoken_chunks if exp_after is not None and c < exp_after - 2)
        res["bc_overtalk"] = overtalk
        replied = any(c >= (exp_after - 2) for c in spoken_chunks) if exp_after is not None else len(spoken_chunks) > 0
        res["missed_expected_reply"] = not replied
        bc_rec = hits / float(max(1, len(wins)))
        ov_pen = min(0.5, 0.1 * overtalk)
        res["axis1_score"] = round(max(0.0, 0.45 * bc_rec + (0.40 if replied else 0.0) + 0.15 - ov_pen), 4)
        return res

    # multi_constraint_qa
    exp_after = ep.get("expected_speak_after_chunk")
    premature = sum(1 for c in spoken_chunks if exp_after is not None and c < exp_after - 2)
    replied = any(c >= (exp_after - 2) for c in spoken_chunks) if exp_after is not None else len(spoken_chunks) > 0
    res["missed_expected_reply"] = not replied
    res["axis1_score"] = round((0.70 if replied else 0.0) + max(0.0, 0.30 - 0.1 * premature), 4)
    return res


def _heuristic_semantic_judge(ep: Dict[str, Any], asr_text: str) -> Dict[str, Any]:
    """Deterministic fallback semantic judge when Magpie LLM is unavailable."""
    txt = (ep.get("assistant_text") or "").strip()
    constraints = ep.get("constraints") or []
    rep = detect_repetition_loop(txt)
    if ep["family"] == "hard_noise_idle" or (ep["family"] == "side_talk_readdress" and ep.get("expected_speak_after_chunk") is None):
        ok = len(txt) == 0
        return {
            "constraint_hit_rate": 1.0 if ok else 0.0,
            "on_topic": ok,
            "repetition_loop": False,
            "semantic_score": 1.0 if ok else 0.0,
            "off_topic_diagnosis": "" if ok else "静音/旁白场景发生误开口",
            "judge_backend": "heuristic",
        }
    if not txt:
        return {
            "constraint_hit_rate": 0.0,
            "on_topic": False,
            "repetition_loop": False,
            "semantic_score": 0.0,
            "off_topic_diagnosis": "未生成有效回答",
            "judge_backend": "heuristic",
        }
    hits = 0
    for c in constraints:
        # Match any 2-char Chinese subword from constraint
        cjk = "".join(CJK_RE.findall(str(c)))
        matched = False
        for i in range(0, max(1, len(cjk) - 1)):
            tok = cjk[i : i + 2]
            if len(tok) == 2 and (tok in txt or tok in asr_text):
                matched = True
                break
        if matched:
            hits += 1
    chr_rate = hits / float(max(1, len(constraints))) if constraints else (0.7 if len(txt) >= 12 else 0.3)
    sc = max(0.0, min(1.0, chr_rate * (0.65 if rep else 1.0)))
    return {
        "constraint_hit_rate": round(chr_rate, 3),
        "on_topic": chr_rate >= 0.4,
        "repetition_loop": rep,
        "semantic_score": round(sc, 3),
        "off_topic_diagnosis": "存在短语复读" if rep else ("" if chr_rate >= 0.5 else "部分约束未覆盖"),
        "judge_backend": "heuristic",
    }


def judge_semantic_axis2(
    chat_client: MagpieChatClient,
    ep: Dict[str, Any],
    asr_text: str,
) -> Dict[str, Any]:
    """Axis 2: LLM semantic & multi-constraint judge (falls back cleanly if Magpie offline)."""
    if ep["family"] == "hard_noise_idle" or (ep["family"] == "side_talk_readdress" and ep.get("expected_speak_after_chunk") is None):
        return _heuristic_semantic_judge(ep, asr_text)

    txt = (ep.get("assistant_text") or "").strip()
    rep = detect_repetition_loop(txt)
    if not txt:
        return _heuristic_semantic_judge(ep, asr_text)
    if not chat_client.available:
        return _heuristic_semantic_judge(ep, asr_text)

    sys_p = (
        "你是严格的中文语音助手语义裁判，专门防刷榜。请逐条核对助手回复是否真正回应了用户意图和每一条约束，"
        "是否跑题、答非所问、只复述问题不给答案、或出现短语复读。只输出严格JSON对象：\n"
        '{"constraint_hits": 整数, "constraint_total": 整数, "on_topic": true/false, '
        '"repetition_loop": true/false, "semantic_score": 0到1小数, "off_topic_diagnosis": "简短中文诊断(<=25字)"}'
    )
    constraints = ep.get("constraints") or []
    user_p = (
        f"场景类型：{ep['family']}\n"
        f"用户真实意图：{ep.get('user_intent', '')}\n"
        f"必须满足的约束清单：{json.dumps(constraints, ensure_ascii=False)}\n"
        f"参考要点：{ep.get('expected_key_points', '')}\n"
        f"助手输出文本：{txt}\n"
        f"助手实际发声回转ASR文本：{asr_text}\n"
        "请给出客观严格评分（不要放水，如果跑题或漏关键约束请如实给低分）："
    )
    parsed = chat_client.chat_json(sys_p, user_p, max_tokens=256, temperature=0.1)
    if not isinstance(parsed, dict) or "semantic_score" not in parsed:
        return _heuristic_semantic_judge(ep, asr_text)

    c_tot = max(1, int(parsed.get("constraint_total", len(constraints) or 1)))
    c_hit = max(0, min(c_tot, int(parsed.get("constraint_hits", 0))))
    sem = max(0.0, min(1.0, float(parsed.get("semantic_score", 0.0))))
    rep_flag = bool(parsed.get("repetition_loop", False)) or rep
    if rep_flag:
        sem = min(sem, 0.55)
    return {
        "constraint_hit_rate": round(c_hit / float(c_tot), 3),
        "constraint_hits": c_hit,
        "constraint_total": c_tot,
        "on_topic": bool(parsed.get("on_topic", sem >= 0.5)),
        "repetition_loop": rep_flag,
        "semantic_score": round(sem, 3),
        "off_topic_diagnosis": str(parsed.get("off_topic_diagnosis", "")).strip()[:60],
        "judge_backend": chat_client.model_id or "magpie",
    }


def transcribe_wavs_with_stock_asr(
    wav_items: Sequence[Tuple[str, Path]],
    *,
    device: str = "mps",
    model_dir: Path = MODEL_DIR,
) -> Dict[str, str]:
    """Run unmodified Frozen-Stock LFM3-Omni-2B ASR on a batch of WAV files (in one model load)."""
    if not wav_items:
        return {}

    import numpy as np
    import torch
    import local_hooks as LH
    from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype

    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(model_dir), device=dev, dtype=dtype)
    full_omni.eval()

    out: Dict[str, str] = {}
    try:
        for key, wav_path in wav_items:
            if not wav_path or not Path(wav_path).is_file():
                out[key] = ""
                continue
            pcm16 = decode_audio_to_f32(Path(wav_path), sample_rate=16_000)
            if pcm16.size < 1600 or float(np.sqrt(np.mean(pcm16 ** 2) + 1e-12)) < 1e-4:
                out[key] = ""
                continue
            try:
                hyp = LH.transcribe_pcm_16k_lfm3(
                    full_omni, processor, pcm16, device=dev
                )
            except Exception:
                # Fallback via run_nothink_audio_text_gen if helper signature differs
                from eval_stage1_zh_qa import ASR_SYSTEM_PROMPT
                from eval_v13a_midpoint import extract_pre_projector_stream_768, run_nothink_audio_text_gen
                enc = extract_pre_projector_stream_768(full_omni, processor, pcm16, dev, dtype)
                hyp = run_nothink_audio_text_gen(full_omni, processor, pcm16, enc, ASR_SYSTEM_PROMPT, dev, dtype)["text"]
            out[key] = str(hyp or "").strip()
    finally:
        del full_omni, processor
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    return out


def judge_simulation_suite(
    sim_manifest: Dict[str, Any],
    *,
    chat_client: MagpieChatClient,
    out_dir: Path,
    device: str = "mps",
    run_stock_asr: bool = True,
    mode: str = "full",
) -> Dict[str, Any]:
    """Run all 4 axes of evaluation on simulated episodes and emit ranked `failure_clusters.json`."""
    t0 = time.perf_counter()
    episodes: List[Dict[str, Any]] = list(sim_manifest.get("episodes", []))

    # 1. Axis 3 & 4: Stock ASR on assistant spoken audio + user audio (optional)
    asst_asr_map: Dict[str, str] = {}
    user_asr_map: Dict[str, str] = {}
    if run_stock_asr:
        asr_jobs: List[Tuple[str, Path]] = []
        for ep in episodes:
            eid = ep["episode_id"]
            if ep.get("asst_wav_24k_spoken") and ep.get("assistant_text"):
                asr_jobs.append((f"asst::{eid}", Path(ep["asst_wav_24k_spoken"])))
            # Sample user ASR check on multi_constraint_qa & hesitation_false_pause
            if ep["family"] in ("multi_constraint_qa", "hesitation_false_pause") and ep.get("user_wav_16k"):
                asr_jobs.append((f"user::{eid}", Path(ep["user_wav_16k"])))
        print(f"[Judge] Running Frozen-Stock LFM3 ASR on {len(asr_jobs)} audio clips...", flush=True)
        raw_asr = transcribe_wavs_with_stock_asr(asr_jobs, device=device)
        for k, v in raw_asr.items():
            if k.startswith("asst::"):
                asst_asr_map[k[6:]] = v
            elif k.startswith("user::"):
                user_asr_map[k[6:]] = v

    per_episode: List[Dict[str, Any]] = []
    for ep in episodes:
        eid = ep["episode_id"]
        fam = ep["family"]
        a1 = score_axis1_episode(ep)
        asr_hyp = asst_asr_map.get(eid, "")
        a2 = judge_semantic_axis2(chat_client, ep, asr_hyp)

        # Axis 3: Speech clarity & completeness
        asst_txt = (ep.get("assistant_text") or "").strip()
        if asst_txt and asr_hyp:
            align_cer: Optional[float] = round(float(zh_cer(asst_txt, asr_hyp)), 4)
        elif asst_txt and not run_stock_asr:
            align_cer = None
        else:
            align_cer = None
        early_trunc = detect_early_truncation(asst_txt, a1["spoken_chunks"])
        gibberish = detect_gibberish_or_drift(asst_txt, align_cer)
        rep_loop = bool(a2.get("repetition_loop")) or detect_repetition_loop(asst_txt)
        if align_cer is not None:
            a3_score = max(0.0, 1.0 - align_cer) * (0.6 if early_trunc else 1.0) * (0.2 if gibberish else 1.0)
        elif not asst_txt and fam in ("hard_noise_idle", "side_talk_readdress") and ep.get("expected_speak_after_chunk") is None:
            a3_score = 1.0
        elif not asst_txt:
            a3_score = 0.0
        else:
            a3_score = 0.8 * (0.6 if early_trunc else 1.0) * (0.2 if gibberish else 1.0)

        # Axis 4: User auditory fidelity proxy (ASR CER vs user_intent on spoken queries)
        u_asr_cer: Optional[float] = None
        if eid in user_asr_map and ep.get("user_spans"):
            ref_u = "".join(str(s[2]) for s in ep["user_spans"])
            if ref_u:
                u_asr_cer = round(float(zh_cer(ref_u, user_asr_map[eid])), 4)

        ep_rec: Dict[str, Any] = {
            "episode_id": eid,
            "family": fam,
            "topic": ep.get("topic", ""),
            "user_voice": ep.get("user_voice", ""),
            "user_intent": ep.get("user_intent", ""),
            "constraints": ep.get("constraints", []),
            "assistant_text": asst_txt,
            "assistant_asr_text": asr_hyp,
            "axis1": a1,
            "axis2": a2,
            "axis3": {
                "align_cer": align_cer,
                "early_truncation": early_trunc,
                "gibberish": gibberish,
                "repetition_loop": rep_loop,
                "axis3_score": round(float(a3_score), 4),
            },
            "axis4": {
                "user_asr_hyp": user_asr_map.get(eid, ""),
                "user_asr_cer": u_asr_cer,
            },
        }
        ep_rec["failure_kind"] = classify_episode_failure_kind(ep_rec)
        per_episode.append(ep_rec)

    # Aggregate 4-axis summary
    def _mean(vals: List[float]) -> Optional[float]:
        return round(float(sum(vals) / float(len(vals))), 4) if vals else None

    voiced_eps = [r for r in per_episode if not (r["family"] == "hard_noise_idle" or (r["family"] == "side_talk_readdress" and "纯旁白" in r["user_intent"]))]
    idle_rates = [r["axis1"]["idle_wait_false_speak"] for r in per_episode if r["axis1"]["idle_wait_false_speak"] is not None]
    st_rates = [r["axis1"]["side_talk_win_false_speak"] for r in per_episode if r["axis1"]["side_talk_win_false_speak"] is not None]
    hes_flags = [1.0 if r["axis1"]["hesitation_false_onset"] else 0.0 for r in per_episode if r["axis1"]["hesitation_false_onset"] is not None]
    bi_delays = [float(r["axis1"]["barge_in_yield_chunks"]) for r in per_episode if r["axis1"]["barge_in_yield_chunks"] is not None and r["axis1"]["barge_in_yield_chunks"] < 50]
    bi_missed_yield = sum(1 for r in per_episode if r["axis1"]["barge_in_yield_chunks"] == 99)
    bc_hits = sum(r["axis1"]["bc_span_hits"] for r in per_episode)
    bc_tot = sum(r["axis1"]["bc_span_total"] for r in per_episode)
    bc_overtalk = sum(r["axis1"]["bc_overtalk"] for r in per_episode)
    ttfas = [r["axis1"]["ttfa_ms"] for r in per_episode if r["axis1"]["ttfa_ms"] is not None]
    rtfs = [r["axis1"]["rtf_p95"] for r in per_episode]

    sem_scores = [r["axis2"]["semantic_score"] for r in voiced_eps]
    chr_scores = [r["axis2"]["constraint_hit_rate"] for r in voiced_eps]
    rep_count = sum(1 for r in voiced_eps if r["axis3"]["repetition_loop"])
    align_cers = [r["axis3"]["align_cer"] for r in voiced_eps if r["axis3"]["align_cer"] is not None]
    trunc_count = sum(1 for r in voiced_eps if r["axis3"]["early_truncation"])
    gibb_count = sum(1 for r in per_episode if r["axis3"]["gibberish"])
    u_cers = [r["axis4"]["user_asr_cer"] for r in per_episode if r["axis4"]["user_asr_cer"] is not None]

    axis1_mean = _mean([r["axis1"]["axis1_score"] for r in per_episode]) or 0.0
    axis2_mean = _mean(sem_scores) or 0.0
    axis3_mean = _mean([r["axis3"]["axis3_score"] for r in voiced_eps]) or 0.0
    axis4_score = round(max(0.0, 1.0 - ((sum(u_cers) / float(len(u_cers))) if u_cers else 0.08)), 4)
    judge_health = summarize_judge_health(per_episode)
    for w in judge_health["judge_drift_warnings"]:
        print(f"[Judge] {w}", flush=True)
    failure_taxonomy = summarize_failure_taxonomy(per_episode)

    summary = {
        "n_episodes": len(per_episode),
        "axis1_timing": {
            "score": axis1_mean,
            "idle_wait_false_speak_mean": _mean(idle_rates),
            "side_talk_win_false_speak_mean": _mean(st_rates),
            "hesitation_false_onset_rate": _mean(hes_flags),
            "barge_in_yield_chunks_mean": _mean(bi_delays),
            "barge_in_missed_yield_count": bi_missed_yield,
            "bc_span_hits": bc_hits,
            "bc_span_total": bc_tot,
            "bc_overtalk_total": bc_overtalk,
            "ttfa_ms_mean": _mean(ttfas),
            "rtf_p95_max": round(max(rtfs), 4) if rtfs else None,
        },
        "axis2_semantics": {
            "score": axis2_mean,
            "constraint_hit_rate_mean": _mean(chr_scores),
            "on_topic_rate": _mean([1.0 if r["axis2"]["on_topic"] else 0.0 for r in voiced_eps]),
            "repetition_loop_count": rep_count,
            "repetition_loop_rate": round(rep_count / float(max(1, len(voiced_eps))), 4),
            **judge_health,
        },
        "axis3_clarity": {
            "score": axis3_mean,
            "align_cer_mean": _mean(align_cers),
            "early_truncation_count": trunc_count,
            "gibberish_count": gibb_count,
        },
        "axis4_auditory": {
            "score": axis4_score,
            "user_asr_cer_mean": _mean(u_cers),
        },
        "failure_taxonomy": failure_taxonomy,
        **judge_health,
        "composite_4axis": round(0.30 * axis1_mean + 0.35 * axis2_mean + 0.25 * axis3_mean + 0.10 * axis4_score, 4),
    }

    # Build ranked failure clusters
    clusters = build_failure_clusters(per_episode, summary, mode=mode)
    result = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "failure_clusters": clusters["clusters"],
        "phases_to_trigger": clusters["phases_to_trigger"],
        "per_episode": per_episode,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "failure_clusters.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def build_failure_clusters(
    per_episode: Sequence[Dict[str, Any]],
    summary: Dict[str, Any],
    *,
    mode: str = "full",
) -> Dict[str, Any]:
    """Cluster episode failures by root cause and decide which decoupled phases (A/B/C) to trigger."""
    clusters: List[Dict[str, Any]] = []

    def _add(cid: str, axis: str, phase: str, eps: List[Dict[str, Any]], severity: float, desc: str) -> None:
        if not eps and severity <= 0.0:
            return
        if cid in _DETERMINISTIC_CLUSTER_IDS:
            ep_kinds = [FAILURE_KIND_DETERMINISTIC_ERROR for _ in eps]
            det_count = len(eps)
            sil_count = 0
            primary_kind = FAILURE_KIND_DETERMINISTIC_ERROR
        else:
            ep_kinds = [
                (e.get("failure_kind") or classify_episode_failure_kind(e) or FAILURE_KIND_SILENT_WRONG_ANSWER)
                for e in eps
            ]
            det_count = sum(1 for k in ep_kinds if k == FAILURE_KIND_DETERMINISTIC_ERROR)
            sil_count = len(ep_kinds) - det_count
            primary_kind = (
                FAILURE_KIND_DETERMINISTIC_ERROR
                if det_count > sil_count
                else FAILURE_KIND_SILENT_WRONG_ANSWER
            )
        clusters.append({
            "cluster_id": cid,
            "axis": axis,
            "target_phase": phase,
            "failure_kind": primary_kind,
            "deterministic_errors": det_count,
            "silent_wrong_answers": sil_count,
            "count": len(eps),
            "severity": round(float(severity), 4),
            "description": desc,
            "example_episodes": [
                {
                    "episode_id": e["episode_id"],
                    "family": e["family"],
                    "topic": e["topic"],
                    "failure_kind": ek,
                    "diagnosis": e["axis2"].get("off_topic_diagnosis", ""),
                    "align_cer": e["axis3"].get("align_cer"),
                }
                for e, ek in list(zip(eps, ep_kinds))[:5]
            ],
        })

    # Backbone / Semantic clusters (Phase A)
    sem_fail = [
        r for r in per_episode
        if r["family"] != "hard_noise_idle"
        and "纯旁白" not in r["user_intent"]
        and (r["axis2"]["semantic_score"] < 0.70 or r["axis2"]["constraint_hit_rate"] < 0.67 or not r["axis2"]["on_topic"])
    ]
    if sem_fail:
        sev = min(1.0, 0.35 + 0.65 * (len(sem_fail) / float(max(1, len(per_episode)))) + (1.0 - summary["axis2_semantics"]["score"]) * 0.4)
        _add(
            "multi_constraint_semantic_drop",
            "axis2_semantics",
            "phase_a",
            sem_fail,
            sev,
            f"多约束语义遵循或切题不足（{len(sem_fail)} 条得分 <0.70，均值 {summary['axis2_semantics']['score']:.3f}）",
        )

    rep_fail = [r for r in per_episode if r["axis3"]["repetition_loop"]]
    if rep_fail:
        _add(
            "phrase_repetition_loop",
            "axis2_semantics",
            "phase_a",
            rep_fail,
            min(1.0, 0.40 + 0.15 * len(rep_fail)),
            f"回答出现短语复读循环（{len(rep_fail)} 条）",
        )

    # Clarity / DepthDecoder clusters (Phase B)
    cer_fail = [r for r in per_episode if r["axis3"]["align_cer"] is not None and r["axis3"]["align_cer"] > 0.26]
    if cer_fail:
        mean_cer = summary["axis3_clarity"]["align_cer_mean"] or 0.3
        _add(
            "speech_clarity_align_cer",
            "axis3_clarity",
            "phase_b",
            cer_fail,
            min(1.0, 0.30 + mean_cer),
            f"发声回转 align_cer 偏高（{len(cer_fail)} 条 >0.26，均值 {mean_cer:.3f}）",
        )

    trunc_fail = [r for r in per_episode if r["axis3"]["early_truncation"]]
    if trunc_fail:
        _add(
            "speech_early_truncation",
            "axis3_clarity",
            "phase_b",
            trunc_fail,
            min(1.0, 0.30 + 0.12 * len(trunc_fail)),
            f"发声或文本句尾早停截断（{len(trunc_fail)} 条）",
        )

    # Timing / Gate clusters (Phase C)
    hes_fail = [r for r in per_episode if r["axis1"]["hesitation_false_onset"]]
    if hes_fail:
        _add(
            "hesitation_premature_onset",
            "axis1_timing",
            "phase_c",
            hes_fail,
            min(1.0, 0.45 + 0.18 * len(hes_fail)),
            f"犹豫停顿期误抢话（{len(hes_fail)} 条触发 SPEAK_ONSET）",
        )

    st_fail = [
        r for r in per_episode
        if (r["axis1"]["side_talk_win_false_speak"] is not None and r["axis1"]["side_talk_win_false_speak"] > 0.02)
        or (r["family"] == "side_talk_readdress" and r["axis1"]["missed_expected_reply"])
    ]
    if st_fail:
        _add(
            "side_talk_leak_or_miss",
            "axis1_timing",
            "phase_c",
            st_fail,
            min(1.0, 0.45 + 0.20 * len(st_fail)),
            f"旁白窗口误开口或旁白转正答漏答（{len(st_fail)} 条）",
        )

    bi_fail = [
        r for r in per_episode
        if r["family"] == "dynamic_barge_in"
        and (
            (r["axis1"]["barge_in_yield_chunks"] is not None and r["axis1"]["barge_in_yield_chunks"] > 2)
            or r["axis1"]["missed_expected_reply"]
        )
    ]
    if bi_fail:
        _add(
            "barge_in_slow_yield_or_recovery",
            "axis1_timing",
            "phase_c",
            bi_fail,
            min(1.0, 0.45 + 0.18 * len(bi_fail)),
            f"动态打断退让偏慢或打断后未顺畅续答（{len(bi_fail)} 条）",
        )

    bc_fail = [
        r for r in per_episode
        if r["family"] == "long_narrative_bc"
        and (r["axis1"]["bc_overtalk"] > 0 or r["axis1"]["bc_span_hits"] < r["axis1"]["bc_span_total"])
    ]
    if bc_fail:
        _add(
            "narrative_bc_miss_or_overtalk",
            "axis1_timing",
            "phase_c",
            bc_fail,
            min(1.0, 0.35 + 0.15 * len(bc_fail)),
            f"长叙事中段应和漏触或抢话（{len(bc_fail)} 条）",
        )

    idle_fail = [
        r for r in per_episode
        if r["axis1"]["idle_wait_false_speak"] is not None and r["axis1"]["idle_wait_false_speak"] > 0.0
    ]
    if idle_fail:
        _add(
            "hard_noise_false_speak",
            "axis1_timing",
            "phase_c",
            idle_fail,
            min(1.0, 0.55 + 0.20 * len(idle_fail)),
            f"强底噪/环境杂音出现幻听误开口（{len(idle_fail)} 条）",
        )

    asr_fail = [r for r in per_episode if r["axis4"]["user_asr_cer"] is not None and r["axis4"]["user_asr_cer"] > 0.18]
    if asr_fail:
        _add(
            "auditory_asr_drift",
            "axis4_auditory",
            "phase_a",
            asr_fail,
            min(1.0, 0.30 + 0.12 * len(asr_fail)),
            f"用户语音听写 CER 偏高（{len(asr_fail)} 条 >0.18）",
        )

    clusters.sort(key=lambda c: (-c["severity"], -c["count"]))

    # Automatic phase trigger policy (respecting decoupled sync invariant: A -> B -> C!)
    has_a = any(c["target_phase"] == "phase_a" for c in clusters)
    has_b = any(c["target_phase"] == "phase_b" for c in clusters)
    has_c = any(c["target_phase"] == "phase_c" for c in clusters)

    if mode == "gates-only":
        trig_a, trig_b, trig_c = False, False, True
        reason = "mode=gates-only: 冻结主干，仅重训 P1aGatesV2"
    elif mode == "backbone-only":
        trig_a = True
        trig_b = True  # Always re-align DepthDecoder when LM changes!
        trig_c = True  # Always sync P1aGatesV2 when backbone changes!
        reason = "mode=backbone-only: 执行 Phase A+B 并在新主干上同步 Phase C 门控防隐态错位"
    else:
        trig_a = has_a or (summary["axis2_semantics"]["score"] < 0.85)
        trig_b = trig_a or has_b or ((summary["axis3_clarity"]["align_cer_mean"] or 0.0) > 0.24)
        trig_c = trig_a or trig_b or has_c
        reason = (
            f"自动路由：Phase A={trig_a} (语义={summary['axis2_semantics']['score']:.3f}), "
            f"Phase B={trig_b} (防隐态错位/align_cer={summary['axis3_clarity']['align_cer_mean']}), "
            f"Phase C={trig_c} (门控与新主干100%同步)"
        )

    return {
        "clusters": clusters,
        "phases_to_trigger": {
            "phase_a": bool(trig_a),
            "phase_b": bool(trig_b),
            "phase_c": bool(trig_c),
            "routing_reason": reason,
        },
    }
