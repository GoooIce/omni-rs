#!/usr/bin/env python3
"""Debiased multimodal `THX-02` pairwise acoustic gate via Magpie `POST /v1/systemone`.

Deep-module invariants:
  - Strictly anonymous (`opt_1` vs `opt_2`): arm names, model IDs, and TTFA/RTF
    latency fields are NEVER passed to the judge.
  - Mandatory bidirectional swap debiasing: every pair is evaluated twice
    (`(cand=opt_1, champ=opt_2)` and `(champ=opt_1, cand=opt_2)`) and averaged
    to eliminate position bias.
  - Explicit 0-based -> 1..5 score calibration (`score_1_5 = raw_score + 1.0`).
  - Honest health & comparability tracking (`ok | degraded | unavailable`):
    when the judge fails or times out, `comparable=False` and `passed=False`
    are returned explicitly (never fabricating a pass).
  - Clean HTTP transport adapter seam (`SystemOneTransport`) for 100% pure
    in-memory unit testing without network calls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

try:
    from .dsp_prosody_audit import (
        AcousticAuditMetrics,
        WavSource,
        audit_wav_prosody,
        render_pairwise_spectrogram_png,
    )
except ImportError:
    from dsp_prosody_audit import (
        AcousticAuditMetrics,
        WavSource,
        audit_wav_prosody,
        render_pairwise_spectrogram_png,
    )

DEFAULT_SYSTEMONE_URL = "http://127.0.0.1:3425/v1/systemone"
DEFAULT_THX02_MODEL = "devnas/spark-thx02/THX-02"

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))

# Leakage guard: these tokens/keys must NEVER appear in the anonymous state sent to THX-02
_FORBIDDEN_STATE_KEYS = frozenset({
    "arm",
    "arm_name",
    "candidate",
    "champion",
    "model_name",
    "ttfa",
    "ttfa_ms",
    "ttfa_first_audio_ms",
    "rtf",
    "rtf_p95",
    "wall_seconds",
    "latency_ms",
})

_CONTINUITY_CRITERIA: Tuple[str, ...] = (
    "1: severe cross-clause breaks, digital zero-gaps, or jarring loudness/pitch jumps",
    "2: noticeable seam discontinuities or abrupt energy/pitch shifts between clauses",
    "3: acceptable continuity with minor audible clause boundaries",
    "4: smooth cross-clause flow with only subtle boundary transitions",
    "5: seamless continuous prosody with zero artificial splice artifacts",
)

_NATURALNESS_CRITERIA: Tuple[str, ...] = (
    "1: robotic, fragmented pacing with awkward pauses or truncated ending",
    "2: stiff or uneven rhythm with unnatural pauses or loudness drift",
    "3: moderately natural speech with minor pacing or intonation stiffness",
    "4: natural conversational rhythm, balanced pauses, and expressive intonation",
    "5: highly natural, human-like spoken delivery with effortless phrasing",
)

# Transport seam: (url, request_payload, timeout_s) -> (http_status, response_json, latency_ms)
SystemOneTransport = Callable[[str, Dict[str, Any], float], Tuple[int, Dict[str, Any], float]]


@dataclass(frozen=True)
class AudioPairInput:
    """One anonymous `(candidate, champion)` audio pair to judge."""

    pair_id: str
    cand_wav: WavSource
    champ_wav: WavSource
    text: Optional[str] = None
    cand_sr: Optional[int] = None
    champ_sr: Optional[int] = None
    cand_metrics: Optional[AcousticAuditMetrics] = None
    champ_metrics: Optional[AcousticAuditMetrics] = None


@dataclass(frozen=True)
class Thx02GateThresholds:
    """Immutable decision thresholds for debiased `THX-02` multimodal audio gating."""

    max_cont_drop: float = 0.20
    min_cont_win_rate: float = 0.40
    max_nat_drop: float = 0.20
    min_nat_win_rate: float = 0.40


DEFAULT_THX02_THRESHOLDS = Thx02GateThresholds()


@dataclass
class Thx02GateVerdict:
    """Aggregated debiased verdict from `devnas/spark-thx02/THX-02`."""

    status: str  # "ok" | "degraded" | "unavailable"
    comparable: bool
    passed: bool
    model: str
    n_pairs_total: int
    n_pairs_valid: int
    cand_cont_mean: float
    champ_cont_mean: float
    delta_cont: float
    cand_cont_win_rate: float
    cand_nat_mean: float
    champ_nat_mean: float
    delta_nat: float
    cand_nat_win_rate: float
    mean_latency_ms: float
    reasons: List[str] = field(default_factory=list)
    per_pair: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_systemone_transport(
    url: str,
    payload: Dict[str, Any],
    timeout_s: float,
) -> Tuple[int, Dict[str, Any], float]:
    """Default local HTTP transport for Magpie `POST /v1/systemone` (proxy-bypassed)."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            body = json.loads(resp.read().decode("utf-8"))
        latency_ms = float(body.get("latency_ms", (time.perf_counter() - t0) * 1000.0))
        return status, body, latency_ms
    except HTTPError as e:
        raw_err = ""
        try:
            raw_err = e.read().decode("utf-8", "ignore")
        except Exception:
            pass
        raise RuntimeError(f"systemone_http_{e.code}: {raw_err[:240]}") from e
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
        raise RuntimeError(f"systemone_transport_error: {e}") from e


def _neutral_acoustic_summary(metrics: AcousticAuditMetrics) -> Dict[str, Any]:
    """Compact anonymous acoustic profile (strictly zero arm/latency leakage)."""
    return {
        "dur_s": metrics.dur_s,
        "voiced_ratio": metrics.voiced_ratio,
        "n_segs": metrics.n_segs,
        "n_pauses": metrics.n_pauses,
        "pause_mean_ms": metrics.pause_mean_ms,
        "pause_cv": metrics.pause_cv,
        "zero_gap_count": metrics.zero_gap_count,
        "zero_gap_total_ms": metrics.zero_gap_total_ms,
        "seg_rms_std_db": metrics.seg_rms_std_db,
        "seam_edge_drms_db": metrics.seam_edge_drms_db,
        "seam_df0_mean_st": metrics.seam_df0_mean_st,
        "seam_spec_l2": metrics.seam_spec_l2,
        "dyn_range_db": metrics.dyn_range_db,
        "tail_50ms_db": metrics.tail_50ms_db,
        "tail_cutoff": metrics.tail_cutoff,
        "clipping": metrics.clipping,
    }


def _assert_anonymous_payload(payload: Mapping[str, Any]) -> None:
    """Enforce zero arm-name or latency-field leakage in the judge request state."""
    state = payload.get("state")
    if not isinstance(state, Mapping):
        raise ValueError("systemone payload missing dict 'state'")

    def _walk(obj: Any) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                kl = str(k).strip().lower()
                if kl in _FORBIDDEN_STATE_KEYS:
                    raise ValueError(f"Forbidden non-anonymous field {k!r} in THX-02 state")
                _walk(v)
        elif isinstance(obj, list):
            for elem in obj:
                _walk(elem)

    _walk(state)


def build_thx02_pairwise_request(
    opt_1_metrics: AcousticAuditMetrics,
    opt_2_metrics: AcousticAuditMetrics,
    spectrogram_data_uri: str,
    *,
    model: str = DEFAULT_THX02_MODEL,
    text: Optional[str] = None,
) -> Dict[str, Any]:
    """Build strictly anonymous `POST /v1/systemone` multimodal pairwise judge payload."""
    state: Dict[str, Any] = {
        "task": (
            "Blind pairwise audio prosody and seam-continuity audit. "
            "Top spectrogram row is opt_1; bottom row is opt_2. "
            "Yellow curves show RMS loudness; red vertical bars highlight >=30ms digital zero-gaps."
        ),
        "spectrogram": {"type": "image", "data": spectrogram_data_uri},
        "opt_1": _neutral_acoustic_summary(opt_1_metrics),
        "opt_2": _neutral_acoustic_summary(opt_2_metrics),
    }
    if text:
        state["utterance_text"] = str(text).strip()[:200]

    payload: Dict[str, Any] = {
        "model": model,
        "state": state,
        "questions": {
            "continuity_choice": {
                "type": "choice",
                "instructions": (
                    "Choose whether opt_1 or opt_2 has smoother cross-clause continuity "
                    "with fewer splice seams, zero-gaps, and loudness/pitch discontinuities."
                ),
                "criteria": {
                    "opt_1": "opt_1 has smoother cross-clause continuity and fewer seam artifacts than opt_2",
                    "opt_2": "opt_2 has smoother cross-clause continuity and fewer seam artifacts than opt_1",
                },
            },
            "naturalness_choice": {
                "type": "choice",
                "instructions": (
                    "Choose whether opt_1 or opt_2 sounds more natural in spoken rhythm, "
                    "pause balance, intonation dynamics, and clean sentence ending."
                ),
                "criteria": {
                    "opt_1": "opt_1 has more natural conversational pacing and prosody than opt_2",
                    "opt_2": "opt_2 has more natural conversational pacing and prosody than opt_1",
                },
            },
            "opt_1_continuity": {
                "type": "score",
                "instructions": "Rate opt_1 cross-clause continuity and seam smoothness (1=worst, 5=best).",
                "criteria": list(_CONTINUITY_CRITERIA),
            },
            "opt_2_continuity": {
                "type": "score",
                "instructions": "Rate opt_2 cross-clause continuity and seam smoothness (1=worst, 5=best).",
                "criteria": list(_CONTINUITY_CRITERIA),
            },
            "opt_1_naturalness": {
                "type": "score",
                "instructions": "Rate opt_1 spoken naturalness, pause balance, and cadence (1=worst, 5=best).",
                "criteria": list(_NATURALNESS_CRITERIA),
            },
            "opt_2_naturalness": {
                "type": "score",
                "instructions": "Rate opt_2 spoken naturalness, pause balance, and cadence (1=worst, 5=best).",
                "criteria": list(_NATURALNESS_CRITERIA),
            },
        },
    }
    _assert_anonymous_payload(payload)
    return payload


def _decode_choice_opt1_prob(answer: Mapping[str, Any], q_name: str) -> float:
    """Decode `P(opt_1)` from a `type='choice'` answer."""
    probs = answer.get("probabilities")
    if isinstance(probs, Mapping) and ("opt_1" in probs or "opt_2" in probs):
        p1 = float(probs.get("opt_1", 0.0))
        p2 = float(probs.get("opt_2", 0.0))
        total = p1 + p2
        if total > 1e-12:
            return max(0.0, min(1.0, p1 / total))
    choice = str(answer.get("choice") or "").strip().lower()
    if choice == "opt_1":
        return 1.0
    if choice == "opt_2":
        return 0.0
    raise ValueError(f"Invalid choice answer for {q_name!r}: {answer!r}")


def _decode_score_1_5(answer: Mapping[str, Any], q_name: str) -> float:
    """Decode a 0-based Magpie System One score (`0..4`) into calibrated 1..5 scale (`raw + 1.0`)."""
    raw_val = answer.get("score")
    if raw_val is not None:
        raw_f = float(raw_val)
    else:
        probs = answer.get("probabilities")
        if not isinstance(probs, Mapping) or not probs:
            raise ValueError(f"Score answer for {q_name!r} missing 'score' and 'probabilities'")
        num = 0.0
        den = 0.0
        for k, v in probs.items():
            p = float(v)
            num += float(int(k)) * p
            den += p
        if den <= 1e-12:
            raise ValueError(f"Score answer for {q_name!r} has zero probability mass")
        raw_f = num / den

    # Critical calibration: System One score criteria are 0-indexed (0..4) -> +1.0 gives 1..5
    calibrated = raw_f + 1.0
    return max(1.0, min(5.0, calibrated))


def _parse_single_pass_response(body: Mapping[str, Any]) -> Dict[str, float]:
    answers = body.get("answers")
    if not isinstance(answers, Mapping):
        raise ValueError("systemone response missing 'answers' dict")
    req_keys = (
        "continuity_choice",
        "naturalness_choice",
        "opt_1_continuity",
        "opt_2_continuity",
        "opt_1_naturalness",
        "opt_2_naturalness",
    )
    for k in req_keys:
        if k not in answers or not isinstance(answers[k], Mapping):
            raise ValueError(f"systemone response missing answer '{k}'")

    return {
        "p_opt1_cont": _decode_choice_opt1_prob(answers["continuity_choice"], "continuity_choice"),
        "p_opt1_nat": _decode_choice_opt1_prob(answers["naturalness_choice"], "naturalness_choice"),
        "opt1_cont": _decode_score_1_5(answers["opt_1_continuity"], "opt_1_continuity"),
        "opt2_cont": _decode_score_1_5(answers["opt_2_continuity"], "opt_2_continuity"),
        "opt1_nat": _decode_score_1_5(answers["opt_1_naturalness"], "opt_1_naturalness"),
        "opt2_nat": _decode_score_1_5(answers["opt_2_naturalness"], "opt_2_naturalness"),
    }


def _win_credit(prob: float) -> float:
    if prob > 0.5 + 1e-6:
        return 1.0
    if prob < 0.5 - 1e-6:
        return 0.0
    return 0.5


def evaluate_thx02_audio_gate(
    pairs: Sequence[AudioPairInput],
    *,
    endpoint: str = DEFAULT_SYSTEMONE_URL,
    model: str = DEFAULT_THX02_MODEL,
    timeout_s: float = 45.0,
    thresholds: Thx02GateThresholds = DEFAULT_THX02_THRESHOLDS,
    transport: Optional[SystemOneTransport] = None,
) -> Thx02GateVerdict:
    """Run bidirectional swap-debiased `THX-02` multimodal evaluation across all audio pairs."""
    n_total = len(pairs)
    if n_total == 0:
        return Thx02GateVerdict(
            status="unavailable",
            comparable=False,
            passed=False,
            model=model,
            n_pairs_total=0,
            n_pairs_valid=0,
            cand_cont_mean=0.0,
            champ_cont_mean=0.0,
            delta_cont=0.0,
            cand_cont_win_rate=0.0,
            cand_nat_mean=0.0,
            champ_nat_mean=0.0,
            delta_nat=0.0,
            cand_nat_win_rate=0.0,
            mean_latency_ms=0.0,
            reasons=["thx02_unavailable: no audio pairs provided"],
            per_pair=[],
        )

    call_transport = transport or default_systemone_transport
    per_pair: List[Dict[str, Any]] = []
    latencies: List[float] = []
    errors: List[str] = []

    for pair in pairs:
        try:
            cand_m = pair.cand_metrics or audit_wav_prosody(
                pair.cand_wav, sample_rate=pair.cand_sr, text=pair.text
            )
            champ_m = pair.champ_metrics or audit_wav_prosody(
                pair.champ_wav, sample_rate=pair.champ_sr, text=pair.text
            )

            # Forward pass: opt_1 = candidate, opt_2 = champion
            png_fwd = render_pairwise_spectrogram_png(
                pair.cand_wav,
                pair.champ_wav,
                sample_rate_a=pair.cand_sr,
                sample_rate_b=pair.champ_sr,
            )
            req_fwd = build_thx02_pairwise_request(
                cand_m, champ_m, png_fwd, model=model, text=pair.text
            )
            st_fwd, body_fwd, lat_fwd = call_transport(endpoint, req_fwd, timeout_s)
            if st_fwd != 200:
                raise RuntimeError(f"forward pass HTTP {st_fwd}")
            fwd = _parse_single_pass_response(body_fwd)
            latencies.append(float(lat_fwd))

            # Reverse pass: opt_1 = champion, opt_2 = candidate (mandatory swap debiasing)
            png_rev = render_pairwise_spectrogram_png(
                pair.champ_wav,
                pair.cand_wav,
                sample_rate_a=pair.champ_sr,
                sample_rate_b=pair.cand_sr,
            )
            req_rev = build_thx02_pairwise_request(
                champ_m, cand_m, png_rev, model=model, text=pair.text
            )
            st_rev, body_rev, lat_rev = call_transport(endpoint, req_rev, timeout_s)
            if st_rev != 200:
                raise RuntimeError(f"reverse pass HTTP {st_rev}")
            rev = _parse_single_pass_response(body_rev)
            latencies.append(float(lat_rev))

            # Debiased candidate/champion averages
            cand_cont = 0.5 * (fwd["opt1_cont"] + rev["opt2_cont"])
            champ_cont = 0.5 * (fwd["opt2_cont"] + rev["opt1_cont"])
            p_cand_cont = 0.5 * (fwd["p_opt1_cont"] + (1.0 - rev["p_opt1_cont"]))

            cand_nat = 0.5 * (fwd["opt1_nat"] + rev["opt2_nat"])
            champ_nat = 0.5 * (fwd["opt2_nat"] + rev["opt1_nat"])
            p_cand_nat = 0.5 * (fwd["p_opt1_nat"] + (1.0 - rev["p_opt1_nat"]))

            per_pair.append({
                "pair_id": pair.pair_id,
                "status": "ok",
                "cand_cont": round(cand_cont, 4),
                "champ_cont": round(champ_cont, 4),
                "delta_cont": round(cand_cont - champ_cont, 4),
                "p_cand_cont": round(p_cand_cont, 4),
                "cont_win_credit": _win_credit(p_cand_cont),
                "cand_nat": round(cand_nat, 4),
                "champ_nat": round(champ_nat, 4),
                "delta_nat": round(cand_nat - champ_nat, 4),
                "p_cand_nat": round(p_cand_nat, 4),
                "nat_win_credit": _win_credit(p_cand_nat),
                "forward": {k: round(v, 4) for k, v in fwd.items()},
                "reverse": {k: round(v, 4) for k, v in rev.items()},
                "latency_ms": round(float(lat_fwd) + float(lat_rev), 2),
            })
        except Exception as e:
            err_msg = f"pair={pair.pair_id}: {e}"
            errors.append(err_msg)
            per_pair.append({
                "pair_id": pair.pair_id,
                "status": "error",
                "error": str(e),
            })

    valid_rows = [r for r in per_pair if r.get("status") == "ok"]
    n_valid = len(valid_rows)
    mean_lat = round(sum(latencies) / float(len(latencies)), 2) if latencies else 0.0

    if n_valid == 0:
        return Thx02GateVerdict(
            status="unavailable",
            comparable=False,
            passed=False,
            model=model,
            n_pairs_total=n_total,
            n_pairs_valid=0,
            cand_cont_mean=0.0,
            champ_cont_mean=0.0,
            delta_cont=0.0,
            cand_cont_win_rate=0.0,
            cand_nat_mean=0.0,
            champ_nat_mean=0.0,
            delta_nat=0.0,
            cand_nat_win_rate=0.0,
            mean_latency_ms=mean_lat,
            reasons=[f"thx02_unavailable: all {n_total} pair(s) failed"] + errors[:4],
            per_pair=per_pair,
        )

    cand_cont_mean = round(sum(r["cand_cont"] for r in valid_rows) / float(n_valid), 4)
    champ_cont_mean = round(sum(r["champ_cont"] for r in valid_rows) / float(n_valid), 4)
    delta_cont = round(cand_cont_mean - champ_cont_mean, 4)
    cand_cont_win_rate = round(sum(r["cont_win_credit"] for r in valid_rows) / float(n_valid), 4)

    cand_nat_mean = round(sum(r["cand_nat"] for r in valid_rows) / float(n_valid), 4)
    champ_nat_mean = round(sum(r["champ_nat"] for r in valid_rows) / float(n_valid), 4)
    delta_nat = round(cand_nat_mean - champ_nat_mean, 4)
    cand_nat_win_rate = round(sum(r["nat_win_credit"] for r in valid_rows) / float(n_valid), 4)

    if n_valid < n_total:
        return Thx02GateVerdict(
            status="degraded",
            comparable=False,
            passed=False,
            model=model,
            n_pairs_total=n_total,
            n_pairs_valid=n_valid,
            cand_cont_mean=cand_cont_mean,
            champ_cont_mean=champ_cont_mean,
            delta_cont=delta_cont,
            cand_cont_win_rate=cand_cont_win_rate,
            cand_nat_mean=cand_nat_mean,
            champ_nat_mean=champ_nat_mean,
            delta_nat=delta_nat,
            cand_nat_win_rate=cand_nat_win_rate,
            mean_latency_ms=mean_lat,
            reasons=[f"thx02_degraded: only {n_valid}/{n_total} pairs succeeded; non-comparable"] + errors[:4],
            per_pair=per_pair,
        )

    reasons: List[str] = []
    if delta_cont < -thresholds.max_cont_drop - 1e-9:
        reasons.append(
            f"thx02_continuity_regression: delta_cont={delta_cont:+.4f} < -{thresholds.max_cont_drop:.2f}"
        )
    if cand_cont_win_rate < thresholds.min_cont_win_rate - 1e-9:
        reasons.append(
            f"thx02_continuity_win_rate: {cand_cont_win_rate:.4f} < {thresholds.min_cont_win_rate:.2f}"
        )
    if delta_nat < -thresholds.max_nat_drop - 1e-9:
        reasons.append(
            f"thx02_naturalness_regression: delta_nat={delta_nat:+.4f} < -{thresholds.max_nat_drop:.2f}"
        )
    if cand_nat_win_rate < thresholds.min_nat_win_rate - 1e-9:
        reasons.append(
            f"thx02_naturalness_win_rate: {cand_nat_win_rate:.4f} < {thresholds.min_nat_win_rate:.2f}"
        )

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"thx02_ok: cont {champ_cont_mean:.3f}->{cand_cont_mean:.3f} ({delta_cont:+.3f}, "
            f"win={cand_cont_win_rate:.2%}), nat {champ_nat_mean:.3f}->{cand_nat_mean:.3f} "
            f"({delta_nat:+.3f}, win={cand_nat_win_rate:.2%})."
        )

    return Thx02GateVerdict(
        status="ok",
        comparable=True,
        passed=passed,
        model=model,
        n_pairs_total=n_total,
        n_pairs_valid=n_valid,
        cand_cont_mean=cand_cont_mean,
        champ_cont_mean=champ_cont_mean,
        delta_cont=delta_cont,
        cand_cont_win_rate=cand_cont_win_rate,
        cand_nat_mean=cand_nat_mean,
        champ_nat_mean=champ_nat_mean,
        delta_nat=delta_nat,
        cand_nat_win_rate=cand_nat_win_rate,
        mean_latency_ms=mean_lat,
        reasons=reasons,
        per_pair=per_pair,
    )
