#!/usr/bin/env python3
"""Deterministic DSP prosody, seam-continuity, and spectrogram audit deep module.

Designed for zero external fragility across any local Python 3.9+ environment:
  - Uses vectorized `numpy` when installed for millisecond-speed DSP & rendering.
  - Falls back cleanly to a pure Python stdlib implementation (`array`, `math`,
    `cmath`, `wave`, `zlib`, `struct`) when `numpy` / `scipy` / `PIL` are absent,
    guaranteeing 100% portability under bare stdlib `scripts/check.py` runners.
"""

from __future__ import annotations

from array import array
import base64
import cmath
from dataclasses import asdict, dataclass
import io
import math
from pathlib import Path
import re
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import wave
import zlib

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - exercised under stdlib-only Python runners
    np = None  # type: ignore

try:
    from PIL import Image as _PILImage  # type: ignore
except ImportError:  # pragma: no cover - exercised explicitly via stdlib encoder tests
    _PILImage = None

_VISIBLE_CHAR_RE = re.compile(r"[^\s，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】\-—…~～]")
_EPS = 1e-12
_ZERO_GAP_ABS_THRESH = 1e-6
_ZERO_GAP_MIN_MS = 30.0
_TAIL_WINDOW_MS = 50.0
_TAIL_CUTOFF_DBFS = -45.0
_CLIPPING_PEAK_THRESH = 0.99

# Compact 5x7 pixel glyphs for anonymous spectrogram row labels ("OPT 1" / "OPT 2")
_BITMAP_FONT_5X7: Dict[str, Tuple[str, ...]] = {
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}

_LUT_STOPS_X: Tuple[float, ...] = (0.0, 0.25, 0.55, 0.80, 1.0)
_LUT_STOPS_RGB: Tuple[Tuple[float, float, float], ...] = (
    (12.0, 14.0, 28.0),
    (24.0, 68.0, 118.0),
    (42.0, 152.0, 148.0),
    (236.0, 168.0, 52.0),
    (252.0, 245.0, 210.0),
)


def _build_colormap_table() -> List[Tuple[int, int, int]]:
    table: List[Tuple[int, int, int]] = []
    for i in range(256):
        x = i / 255.0
        seg = 0
        while seg < len(_LUT_STOPS_X) - 2 and x > _LUT_STOPS_X[seg + 1]:
            seg += 1
        x0, x1 = _LUT_STOPS_X[seg], _LUT_STOPS_X[seg + 1]
        t = (x - x0) / max(1e-9, x1 - x0)
        c0, c1 = _LUT_STOPS_RGB[seg], _LUT_STOPS_RGB[seg + 1]
        rgb = tuple(int(max(0, min(255, round(c0[k] + t * (c1[k] - c0[k]))))) for k in range(3))
        table.append(rgb)  # type: ignore[arg-type]
    return table


_LUT_LIST: List[Tuple[int, int, int]] = _build_colormap_table()
_LUT_NP = np.array(_LUT_LIST, dtype=np.uint8) if np is not None else None


@dataclass(frozen=True)
class AcousticAuditMetrics:
    """Structured deterministic prosody, seam-continuity, and audio-integrity metrics."""

    dur_s: float
    chars_per_sec: Optional[float]
    voiced_ratio: float
    n_segs: int
    n_pauses: int
    pause_mean_ms: float
    pause_cv: float
    zero_gap_count: int
    zero_gap_total_ms: float
    seg_rms_std_db: float
    seam_body_drms_db: float
    seam_edge_drms_db: float
    seam_edge_drms_max_db: float
    f0_med_hz: float
    f0_iqr_st: float
    onset_f0_reset_st: float
    final_drop_ratio: float
    seam_df0_mean_st: float
    seam_df0_med_st: float
    seam_spec_l2: float
    dyn_range_db: float
    tail_50ms_db: float
    tail_cutoff: bool
    clipping: bool
    peak_abs: float = 0.0
    sample_rate: int = 24000

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DspGuardrailThresholds:
    """Immutable hard-floor thresholds for deterministic DSP acoustic guardrails."""

    max_clipping_count: int = 0
    max_tail_cutoff_count: int = 0
    max_zero_gap_regression: int = 0
    max_zero_gap_abs_no_champ: int = 0
    max_seg_rms_std_db: float = 1.60
    max_seg_rms_std_regression_db: float = 0.60
    max_pause_cv: float = 0.60
    max_pause_cv_regression: float = 0.20


DEFAULT_DSP_GUARDRAIL_THRESHOLDS = DspGuardrailThresholds()

WavSource = Union[Path, str, Sequence[float], Any]


def _parse_riff_wav_raw(path: Path) -> Tuple[int, int, int, int, bytes]:
    """Parse RIFF/WAVE supporting both PCM (`fmt=1`) and IEEE float (`fmt=3`, e.g. Rust `eval-p1a`)."""
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"Not a RIFF/WAVE file: {path}")
    pos = 12
    fmt_tag: Optional[int] = None
    n_channels = 0
    sr = 0
    bits_per_sample = 0
    pcm_bytes = b""
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        pos += 8
        chunk = data[pos : pos + chunk_size]
        pos += chunk_size + (chunk_size & 1)
        if chunk_id == b"fmt " and len(chunk) >= 16:
            fmt_tag, n_channels, sr, _, _, bits_per_sample = struct.unpack_from("<HHIIHH", chunk, 0)
        elif chunk_id == b"data":
            pcm_bytes = chunk
            break
    if fmt_tag is None or n_channels <= 0 or sr <= 0:
        raise ValueError(f"Malformed WAV header in {path}")
    return fmt_tag, n_channels, sr, bits_per_sample, pcm_bytes


def _load_wav_samples_stdlib(
    wav_source: WavSource,
    *,
    sample_rate: Optional[int] = None,
) -> Tuple[List[float], int]:
    if not isinstance(wav_source, (Path, str)):
        sr = int(sample_rate or 24000)
        if sr <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sr}")
        return [float(x) for x in wav_source], sr

    path = Path(wav_source)
    fmt_tag, n_channels, sr, bits_per_sample, raw = _parse_riff_wav_raw(path)
    if not raw:
        return [], int(sr)

    if fmt_tag == 3 and bits_per_sample == 32:
        arr_f = array("f")
        arr_f.frombytes(raw[: (len(raw) // 4) * 4])
        if struct.pack("=f", 1.0) != struct.pack("<f", 1.0):
            arr_f.byteswap()
        vals = [float(v) if math.isfinite(v) else 0.0 for v in arr_f]
    elif fmt_tag == 1 and bits_per_sample == 16:
        arr = array("h")
        arr.frombytes(raw[: (len(raw) // 2) * 2])
        if struct.pack("=h", 1) != struct.pack("<h", 1):
            arr.byteswap()
        vals = [v / 32768.0 for v in arr]
    elif fmt_tag == 1 and bits_per_sample == 8:
        vals = [(b - 128.0) / 128.0 for b in raw]
    elif fmt_tag == 1 and bits_per_sample == 32:
        arr4 = array("i")
        arr4.frombytes(raw[: (len(raw) // 4) * 4])
        if struct.pack("=i", 1) != struct.pack("<i", 1):
            arr4.byteswap()
        vals = [v / 2147483648.0 for v in arr4]
    else:
        raise ValueError(
            f"Unsupported WAV format fmt={fmt_tag}, bits={bits_per_sample} in {path}"
        )

    if n_channels > 1:
        mono: List[float] = []
        inv = 1.0 / float(n_channels)
        for i in range(0, len(vals), n_channels):
            mono.append(sum(vals[i : i + n_channels]) * inv)
        vals = mono
    return vals, int(sr)


def load_wav_mono_f32(
    wav_source: WavSource,
    *,
    sample_rate: Optional[int] = None,
) -> Tuple[Any, int]:
    """Load mono float32 PCM in `[-1.0, 1.0]` as `np.ndarray` (or `list[float]` without numpy)."""
    if np is None:
        return _load_wav_samples_stdlib(wav_source, sample_rate=sample_rate)

    if not isinstance(wav_source, (Path, str)):
        sr = int(sample_rate or 24000)
        if sr <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sr}")
        arr = np.asarray(wav_source, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        elif arr.ndim > 2:
            arr = arr.reshape(-1)
        return np.ascontiguousarray(arr, dtype=np.float32), sr

    path = Path(wav_source)
    fmt_tag, n_channels, sr, bits_per_sample, raw = _parse_riff_wav_raw(path)
    if not raw:
        return np.zeros(0, dtype=np.float32), int(sr)

    if fmt_tag == 3 and bits_per_sample == 32:
        pcm = np.frombuffer(raw[: (len(raw) // 4) * 4], dtype="<f4").astype(np.float32)
        pcm = np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0)
    elif fmt_tag == 1 and bits_per_sample == 16:
        pcm = np.frombuffer(raw[: (len(raw) // 2) * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif fmt_tag == 1 and bits_per_sample == 8:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif fmt_tag == 1 and bits_per_sample == 32:
        pcm = np.frombuffer(raw[: (len(raw) // 4) * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(
            f"Unsupported WAV format fmt={fmt_tag}, bits={bits_per_sample} in {path}"
        )

    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float32), int(sr)


# =============================================================================
# Pure-stdlib DSP fallback helpers (zero third-party dependencies)
# =============================================================================


def _percentile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _rms_db_list(vals: Sequence[float]) -> float:
    n = len(vals)
    if n == 0:
        return -120.0
    s2 = 0.0
    for x in vals:
        s2 += x * x
    rms = math.sqrt(s2 / float(n) + _EPS)
    return float(20.0 * math.log10(max(rms, 1e-6)))


def _std_list(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mu = sum(vals) / float(n)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / float(n))


def _radix2_fft(buf: List[complex]) -> List[complex]:
    n = len(buf)
    if n <= 1:
        return buf
    # Iterative Cooley-Tukey radix-2 FFT
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            buf[i], buf[j] = buf[j], buf[i]
    length = 2
    while length <= n:
        ang = -2.0 * math.pi / float(length)
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = buf[i + k]
                v = buf[i + k + half] * w
                buf[i + k] = u + v
                buf[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return buf


def _rfft_power_stdlib(frame: Sequence[float], nfft: int) -> List[float]:
    buf = [complex(frame[i], 0.0) if i < len(frame) else 0.0j for i in range(nfft)]
    spec = _radix2_fft(buf)
    half = nfft // 2 + 1
    return [(spec[k].real * spec[k].real + spec[k].imag * spec[k].imag) for k in range(half)]


def _audit_wav_prosody_stdlib(
    pcm: List[float],
    sr: int,
    *,
    text: Optional[str] = None,
) -> AcousticAuditMetrics:
    n = len(pcm)
    dur_s = float(n) / float(sr) if sr > 0 else 0.0
    peak_abs = max((abs(x) for x in pcm), default=0.0)
    clipping = peak_abs >= _CLIPPING_PEAK_THRESH

    tail_n = max(1, int(round(sr * (_TAIL_WINDOW_MS / 1000.0))))
    tail_50ms_db = _rms_db_list(pcm[-tail_n:]) if n > 0 else -120.0
    tail_cutoff = bool(n > 0 and tail_50ms_db > _TAIL_CUTOFF_DBFS)

    chars_per_sec: Optional[float] = None
    if text is not None:
        vis_chars = len(_VISIBLE_CHAR_RE.findall(str(text)))
        chars_per_sec = round(float(vis_chars) / dur_s, 4) if dur_s > 1e-6 else 0.0

    # Zero gaps inside active bounds
    zero_gaps: List[Tuple[int, int]] = []
    first_nz = -1
    last_nz = -1
    for i, x in enumerate(pcm):
        if abs(x) >= _ZERO_GAP_ABS_THRESH:
            if first_nz < 0:
                first_nz = i
            last_nz = i
    if first_nz >= 0 and last_nz > first_nz:
        min_samp = max(1, int(round(sr * (_ZERO_GAP_MIN_MS / 1000.0))))
        run_start = -1
        for i in range(first_nz, last_nz + 1):
            if abs(pcm[i]) < _ZERO_GAP_ABS_THRESH:
                if run_start < 0:
                    run_start = i
            else:
                if run_start >= 0 and (i - run_start) >= min_samp:
                    zero_gaps.append((run_start, i))
                run_start = -1
    zero_gap_count = len(zero_gaps)
    zero_gap_total_ms = sum((e - s) * 1000.0 / float(sr) for s, e in zero_gaps) if sr > 0 else 0.0

    # Frame RMS
    win = max(16, int(round(sr * 0.020)))
    hop = max(8, int(round(sr * 0.010)))
    frame_db: List[float] = []
    if n < win:
        frame_db.append(_rms_db_list(pcm))
    else:
        for start in range(0, n - win + 1, hop):
            frame_db.append(_rms_db_list(pcm[start : start + win]))

    sorted_fdb = sorted(frame_db)
    peak_db = _percentile_sorted(sorted_fdb, 95.0) if sorted_fdb else -120.0
    voiced_thresh = max(-42.0, peak_db - 28.0)
    voiced = [db >= voiced_thresh for db in frame_db]
    voiced_ratio = (sum(1 for v in voiced if v) / float(len(voiced))) if voiced else 0.0

    segs: List[Tuple[int, int]] = []
    if peak_db >= -50.0 and voiced:
        v_seg = list(voiced)
        for gs, ge in zero_gaps:
            f0 = max(0, gs // hop)
            f1 = min(len(v_seg), (ge + hop - 1) // hop)
            for fi in range(f0, f1):
                v_seg[fi] = False
        raw_segs: List[Tuple[int, int]] = []
        in_run = False
        rs = 0
        for fi, flag in enumerate(v_seg):
            if flag and not in_run:
                rs = fi
                in_run = True
            elif not flag and in_run:
                raw_segs.append((rs * hop, min(n, fi * hop + hop)))
                in_run = False
        if in_run:
            raw_segs.append((rs * hop, min(n, len(v_seg) * hop + hop)))

        if raw_segs:
            min_pause_samp = int(round(sr * 0.060))
            merged: List[Tuple[int, int]] = [raw_segs[0]]
            for s_idx, e_idx in raw_segs[1:]:
                ps, pe = merged[-1]
                has_zg = any(gs < s_idx and ge > pe for gs, ge in zero_gaps)
                if (s_idx - pe) < min_pause_samp and not has_zg:
                    merged[-1] = (ps, e_idx)
                else:
                    merged.append((s_idx, e_idx))
            min_seg_samp = max(1, int(round(sr * 0.040)))
            segs = [(s, e) for s, e in merged if (e - s) >= min_seg_samp]

    n_segs = len(segs)
    pauses_ms = [max(0.0, (segs[i + 1][0] - segs[i][1]) * 1000.0 / float(sr)) for i in range(n_segs - 1)]
    n_pauses = len(pauses_ms)
    pause_mean_ms = (sum(pauses_ms) / float(n_pauses)) if n_pauses > 0 else 0.0
    pause_cv = (_std_list(pauses_ms) / pause_mean_ms) if (n_pauses >= 2 and pause_mean_ms > 1e-6) else 0.0

    voiced_dbs = sorted(db for db, v in zip(frame_db, voiced) if v)
    dyn_range_db = (
        _percentile_sorted(voiced_dbs, 95.0) - _percentile_sorted(voiced_dbs, 10.0)
        if len(voiced_dbs) >= 4
        else 0.0
    )

    seg_rms_list = [_rms_db_list(pcm[s:e]) for s, e in segs]
    seg_rms_std_db = _std_list(seg_rms_list) if len(seg_rms_list) >= 2 else 0.0

    body_drms: List[float] = []
    edge_drms: List[float] = []
    spec_l2s: List[float] = []
    edge_n = max(16, int(round(sr * 0.080)))
    spec_n = max(32, int(round(sr * 0.060)))
    nfft_sp = 256
    hann_sp = [0.5 - 0.5 * math.cos(2.0 * math.pi * k / float(nfft_sp - 1)) for k in range(nfft_sp)]

    def _spec_vec_stdlib(x_slice: Sequence[float]) -> Optional[List[float]]:
        if len(x_slice) < 32:
            return None
        fr = [x_slice[k] * hann_sp[k] if k < len(x_slice) else 0.0 for k in range(nfft_sp)]
        p = _rfft_power_stdlib(fr, nfft_sp)
        f_hi = min(7600.0, 0.49 * sr)
        vals = [
            math.log10(p[k] + 1e-10)
            for k in range(len(p))
            if 80.0 <= (k * float(sr) / float(nfft_sp)) <= f_hi
        ]
        if not vals:
            return None
        mu = sum(vals) / float(len(vals))
        centered = [v - mu for v in vals]
        norm = math.sqrt(sum(v * v for v in centered))
        return [v / norm for v in centered] if norm > 1e-9 else centered

    for i in range(n_segs - 1):
        s0, e0 = segs[i]
        s1, e1 = segs[i + 1]
        body_drms.append(abs(seg_rms_list[i + 1] - seg_rms_list[i]))
        edge_drms.append(abs(_rms_db_list(pcm[s1 : min(e1, s1 + edge_n)]) - _rms_db_list(pcm[max(s0, e0 - edge_n) : e0])))
        sp0 = _spec_vec_stdlib(pcm[max(s0, e0 - spec_n) : e0])
        sp1 = _spec_vec_stdlib(pcm[s1 : min(e1, s1 + spec_n)])
        if sp0 and sp1 and len(sp0) == len(sp1):
            spec_l2s.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(sp0, sp1))))

    seam_body_drms_db = (sum(body_drms) / float(len(body_drms))) if body_drms else 0.0
    seam_edge_drms_db = (sum(edge_drms) / float(len(edge_drms))) if edge_drms else 0.0
    seam_edge_drms_max_db = max(edge_drms) if edge_drms else 0.0
    seam_spec_l2 = (sum(spec_l2s) / float(len(spec_l2s))) if spec_l2s else 0.0

    # Pure-stdlib autocorrelation F0 track (hop 20ms for fast stdlib execution)
    f0_win = max(64, int(round(sr * 0.030)))
    f0_hop = max(64, int(round(sr * 0.020)))
    min_lag = max(2, int(math.floor(sr / 450.0)))
    max_lag = min(f0_win - 2, int(math.ceil(sr / 75.0)))
    f0_track: List[float] = []
    if n >= f0_win and max_lag > min_lag:
        nfft_f0 = 1
        while nfft_f0 < 2 * f0_win:
            nfft_f0 <<= 1
        for start in range(0, n - f0_win + 1, f0_hop):
            fr = pcm[start : start + f0_win]
            db = _rms_db_list(fr)
            if db < voiced_thresh:
                f0_track.append(0.0)
                continue
            mu = sum(fr) / float(f0_win)
            centered = [x - mu for x in fr]
            e0 = sum(x * x for x in centered)
            if e0 <= 1e-9:
                f0_track.append(0.0)
                continue
            # FFT autocorrelation: IFFT(|FFT(x)|^2)
            buf = [complex(centered[k], 0.0) if k < f0_win else 0.0j for k in range(nfft_f0)]
            sp = _radix2_fft(buf)
            ps = [complex(c.real * c.real + c.imag * c.imag, 0.0) for c in sp]
            # conj(FFT(conj(ps))) / nfft = IFFT(ps); ps is real so conj(ps)=ps
            acf_c = _radix2_fft(ps)
            denom = max(acf_c[0].real, _EPS)
            best_lag = min_lag
            best_v = -1.0
            for lag in range(min_lag, max_lag + 1):
                v = acf_c[lag].real / denom
                if v > best_v:
                    best_v = v
                    best_lag = lag
            if best_v >= 0.45:
                hz = float(sr) / float(best_lag)
                f0_track.append(hz if 75.0 <= hz <= 450.0 else 0.0)
            else:
                f0_track.append(0.0)

    voiced_f0 = sorted(v for v in f0_track if v > 0.0)
    if voiced_f0:
        f0_med_hz = _percentile_sorted(voiced_f0, 50.0)
        st_vals = sorted(12.0 * math.log2(max(v, 1.0) / 100.0) for v in voiced_f0)
        f0_iqr_st = _percentile_sorted(st_vals, 75.0) - _percentile_sorted(st_vals, 25.0)
    else:
        f0_med_hz = 0.0
        f0_iqr_st = 0.0

    def _f0_slice_st(s_samp: int, e_samp: int) -> List[float]:
        if not f0_track or e_samp <= s_samp:
            return []
        f0_i = max(0, s_samp // f0_hop)
        f1_i = min(len(f0_track), max(f0_i + 1, e_samp // f0_hop))
        return sorted(12.0 * math.log2(v / 100.0) for v in f0_track[f0_i:f1_i] if v > 0.0)

    drop_hits = 0
    drop_tot = 0
    tail_200 = int(round(sr * 0.200))
    for s0, e0 in segs:
        sv = _f0_slice_st(s0, e0)
        tv = _f0_slice_st(max(s0, e0 - tail_200), e0)
        if len(sv) >= 3 and tv:
            drop_tot += 1
            if _percentile_sorted(tv, 50.0) < _percentile_sorted(sv, 50.0):
                drop_hits += 1
    final_drop_ratio = (float(drop_hits) / float(drop_tot)) if drop_tot > 0 else 0.0

    resets: List[float] = []
    seam_df0s: List[float] = []
    w_reset = int(round(sr * 0.150))
    w_seam = int(round(sr * 0.120))
    for i in range(n_segs - 1):
        s0, e0 = segs[i]
        s1, e1 = segs[i + 1]
        p_r = _f0_slice_st(max(s0, e0 - w_reset), e0)
        n_r = _f0_slice_st(s1, min(e1, s1 + w_reset))
        if p_r and n_r:
            resets.append(_percentile_sorted(n_r, 50.0) - _percentile_sorted(p_r, 50.0))
        p_s = _f0_slice_st(max(s0, e0 - w_seam), e0)
        n_s = _f0_slice_st(s1, min(e1, s1 + w_seam))
        if p_s and n_s:
            seam_df0s.append(abs(_percentile_sorted(n_s, 50.0) - _percentile_sorted(p_s, 50.0)))

    onset_f0_reset_st = _percentile_sorted(sorted(resets), 50.0) if resets else 0.0
    seam_df0_mean_st = (sum(seam_df0s) / float(len(seam_df0s))) if seam_df0s else 0.0
    seam_df0_med_st = _percentile_sorted(sorted(seam_df0s), 50.0) if seam_df0s else 0.0

    return AcousticAuditMetrics(
        dur_s=round(dur_s, 4),
        chars_per_sec=chars_per_sec,
        voiced_ratio=round(voiced_ratio, 4),
        n_segs=int(n_segs),
        n_pauses=int(n_pauses),
        pause_mean_ms=round(pause_mean_ms, 2),
        pause_cv=round(pause_cv, 4),
        zero_gap_count=int(zero_gap_count),
        zero_gap_total_ms=round(zero_gap_total_ms, 2),
        seg_rms_std_db=round(seg_rms_std_db, 4),
        seam_body_drms_db=round(seam_body_drms_db, 4),
        seam_edge_drms_db=round(seam_edge_drms_db, 4),
        seam_edge_drms_max_db=round(seam_edge_drms_max_db, 4),
        f0_med_hz=round(f0_med_hz, 2),
        f0_iqr_st=round(f0_iqr_st, 4),
        onset_f0_reset_st=round(onset_f0_reset_st, 4),
        final_drop_ratio=round(final_drop_ratio, 4),
        seam_df0_mean_st=round(seam_df0_mean_st, 4),
        seam_df0_med_st=round(seam_df0_med_st, 4),
        seam_spec_l2=round(seam_spec_l2, 4),
        dyn_range_db=round(dyn_range_db, 4),
        tail_50ms_db=round(tail_50ms_db, 2),
        tail_cutoff=tail_cutoff,
        clipping=clipping,
        peak_abs=round(peak_abs, 5),
        sample_rate=int(sr),
    )


# =============================================================================
# Vectorized NumPy DSP fast path
# =============================================================================


def _rms_db(x: Any) -> float:
    if x.size == 0:
        return -120.0
    val = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + _EPS))
    return float(20.0 * math.log10(max(val, 1e-6)))


def _detect_zero_gaps(
    pcm: Any,
    sr: int,
    *,
    abs_thresh: float = _ZERO_GAP_ABS_THRESH,
    min_ms: float = _ZERO_GAP_MIN_MS,
) -> List[Tuple[int, int]]:
    """Detect internal contiguous digital-zero splice gaps (`|x| < 1e-6` for `>= 30 ms`)."""
    n = pcm.size
    if n == 0 or sr <= 0:
        return []
    nonzero_idx = np.flatnonzero(np.abs(pcm) >= abs_thresh)
    if nonzero_idx.size < 2:
        return []
    first_nz = int(nonzero_idx[0])
    last_nz = int(nonzero_idx[-1])
    if last_nz <= first_nz:
        return []

    sub = np.abs(pcm[first_nz : last_nz + 1]) < abs_thresh
    min_samples = max(1, int(round(sr * (min_ms / 1000.0))))

    padded = np.concatenate(([False], sub, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    gaps: List[Tuple[int, int]] = []
    for s, e in zip(starts, ends):
        if int(e - s) >= min_samples:
            gaps.append((first_nz + int(s), first_nz + int(e)))
    return gaps


def _frame_rms_db(pcm: Any, sr: int, win_ms: float = 20.0, hop_ms: float = 10.0) -> Tuple[Any, int, int]:
    win = max(16, int(round(sr * win_ms / 1000.0)))
    hop = max(8, int(round(sr * hop_ms / 1000.0)))
    n = pcm.size
    if n < win:
        return np.array([_rms_db(pcm)], dtype=np.float32), win, hop
    n_frames = 1 + (n - win) // hop
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = pcm[idx].astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + _EPS)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    return db.astype(np.float32), win, hop


def _segment_speech_regions(
    pcm: Any,
    sr: int,
    frame_db: Any,
    hop: int,
    zero_gaps: Sequence[Tuple[int, int]],
    *,
    min_seg_ms: float = 40.0,
    min_pause_ms: float = 60.0,
) -> Tuple[List[Tuple[int, int]], float]:
    """Segment active speech intervals in sample coordinates, splitting on pauses and zero-gaps."""
    n = pcm.size
    if n == 0 or frame_db.size == 0:
        return [], 0.0

    peak_db = float(np.percentile(frame_db, 95))
    if peak_db < -50.0:
        return [], 0.0

    voiced_thresh = max(-42.0, peak_db - 28.0)
    voiced = frame_db >= voiced_thresh
    voiced_ratio = float(np.mean(voiced))

    if zero_gaps:
        voiced_seg = voiced.copy()
        for gs, ge in zero_gaps:
            f0 = max(0, gs // hop)
            f1 = min(voiced_seg.size, (ge + hop - 1) // hop)
            if f1 > f0:
                voiced_seg[f0:f1] = False
    else:
        voiced_seg = voiced

    padded = np.concatenate(([False], voiced_seg, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    raw_segs: List[Tuple[int, int]] = []
    for fs, fe in zip(starts, ends):
        s_idx = max(0, int(fs) * hop)
        e_idx = min(n, int(fe) * hop + hop)
        raw_segs.append((s_idx, e_idx))

    if not raw_segs:
        return [], voiced_ratio

    min_pause_samp = int(round(sr * min_pause_ms / 1000.0))
    merged: List[Tuple[int, int]] = [raw_segs[0]]
    for s_idx, e_idx in raw_segs[1:]:
        prev_s, prev_e = merged[-1]
        gap_len = s_idx - prev_e
        has_zero_gap = any(gs < s_idx and ge > prev_e for gs, ge in zero_gaps)
        if gap_len < min_pause_samp and not has_zero_gap:
            merged[-1] = (prev_s, e_idx)
        else:
            merged.append((s_idx, e_idx))

    min_seg_samp = max(1, int(round(sr * min_seg_ms / 1000.0)))
    segs = [(s, e) for s, e in merged if (e - s) >= min_seg_samp]
    return segs, voiced_ratio


def _estimate_f0_track(
    pcm: Any,
    sr: int,
    *,
    win_ms: float = 30.0,
    hop_ms: float = 10.0,
    fmin_hz: float = 75.0,
    fmax_hz: float = 450.0,
    voicing_thresh: float = 0.45,
) -> Tuple[Any, int]:
    """Pure-NumPy normalized autocorrelation F0 estimator (returns Hz, 0.0 for unvoiced)."""
    win = max(64, int(round(sr * win_ms / 1000.0)))
    hop = max(32, int(round(sr * hop_ms / 1000.0)))
    n = pcm.size
    if n < win:
        return np.zeros(0, dtype=np.float32), hop

    n_frames = 1 + (n - win) // hop
    min_lag = max(2, int(math.floor(sr / fmax_hz)))
    max_lag = min(win - 2, int(math.ceil(sr / fmin_hz)))
    if max_lag <= min_lag:
        return np.zeros(n_frames, dtype=np.float32), hop

    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = pcm[idx].astype(np.float64)
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    energy = np.sum(frames * frames, axis=1)
    rms = np.sqrt(energy / float(win) + _EPS)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    peak_db = float(np.percentile(db, 95)) if db.size else -120.0
    amp_thresh = max(-42.0, peak_db - 28.0)

    nfft = 1
    while nfft < 2 * win:
        nfft <<= 1
    spec = np.fft.rfft(frames, n=nfft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=1)[:, :win]
    denom = np.maximum(acf[:, 0:1], _EPS)
    nacf = acf / denom

    search = nacf[:, min_lag : max_lag + 1]
    rel_idx = np.argmax(search, axis=1)
    best_val = search[np.arange(n_frames), rel_idx]
    best_lag = rel_idx + min_lag

    f0 = np.zeros(n_frames, dtype=np.float32)
    valid = (db >= amp_thresh) & (best_val >= voicing_thresh) & (energy > 1e-9)
    for i in np.flatnonzero(valid):
        lag = int(best_lag[i])
        if 1 <= lag < win - 1:
            y0, y1, y2 = float(nacf[i, lag - 1]), float(nacf[i, lag]), float(nacf[i, lag + 1])
            denom_p = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom_p if abs(denom_p) > 1e-9 else 0.0
            delta = max(-0.5, min(0.5, delta))
            lag_f = float(lag) + delta
        else:
            lag_f = float(lag)
        if lag_f > 0.0:
            hz = float(sr) / lag_f
            if fmin_hz <= hz <= fmax_hz:
                f0[i] = hz
    return f0, hop


def _hz_to_st(hz: Any) -> Any:
    return 12.0 * np.log2(np.maximum(hz.astype(np.float64), 1.0) / 100.0)


def _mean_log_spectrum(x: Any, sr: int, nfft: int = 512) -> Optional[Any]:
    if x.size < 32:
        return None
    nfft_eff = min(nfft, 1 << max(5, int(math.floor(math.log2(max(32, x.size))))))
    hop = max(16, nfft_eff // 2)
    window = np.hanning(nfft_eff)
    if x.size < nfft_eff:
        buf = np.zeros(nfft_eff, dtype=np.float64)
        buf[: x.size] = x
        frames = buf[None, :] * window[None, :]
    else:
        n_frames = 1 + (x.size - nfft_eff) // hop
        idx = np.arange(nfft_eff)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = x[idx].astype(np.float64) * window[None, :]
    mag2 = np.abs(np.fft.rfft(frames, n=nfft_eff, axis=1)) ** 2
    freqs = np.fft.rfftfreq(nfft_eff, d=1.0 / float(sr))
    band = (freqs >= 80.0) & (freqs <= min(7600.0, 0.49 * sr))
    if not np.any(band):
        return None
    spec = np.mean(np.log10(mag2[:, band] + 1e-10), axis=0)
    spec = spec - float(np.mean(spec))
    norm = float(np.linalg.norm(spec))
    if norm > 1e-9:
        spec = spec / norm
    return spec


def audit_wav_prosody(
    wav_source: WavSource,
    *,
    sample_rate: Optional[int] = None,
    text: Optional[str] = None,
) -> AcousticAuditMetrics:
    """Compute deterministic acoustic, prosody, seam-continuity, and integrity metrics."""
    if np is None:
        pcm_list, sr = _load_wav_samples_stdlib(wav_source, sample_rate=sample_rate)
        return _audit_wav_prosody_stdlib(pcm_list, sr, text=text)

    pcm, sr = load_wav_mono_f32(wav_source, sample_rate=sample_rate)
    n = pcm.size
    dur_s = float(n) / float(sr) if sr > 0 else 0.0
    peak_abs = float(np.max(np.abs(pcm))) if n > 0 else 0.0
    clipping = peak_abs >= _CLIPPING_PEAK_THRESH

    tail_n = max(1, int(round(sr * (_TAIL_WINDOW_MS / 1000.0))))
    tail_slice = pcm[-tail_n:] if n > 0 else pcm
    tail_50ms_db = _rms_db(tail_slice)
    tail_cutoff = bool(n > 0 and tail_50ms_db > _TAIL_CUTOFF_DBFS)

    chars_per_sec: Optional[float] = None
    if text is not None:
        vis_chars = len(_VISIBLE_CHAR_RE.findall(str(text)))
        chars_per_sec = round(float(vis_chars) / dur_s, 4) if dur_s > 1e-6 else 0.0

    zero_gaps = _detect_zero_gaps(pcm, sr)
    zero_gap_count = len(zero_gaps)
    zero_gap_total_ms = sum((e - s) * 1000.0 / float(sr) for s, e in zero_gaps) if sr > 0 else 0.0

    frame_db, _win, hop = _frame_rms_db(pcm, sr)
    segs, voiced_ratio = _segment_speech_regions(pcm, sr, frame_db, hop, zero_gaps)
    n_segs = len(segs)

    pauses_ms: List[float] = []
    for i in range(n_segs - 1):
        gap_ms = max(0.0, (segs[i + 1][0] - segs[i][1]) * 1000.0 / float(sr))
        pauses_ms.append(gap_ms)
    n_pauses = len(pauses_ms)
    pause_mean_ms = float(np.mean(pauses_ms)) if pauses_ms else 0.0
    if len(pauses_ms) >= 2 and pause_mean_ms > 1e-6:
        pause_cv = float(np.std(pauses_ms) / pause_mean_ms)
    else:
        pause_cv = 0.0

    peak_db = float(np.percentile(frame_db, 95)) if frame_db.size else -120.0
    voiced_mask = frame_db >= max(-42.0, peak_db - 28.0)
    voiced_frame_db = frame_db[voiced_mask]
    if voiced_frame_db.size >= 4:
        dyn_range_db = float(np.percentile(voiced_frame_db, 95) - np.percentile(voiced_frame_db, 10))
    else:
        dyn_range_db = 0.0

    seg_rms_list = [_rms_db(pcm[s:e]) for s, e in segs]
    seg_rms_std_db = float(np.std(seg_rms_list)) if len(seg_rms_list) >= 2 else 0.0

    body_drms: List[float] = []
    edge_drms: List[float] = []
    spec_l2s: List[float] = []
    edge_n = max(16, int(round(sr * 0.080)))
    spec_n = max(32, int(round(sr * 0.060)))

    for i in range(n_segs - 1):
        s0, e0 = segs[i]
        s1, e1 = segs[i + 1]
        body_drms.append(abs(seg_rms_list[i + 1] - seg_rms_list[i]))
        tail_seg0 = pcm[max(s0, e0 - edge_n) : e0]
        head_seg1 = pcm[s1 : min(e1, s1 + edge_n)]
        edge_drms.append(abs(_rms_db(head_seg1) - _rms_db(tail_seg0)))

        sp0 = _mean_log_spectrum(pcm[max(s0, e0 - spec_n) : e0], sr)
        sp1 = _mean_log_spectrum(pcm[s1 : min(e1, s1 + spec_n)], sr)
        if sp0 is not None and sp1 is not None and sp0.shape == sp1.shape:
            spec_l2s.append(float(np.linalg.norm(sp1 - sp0)))

    seam_body_drms_db = float(np.mean(body_drms)) if body_drms else 0.0
    seam_edge_drms_db = float(np.mean(edge_drms)) if edge_drms else 0.0
    seam_edge_drms_max_db = float(np.max(edge_drms)) if edge_drms else 0.0
    seam_spec_l2 = float(np.mean(spec_l2s)) if spec_l2s else 0.0

    f0_hz, f0_hop = _estimate_f0_track(pcm, sr)
    voiced_f0 = f0_hz[f0_hz > 0.0]
    if voiced_f0.size > 0:
        f0_med_hz = float(np.median(voiced_f0))
        st_all = _hz_to_st(voiced_f0)
        f0_iqr_st = float(np.percentile(st_all, 75) - np.percentile(st_all, 25))
    else:
        f0_med_hz = 0.0
        f0_iqr_st = 0.0

    def _seg_f0_slice(start_samp: int, end_samp: int) -> Any:
        if f0_hz.size == 0 or end_samp <= start_samp:
            return np.zeros(0, dtype=np.float32)
        f_start = max(0, start_samp // f0_hop)
        f_end = min(f0_hz.size, max(f_start + 1, end_samp // f0_hop))
        vals = f0_hz[f_start:f_end]
        return vals[vals > 0.0]

    drop_hits = 0
    drop_total = 0
    tail_200_n = int(round(sr * 0.200))
    for s0, e0 in segs:
        seg_vals = _seg_f0_slice(s0, e0)
        tail_vals = _seg_f0_slice(max(s0, e0 - tail_200_n), e0)
        if seg_vals.size >= 3 and tail_vals.size >= 1:
            drop_total += 1
            if float(np.median(tail_vals)) < float(np.median(seg_vals)):
                drop_hits += 1
    final_drop_ratio = float(drop_hits) / float(drop_total) if drop_total > 0 else 0.0

    win_reset_n = int(round(sr * 0.150))
    win_seam_n = int(round(sr * 0.120))
    onset_resets: List[float] = []
    seam_df0s: List[float] = []
    for i in range(n_segs - 1):
        s0, e0 = segs[i]
        s1, e1 = segs[i + 1]
        prev_r = _seg_f0_slice(max(s0, e0 - win_reset_n), e0)
        next_r = _seg_f0_slice(s1, min(e1, s1 + win_reset_n))
        if prev_r.size > 0 and next_r.size > 0:
            prev_st = float(np.median(_hz_to_st(prev_r)))
            next_st = float(np.median(_hz_to_st(next_r)))
            onset_resets.append(next_st - prev_st)

        prev_s = _seg_f0_slice(max(s0, e0 - win_seam_n), e0)
        next_s = _seg_f0_slice(s1, min(e1, s1 + win_seam_n))
        if prev_s.size > 0 and next_s.size > 0:
            prev_st = float(np.median(_hz_to_st(prev_s)))
            next_st = float(np.median(_hz_to_st(next_s)))
            seam_df0s.append(abs(next_st - prev_st))

    onset_f0_reset_st = float(np.median(onset_resets)) if onset_resets else 0.0
    seam_df0_mean_st = float(np.mean(seam_df0s)) if seam_df0s else 0.0
    seam_df0_med_st = float(np.median(seam_df0s)) if seam_df0s else 0.0

    return AcousticAuditMetrics(
        dur_s=round(dur_s, 4),
        chars_per_sec=chars_per_sec,
        voiced_ratio=round(voiced_ratio, 4),
        n_segs=int(n_segs),
        n_pauses=int(n_pauses),
        pause_mean_ms=round(pause_mean_ms, 2),
        pause_cv=round(pause_cv, 4),
        zero_gap_count=int(zero_gap_count),
        zero_gap_total_ms=round(zero_gap_total_ms, 2),
        seg_rms_std_db=round(seg_rms_std_db, 4),
        seam_body_drms_db=round(seam_body_drms_db, 4),
        seam_edge_drms_db=round(seam_edge_drms_db, 4),
        seam_edge_drms_max_db=round(seam_edge_drms_max_db, 4),
        f0_med_hz=round(f0_med_hz, 2),
        f0_iqr_st=round(f0_iqr_st, 4),
        onset_f0_reset_st=round(onset_f0_reset_st, 4),
        final_drop_ratio=round(final_drop_ratio, 4),
        seam_df0_mean_st=round(seam_df0_mean_st, 4),
        seam_df0_med_st=round(seam_df0_med_st, 4),
        seam_spec_l2=round(seam_spec_l2, 4),
        dyn_range_db=round(dyn_range_db, 4),
        tail_50ms_db=round(tail_50ms_db, 2),
        tail_cutoff=tail_cutoff,
        clipping=clipping,
        peak_abs=round(peak_abs, 5),
        sample_rate=int(sr),
    )


def _metric_get(m: Union[AcousticAuditMetrics, Mapping[str, Any]], key: str, default: Any = 0.0) -> Any:
    if isinstance(m, Mapping):
        return m.get(key, default)
    return getattr(m, key, default)


def _summarize_metrics_list(
    metrics_list: Sequence[Union[AcousticAuditMetrics, Mapping[str, Any]]],
) -> Dict[str, Any]:
    n = len(metrics_list)
    if n == 0:
        return {
            "n_clips": 0,
            "clipping_count": 0,
            "tail_cutoff_count": 0,
            "zero_gap_total_count": 0,
            "zero_gap_mean_count": 0.0,
            "zero_gap_total_ms": 0.0,
            "seg_rms_std_db_mean": 0.0,
            "seam_edge_drms_db_mean": 0.0,
            "seam_df0_mean_st_mean": 0.0,
            "pause_cv_mean": 0.0,
            "dur_s_mean": 0.0,
        }

    clipping_count = sum(1 for m in metrics_list if bool(_metric_get(m, "clipping", False)))
    tail_cutoff_count = sum(1 for m in metrics_list if bool(_metric_get(m, "tail_cutoff", False)))
    zero_gap_total = sum(int(_metric_get(m, "zero_gap_count", 0)) for m in metrics_list)
    zero_gap_ms = sum(float(_metric_get(m, "zero_gap_total_ms", 0.0)) for m in metrics_list)

    def _mean(k: str) -> float:
        return round(sum(float(_metric_get(m, k, 0.0)) for m in metrics_list) / float(n), 4)

    return {
        "n_clips": n,
        "clipping_count": clipping_count,
        "tail_cutoff_count": tail_cutoff_count,
        "zero_gap_total_count": zero_gap_total,
        "zero_gap_mean_count": round(float(zero_gap_total) / float(n), 4),
        "zero_gap_total_ms": round(zero_gap_ms, 2),
        "seg_rms_std_db_mean": _mean("seg_rms_std_db"),
        "seam_edge_drms_db_mean": _mean("seam_edge_drms_db"),
        "seam_df0_mean_st_mean": _mean("seam_df0_mean_st"),
        "pause_cv_mean": _mean("pause_cv"),
        "dur_s_mean": _mean("dur_s"),
    }


def evaluate_dsp_hard_guardrails(
    cand_metrics_list: Sequence[Union[AcousticAuditMetrics, Mapping[str, Any]]],
    champ_metrics_list: Optional[Sequence[Union[AcousticAuditMetrics, Mapping[str, Any]]]] = None,
    *,
    thresholds: DspGuardrailThresholds = DEFAULT_DSP_GUARDRAIL_THRESHOLDS,
) -> Dict[str, Any]:
    """Evaluate deterministic DSP hard guardrails (clipping, tail cutoff, zero-gaps, loudness, pause CV)."""
    cand_sum = _summarize_metrics_list(cand_metrics_list)
    champ_sum = _summarize_metrics_list(champ_metrics_list) if champ_metrics_list else None
    failures: List[str] = []

    if cand_sum["n_clips"] == 0:
        failures.append("dsp_guardrail: candidate metrics list is empty")
        return {
            "passed": False,
            "failures": failures,
            "candidate_summary": cand_sum,
            "champion_summary": champ_sum,
            "deltas": None,
        }

    if cand_sum["clipping_count"] > thresholds.max_clipping_count:
        failures.append(
            f"dsp_clipping: {cand_sum['clipping_count']}/{cand_sum['n_clips']} clips have peak >= {_CLIPPING_PEAK_THRESH}"
        )

    if cand_sum["tail_cutoff_count"] > thresholds.max_tail_cutoff_count:
        failures.append(
            f"dsp_tail_cutoff: {cand_sum['tail_cutoff_count']}/{cand_sum['n_clips']} clips exceed {_TAIL_CUTOFF_DBFS:.0f} dBFS in final 50ms"
        )

    if champ_sum is not None:
        if cand_sum["zero_gap_total_count"] > champ_sum["zero_gap_total_count"] + thresholds.max_zero_gap_regression:
            failures.append(
                f"dsp_zero_gap_regression: candidate zero_gap_count={cand_sum['zero_gap_total_count']} "
                f"> champion {champ_sum['zero_gap_total_count']}"
            )
    elif cand_sum["zero_gap_total_count"] > thresholds.max_zero_gap_abs_no_champ:
        failures.append(
            f"dsp_zero_gap: candidate zero_gap_count={cand_sum['zero_gap_total_count']} > {thresholds.max_zero_gap_abs_no_champ}"
        )

    cand_rms_std = cand_sum["seg_rms_std_db_mean"]
    if cand_rms_std > thresholds.max_seg_rms_std_db + 1e-9:
        failures.append(
            f"dsp_seg_rms_std_db: candidate mean {cand_rms_std:.4f} dB > ceiling {thresholds.max_seg_rms_std_db:.2f} dB"
        )
    if champ_sum is not None:
        champ_rms_std = champ_sum["seg_rms_std_db_mean"]
        if cand_rms_std > champ_rms_std + thresholds.max_seg_rms_std_regression_db + 1e-9:
            failures.append(
                f"dsp_seg_rms_std_db_regression: candidate {cand_rms_std:.4f} dB > "
                f"champion {champ_rms_std:.4f} + {thresholds.max_seg_rms_std_regression_db:.2f} dB"
            )

    cand_pcv = cand_sum["pause_cv_mean"]
    if cand_pcv > thresholds.max_pause_cv + 1e-9:
        if champ_sum is None:
            failures.append(
                f"dsp_pause_cv: candidate mean {cand_pcv:.4f} > ceiling {thresholds.max_pause_cv:.2f}"
            )
        else:
            champ_pcv = champ_sum["pause_cv_mean"]
            if cand_pcv > champ_pcv + thresholds.max_pause_cv_regression + 1e-9:
                failures.append(
                    f"dsp_pause_cv_regression: candidate {cand_pcv:.4f} > ceiling {thresholds.max_pause_cv:.2f} "
                    f"and regressed > +{thresholds.max_pause_cv_regression:.2f} vs champion {champ_pcv:.4f}"
                )

    deltas: Optional[Dict[str, Any]] = None
    if champ_sum is not None:
        deltas = {
            "zero_gap_total_count": cand_sum["zero_gap_total_count"] - champ_sum["zero_gap_total_count"],
            "seg_rms_std_db_mean": round(cand_sum["seg_rms_std_db_mean"] - champ_sum["seg_rms_std_db_mean"], 4),
            "seam_edge_drms_db_mean": round(
                cand_sum["seam_edge_drms_db_mean"] - champ_sum["seam_edge_drms_db_mean"], 4
            ),
            "pause_cv_mean": round(cand_sum["pause_cv_mean"] - champ_sum["pause_cv_mean"], 4),
        }

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "candidate_summary": cand_sum,
        "champion_summary": champ_sum,
        "deltas": deltas,
    }


# =============================================================================
# Spectrogram rendering & PNG encoding (PIL + pure stdlib zlib/struct fallback)
# =============================================================================


def _encode_png_rows_stdlib(rows: Sequence[bytes], width: int, height: int) -> bytes:
    """Pure stdlib (`zlib` + `struct`) RGB24 PNG encoder from raw scanline rows."""
    raw = b"".join(b"\x00" + r for r in rows)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _encode_rgb_png_stdlib(rgb: Any) -> bytes:
    """Pure stdlib RGB24 PNG encoder supporting either `np.ndarray` or `list[bytearray]`."""
    if np is not None and isinstance(rgb, np.ndarray):
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) uint8 RGB array, got shape {arr.shape}")
        height, width, _ = arr.shape
        rows = [arr[y].tobytes() for y in range(height)]
        return _encode_png_rows_stdlib(rows, width, height)
    height = len(rgb)
    width = len(rgb[0]) // 3 if height > 0 else 0
    return _encode_png_rows_stdlib([bytes(r) for r in rgb], width, height)


def encode_rgb_png(rgb: Any, *, force_stdlib: bool = False) -> bytes:
    """Encode RGB image to PNG bytes (PIL if available, else pure stdlib)."""
    if not force_stdlib and _PILImage is not None and np is not None and isinstance(rgb, np.ndarray):
        buf = io.BytesIO()
        _PILImage.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
        return buf.getvalue()
    return _encode_rgb_png_stdlib(rgb)


def _draw_label_np(canvas: Any, text: str, x0: int, y0: int, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
    h, w, _ = canvas.shape
    box_w = len(text) * 6 + 4
    box_h = 11
    y1 = min(h, y0 + box_h)
    x1 = min(w, x0 + box_w)
    if y1 > y0 and x1 > x0:
        canvas[y0:y1, x0:x1] = (canvas[y0:y1, x0:x1].astype(np.uint16) // 3).astype(np.uint8)
    cx = x0 + 2
    for ch in text:
        glyph = _BITMAP_FONT_5X7.get(ch.upper(), _BITMAP_FONT_5X7[" "])
        for r, row_bits in enumerate(glyph):
            py = y0 + 2 + r
            if py >= h:
                break
            for c, bit in enumerate(row_bits):
                px = cx + c
                if bit == "1" and px < w:
                    canvas[py, px] = color
        cx += 6


def _render_single_panel_np(pcm: Any, sr: int, *, width: int, height: int, label: str) -> Any:
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[:, :] = _LUT_NP[0]

    n = pcm.size
    if n == 0 or sr <= 0:
        _draw_label_np(panel, label, 4, 4)
        return panel

    nfft = 512 if sr >= 20000 else 256
    win = np.hanning(nfft)
    centers = np.linspace(0, max(0, n - 1), width).astype(np.int64)
    half = nfft // 2
    padded = np.pad(pcm.astype(np.float64), (half, half), mode="constant")
    idx = centers[:, None] + np.arange(nfft)[None, :]
    frames = padded[idx] * win[None, :]
    power = np.abs(np.fft.rfft(frames, n=nfft, axis=1)) ** 2
    db = 10.0 * np.log10(power + 1e-10)

    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
    f_lo = 80.0
    f_hi = max(f_lo * 2.0, min(8000.0, 0.49 * float(sr)))
    log_freqs = np.geomspace(f_lo, f_hi, height)
    bin_pos = np.interp(log_freqs, freqs, np.arange(freqs.size))
    bin_idx = np.clip(np.round(bin_pos).astype(np.int64), 0, freqs.size - 1)

    spec_img = db[:, bin_idx].T[::-1, :]
    hi = float(np.percentile(spec_img, 98))
    lo = hi - 65.0
    norm = np.clip((spec_img - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    lut_idx = np.clip(np.round(norm * 255.0).astype(np.int64), 0, 255)
    panel = _LUT_NP[lut_idx]

    zero_gaps = _detect_zero_gaps(pcm, sr)
    for gs, ge in zero_gaps:
        x0 = max(0, int(math.floor(gs * width / float(n))))
        x1 = min(width, max(x0 + 2, int(math.ceil(ge * width / float(n)))))
        panel[:, x0:x1] = np.clip(
            panel[:, x0:x1].astype(np.float32) * 0.25 + np.array([255.0, 40.0, 40.0], dtype=np.float32) * 0.75,
            0,
            255,
        ).astype(np.uint8)

    frame_rms = np.sqrt(np.mean(padded[idx] ** 2, axis=1) + _EPS)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    rms_norm = np.clip((frame_db + 60.0) / 60.0, 0.0, 1.0)
    ys = np.clip(np.round((1.0 - rms_norm) * (height - 4) + 2).astype(np.int64), 1, height - 2)
    yellow = np.array([255, 232, 48], dtype=np.uint8)
    for x in range(width):
        y = int(ys[x])
        panel[max(0, y - 1) : min(height, y + 1), x] = yellow
        if x > 0:
            y_prev = int(ys[x - 1])
            y_lo, y_hi = (y_prev, y) if y_prev <= y else (y, y_prev)
            if y_hi - y_lo > 1:
                panel[y_lo : y_hi + 1, x] = yellow

    _draw_label_np(panel, label, 4, 4)
    return panel


def _render_single_panel_stdlib(pcm: List[float], sr: int, *, width: int, height: int, label: str) -> List[bytearray]:
    bg = _LUT_LIST[0]
    rows = [bytearray(bytes(bg) * width) for _ in range(height)]
    n = len(pcm)
    if n == 0 or sr <= 0:
        return rows

    nfft = 256
    half = nfft // 2
    hann = [0.5 - 0.5 * math.cos(2.0 * math.pi * k / float(nfft - 1)) for k in range(nfft)]
    f_lo = 80.0
    f_hi = max(f_lo * 2.0, min(8000.0, 0.49 * float(sr)))
    ratio = (f_hi / f_lo) ** (1.0 / max(1, height - 1))
    bin_idx: List[int] = []
    for row in range(height):
        freq = f_lo * (ratio ** (height - 1 - row))
        b = int(round(freq * nfft / float(sr)))
        bin_idx.append(max(0, min(half, b)))

    cols_db: List[List[float]] = []
    rms_ys: List[int] = []
    all_vals: List[float] = []
    for x in range(width):
        c = int(round(x * max(0, n - 1) / float(max(1, width - 1))))
        fr = [
            (pcm[c - half + k] if 0 <= (c - half + k) < n else 0.0) * hann[k]
            for k in range(nfft)
        ]
        p = _rfft_power_stdlib(fr, nfft)
        col = [10.0 * math.log10(p[b] + 1e-10) for b in bin_idx]
        cols_db.append(col)
        all_vals.extend(col)
        rms_db = _rms_db_list(pcm[max(0, c - half) : min(n, c + half)])
        rms_norm = max(0.0, min(1.0, (rms_db + 60.0) / 60.0))
        rms_ys.append(max(1, min(height - 2, int(round((1.0 - rms_norm) * (height - 4) + 2)))))

    all_vals.sort()
    hi = _percentile_sorted(all_vals, 98.0) if all_vals else 0.0
    lo = hi - 65.0
    inv_span = 255.0 / max(1e-6, hi - lo)
    for x in range(width):
        col = cols_db[x]
        off = x * 3
        for y in range(height):
            idx = max(0, min(255, int(round((col[y] - lo) * inv_span))))
            r, g, b = _LUT_LIST[idx]
            row_buf = rows[y]
            row_buf[off] = r
            row_buf[off + 1] = g
            row_buf[off + 2] = b

    # Zero-gap red stripes
    first_nz = next((i for i, v in enumerate(pcm) if abs(v) >= _ZERO_GAP_ABS_THRESH), -1)
    last_nz = next((i for i in range(n - 1, -1, -1) if abs(pcm[i]) >= _ZERO_GAP_ABS_THRESH), -1)
    if first_nz >= 0 and last_nz > first_nz:
        min_s = max(1, int(round(sr * (_ZERO_GAP_MIN_MS / 1000.0))))
        rs = -1
        for i in range(first_nz, last_nz + 1):
            if abs(pcm[i]) < _ZERO_GAP_ABS_THRESH:
                if rs < 0:
                    rs = i
            else:
                if rs >= 0 and (i - rs) >= min_s:
                    x0 = max(0, int(math.floor(rs * width / float(n))))
                    x1 = min(width, max(x0 + 2, int(math.ceil(i * width / float(n)))))
                    for y in range(height):
                        rb = rows[y]
                        for x in range(x0, x1):
                            off = x * 3
                            rb[off] = min(255, int(rb[off] * 0.25 + 191))
                            rb[off + 1] = min(255, int(rb[off + 1] * 0.25 + 30))
                            rb[off + 2] = min(255, int(rb[off + 2] * 0.25 + 30))
                rs = -1

    # Yellow RMS curve
    for x, y in enumerate(rms_ys):
        off = x * 3
        for yy in range(max(0, y - 1), min(height, y + 1)):
            rows[yy][off : off + 3] = b"\xff\xe8\x30"

    # Corner label
    cx = 6
    for ch in label:
        glyph = _BITMAP_FONT_5X7.get(ch.upper(), _BITMAP_FONT_5X7[" "])
        for r_i, bits in enumerate(glyph):
            py = 6 + r_i
            if py >= height:
                break
            for c_i, bit in enumerate(bits):
                px = cx + c_i
                if bit == "1" and px < width:
                    off = px * 3
                    rows[py][off : off + 3] = b"\xff\xff\xff"
        cx += 6
    return rows


def render_pairwise_spectrogram_png(
    wav_opt_a: WavSource,
    wav_opt_b: WavSource,
    *,
    sample_rate_a: Optional[int] = None,
    sample_rate_b: Optional[int] = None,
    width: int = 320,
    row_height: int = 80,
    force_stdlib_png: bool = False,
) -> str:
    """Render compact stacked 2-row spectrogram (`OPT 1` top, `OPT 2` bottom) as a PNG data URI."""
    if np is None:
        pcm_a, sr_a = _load_wav_samples_stdlib(wav_opt_a, sample_rate=sample_rate_a)
        pcm_b, sr_b = _load_wav_samples_stdlib(wav_opt_b, sample_rate=sample_rate_b)
        panel_a = _render_single_panel_stdlib(pcm_a, sr_a, width=width, height=row_height, label="OPT 1")
        panel_b = _render_single_panel_stdlib(pcm_b, sr_b, width=width, height=row_height, label="OPT 2")
        sep = [bytearray(b"\xdc\xdc\xdc" * width) for _ in range(3)]
        png_bytes = encode_rgb_png(panel_a + sep + panel_b, force_stdlib=True)
        return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

    pcm_a, sr_a = load_wav_mono_f32(wav_opt_a, sample_rate=sample_rate_a)
    pcm_b, sr_b = load_wav_mono_f32(wav_opt_b, sample_rate=sample_rate_b)
    panel_a = _render_single_panel_np(pcm_a, sr_a, width=width, height=row_height, label="OPT 1")
    panel_b = _render_single_panel_np(pcm_b, sr_b, width=width, height=row_height, label="OPT 2")
    sep = np.full((3, width, 3), 220, dtype=np.uint8)
    canvas = np.concatenate([panel_a, sep, panel_b], axis=0)
    png_bytes = encode_rgb_png(canvas, force_stdlib=force_stdlib_png)
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
