"""Audio ingest, dual-track extraction, waveform peaks, VAD, pause & crosstalk analysis.

Stdlib-first RIFF/WAVE engine (handles PCM16/PCM24/PCM32 and IEEE float32/64, mono & stereo)
paired with `ffmpeg`/`ffprobe` for non-WAV formats and high-quality sample-rate conversion.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.request import ProxyHandler, Request, build_opener

try:
    import numpy as _NP  # type: ignore
except Exception:
    _NP = None

from .schema import (
    DuplexClip,
    SourceRecording,
    StudioProject,
    file_sha256,
    is_remote_media_ref,
    make_id,
    sanitize_slug,
)

USER_SAMPLE_RATE = 16_000
ASSISTANT_SAMPLE_RATE = 24_000
CHUNK_MS = 160
USER_SAMPLES_PER_CHUNK = 2_560
ASSISTANT_SAMPLES_PER_CHUNK = 3_840

DEFAULT_STREAM_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB bounded LRU cache on local SSD
_STREAM_HTTP_OPENER = build_opener(ProxyHandler({}))
_WAV_HEADER_CACHE_LOCK = threading.RLock()
_WAV_HEADER_CACHE: Dict[str, Dict[str, int]] = {}
_STREAM_CACHE_LOCK = threading.RLock()


def _parse_wav_header_bytes(buf: bytes, total_size: int, label: str) -> Dict[str, int]:
    if len(buf) < 12 or buf[0:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {label}")
    audio_format: Optional[int] = None
    channels: Optional[int] = None
    sample_rate: Optional[int] = None
    bits_per_sample: Optional[int] = None
    data_offset: Optional[int] = None
    data_size = 0
    pos = 12
    buf_len = len(buf)
    while pos + 8 <= buf_len:
        chunk_id = buf[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", buf, pos + 4)[0]
        body_start = pos + 8
        if chunk_id == b"fmt " and body_start + 16 <= buf_len:
            fmt_end = min(buf_len, body_start + min(chunk_size, 40))
            fmt_body = buf[body_start:fmt_end]
            audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from("<HHIIHH", fmt_body, 0)
            if audio_format == 0xFFFE and len(fmt_body) >= 26:
                audio_format = struct.unpack_from("<H", fmt_body, 24)[0]
        elif chunk_id == b"data":
            data_offset = body_start
            data_size = min(chunk_size, max(0, total_size - body_start))
            if audio_format is not None:
                break
        pos = body_start + chunk_size + (chunk_size & 1)
    if (
        audio_format is None
        or channels is None
        or sample_rate is None
        or bits_per_sample is None
        or data_offset is None
    ):
        raise ValueError(f"Missing fmt or data chunk in WAV header: {label}")
    bytes_per_sample = bits_per_sample // 8
    block_align = max(1, channels * bytes_per_sample)
    total_frames = data_size // block_align
    return {
        "audio_format": int(audio_format),
        "channels": int(channels),
        "sample_rate": int(sample_rate),
        "bits_per_sample": int(bits_per_sample),
        "block_align": int(block_align),
        "data_offset": int(data_offset),
        "data_size": int(data_size),
        "total_frames": int(total_frames),
        "file_size": int(total_size),
    }


def _http_fetch_range(url: str, start: int, end_inclusive: int, *, timeout: float = 20.0) -> Tuple[bytes, int]:
    req = Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"}, method="GET")
    with _STREAM_HTTP_OPENER.open(req, timeout=timeout) as resp:
        data = resp.read()
        cr = resp.headers.get("Content-Range", "")
        m = re.search(r"/(\d+)$", cr)
        if m:
            total_size = int(m.group(1))
        else:
            cl = resp.headers.get("Content-Length")
            total_size = int(cl) if cl and cl.isdigit() else len(data)
            if resp.status == 200 and start > 0:
                data = data[start : end_inclusive + 1]
        return data, total_size


def read_remote_wav_header(url: str) -> Dict[str, int]:
    with _WAV_HEADER_CACHE_LOCK:
        cached = _WAV_HEADER_CACHE.get(url)
        if cached is not None:
            return cached
    raw, total_size = _http_fetch_range(url, 0, 65535)
    hdr = _parse_wav_header_bytes(raw, total_size, url)
    with _WAV_HEADER_CACHE_LOCK:
        if len(_WAV_HEADER_CACHE) > 4096:
            _WAV_HEADER_CACHE.clear()
        _WAV_HEADER_CACHE[url] = hdr
    return hdr


def _evict_stream_cache_if_needed(cache_dir: Path, max_bytes: int = DEFAULT_STREAM_CACHE_MAX_BYTES) -> None:
    if not cache_dir.is_dir():
        return
    entries: List[Tuple[float, int, Path]] = []
    total = 0
    for p in cache_dir.iterdir():
        if not p.is_file() or p.suffix != ".pcm":
            continue
        try:
            st = p.stat()
            entries.append((st.st_mtime, st.st_size, p))
            total += st.st_size
        except OSError:
            continue
    if total <= max_bytes:
        return
    target = int(max_bytes * 0.80)
    entries.sort(key=lambda x: x[0])
    for _, sz, p in entries:
        if total <= target:
            break
        try:
            p.unlink(missing_ok=True)
            total -= sz
        except OSError:
            continue


def _fetch_remote_slice_cached(
    url: str,
    byte_start: int,
    byte_end_exclusive: int,
    *,
    cache_dir: Optional[Path] = None,
    max_cache_bytes: int = DEFAULT_STREAM_CACHE_MAX_BYTES,
) -> bytes:
    if byte_end_exclusive <= byte_start:
        return b""
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        key = hashlib.sha256(f"{url}:{byte_start}:{byte_end_exclusive}".encode("utf-8")).hexdigest()[:24]
        cache_path = cache_dir / f"{key}.pcm"
        if cache_path.is_file():
            try:
                now = time.time()
                os.utime(cache_path, (now, now))
                return cache_path.read_bytes()
            except OSError:
                pass
    data, _ = _http_fetch_range(url, byte_start, byte_end_exclusive - 1)
    if cache_path is not None and data:
        with _STREAM_CACHE_LOCK:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, cache_path)
                _evict_stream_cache_if_needed(cache_dir, max_bytes=max_cache_bytes)
            except OSError:
                pass
    return data


def stream_cache_stats(project: StudioProject) -> Dict[str, Any]:
    """Return local bounded LRU stream cache file count and size in MB."""
    cdir = project.stream_cache_dir
    if not cdir.is_dir():
        return {"files": 0, "bytes": 0, "mb": 0.0, "limit_mb": round(DEFAULT_STREAM_CACHE_MAX_BYTES / (1024 * 1024), 1)}
    cnt = 0
    total = 0
    for p in cdir.iterdir():
        if p.is_file() and p.suffix == ".pcm":
            try:
                total += p.stat().st_size
                cnt += 1
            except OSError:
                continue
    return {
        "files": cnt,
        "bytes": total,
        "mb": round(total / (1024 * 1024), 2),
        "limit_mb": round(DEFAULT_STREAM_CACHE_MAX_BYTES / (1024 * 1024), 1),
    }


def clear_stream_cache(project: StudioProject) -> Dict[str, Any]:
    """Remove all locally cached remote PCM slices (recordings remain intact)."""
    with _STREAM_CACHE_LOCK:
        cdir = project.stream_cache_dir
        removed = 0
        if cdir.is_dir():
            for p in cdir.iterdir():
                if p.is_file() and p.suffix == ".pcm":
                    try:
                        p.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        pass
    return {"removed_files": removed, **stream_cache_stats(project)}


def is_clip_stream_cached(project: StudioProject, clip: DuplexClip, rec: SourceRecording) -> bool:
    """Fast check whether a streamed clip's remote PCM slice is already warm in local `_stream_cache`."""
    if not is_remote_media_ref(rec.primary_rel_path):
        return True
    cdir = project.stream_cache_dir
    if not cdir.is_dir():
        return False
    with _WAV_HEADER_CACHE_LOCK:
        hdr = _WAV_HEADER_CACHE.get(rec.primary_rel_path)
    if hdr is None:
        return False
    sr = hdr["sample_rate"]
    ba = hdr["block_align"]
    tf = hdr["total_frames"]
    f0 = max(0, min(tf, int(round(clip.source_start_ms * sr / 1000.0))))
    f1 = max(f0, min(tf, int(round(clip.source_end_ms * sr / 1000.0))))
    b0 = hdr["data_offset"] + f0 * ba
    b1 = hdr["data_offset"] + f1 * ba
    key = hashlib.sha256(f"{rec.primary_rel_path}:{b0}:{b1}".encode("utf-8")).hexdigest()[:24]
    return (cdir / f"{key}.pcm").is_file()


def read_wav_channels_f32(
    path: Union[str, Path],
    *,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    cache_dir: Optional[Path] = None,
) -> Tuple[List[List[float]], int]:
    """Read PCM16/24/32 or IEEE float32/64 WAV as per-channel float32 lists `[ch][sample]`.

    Supports both local WAV files and HTTP(S) Range-capable streaming URLs.
    When `start_ms` / `end_ms` are supplied, seeks directly inside the `data` chunk and reads
    only the requested time slice (avoiding decoding 10+ minute recordings for a 15s clip).
    """
    ref_str = str(path)
    if is_remote_media_ref(ref_str):
        hdr = read_remote_wav_header(ref_str)
        audio_format = hdr["audio_format"]
        channels = hdr["channels"]
        sample_rate = hdr["sample_rate"]
        bits_per_sample = hdr["bits_per_sample"]
        block_align = hdr["block_align"]
        data_offset = hdr["data_offset"]
        total_frames = hdr["total_frames"]
        if start_ms is not None or end_ms is not None:
            f0 = max(0, int(round((start_ms or 0) * sample_rate / 1000.0)))
            f1 = total_frames if end_ms is None else min(total_frames, int(round(end_ms * sample_rate / 1000.0)))
            f0 = min(f0, total_frames)
            f1 = max(f0, f1)
        else:
            f0, f1 = 0, total_frames
        b0 = data_offset + f0 * block_align
        b1 = data_offset + f1 * block_align
        pcm_bytes = _fetch_remote_slice_cached(ref_str, b0, b1, cache_dir=cache_dir)
    else:
        p = Path(path)
        audio_format = None
        channels = None
        sample_rate = None
        bits_per_sample = None
        data_offset = None
        data_size = 0

        with p.open("rb") as fh:
            header = fh.read(12)
            if len(header) < 12 or header[0:4] != b"RIFF" or header[8:12] != b"WAVE":
                raise ValueError(f"Not a valid RIFF/WAVE file: {p}")
            file_size = p.stat().st_size
            pos = 12
            while pos + 8 <= file_size:
                fh.seek(pos)
                ch_hdr = fh.read(8)
                if len(ch_hdr) < 8:
                    break
                chunk_id = ch_hdr[0:4]
                chunk_size = struct.unpack_from("<I", ch_hdr, 4)[0]
                body_start = pos + 8
                body_size = min(chunk_size, max(0, file_size - body_start))
                if chunk_id == b"fmt " and body_size >= 16:
                    fmt_body = fh.read(min(body_size, 40))
                    audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                        "<HHIIHH", fmt_body, 0
                    )
                    if audio_format == 0xFFFE and len(fmt_body) >= 26:
                        audio_format = struct.unpack_from("<H", fmt_body, 24)[0]
                elif chunk_id == b"data":
                    data_offset = body_start
                    data_size = body_size
                    if audio_format is not None:
                        break
                pos = body_start + chunk_size + (chunk_size & 1)

            if (
                audio_format is None
                or channels is None
                or sample_rate is None
                or bits_per_sample is None
                or data_offset is None
            ):
                raise ValueError(f"Missing fmt or data chunk in WAV: {p}")

            bytes_per_sample = bits_per_sample // 8
            block_align = max(1, channels * bytes_per_sample)
            total_frames = data_size // block_align

            if start_ms is not None or end_ms is not None:
                f0 = max(0, int(round((start_ms or 0) * sample_rate / 1000.0)))
                f1 = total_frames if end_ms is None else min(total_frames, int(round(end_ms * sample_rate / 1000.0)))
                f0 = min(f0, total_frames)
                f1 = max(f0, f1)
                fh.seek(data_offset + f0 * block_align)
                pcm_bytes = fh.read((f1 - f0) * block_align)
            else:
                fh.seek(data_offset)
                pcm_bytes = fh.read(total_frames * block_align)

    if _NP is not None and (audio_format, bits_per_sample) in ((3, 32), (3, 64), (1, 16), (1, 32)):
        bps = bits_per_sample // 8
        frame_bytes = channels * bps
        n_frames = len(pcm_bytes) // frame_bytes if frame_bytes > 0 else 0
        if n_frames == 0:
            return [[] for _ in range(channels)], int(sample_rate)
        raw_buf = pcm_bytes[: n_frames * frame_bytes]
        if audio_format == 3 and bits_per_sample == 32:
            arr = _NP.frombuffer(raw_buf, dtype="<f4")
        elif audio_format == 3 and bits_per_sample == 64:
            arr = _NP.frombuffer(raw_buf, dtype="<f8")
        elif audio_format == 1 and bits_per_sample == 16:
            arr = _NP.frombuffer(raw_buf, dtype="<i2").astype(_NP.float64) * (1.0 / 32768.0)
        else:
            arr = _NP.frombuffer(raw_buf, dtype="<i4").astype(_NP.float64) * (1.0 / 2147483648.0)
        if channels == 1:
            return [arr.tolist()], int(sample_rate)
        mat = arr.reshape(n_frames, channels)
        return [mat[:, ch].tolist() for ch in range(channels)], int(sample_rate)

    if audio_format == 3 and bits_per_sample == 32:
        count = len(pcm_bytes) // 4
        interleaved = list(struct.unpack_from(f"<{count}f", pcm_bytes, 0))
    elif audio_format == 3 and bits_per_sample == 64:
        count = len(pcm_bytes) // 8
        interleaved = [float(v) for v in struct.unpack_from(f"<{count}d", pcm_bytes, 0)]
    elif audio_format == 1 and bits_per_sample == 16:
        count = len(pcm_bytes) // 2
        interleaved = [v / 32768.0 for v in struct.unpack_from(f"<{count}h", pcm_bytes, 0)]
    elif audio_format == 1 and bits_per_sample == 24:
        n_samples = len(pcm_bytes) // 3
        interleaved = []
        for i in range(n_samples):
            b0, b1, b2 = pcm_bytes[i * 3], pcm_bytes[i * 3 + 1], pcm_bytes[i * 3 + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            interleaved.append(val / 8388608.0)
    elif audio_format == 1 and bits_per_sample == 32:
        count = len(pcm_bytes) // 4
        interleaved = [v / 2147483648.0 for v in struct.unpack_from(f"<{count}i", pcm_bytes, 0)]
    else:
        raise ValueError(
            f"Unsupported WAV format={audio_format} bits={bits_per_sample} in {ref_str}"
        )

    n_frames = len(interleaved) // channels
    if channels == 1:
        return [interleaved[:n_frames]], int(sample_rate)
    out: List[List[float]] = [[] for _ in range(channels)]
    for ch in range(channels):
        out[ch] = interleaved[ch : n_frames * channels : channels]
    return out, int(sample_rate)


def write_wav_pcm16(
    path: Union[str, Path],
    channels_data: Sequence[Sequence[float]],
    sample_rate: int,
) -> Path:
    """Write 16-bit PCM WAV from `[ch][sample]` float lists in `[-1.0, 1.0]`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ch_count = len(channels_data)
    if ch_count == 0:
        raise ValueError("write_wav_pcm16 requires at least one channel")
    n_frames = min(len(c) for c in channels_data)
    if ch_count == 1:
        ints = [max(-32768, min(32767, int(round(float(x) * 32767.0)))) for x in channels_data[0][:n_frames]]
    else:
        ints = []
        for i in range(n_frames):
            for ch in range(ch_count):
                x = float(channels_data[ch][i])
                ints.append(max(-32768, min(32767, int(round(x * 32767.0)))))
    data = struct.pack(f"<{len(ints)}h", *ints)
    block_align = ch_count * 2
    byte_rate = int(sample_rate) * block_align
    fmt = struct.pack("<HHIIHH", 1, ch_count, int(sample_rate), byte_rate, block_align, 16)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    header = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    out.write_bytes(header + body)
    return out


def write_wav_ieee_f32_mono(
    path: Union[str, Path], samples: Sequence[float], sample_rate: int = USER_SAMPLE_RATE
) -> Path:
    """Write mono 32-bit IEEE float WAV matching `lfm3-duplex-v1` `audio_cache` expectations."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    data = struct.pack(f"<{n}f", *[float(x) for x in samples])
    fmt = struct.pack("<HHIIHH", 3, 1, int(sample_rate), int(sample_rate) * 4, 4, 32)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    header = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    out.write_bytes(header + body)
    return out


def resample_mono(samples: Sequence[float], src_sr: int, dst_sr: int) -> List[float]:
    """Resample mono float PCM using `scipy.signal.resample_poly`, `ffmpeg`, or linear fallback."""
    if src_sr == dst_sr or not samples:
        return list(samples)
    try:
        import numpy as np  # type: ignore
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(int(src_sr), int(dst_sr))
        arr = np.asarray(samples, dtype=np.float32)
        return resample_poly(arr, int(dst_sr) // g, int(src_sr) // g).astype(np.float32).tolist()
    except Exception:
        pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None and len(samples) >= 32:
        try:
            with tempfile.TemporaryDirectory() as td:
                in_wav = Path(td) / "in.wav"
                out_wav = Path(td) / "out.wav"
                write_wav_ieee_f32_mono(in_wav, samples, sample_rate=src_sr)
                proc = subprocess.run(
                    [
                        ffmpeg,
                        "-nostdin",
                        "-y",
                        "-loglevel",
                        "error",
                        "-i",
                        str(in_wav),
                        "-ac",
                        "1",
                        "-ar",
                        str(int(dst_sr)),
                        "-c:a",
                        "pcm_f32le",
                        str(out_wav),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode == 0 and out_wav.is_file():
                    chs, _ = read_wav_channels_f32(out_wav)
                    return chs[0]
        except Exception:
            pass

    # Pure-Python linear interpolation fallback (hermetic for unit tests)
    src_n = len(samples)
    dst_n = max(1, int(round(src_n * (dst_sr / float(src_sr)))))
    ratio = (src_n - 1) / float(max(dst_n - 1, 1))
    out = []
    for i in range(dst_n):
        pos = i * ratio
        lo = int(math.floor(pos))
        hi = min(src_n - 1, lo + 1)
        frac = pos - lo
        out.append(float(samples[lo]) * (1.0 - frac) + float(samples[hi]) * frac)
    return out


def normalize_to_wav(src_path: Union[str, Path], dst_wav: Path, *, max_channels: int = 2) -> Tuple[int, int, int]:
    """Ingest any audio file into an immutable uncompressed PCM WAV under `raw_audio/`.

    Returns `(sample_rate, channels, duration_ms)`.
    """
    src = Path(src_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)

    # Fast path: valid RIFF WAV already readable by our pure-Python parser -> copy bit-exact
    if src.suffix.lower() == ".wav":
        try:
            chs, sr = read_wav_channels_f32(src)
            if chs and chs[0]:
                if len(chs) <= max_channels:
                    shutil.copy2(src, dst_wav)
                    dur_ms = max(1, int(round(len(chs[0]) * 1000.0 / float(sr))))
                    return sr, len(chs), dur_ms
                write_wav_pcm16(dst_wav, chs[:max_channels], sr)
                dur_ms = max(1, int(round(len(chs[0]) * 1000.0 / float(sr))))
                return sr, max_channels, dur_ms
        except Exception:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"Cannot decode non-WAV audio {src.name}: `ffmpeg` is not installed on PATH"
        )
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or not dst_wav.is_file():
        raise RuntimeError(f"ffmpeg failed decoding {src.name}: {proc.stderr[-400:]}")
    chs, sr = read_wav_channels_f32(dst_wav)
    if len(chs) > max_channels:
        write_wav_pcm16(dst_wav, chs[:max_channels], sr)
        chs = chs[:max_channels]
    dur_ms = max(1, int(round(len(chs[0]) * 1000.0 / float(sr))))
    return sr, len(chs), dur_ms


def estimate_recording_acoustics(samples: Sequence[float], sample_rate: int) -> Tuple[float, float, str]:
    """Estimate (noise_floor_dbfs, snr_db, suggested_acoustic_scene) on a mono track using 100 ms frames."""
    if not samples or sample_rate <= 0:
        return -60.0, 0.0, "quiet_room"
    win = max(1, int(round(sample_rate * 0.1)))
    frame_dbs: List[float] = []
    for i in range(0, len(samples), win):
        seg = samples[i : i + win]
        if len(seg) < win // 2:
            continue
        frame_dbs.append(rms_db(seg))
    if not frame_dbs:
        db = rms_db(samples)
        return round(db, 1), 0.0, "quiet_room"
    frame_dbs.sort()
    n = len(frame_dbs)
    p15 = frame_dbs[min(n - 1, max(0, int(0.15 * (n - 1))))]
    p90 = frame_dbs[min(n - 1, max(0, int(0.90 * (n - 1))))]
    noise_floor = round(max(-80.0, p15), 1)
    snr = round(max(0.0, p90 - p15), 1)
    if noise_floor <= -46.0:
        scene = "quiet_room"
    elif noise_floor <= -34.0:
        scene = "indoor_ambience"
    else:
        scene = "street_car"
    return noise_floor, snr, scene


def import_source_recording(
    project: StudioProject,
    primary_file: Union[str, Path],
    *,
    assistant_file: Optional[Union[str, Path]] = None,
    name: Optional[str] = None,
    cluster_id: Optional[str] = None,
    user_speaker_id: str = "spk_user_01",
    assistant_speaker_id: str = "spk_asst_01",
    acoustic_scene: Optional[str] = None,
    swap_channels: bool = False,
    locked_split: Optional[str] = None,
    notes: str = "",
    auto_create_clip: bool = True,
    auto_clip_max_ms: int = 90_000,
) -> Tuple[SourceRecording, Optional[DuplexClip]]:
    """Import an immutable `SourceRecording` into `project/raw_audio/` and optionally create a 1:1 clip."""
    src_primary = Path(primary_file).expanduser().resolve()
    rec_id = make_id("rec")
    base_name = name.strip() if (name and name.strip()) else src_primary.stem
    slug = sanitize_slug(base_name, fallback=rec_id)

    primary_dst = project.raw_audio_dir / f"{rec_id}_{slug}.wav"
    sr, ch_count, dur_ms = normalize_to_wav(src_primary, primary_dst, max_channels=2)
    assistant_rel: Optional[str] = None

    if assistant_file is not None:
        src_asst = Path(assistant_file).expanduser().resolve()
        asst_dst = project.raw_audio_dir / f"{rec_id}_{slug}_assistant.wav"
        a_sr, _, a_dur_ms = normalize_to_wav(src_asst, asst_dst, max_channels=1)
        # Ensure paired files align cleanly in duration (keep max duration; extraction zero-pads short tail)
        dur_ms = max(dur_ms, a_dur_ms)
        if a_sr != sr:
            a_chs, _ = read_wav_channels_f32(asst_dst)
            write_wav_pcm16(asst_dst, [resample_mono(a_chs[0], a_sr, sr)], sr)
        layout = "paired_dual"
        ch_count = 2
        assistant_rel = str(asst_dst.relative_to(project.root).as_posix())
    else:
        layout = "stereo_lr" if ch_count >= 2 else "mono"

    # Measure acoustic noise floor & SNR on user channel to track corpus environmental diversity
    p_chs_probe, p_sr_probe = read_wav_channels_f32(primary_dst)
    user_probe = p_chs_probe[1] if (layout == "stereo_lr" and swap_channels and len(p_chs_probe) > 1) else p_chs_probe[0]
    est_floor_db, est_snr_db, est_scene = estimate_recording_acoustics(user_probe, p_sr_probe)
    chosen_scene = (acoustic_scene or "").strip() or est_scene

    rec = SourceRecording(
        id=rec_id,
        name=base_name,
        channel_layout=layout,
        primary_rel_path=str(primary_dst.relative_to(project.root).as_posix()),
        assistant_rel_path=assistant_rel,
        acoustic_scene=chosen_scene,
        noise_floor_dbfs=est_floor_db,
        snr_db=est_snr_db,
        swap_channels=bool(swap_channels),
        sample_rate=sr,
        channels=ch_count,
        duration_ms=dur_ms,
        sha256=file_sha256(primary_dst),
        cluster_id=(cluster_id or f"cluster_{slug}_{rec_id[-4:]}").strip(),
        user_speaker_id=user_speaker_id.strip() or "spk_user_01",
        assistant_speaker_id=assistant_speaker_id.strip() or "spk_asst_01",
        locked_split=locked_split or None,
        notes=notes,
    )
    project.save_recording(rec)

    created_clip: Optional[DuplexClip] = None
    if auto_create_clip and dur_ms <= auto_clip_max_ms:
        created_clip = DuplexClip(
            id=make_id("clip"),
            title=base_name,
            recording_id=rec.id,
            source_start_ms=0,
            source_end_ms=dur_ms,
            topic=base_name,
        )
        project.save_clip(created_clip, actor="system:import", reason="auto_clip_1to1")
    return rec, created_clip


def register_stream_recording(
    project: StudioProject,
    primary_url: str,
    *,
    assistant_url: Optional[str] = None,
    name: str,
    cluster_id: str,
    user_speaker_id: str = "spk_user_01",
    assistant_speaker_id: str = "spk_asst_01",
    sample_rate: Optional[int] = None,
    channels: Optional[int] = None,
    duration_ms: Optional[int] = None,
    user_channel: int = 0,
    assistant_channel: int = 1,
    side_channels: Sequence[int] = (),
    stream_source_id: Optional[str] = None,
    acoustic_scene: Optional[str] = None,
    swap_channels: bool = False,
    locked_split: Optional[str] = None,
    notes: str = "",
    probe_acoustics: bool = False,
) -> SourceRecording:
    """Register a zero-copy HTTP Range streaming `SourceRecording` (writes 0 bytes to `raw_audio/`)."""
    if not is_remote_media_ref(primary_url):
        raise ValueError(f"primary_url must be http(s):// URL, got {primary_url!r}")
    if assistant_url is not None and not is_remote_media_ref(assistant_url):
        raise ValueError(f"assistant_url must be http(s):// URL, got {assistant_url!r}")

    if sample_rate is None or channels is None or duration_ms is None:
        hdr = read_remote_wav_header(primary_url)
        sample_rate = hdr["sample_rate"]
        channels = hdr["channels"]
        duration_ms = max(1, int(round(hdr["total_frames"] * 1000.0 / float(sample_rate))))
        if assistant_url is not None:
            ahdr = read_remote_wav_header(assistant_url)
            a_dur = max(1, int(round(ahdr["total_frames"] * 1000.0 / float(ahdr["sample_rate"]))))
            duration_ms = max(duration_ms, a_dur)

    layout = "paired_dual" if assistant_url else ("stereo_lr" if int(channels) >= 2 else "mono")
    est_floor_db: Optional[float] = None
    est_snr_db: Optional[float] = None
    chosen_scene = (acoustic_scene or "").strip() or "unknown"
    if probe_acoustics:
        try:
            probe_end = min(int(duration_ms), 4000)
            p_chs, p_sr = read_wav_channels_f32(
                primary_url, start_ms=0, end_ms=probe_end, cache_dir=project.stream_cache_dir
            )
            u_idx = assistant_channel if (layout == "stereo_lr" and swap_channels and assistant_channel < len(p_chs)) else user_channel
            u_probe = p_chs[u_idx] if u_idx < len(p_chs) else p_chs[0]
            est_floor_db, est_snr_db, est_scene = estimate_recording_acoustics(u_probe, p_sr)
            if chosen_scene == "unknown":
                chosen_scene = est_scene
        except Exception:
            pass

    rec_id = make_id("rec")
    sig = hashlib.sha256(f"stream:{primary_url}|{assistant_url or ''}|{duration_ms}".encode("utf-8")).hexdigest()
    rec = SourceRecording(
        id=rec_id,
        name=name.strip() or rec_id,
        channel_layout=layout,
        primary_rel_path=primary_url,
        assistant_rel_path=assistant_url,
        storage_mode="stream_http",
        stream_source_id=stream_source_id,
        user_channel=int(user_channel),
        assistant_channel=int(assistant_channel),
        side_channels=[int(c) for c in side_channels],
        acoustic_scene=chosen_scene,
        noise_floor_dbfs=est_floor_db,
        snr_db=est_snr_db,
        swap_channels=bool(swap_channels),
        sample_rate=int(sample_rate),
        channels=max(2, int(channels)) if layout == "paired_dual" else int(channels),
        duration_ms=int(duration_ms),
        sha256=sig,
        cluster_id=cluster_id.strip(),
        user_speaker_id=user_speaker_id.strip() or "spk_user_01",
        assistant_speaker_id=assistant_speaker_id.strip() or "spk_asst_01",
        locked_split=locked_split or None,
        notes=notes,
    )
    project.save_recording(rec)
    return rec


def load_recording_tracks(
    project: StudioProject,
    rec: SourceRecording,
    *,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
) -> Tuple[List[float], List[float], int]:
    """Return `(user_samples, assistant_samples, sample_rate)` honoring layout, multi-channel side-talk & `swap_channels`."""
    primary_ref: Union[str, Path] = (
        rec.primary_rel_path
        if is_remote_media_ref(rec.primary_rel_path)
        else project.resolve_rel_path(rec.primary_rel_path)
    )
    p_chs, sr = read_wav_channels_f32(
        primary_ref,
        start_ms=start_ms,
        end_ms=end_ms,
        cache_dir=project.stream_cache_dir,
    )

    if rec.channel_layout == "paired_dual":
        assert rec.assistant_rel_path is not None
        asst_ref: Union[str, Path] = (
            rec.assistant_rel_path
            if is_remote_media_ref(rec.assistant_rel_path)
            else project.resolve_rel_path(rec.assistant_rel_path)
        )
        a_chs, a_sr = read_wav_channels_f32(
            asst_ref,
            start_ms=start_ms,
            end_ms=end_ms,
            cache_dir=project.stream_cache_dir,
        )
        u_raw = p_chs[0]
        a_raw = a_chs[0] if a_sr == sr else resample_mono(a_chs[0], a_sr, sr)
        max_n = max(len(u_raw), len(a_raw))
        if len(u_raw) < max_n:
            u_raw = u_raw + [0.0] * (max_n - len(u_raw))
        if len(a_raw) < max_n:
            a_raw = a_raw + [0.0] * (max_n - len(a_raw))
        return (a_raw, u_raw, sr) if rec.swap_channels else (u_raw, a_raw, sr)

    if rec.channel_layout == "stereo_lr" and len(p_chs) >= 2:
        u_idx = rec.user_channel if 0 <= rec.user_channel < len(p_chs) else 0
        a_idx = rec.assistant_channel if 0 <= rec.assistant_channel < len(p_chs) else 1
        left = list(p_chs[u_idx])
        right = list(p_chs[a_idx])
        if rec.side_channels:
            # Mix extra 3ch/4ch bystander channels into the user mic track for real `side_talk` modeling
            for sc in rec.side_channels:
                if 0 <= sc < len(p_chs) and sc != u_idx and sc != a_idx:
                    other = p_chs[sc]
                    for i in range(min(len(left), len(other))):
                        v = left[i] + 0.75 * other[i]
                        left[i] = 0.98 if v > 0.98 else (-0.98 if v < -0.98 else v)
        return (right, left, sr) if rec.swap_channels else (left, right, sr)

    # Mono layout: both views reference the mono capture (compiler blocks unoverridden overlaps!)
    mono = p_chs[0]
    return list(mono), list(mono), sr


def rms_db(samples: Sequence[float]) -> float:
    if not samples:
        return -120.0
    if _NP is not None and len(samples) >= 64:
        arr = _NP.asarray(samples, dtype=_NP.float64)
        sq = float(_NP.dot(arr, arr)) / float(arr.size)
        return round(20.0 * math.log10(max(math.sqrt(sq), 1e-6)), 2)
    sq = sum(float(x) * float(x) for x in samples) / float(len(samples))
    return round(20.0 * math.log10(max(math.sqrt(sq), 1e-6)), 2)


def _apply_gain(samples: Sequence[float], gain_db: float) -> List[float]:
    if abs(gain_db) < 1e-3:
        return list(samples)
    factor = 10.0 ** (float(gain_db) / 20.0)
    if _NP is not None and len(samples) >= 64:
        arr = _NP.asarray(samples, dtype=_NP.float64) * factor
        return _NP.clip(arr, -0.99, 0.99).tolist()
    return [max(-0.99, min(0.99, float(x) * factor)) for x in samples]


def _apply_micro_fade(samples: List[float], sr: int, fade_ms: float = 6.0) -> List[float]:
    n = len(samples)
    fade_n = min(n // 2, max(1, int(sr * fade_ms / 1000.0)))
    if fade_n <= 0:
        return samples
    out = list(samples)
    for i in range(fade_n):
        g = i / float(fade_n)
        out[i] *= g
        out[n - 1 - i] *= g
    return out


def generate_room_noise(
    num_samples: int,
    sr: int,
    *,
    seed_key: str,
    target_rms_db: float = -50.0,
    donor_samples: Optional[Sequence[float]] = None,
) -> List[float]:
    """Generate realistic low-level room floor (sampled from quietest recording window or pink floor)."""
    if num_samples <= 0:
        return []

    if donor_samples and len(donor_samples) >= int(sr * 0.4):
        win_n = int(sr * 0.4)
        step_n = max(1, win_n // 2)
        best_rms = 999.0
        best_start: Optional[int] = None
        if _NP is not None:
            d_arr = _NP.asarray(donor_samples, dtype=_NP.float64)
            csum = _NP.empty(d_arr.size + 1, dtype=_NP.float64)
            csum[0] = 0.0
            _NP.cumsum(d_arr * d_arr, out=csum[1:])
            starts = _NP.arange(0, d_arr.size - win_n + 1, step_n, dtype=_NP.int64)
            if starts.size > 0:
                sqs = _NP.maximum((csum[starts + win_n] - csum[starts]) / float(win_n), 0.0)
                dbs = _NP.round(20.0 * _NP.log10(_NP.maximum(_NP.sqrt(sqs), 1e-6)), 2)
                for idx, db in enumerate(dbs.tolist()):
                    if -68.0 <= db <= -38.0 and db < best_rms:
                        best_rms = db
                        best_start = int(starts[idx])
        else:
            for start in range(0, len(donor_samples) - win_n + 1, step_n):
                db = rms_db(donor_samples[start : start + win_n])
                if -68.0 <= db <= -38.0 and db < best_rms:
                    best_rms = db
                    best_start = start
        best_slice: Optional[List[float]] = (
            list(donor_samples[best_start : best_start + win_n]) if best_start is not None else None
        )
        if best_slice is not None:
            # Crossfade-tile the quiet room slice cleanly
            xf = min(len(best_slice) // 8, int(sr * 0.03))
            out: List[float] = []
            tile = _apply_micro_fade(best_slice, sr, fade_ms=15.0)
            stride = max(1, len(tile) - xf)
            while len(out) < num_samples:
                if not out:
                    out.extend(tile)
                else:
                    for k in range(xf):
                        idx = len(out) - xf + k
                        if 0 <= idx < len(out):
                            alpha = k / float(max(xf, 1))
                            out[idx] = out[idx] * (1.0 - alpha) + tile[k] * alpha
                    out.extend(tile[xf:])
            return out[:num_samples]

    # Deterministic gentle pink-filtered room floor (~-50 dBFS)
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    state = int.from_bytes(digest[:8], "little") or 0x9E3779B97F4A7C15
    target_amp = 10.0 ** (target_rms_db / 20.0)
    b0 = b1 = b2 = 0.0
    raw: List[float] = []
    for _ in range(num_samples):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        white = ((state >> 33) / float(1 << 31)) * 2.0 - 1.0
        b0 = 0.997 * b0 + white * 0.029
        b1 = 0.985 * b1 + white * 0.032
        b2 = 0.950 * b2 + white * 0.048
        raw.append(b0 + b1 + b2 + white * 0.015)
    cur_rms = math.sqrt(max(sum(x * x for x in raw) / float(len(raw)), 1e-12))
    scale = target_amp / cur_rms
    return [max(-0.5, min(0.5, x * scale)) for x in raw]


def _extract_clip_tracks_impl(
    project: StudioProject,
    clip: DuplexClip,
    *,
    apply_assistant_mask: Optional[bool] = None,
    need_unmasked: bool = False,
) -> Tuple[List[float], List[float], List[float]]:
    """Shared single-pass extractor returning `(user_16k, assistant_24k, assistant_24k_unmasked)`."""
    rec = project.get_recording(clip.recording_id)
    u_slice, a_slice, src_sr = load_recording_tracks(
        project,
        rec,
        start_ms=clip.source_start_ms,
        end_ms=clip.source_end_ms,
    )

    u_16k = resample_mono(u_slice, src_sr, USER_SAMPLE_RATE)
    a_24k = resample_mono(a_slice, src_sr, ASSISTANT_SAMPLE_RATE)

    u_16k = _apply_gain(u_16k, clip.user_gain_db)
    a_24k = _apply_gain(a_24k, clip.assistant_gain_db)

    if clip.leading_noise_prepend_ms > 0:
        n_pre_u = int(round(clip.leading_noise_prepend_ms * USER_SAMPLE_RATE / 1000.0))
        n_pre_a = int(round(clip.leading_noise_prepend_ms * ASSISTANT_SAMPLE_RATE / 1000.0))
        donor = u_16k if clip.leading_noise_mode == "sampled_room_floor" else None
        pre_u = generate_room_noise(
            n_pre_u,
            USER_SAMPLE_RATE,
            seed_key=f"{clip.id}:lead_u",
            target_rms_db=-50.0,
            donor_samples=donor,
        )
        u_16k = pre_u + u_16k
        a_24k = [0.0] * n_pre_a + a_24k

    eff_u_len = max(1, int(round(clip.effective_duration_ms * USER_SAMPLE_RATE / 1000.0)))
    eff_a_len = max(1, int(round(clip.effective_duration_ms * ASSISTANT_SAMPLE_RATE / 1000.0)))
    if len(u_16k) < eff_u_len:
        u_16k = u_16k + [0.0] * (eff_u_len - len(u_16k))
    else:
        u_16k = u_16k[:eff_u_len]
    if len(a_24k) < eff_a_len:
        a_24k = a_24k + [0.0] * (eff_a_len - len(a_24k))
    else:
        a_24k = a_24k[:eff_a_len]

    # Mask outside assistant spans if requested (keeps stereo audition & mono clips clean)
    should_mask = clip.mute_assistant_outside_spans if apply_assistant_mask is None else apply_assistant_mask
    asst_spans = [sp for sp in clip.track_spans if sp.track == "assistant"]
    a_24k_unmasked = a_24k
    if should_mask and (asst_spans or rec.channel_layout == "mono"):
        masked = [0.0] * len(a_24k)
        for sp in asst_spans:
            i0 = max(0, min(len(a_24k), int(round(sp.start_ms * ASSISTANT_SAMPLE_RATE / 1000.0))))
            i1 = max(i0, min(len(a_24k), int(round(sp.end_ms * ASSISTANT_SAMPLE_RATE / 1000.0))))
            seg = _apply_micro_fade(a_24k[i0:i1], ASSISTANT_SAMPLE_RATE, fade_ms=6.0)
            masked[i0 : i0 + len(seg)] = seg
        if need_unmasked:
            a_24k_unmasked = a_24k
        a_24k = masked

    # Splice clean per-span assistant audio overrides (if bound)
    for sp in asst_spans:
        if sp.audio_override is None:
            continue
        ov_path = project.resolve_rel_path(sp.audio_override.rel_path)
        if not ov_path.is_file():
            continue
        ov_chs, ov_sr = read_wav_channels_f32(ov_path)
        ov_24k = resample_mono(ov_chs[0], ov_sr, ASSISTANT_SAMPLE_RATE)
        i0 = max(0, min(len(a_24k), int(round(sp.start_ms * ASSISTANT_SAMPLE_RATE / 1000.0))))
        i1 = max(i0, min(len(a_24k), int(round(sp.end_ms * ASSISTANT_SAMPLE_RATE / 1000.0))))
        target_n = i1 - i0
        if target_n <= 0:
            continue
        if len(ov_24k) < target_n:
            ov_24k = ov_24k + [0.0] * (target_n - len(ov_24k))
        else:
            ov_24k = ov_24k[:target_n]
        ov_24k = _apply_micro_fade(ov_24k, ASSISTANT_SAMPLE_RATE, fade_ms=6.0)
        a_24k[i0:i1] = ov_24k
        if need_unmasked and a_24k_unmasked is not a_24k:
            a_24k_unmasked[i0:i1] = ov_24k

    return u_16k, a_24k, a_24k_unmasked


def extract_clip_tracks(
    project: StudioProject,
    clip: DuplexClip,
    *,
    apply_assistant_mask: Optional[bool] = None,
) -> Tuple[List[float], List[float]]:
    """Extract aligned `(user_16k, assistant_24k)` float32 PCM for `clip`."""
    u_16k, a_24k, _ = _extract_clip_tracks_impl(
        project, clip, apply_assistant_mask=apply_assistant_mask, need_unmasked=False
    )
    return u_16k, a_24k


def extract_clip_tracks_with_unmasked(
    project: StudioProject,
    clip: DuplexClip,
) -> Tuple[List[float], List[float], List[float]]:
    """Single-pass extraction returning `(user_16k, assistant_24k_masked, assistant_24k_unmasked)`."""
    return _extract_clip_tracks_impl(project, clip, apply_assistant_mask=None, need_unmasked=True)


def mix_stereo_audition(user_16k: Sequence[float], asst_24k: Sequence[float]) -> Tuple[List[float], List[float]]:
    """Build 24 kHz stereo mix (Left-biased User 0.85/0.30, Right-biased Assistant 0.30/0.90)."""
    user_24k = resample_mono(user_16k, USER_SAMPLE_RATE, ASSISTANT_SAMPLE_RATE)
    n = max(len(user_24k), len(asst_24k))
    if len(user_24k) < n:
        user_24k = user_24k + [0.0] * (n - len(user_24k))
    asst_list = list(asst_24k) + [0.0] * (n - len(asst_24k))
    left = [0.0] * n
    right = [0.0] * n
    peak = 0.0
    for i in range(n):
        u = float(user_24k[i])
        a = float(asst_list[i])
        lv = 0.85 * u + 0.30 * a
        rv = 0.30 * u + 0.90 * a
        left[i] = lv
        right[i] = rv
        peak = max(peak, abs(lv), abs(rv))
    gain = (0.94 / peak) if peak > 0.94 else 1.0
    if gain < 1.0:
        left = [x * gain for x in left]
        right = [x * gain for x in right]
    return left, right


def compute_peaks(samples: Sequence[float], bins: int = 800) -> List[float]:
    """Compute normalized peak amplitudes `[0.0 .. 1.0]` in `bins` uniform time buckets."""
    n = len(samples)
    if n == 0 or bins <= 0:
        return []
    actual_bins = min(bins, n)
    out: List[float] = []
    for b in range(actual_bins):
        i0 = (b * n) // actual_bins
        i1 = max(i0 + 1, ((b + 1) * n) // actual_bins)
        mx = 0.0
        for x in samples[i0:i1]:
            ax = abs(float(x))
            if ax > mx:
                mx = ax
        out.append(round(min(1.0, mx), 4))
    return out


def compute_chunk_rms_db(samples_16k: Sequence[float], num_chunks: int) -> List[float]:
    out: List[float] = []
    for i in range(num_chunks):
        s0 = i * USER_SAMPLES_PER_CHUNK
        s1 = s0 + USER_SAMPLES_PER_CHUNK
        seg = samples_16k[s0:s1]
        out.append(rms_db(seg) if seg else -120.0)
    return out


def detect_vad_spans(
    samples: Sequence[float],
    sr: int,
    *,
    threshold_db: float = -36.0,
    frame_ms: int = 20,
    min_speech_ms: int = 160,
    min_silence_ms: int = 320,
    pad_ms: int = 60,
) -> List[Tuple[int, int]]:
    """Deterministic energy VAD returning non-overlapping `(start_ms, end_ms)` active regions."""
    n = len(samples)
    if n == 0 or sr <= 0:
        return []
    frame_n = max(1, int(round(sr * frame_ms / 1000.0)))
    total_ms = int(round(n * 1000.0 / float(sr)))
    num_frames = (n + frame_n - 1) // frame_n
    active = []
    for i in range(num_frames):
        seg = samples[i * frame_n : min(n, (i + 1) * frame_n)]
        active.append(rms_db(seg) >= threshold_db)

    raw_spans: List[Tuple[int, int]] = []
    in_speech = False
    start_f = 0
    for i, flag in enumerate(active):
        if flag and not in_speech:
            in_speech = True
            start_f = i
        elif not flag and in_speech:
            in_speech = False
            raw_spans.append((start_f * frame_ms, min(total_ms, i * frame_ms)))
    if in_speech:
        raw_spans.append((start_f * frame_ms, total_ms))

    # Merge short gaps (< min_silence_ms)
    merged: List[Tuple[int, int]] = []
    for s, e in raw_spans:
        if merged and (s - merged[-1][1]) < min_silence_ms:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Filter ultra-short blips and apply gentle padding without colliding
    result: List[Tuple[int, int]] = []
    for s, e in merged:
        if (e - s) < min_speech_ms:
            continue
        ps = max(0, s - pad_ms)
        pe = min(total_ms, e + pad_ms)
        if result and ps < result[-1][1]:
            mid = (result[-1][1] + ps) // 2
            result[-1] = (result[-1][0], mid)
            ps = mid
        if pe > ps:
            result.append((ps, pe))
    return result


def detect_internal_pauses(
    samples: Sequence[float],
    sr: int,
    span_start_ms: int,
    span_end_ms: int,
    *,
    silence_threshold_db: float = -40.0,
    min_pause_ms: int = 480,
    frame_ms: int = 40,
) -> List[Tuple[int, int]]:
    """Detect internal silent gaps `>= min_pause_ms` inside an assistant `TrackSpan`."""
    i0 = max(0, int(round(span_start_ms * sr / 1000.0)))
    i1 = min(len(samples), int(round(span_end_ms * sr / 1000.0)))
    seg = samples[i0:i1]
    if len(seg) < int(sr * (min_pause_ms / 1000.0)):
        return []
    frame_n = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = len(seg) // frame_n
    if _NP is not None and n_frames > 0:
        arr = _NP.asarray(seg[: n_frames * frame_n], dtype=_NP.float64).reshape(n_frames, frame_n)
        rms = _NP.sqrt(_NP.maximum(_NP.mean(arr * arr, axis=1), 1e-12))
        dbs = _NP.round(20.0 * _NP.log10(rms), 2)
        quiet = (dbs < silence_threshold_db).tolist()
    else:
        quiet = [rms_db(seg[k * frame_n : (k + 1) * frame_n]) < silence_threshold_db for k in range(n_frames)]

    pauses: List[Tuple[int, int]] = []
    in_q = False
    q_start = 0
    for k, is_q in enumerate(quiet):
        if is_q and not in_q:
            in_q = True
            q_start = k
        elif not is_q and in_q:
            in_q = False
            dur = (k - q_start) * frame_ms
            # Ignore leading/trailing edges; only flag interior pauses flanked by speech
            if dur >= min_pause_ms and q_start > 1 and k < n_frames - 1:
                pauses.append((span_start_ms + q_start * frame_ms, span_start_ms + k * frame_ms))
    return pauses


def detect_crosstalk_warnings(
    user_16k: Sequence[float],
    asst_24k_unmasked: Sequence[float],
    clip: DuplexClip,
    *,
    bleed_threshold_db: float = -30.0,
) -> List[Dict[str, Any]]:
    """Flag dual-track bleed when an unannotated assistant track has loud energy during user speech."""
    warnings: List[Dict[str, Any]] = []
    asst_spans = [sp for sp in clip.track_spans if sp.track == "assistant"]
    for usp in clip.track_spans:
        if usp.track != "user":
            continue
        # Check if any assistant span covers this user span
        if any(not (asp.end_ms <= usp.start_ms or asp.start_ms >= usp.end_ms) for asp in asst_spans):
            continue
        u0 = int(round(usp.start_ms * USER_SAMPLE_RATE / 1000.0))
        u1 = int(round(usp.end_ms * USER_SAMPLE_RATE / 1000.0))
        a0 = int(round(usp.start_ms * ASSISTANT_SAMPLE_RATE / 1000.0))
        a1 = int(round(usp.end_ms * ASSISTANT_SAMPLE_RATE / 1000.0))
        u_db = rms_db(user_16k[u0:u1])
        a_db = rms_db(asst_24k_unmasked[a0:a1])
        if u_db > -30.0 and a_db > bleed_threshold_db and (u_db - a_db) < 22.0:
            warnings.append(
                {
                    "code": "potential_crosstalk",
                    "span_id": usp.id,
                    "start_ms": usp.start_ms,
                    "end_ms": usp.end_ms,
                    "user_rms_db": u_db,
                    "assistant_rms_db": a_db,
                    "message": (
                        f"用户段 [{usp.start_ms/1000:.2f}s–{usp.end_ms/1000:.2f}s] 期间助手原轨能量 "
                        f"{a_db:.1f} dBFS（与用户轨 {u_db:.1f} dBFS 差值偏小），疑有串音或漏标助手回复。"
                    ),
                }
            )
    return warnings
