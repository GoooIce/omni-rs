#!/usr/bin/env python3
"""Zero-dependency read-only HTTP Range & catalog streaming server for NAS raw duplex corpora.

Designed to run directly on a LAN NAS (e.g. `devnas:/volume1/dataset/lfm3_duplex_raw`) so
Duplex Studio on macOS can stream-browse, audition, slice, score, and export tens of gigabytes
of dual-/multi-channel WAV recordings with zero local full-archive copying.

Endpoints (all read-only except POST /reindex):
  GET  /health
  GET  /catalog?source=all|magichub|smoothconv&subset=all&channels=all|2|3+&q=&offset=0&limit=40
  GET  /item/<item_id>           (returns metadata + parsed human transcript tracks)
  GET  /raw/<rel_path>           (RFC 7233 Range-capable byte streaming, HEAD supported)
  GET  /slice/<rel_path>?start_ms=&end_ms=&assistant_rel=&swap=&side=2,3&track=mix|user|assistant
  GET  /peaks/<rel_path>?bins=1000&assistant_rel=&swap=&side=2,3
  POST /reindex
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, unquote, urlparse

CATALOG_CACHE_NAME = ".stream_catalog_v1.json"
_MAGICHUB_LINE_RE = re.compile(r"^\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]\s+(\S+)\s+(\S+)\s+(.*)$")
_INLINE_TAG_RE = re.compile(r"(\[\+\]|\[LAUGHTER\]|\[SONANT\]|\[ENS\]|\[MUSIC\]|\[SYSTEM\]|\[PII\]|\[\*\]|<[^>]+>)")


def _clean_text(raw: str) -> str:
    if not raw:
        return ""
    s = raw.strip().lstrip("\ufeff")
    cleaned = _INLINE_TAG_RE.sub("", s)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", cleaned):
        return ""
    return cleaned


def _dedup_and_merge_track(segs: List[Dict[str, Any]], max_gap_ms: int = 160) -> List[Dict[str, Any]]:
    if not segs:
        return []
    ordered = sorted(segs, key=lambda x: (x["start_ms"], x["end_ms"]))
    out: List[Dict[str, Any]] = []
    for seg in ordered:
        s = int(seg["start_ms"])
        e = int(seg["end_ms"])
        if e - s < 80:
            continue
        if not out:
            out.append(dict(seg, start_ms=s, end_ms=e))
            continue
        prev = out[-1]
        if s < prev["end_ms"]:
            if prev.get("turn") == seg.get("turn") and (prev["end_ms"] - s) <= 400:
                prev["end_ms"] = max(prev["end_ms"], e)
                if seg["text"] and seg["text"] not in prev["text"]:
                    prev["text"] = (prev["text"] + " " + seg["text"]).strip() if prev["text"] else seg["text"]
                continue
            s = prev["end_ms"] + 10
            if e - s < 80:
                continue
        elif (
            s - prev["end_ms"] <= max_gap_ms
            and prev.get("turn") == seg.get("turn")
            and prev.get("turn") != "backchannel"
            and (e - prev["start_ms"]) <= 9000
        ):
            prev["end_ms"] = e
            if seg["text"]:
                prev["text"] = (prev["text"] + "，" + seg["text"]).strip("，") if prev["text"] else seg["text"]
            continue
        out.append(dict(seg, start_ms=s, end_ms=e))
    return out


def read_wav_header(path: Path) -> Dict[str, int]:
    """Read RIFF/WAVE fmt + data chunk offsets without loading PCM samples."""
    file_size = path.stat().st_size
    audio_format: Optional[int] = None
    channels: Optional[int] = None
    sample_rate: Optional[int] = None
    bits_per_sample: Optional[int] = None
    data_offset: Optional[int] = None
    data_size = 0

    with path.open("rb") as fh:
        hdr = fh.read(12)
        if len(hdr) < 12 or hdr[0:4] != b"RIFF" or hdr[8:12] != b"WAVE":
            raise ValueError(f"Not a RIFF/WAVE file: {path}")
        pos = 12
        while pos + 8 <= file_size:
            fh.seek(pos)
            ch_hdr = fh.read(8)
            if len(ch_hdr) < 8:
                break
            cid = ch_hdr[0:4]
            csz = struct.unpack_from("<I", ch_hdr, 4)[0]
            body_start = pos + 8
            body_size = min(csz, max(0, file_size - body_start))
            if cid == b"fmt " and body_size >= 16:
                fmt = fh.read(min(body_size, 40))
                audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from("<HHIIHH", fmt, 0)
                if audio_format == 0xFFFE and len(fmt) >= 26:
                    audio_format = struct.unpack_from("<H", fmt, 24)[0]
            elif cid == b"data":
                data_offset = body_start
                data_size = body_size
                if audio_format is not None:
                    break
            pos = body_start + csz + (csz & 1)

    if (
        audio_format is None
        or channels is None
        or sample_rate is None
        or bits_per_sample is None
        or data_offset is None
    ):
        raise ValueError(f"Incomplete WAV header: {path}")
    block_align = max(1, channels * (bits_per_sample // 8))
    total_frames = data_size // block_align
    duration_ms = max(1, int(round(total_frames * 1000.0 / float(sample_rate))))
    return {
        "audio_format": int(audio_format),
        "channels": int(channels),
        "sample_rate": int(sample_rate),
        "bits_per_sample": int(bits_per_sample),
        "block_align": int(block_align),
        "data_offset": int(data_offset),
        "data_size": int(data_size),
        "total_frames": int(total_frames),
        "duration_ms": int(duration_ms),
        "file_size": int(file_size),
    }


def _decode_pcm_bytes(pcm_bytes: bytes, hdr: Dict[str, int]) -> List[List[float]]:
    fmt = hdr["audio_format"]
    bits = hdr["bits_per_sample"]
    ch_n = hdr["channels"]
    if fmt == 3 and bits == 32:
        cnt = len(pcm_bytes) // 4
        inter = struct.unpack_from(f"<{cnt}f", pcm_bytes, 0)
    elif fmt == 1 and bits == 16:
        cnt = len(pcm_bytes) // 2
        inter = [v / 32768.0 for v in struct.unpack_from(f"<{cnt}h", pcm_bytes, 0)]
    elif fmt == 1 and bits == 24:
        n_s = len(pcm_bytes) // 3
        inter = []
        for i in range(n_s):
            b0, b1, b2 = pcm_bytes[i * 3], pcm_bytes[i * 3 + 1], pcm_bytes[i * 3 + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            inter.append(val / 8388608.0)
    elif fmt == 1 and bits == 32:
        cnt = len(pcm_bytes) // 4
        inter = [v / 2147483648.0 for v in struct.unpack_from(f"<{cnt}i", pcm_bytes, 0)]
    else:
        raise ValueError(f"Unsupported WAV format={fmt} bits={bits}")
    n_frames = len(inter) // ch_n
    if ch_n == 1:
        return [list(inter[:n_frames])]
    return [list(inter[c : n_frames * ch_n : ch_n]) for c in range(ch_n)]


def read_wav_slice(path: Path, start_ms: int, end_ms: int) -> Tuple[List[List[float]], int]:
    hdr = read_wav_header(path)
    sr = hdr["sample_rate"]
    ba = hdr["block_align"]
    total_f = hdr["total_frames"]
    f0 = max(0, min(total_f, int(round(start_ms * sr / 1000.0))))
    f1 = max(f0, min(total_f, int(round(end_ms * sr / 1000.0))))
    with path.open("rb") as fh:
        fh.seek(hdr["data_offset"] + f0 * ba)
        raw = fh.read((f1 - f0) * ba)
    return _decode_pcm_bytes(raw, hdr), sr


def encode_wav_pcm16_bytes(channels_data: Sequence[Sequence[float]], sample_rate: int) -> bytes:
    ch_n = len(channels_data)
    n_frames = min(len(c) for c in channels_data) if ch_n else 0
    if ch_n == 1:
        ints = [max(-32768, min(32767, int(round(float(x) * 32767.0)))) for x in channels_data[0][:n_frames]]
    else:
        ints = []
        for i in range(n_frames):
            for ch in range(ch_n):
                ints.append(max(-32768, min(32767, int(round(float(channels_data[ch][i]) * 32767.0)))))
    data = struct.pack(f"<{len(ints)}h", *ints)
    ba = ch_n * 2
    fmt = struct.pack("<HHIIHH", 1, ch_n, int(sample_rate), int(sample_rate) * ba, ba, 16)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data


def compute_fast_wav_peaks(
    path: Path,
    bins: int = 1000,
    *,
    ch_user: int = 0,
    ch_asst: int = 1,
    side_channels: Sequence[int] = (),
    assistant_path: Optional[Path] = None,
    swap_channels: bool = False,
) -> Dict[str, Any]:
    """Compute min/max amplitude envelope directly on NAS by bounded strided reads inside WAV data."""
    bins = max(100, min(4000, int(bins)))
    hdr = read_wav_header(path)
    sr = hdr["sample_rate"]
    ba = hdr["block_align"]
    total_f = hdr["total_frames"]
    # Sample at most 192 frames per bin so even a 1-hour 48 kHz WAV finishes in ~15 ms
    max_probe_per_bin = 192

    def _scan_one(wav_p: Path, h: Dict[str, int], target_chs: Sequence[int]) -> List[List[float]]:
        tf = h["total_frames"]
        out = [[0.0] * bins for _ in target_chs]
        if tf <= 0:
            return out
        with wav_p.open("rb") as fh:
            for b in range(bins):
                f0 = (b * tf) // bins
                f1 = max(f0 + 1, ((b + 1) * tf) // bins)
                span = f1 - f0
                read_n = min(span, max_probe_per_bin)
                mid = f0 + max(0, (span - read_n) // 2)
                fh.seek(h["data_offset"] + mid * h["block_align"])
                raw = fh.read(read_n * h["block_align"])
                chs = _decode_pcm_bytes(raw, h)
                for ti, ci in enumerate(target_chs):
                    if ci < len(chs) and chs[ci]:
                        out[ti][b] = round(max(abs(x) for x in chs[ci]), 4)
        return out

    if assistant_path is not None and assistant_path.is_file():
        ahdr = read_wav_header(assistant_path)
        u_p = _scan_one(path, hdr, [0])[0]
        a_p = _scan_one(assistant_path, ahdr, [0])[0]
        if swap_channels:
            u_p, a_p = a_p, u_p
        return {
            "duration_ms": max(hdr["duration_ms"], ahdr["duration_ms"]),
            "sample_rate": sr,
            "channel_layout": "paired_dual",
            "user_peaks": u_p,
            "assistant_peaks": a_p,
        }

    ch_count = hdr["channels"]
    wanted = sorted({c for c in [ch_user, ch_asst, *side_channels] if 0 <= c < ch_count})
    scanned = _scan_one(path, hdr, wanted)
    by_ch = dict(zip(wanted, scanned))
    u_base = list(by_ch.get(ch_user, [0.0] * bins))
    for sc in side_channels:
        if sc in by_ch:
            sp = by_ch[sc]
            for i in range(bins):
                if sp[i] > u_base[i]:
                    u_base[i] = sp[i]
    a_base = list(by_ch.get(ch_asst, [0.0] * bins)) if ch_count >= 2 else []
    if swap_channels and a_base:
        u_base, a_base = a_base, u_base
    return {
        "duration_ms": hdr["duration_ms"],
        "sample_rate": sr,
        "channel_layout": "stereo_lr" if ch_count >= 2 else "mono",
        "user_peaks": u_base,
        "assistant_peaks": a_base,
    }


def _parse_magichub_txt(path: Path) -> List[Dict[str, Any]]:
    segs: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _MAGICHUB_LINE_RE.match(line)
        if not m:
            continue
        t0, t1, spk, _, raw_text = m.groups()
        if spk == "0":
            continue
        txt = _clean_text(raw_text)
        if not txt or "语音采集" in txt or "晴数智慧" in txt:
            continue
        segs.append(
            {
                "start_ms": int(round(float(t0) * 1000.0)),
                "end_ms": int(round(float(t1) * 1000.0)),
                "text": txt,
                "turn": "complete",
                "speaker": spk,
            }
        )
    return _dedup_and_merge_track(segs)


def _parse_smoothconv_json(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    ch0: List[Dict[str, Any]] = []
    ch1: List[Dict[str, Any]] = []
    side: List[Dict[str, Any]] = []
    env_hint = ""
    for inst in obj.get("instances") or []:
        ch = inst.get("channelIndex")
        if not isinstance(ch, int) or ch < 0:
            continue
        attrs = inst.get("attributes") or {}
        if not env_hint:
            ev_s = str(attrs.get("这段数据是在什么环境") or "").strip()
            if ev_s and ev_s.lower() != "unknown":
                env_hint = ev_s
        raw_text = inst.get("text")
        if not isinstance(raw_text, str):
            continue
        txt = _clean_text(raw_text)
        if not txt:
            continue
        turn = str(attrs.get("turn") or "complete").strip().lower()
        seg = {
            "start_ms": int(round(float(inst["start"]) * 1000.0)),
            "end_ms": int(round(float(inst["end"]) * 1000.0)),
            "text": txt,
            "turn": turn,
            "speaker": str(attrs.get("speaker") or f"ch{ch}"),
            "channel": ch,
        }
        if ch == 0:
            ch0.append(seg)
        elif ch == 1:
            ch1.append(seg)
        else:
            side.append(seg)
    return _dedup_and_merge_track(ch0), _dedup_and_merge_track(ch1), _dedup_and_merge_track(side), env_hint


class NasCorpusCatalog:
    """Indexed, read-only catalog over `magichub_zh/` and `smoothconv/*` on NAS disk."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.cache_path = self.root / CATALOG_CACHE_NAME
        self._lock = threading.RLock()
        self.items: List[Dict[str, Any]] = []
        self.by_id: Dict[str, Dict[str, Any]] = {}
        self.subsets: List[Dict[str, Any]] = []
        self.total_duration_s: float = 0.0
        self.total_bytes: int = 0
        self.built_at: float = 0.0

    def resolve_safe(self, rel_path: str) -> Path:
        rel_clean = rel_path.lstrip("/")
        if ".." in Path(rel_clean).parts:
            raise PermissionError("Path traversal denied")
        target = (self.root / rel_clean).resolve()
        target.relative_to(self.root)
        return target

    def load_or_build(self, *, force: bool = False) -> None:
        with self._lock:
            if not force and self.cache_path.is_file():
                try:
                    cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                    if cached.get("version") == 1 and isinstance(cached.get("items"), list) and cached["items"]:
                        self._apply_items(cached["items"], float(cached.get("built_at", time.time())))
                        return
                except Exception:
                    pass
            t0 = time.perf_counter()
            items = self._scan_disk()
            built_at = time.time()
            self._apply_items(items, built_at)
            payload = {"version": 1, "built_at": built_at, "items": items}
            try:
                tmp = self.cache_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self.cache_path)
            except Exception:
                pass
            elapsed = time.perf_counter() - t0
            print(
                f"[nas-stream] Indexed {len(items)} sessions ({self.total_duration_s / 3600.0:.1f} h, "
                f"{self.total_bytes / 1e9:.2f} GB) in {elapsed:.2f}s",
                flush=True,
            )

    def _apply_items(self, items: List[Dict[str, Any]], built_at: float) -> None:
        self.items = items
        self.by_id = {it["item_id"]: it for it in items}
        self.built_at = built_at
        self.total_duration_s = round(sum(it["duration_ms"] for it in items) / 1000.0, 1)
        self.total_bytes = sum(int(it.get("size_bytes", 0)) for it in items)
        sub_map: Dict[str, Dict[str, Any]] = {}
        for it in items:
            sk = it["subset"]
            row = sub_map.setdefault(
                sk,
                {
                    "subset": sk,
                    "source": it["source"],
                    "channels": it["channels"],
                    "count": 0,
                    "duration_s": 0.0,
                    "size_gb": 0.0,
                },
            )
            row["count"] += 1
            row["duration_s"] += it["duration_ms"] / 1000.0
            row["size_gb"] += int(it.get("size_bytes", 0)) / 1e9
        for row in sub_map.values():
            row["duration_s"] = round(row["duration_s"], 1)
            row["size_gb"] = round(row["size_gb"], 2)
        self.subsets = sorted(sub_map.values(), key=lambda x: (x["source"], x["channels"], x["subset"]))

    def _scan_disk(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []

        # 1. MagicHub dual-track Chinese conversations
        mh_dir = self.root / "magichub_zh"
        mh_wav = mh_dir / "WAV"
        mh_txt = mh_dir / "TXT"
        if mh_wav.is_dir():
            topic_by_wav: Dict[str, str] = {}
            utt = mh_dir / "UTTERANCEINFO.txt"
            if utt.is_file():
                for ln in utt.read_text(encoding="utf-8-sig", errors="replace").splitlines()[1:]:
                    cols = ln.split("\t")
                    if len(cols) >= 4:
                        topic_by_wav[cols[1].strip()] = cols[3].strip()
            pairs: Dict[str, List[Path]] = {}
            for w in sorted(mh_wav.glob("*.wav")):
                parts = w.stem.split("_")
                if len(parts) >= 4:
                    pairs.setdefault("_".join(parts[:3]), []).append(w)
            for conv_key in sorted(k for k, v in pairs.items() if len(v) == 2):
                w_a, w_b = sorted(pairs[conv_key])
                try:
                    ha = read_wav_header(w_a)
                    hb = read_wav_header(w_b)
                except Exception:
                    continue
                spk_u = w_a.stem.split("_")[-1]
                spk_a = w_b.stem.split("_")[-1]
                topic = topic_by_wav.get(w_a.name) or topic_by_wav.get(w_b.name) or "日常对话"
                t_a = mh_txt / f"{w_a.stem}.txt"
                t_b = mh_txt / f"{w_b.stem}.txt"
                items.append(
                    {
                        "item_id": f"mh:{conv_key}",
                        "source": "magichub",
                        "subset": "magichub_zh",
                        "title": f"MH·{topic}·{conv_key}",
                        "name": f"MH_{conv_key}_{topic}",
                        "domain": topic,
                        "topic": topic,
                        "channel_layout": "paired_dual",
                        "channels": 2,
                        "sample_rate": ha["sample_rate"],
                        "duration_ms": max(ha["duration_ms"], hb["duration_ms"]),
                        "size_bytes": ha["file_size"] + hb["file_size"],
                        "primary_rel": str(w_a.relative_to(self.root).as_posix()),
                        "assistant_rel": str(w_b.relative_to(self.root).as_posix()),
                        "txt_user_rel": str(t_a.relative_to(self.root).as_posix()) if t_a.is_file() else None,
                        "txt_asst_rel": str(t_b.relative_to(self.root).as_posix()) if t_b.is_file() else None,
                        "cluster_id": f"magichub_{conv_key}",
                        "user_speaker_id": f"mh_{spk_u}",
                        "assistant_speaker_id": f"mh_{spk_a}",
                        "user_channel": 0,
                        "assistant_channel": 1,
                        "side_channels": [],
                        "has_transcript": t_a.is_file() and t_b.is_file(),
                    }
                )

        # 2. SmoothConv 2ch / 3ch / 4ch
        sc_root = self.root / "smoothconv"
        if sc_root.is_dir():
            for sub_dir in sorted(p for p in sc_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
                sub = sub_dir.name
                domain = "辅导答疑" if sub.lower().startswith("edu") else "自然闲聊"
                for w in sorted(sub_dir.glob("*.wav")):
                    try:
                        hw = read_wav_header(w)
                    except Exception:
                        continue
                    j = w.with_suffix(".json")
                    short_id = w.stem[:26]
                    ch_n = hw["channels"]
                    side_chs = list(range(2, ch_n)) if ch_n > 2 else []
                    items.append(
                        {
                            "item_id": f"sc:{sub}:{w.stem}",
                            "source": "smoothconv",
                            "subset": sub,
                            "title": f"SC·{domain}·{short_id}" + (f" ({ch_n}ch含旁白)" if side_chs else ""),
                            "name": f"SC_{domain}_{short_id}",
                            "domain": domain,
                            "topic": f"sc_{sub}_{short_id}",
                            "channel_layout": "stereo_lr" if ch_n >= 2 else "mono",
                            "channels": ch_n,
                            "sample_rate": hw["sample_rate"],
                            "duration_ms": hw["duration_ms"],
                            "size_bytes": hw["file_size"],
                            "primary_rel": str(w.relative_to(self.root).as_posix()),
                            "assistant_rel": None,
                            "json_rel": str(j.relative_to(self.root).as_posix()) if j.is_file() else None,
                            "cluster_id": f"sc_{sub}_{short_id}",
                            "user_speaker_id": f"sc_{short_id}_ch0",
                            "assistant_speaker_id": f"sc_{short_id}_ch1",
                            "user_channel": 0,
                            "assistant_channel": 1,
                            "side_channels": side_chs,
                            "has_transcript": j.is_file(),
                        }
                    )
        return items

    def query(
        self,
        *,
        source: str = "all",
        subset: str = "all",
        channels: str = "all",
        q: str = "",
        offset: int = 0,
        limit: int = 40,
    ) -> Dict[str, Any]:
        ql = q.strip().lower()
        filtered: List[Dict[str, Any]] = []
        for it in self.items:
            if source != "all" and it["source"] != source:
                continue
            if subset != "all" and it["subset"] != subset:
                continue
            if channels == "2" and it["channels"] != 2:
                continue
            if channels == "3+" and it["channels"] < 3:
                continue
            if channels in ("3", "4") and it["channels"] != int(channels):
                continue
            if ql:
                hay = f"{it['title']} {it['subset']} {it['topic']} {it['cluster_id']} {it['item_id']}".lower()
                if ql not in hay:
                    continue
            filtered.append(it)
        total = len(filtered)
        off = max(0, int(offset))
        lim = max(1, min(200, int(limit)))
        page = filtered[off : off + lim]
        return {
            "total": total,
            "offset": off,
            "limit": lim,
            "has_more": (off + len(page)) < total,
            "items": page,
            "subsets": self.subsets,
        }

    def get_item_detail(self, item_id: str) -> Dict[str, Any]:
        it = self.by_id.get(item_id)
        if it is None:
            raise KeyError(f"Catalog item not found: {item_id}")
        detail = dict(it)
        u_segs: List[Dict[str, Any]] = []
        a_segs: List[Dict[str, Any]] = []
        side_segs: List[Dict[str, Any]] = []
        env_hint = ""
        if it["source"] == "magichub":
            if it.get("txt_user_rel"):
                u_segs = _parse_magichub_txt(self.resolve_safe(it["txt_user_rel"]))
            if it.get("txt_asst_rel"):
                a_segs = _parse_magichub_txt(self.resolve_safe(it["txt_asst_rel"]))
        elif it["source"] == "smoothconv" and it.get("json_rel"):
            u_segs, a_segs, side_segs, env_hint = _parse_smoothconv_json(self.resolve_safe(it["json_rel"]))
        detail["u_segs"] = u_segs
        detail["a_segs"] = a_segs
        detail["side_segs"] = side_segs
        detail["env_hint"] = env_hint
        return detail


class NasStreamHandler(BaseHTTPRequestHandler):
    server_version = "DuplexNasStream/1.0"

    @property
    def catalog(self) -> NasCorpusCatalog:
        return self.server.catalog  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if getattr(self.server, "quiet", False):
            return
        super().log_message(format, *args)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        try:
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_file_range(self, target: Path, *, head_only: bool = False) -> None:
        if not target.is_file():
            self._send_json({"error": f"File not found: {target.name}"}, HTTPStatus.NOT_FOUND)
            return
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        total = target.stat().st_size
        range_hdr = self.headers.get("Range")
        if total > 0 and range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",")[0].strip()
            parts = spec.split("-")
            if len(parts) != 2:
                self._send_json({"error": "Invalid Range"}, HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            try:
                if not parts[0] and parts[1]:
                    suffix = int(parts[1])
                    start = max(0, total - suffix)
                    end = total - 1
                else:
                    start = int(parts[0]) if parts[0] else 0
                    end = int(parts[1]) if parts[1] else (total - 1)
            except ValueError:
                self._send_json({"error": "Invalid Range"}, HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            if start < 0 or start >= total or end < start:
                self._send_json({"error": "Range not satisfiable"}, HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            end = min(end, total - 1)
            chunk_len = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(chunk_len))
            try:
                self.end_headers()
                if head_only:
                    return
                with target.open("rb") as fh:
                    fh.seek(start)
                    rem = chunk_len
                    while rem > 0:
                        buf = fh.read(min(131072, rem))
                        if not buf:
                            break
                        self.wfile.write(buf)
                        rem -= len(buf)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        try:
            self.end_headers()
            if head_only:
                return
            with target.open("rb") as fh:
                while True:
                    buf = fh.read(131072)
                    if not buf:
                        break
                    self.wfile.write(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path.startswith("/raw/"):
            try:
                target = self.catalog.resolve_safe(path[len("/raw/") :])
                self._serve_file_range(target, head_only=True)
            except PermissionError:
                self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/reindex":
            self.catalog.load_or_build(force=True)
            self._send_json(
                {
                    "ok": True,
                    "total_items": len(self.catalog.items),
                    "total_duration_s": self.catalog.total_duration_s,
                    "subsets": self.catalog.subsets,
                }
            )
            return
        self._send_json({"error": f"Unknown POST path: {path}"}, HTTPStatus.NOT_FOUND)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        try:
            if path in ("/", "/health"):
                self._send_json(
                    {
                        "ok": True,
                        "service": "duplex-nas-stream",
                        "root": str(self.catalog.root),
                        "total_items": len(self.catalog.items),
                        "total_duration_s": self.catalog.total_duration_s,
                        "total_duration_h": round(self.catalog.total_duration_s / 3600.0, 2),
                        "total_gb": round(self.catalog.total_bytes / 1e9, 2),
                        "subsets": self.catalog.subsets,
                    }
                )
                return

            if path == "/catalog":
                res = self.catalog.query(
                    source=qs.get("source", ["all"])[0],
                    subset=qs.get("subset", ["all"])[0],
                    channels=qs.get("channels", ["all"])[0],
                    q=qs.get("q", [""])[0],
                    offset=int(qs.get("offset", ["0"])[0]),
                    limit=int(qs.get("limit", ["40"])[0]),
                )
                self._send_json(res)
                return

            if path.startswith("/item/"):
                item_id = path[len("/item/") :]
                self._send_json(self.catalog.get_item_detail(item_id))
                return

            if path.startswith("/raw/"):
                target = self.catalog.resolve_safe(path[len("/raw/") :])
                self._serve_file_range(target, head_only=False)
                return

            if path.startswith("/peaks/"):
                rel = path[len("/peaks/") :]
                target = self.catalog.resolve_safe(rel)
                bins = int(qs.get("bins", ["1000"])[0])
                asst_rel = qs.get("assistant_rel", [""])[0].strip()
                asst_path = self.catalog.resolve_safe(asst_rel) if asst_rel else None
                swap = qs.get("swap", ["false"])[0].lower() == "true"
                side_raw = qs.get("side", [""])[0].strip()
                side_chs = [int(x) for x in side_raw.split(",") if x.strip().isdigit()] if side_raw else []
                res = compute_fast_wav_peaks(
                    target,
                    bins=bins,
                    ch_user=int(qs.get("ch_user", ["0"])[0]),
                    ch_asst=int(qs.get("ch_asst", ["1"])[0]),
                    side_channels=side_chs,
                    assistant_path=asst_path,
                    swap_channels=swap,
                )
                self._send_json(res)
                return

            if path.startswith("/slice/"):
                rel = path[len("/slice/") :]
                target = self.catalog.resolve_safe(rel)
                s_ms = max(0, int(qs.get("start_ms", ["0"])[0]))
                e_ms = max(s_ms + 160, int(qs.get("end_ms", ["25000"])[0]))
                # Cap preview slice to 90s to stay instant
                e_ms = min(e_ms, s_ms + 90_000)
                asst_rel = qs.get("assistant_rel", [""])[0].strip()
                swap = qs.get("swap", ["false"])[0].lower() == "true"
                side_raw = qs.get("side", [""])[0].strip()
                side_chs = [int(x) for x in side_raw.split(",") if x.strip().isdigit()] if side_raw else []
                chs, sr = read_wav_slice(target, s_ms, e_ms)
                if asst_rel:
                    a_chs, _ = read_wav_slice(self.catalog.resolve_safe(asst_rel), s_ms, e_ms)
                    u_pcm = chs[0]
                    a_pcm = a_chs[0]
                    n = max(len(u_pcm), len(a_pcm))
                    if len(u_pcm) < n:
                        u_pcm.extend([0.0] * (n - len(u_pcm)))
                    if len(a_pcm) < n:
                        a_pcm.extend([0.0] * (n - len(a_pcm)))
                else:
                    u_pcm = list(chs[0]) if chs else []
                    for sc in side_chs:
                        if sc < len(chs):
                            other = chs[sc]
                            for i in range(min(len(u_pcm), len(other))):
                                u_pcm[i] = max(-0.98, min(0.98, u_pcm[i] + 0.75 * other[i]))
                    a_pcm = list(chs[1]) if len(chs) >= 2 else list(u_pcm)
                if swap:
                    u_pcm, a_pcm = a_pcm, u_pcm
                track = qs.get("track", ["mix"])[0]
                if track == "user":
                    wav_bytes = encode_wav_pcm16_bytes([u_pcm], sr)
                elif track == "assistant":
                    wav_bytes = encode_wav_pcm16_bytes([a_pcm], sr)
                else:
                    # Gentle stereo pan (user left-ish, assistant right-ish)
                    left = [max(-0.98, min(0.98, 0.85 * u + 0.25 * a)) for u, a in zip(u_pcm, a_pcm)]
                    right = [max(-0.98, min(0.98, 0.25 * u + 0.85 * a)) for u, a in zip(u_pcm, a_pcm)]
                    wav_bytes = encode_wav_pcm16_bytes([left, right], sr)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("Cache-Control", "no-store")
                try:
                    self.end_headers()
                    self.wfile.write(wav_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
        except PermissionError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.FORBIDDEN)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except (ValueError, FileNotFoundError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": f"Internal error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def create_nas_stream_server(
    root: Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8875,
    rebuild_index: bool = False,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    catalog = NasCorpusCatalog(root)
    catalog.load_or_build(force=rebuild_index)
    httpd = ThreadingHTTPServer((host, int(port)), NasStreamHandler)
    httpd.daemon_threads = True
    httpd.catalog = catalog  # type: ignore[attr-defined]
    httpd.quiet = quiet  # type: ignore[attr-defined]
    return httpd


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only HTTP Range & catalog streaming server for NAS duplex corpora.")
    ap.add_argument("--root", type=Path, required=True, help="Raw corpus directory (containing magichub_zh/ and smoothconv/)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8875)
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    httpd = create_nas_stream_server(
        args.root,
        host=args.host,
        port=args.port,
        rebuild_index=args.rebuild_index,
        quiet=args.quiet,
    )
    actual_port = httpd.server_address[1]
    print(f"[nas-stream] Serving {args.root.resolve()} on http://{args.host}:{actual_port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[nas-stream] Shutting down.", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
