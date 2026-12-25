"""Zero-dependency local HTTP server & REST API for Duplex Studio.

Serves the zero-build HTML5 Canvas web workbench, HTTP Range-capable PCM16 audition streams,
multipart/path recording imports, local VAD/`r2t2` pre-annotation, one-click QC repairs,
per-span WAV/TTS overrides, LiquidCodec round-trip diagnostics, and `lfm3-duplex-v1` exports.
"""

from __future__ import annotations

import atexit
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import parse_qs, unquote, urlparse

from .analytics import (
    build_review_queue,
    compute_corpus_dashboard,
    read_or_init_guidelines,
    save_guidelines,
)
from .assist import (
    local_capabilities,
    preannotate_clip,
    run_codec_roundtrip_diagnostic,
    synthesize_span_override,
    transcribe_single_span,
)
from .d1_judge import (
    d1_omni_capabilities,
    is_d1_score_stale,
    score_clip_with_d1,
)
from .jobs import JobManager, scan_audio_directory
from .audio import (
    ASSISTANT_SAMPLE_RATE,
    USER_SAMPLE_RATE,
    clear_stream_cache,
    compute_peaks,
    extract_clip_tracks,
    import_source_recording,
    load_recording_tracks,
    mix_stereo_audition,
    normalize_to_wav,
    resample_mono,
    stream_cache_stats,
    write_wav_pcm16,
)
from .stream_source import (
    fetch_remote_recording_peaks,
    fetch_stream_catalog,
    probe_stream_source,
    proxy_stream_preview_wav,
    stream_load_item,
)
from .compiler import (
    CompilationBlockedError,
    SplitConflictError,
    assign_disjoint_splits,
    evaluate_clip_qc,
    export_dataset,
    infer_primary_family,
    preview_clip_grid,
)
from .schema import (
    AnnotationSchemaError,
    AudioOverride,
    DuplexClip,
    StudioProject,
    TextAnchor,
    TrackSpan,
    make_id,
    sanitize_slug,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _parse_multipart(content_type: str, body: bytes) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    """Parse `multipart/form-data` without deprecated stdlib `cgi`."""
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type)
    if not match:
        raise ValueError("Missing multipart boundary in Content-Type")
    boundary = (match.group(1) or match.group(2)).encode("latin-1")
    delimiter = b"--" + boundary
    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes]] = {}

    for part in body.split(delimiter)[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        header_end = part.find(b"\r\n\r\n")
        if header_end < 0:
            continue
        header_blob = part[:header_end].decode("utf-8", errors="replace")
        payload = part[header_end + 4 :]
        disp_line = ""
        for line in header_blob.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp_line = line
                break
        name_m = re.search(r'name="([^"]+)"', disp_line)
        if not name_m:
            continue
        field_name = name_m.group(1)
        fn_m = re.search(r'filename="([^"]*)"', disp_line)
        if fn_m is not None and fn_m.group(1):
            files[field_name] = (Path(fn_m.group(1)).name, payload)
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")
    return fields, files


def _split_text_at_ratio(text: str, ratio: float) -> Tuple[str, str]:
    """Split Chinese transcript near `ratio` preferring punctuation boundaries."""
    s = text.strip()
    if len(s) <= 1:
        return s, ""
    target = max(1, min(len(s) - 1, int(round(len(s) * ratio))))
    punct = set("，。！？、；：,.!?;:")
    best = target
    best_dist = 999
    for idx in range(max(1, target - 4), min(len(s), target + 5)):
        if s[idx - 1] in punct:
            d = abs(idx - target)
            if d < best_dist:
                best_dist = d
                best = idx
    return s[:best].strip(), s[best:].strip()


class StudioRuntime:
    """Shared state, atomic audio render cache, and QC memoization attached to the HTTP server."""

    def __init__(self, project: StudioProject) -> None:
        self.project = project
        self.jobs = JobManager(project)
        self._cache_dir = Path(tempfile.mkdtemp(prefix="duplex_studio_cache_"))
        self._cache_lock = threading.RLock()
        self._qc_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        atexit.register(self._cleanup_cache)

    def _cleanup_cache(self) -> None:
        shutil.rmtree(self._cache_dir, ignore_errors=True)

    def get_clip_qc(
        self,
        clip: DuplexClip,
        rec: Optional[SourceRecording],
        *,
        include_audio: bool = False,
    ) -> Dict[str, Any]:
        if rec is None:
            return {"passed": False, "blockers": [], "warnings": []}
        key = (clip.id, clip.updated_at, rec.sha256, int(rec.swap_channels), rec.channel_layout, int(include_audio))
        with self._cache_lock:
            cached = self._qc_cache.get(key)
        if cached is not None:
            return cached
        qc = evaluate_clip_qc(self.project, clip, allow_remote_audio=False, include_audio=include_audio)
        with self._cache_lock:
            if len(self._qc_cache) > 4096:
                self._qc_cache.clear()
            self._qc_cache[key] = qc
        return qc

    def render_recording_wav(self, rec_id: str, track: str = "mix") -> Path:
        rec = self.project.get_recording(rec_id)
        key = hashlib.sha256(
            f"rec:{rec.id}:{rec.sha256}:{int(rec.swap_channels)}:{track}".encode("utf-8")
        ).hexdigest()[:16]
        out = self._cache_dir / f"rec_{key}.wav"
        if out.is_file():
            return out
        with self._cache_lock:
            if out.is_file():
                return out
            tmp_out = self._cache_dir / f".tmp_rec_{key}_{threading.get_ident()}.wav"
            u, a, sr = load_recording_tracks(self.project, rec)
            if track == "user":
                write_wav_pcm16(tmp_out, [u], sr)
            elif track == "assistant":
                write_wav_pcm16(tmp_out, [a], sr)
            else:
                u16 = resample_mono(u, sr, USER_SAMPLE_RATE)
                a24 = resample_mono(a, sr, ASSISTANT_SAMPLE_RATE)
                left, right = mix_stereo_audition(u16, a24)
                write_wav_pcm16(tmp_out, [left, right], ASSISTANT_SAMPLE_RATE)
            os.replace(tmp_out, out)
            return out

    def render_clip_wav(self, clip: DuplexClip, track: str = "mix") -> Path:
        rec = self.project.get_recording(clip.recording_id)
        override_sig = "|".join(
            f"{s.id}:{s.start_ms}:{s.end_ms}:{s.audio_override.rel_path if s.audio_override else ''}"
            for s in clip.track_spans
            if s.track == "assistant"
        )
        key = hashlib.sha256(
            (
                f"clip:{clip.id}:{rec.sha256}:{int(rec.swap_channels)}:"
                f"{clip.source_start_ms}:{clip.source_end_ms}:"
                f"{clip.leading_noise_prepend_ms}:{clip.leading_noise_mode}:"
                f"{clip.user_gain_db}:{clip.assistant_gain_db}:"
                f"{int(clip.mute_assistant_outside_spans)}:{override_sig}:{track}"
            ).encode("utf-8")
        ).hexdigest()[:16]
        out = self._cache_dir / f"clip_{key}.wav"
        if out.is_file():
            return out
        with self._cache_lock:
            if out.is_file():
                return out
            tmp_out = self._cache_dir / f".tmp_clip_{key}_{threading.get_ident()}.wav"
            u16, a24 = extract_clip_tracks(self.project, clip)
            if track == "user":
                write_wav_pcm16(tmp_out, [u16], USER_SAMPLE_RATE)
            elif track == "assistant":
                write_wav_pcm16(tmp_out, [a24], ASSISTANT_SAMPLE_RATE)
            else:
                left, right = mix_stereo_audition(u16, a24)
                write_wav_pcm16(tmp_out, [left, right], ASSISTANT_SAMPLE_RATE)
            os.replace(tmp_out, out)
            return out


class DuplexStudioHandler(BaseHTTPRequestHandler):
    server_version = "DuplexStudio/1.0"

    @property
    def rt(self) -> StudioRuntime:
        return self.server.runtime  # type: ignore[attr-defined]

    @property
    def project(self) -> StudioProject:
        return self.rt.project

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

    def _send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST, extra: Optional[Dict[str, Any]] = None) -> None:
        body: Dict[str, Any] = {"error": message}
        if extra:
            body.update(extra)
        self._send_json(body, status=status)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> Dict[str, Any]:
        raw = self._read_body()
        if not raw:
            return {}
        val = json.loads(raw.decode("utf-8"))
        if not isinstance(val, dict):
            raise ValueError("JSON body must be an object")
        return val

    def _serve_file_with_range(self, file_path: Path, content_type: Optional[str] = None) -> None:
        if not file_path.is_file():
            self._send_error_json(f"File not found: {file_path.name}", HTTPStatus.NOT_FOUND)
            return
        ctype = content_type or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        total = file_path.stat().st_size
        range_hdr = self.headers.get("Range")
        if total > 0 and range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",")[0].strip()
            parts = spec.split("-")
            if len(parts) != 2:
                self._send_error_json("Invalid Range header", HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            try:
                if not parts[0] and parts[1]:
                    suffix = int(parts[1])
                    if suffix <= 0:
                        raise ValueError("empty suffix")
                    start = max(0, total - suffix)
                    end = total - 1
                else:
                    start = int(parts[0]) if parts[0] else 0
                    end = int(parts[1]) if parts[1] else (total - 1)
            except ValueError:
                self._send_error_json("Invalid Range header", HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            if start < 0 or start >= total or end < start:
                self._send_error_json("Range not satisfiable", HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            end = min(end, total - 1)
            chunk_len = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(chunk_len))
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                with file_path.open("rb") as fh:
                    fh.seek(start)
                    remaining = chunk_len
                    while remaining > 0:
                        buf = fh.read(min(65536, remaining))
                        if not buf:
                            break
                        self.wfile.write(buf)
                        remaining -= len(buf)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.send_header("Cache-Control", "no-store")
        try:
            self.end_headers()
            with file_path.open("rb") as fh:
                while True:
                    buf = fh.read(65536)
                    if not buf:
                        break
                    self.wfile.write(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ------------------------------------------------------------------
    # GET routes
    # ------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                self._serve_file_with_range(STATIC_DIR / "index.html", "text/html; charset=utf-8")
                return
            if path == "/favicon.ico":
                self._serve_file_with_range(STATIC_DIR / "favicon.svg", "image/svg+xml")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                if ".." in Path(rel).parts:
                    self._send_error_json("Invalid static path", HTTPStatus.FORBIDDEN)
                    return
                target = (STATIC_DIR / rel).resolve()
                target.relative_to(STATIC_DIR.resolve())
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if target.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                elif target.suffix == ".css":
                    ctype = "text/css; charset=utf-8"
                elif target.suffix == ".svg":
                    ctype = "image/svg+xml"
                self._serve_file_with_range(target, ctype)
                return
            if path.startswith("/files/"):
                rel = path[len("/files/") :]
                target = self.project.resolve_rel_path(rel)
                self._serve_file_with_range(target)
                return

            if path == "/api/project":
                self._send_json(
                    {
                        "summary": self.project.summary(),
                        "meta": self.project.read_meta(),
                        "capabilities": local_capabilities(self.project),
                        "stream_url": self.project.get_stream_url(),
                        "stream_cache": stream_cache_stats(self.project),
                    }
                )
                return

            if path == "/api/d1/status":
                self._send_json(d1_omni_capabilities(force_refresh=True))
                return

            if path == "/api/stream/status":
                url = qs.get("url", [self.project.get_stream_url()])[0]
                st_info = probe_stream_source(url, force_refresh=True)
                st_info["cache"] = stream_cache_stats(self.project)
                self._send_json(st_info)
                return

            if path == "/api/stream/catalog":
                url = qs.get("url", [self.project.get_stream_url()])[0]
                res = fetch_stream_catalog(
                    self.project,
                    url,
                    source=qs.get("source", ["all"])[0],
                    subset=qs.get("subset", ["all"])[0],
                    channels=qs.get("channels", ["all"])[0],
                    q=qs.get("q", [""])[0],
                    offset=int(qs.get("offset", ["0"])[0]),
                    limit=int(qs.get("limit", ["40"])[0]),
                    unloaded_only=qs.get("unloaded_only", ["false"])[0].lower() == "true",
                )
                self._send_json(res)
                return

            if path == "/api/stream/preview":
                item_id = qs.get("item_id", [""])[0].strip()
                if not item_id:
                    raise ValueError("缺少 item_id")
                url = qs.get("url", [self.project.get_stream_url()])[0]
                wav_bytes, ctype = proxy_stream_preview_wav(
                    url,
                    item_id,
                    start_ms=int(qs.get("start_ms", ["0"])[0]),
                    duration_ms=int(qs.get("duration_ms", ["25000"])[0]),
                    track=qs.get("track", ["mix"])[0],
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("Cache-Control", "no-store")
                try:
                    self.end_headers()
                    self.wfile.write(wav_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            if path == "/api/dashboard":
                self._send_json(compute_corpus_dashboard(self.project))
                return

            if path == "/api/guidelines":
                self._send_json(
                    {
                        "content": read_or_init_guidelines(self.project),
                        "path": str(self.project.guidelines_path),
                    }
                )
                return

            if path == "/api/queue":
                mode = qs.get("mode", ["pending"])[0]
                family = qs.get("family", ["all"])[0]
                self._send_json(build_review_queue(self.project, mode=mode, family=family))
                return

            if path == "/api/jobs":
                limit = max(1, min(100, int(qs.get("limit", ["30"])[0])))
                self._send_json({"jobs": self.rt.jobs.list_jobs(limit=limit)})
                return

            m_job = re.fullmatch(r"/api/jobs/([^/]+)", path)
            if m_job:
                self._send_json({"job": self.rt.jobs.get_job(m_job.group(1))})
                return

            if path == "/api/recordings":
                clips = self.project.list_clips()
                clip_counts: Dict[str, int] = {}
                for c in clips:
                    clip_counts[c.recording_id] = clip_counts.get(c.recording_id, 0) + 1
                rows = []
                for r in self.project.list_recordings():
                    d = r.to_dict()
                    d["clip_count"] = clip_counts.get(r.id, 0)
                    rows.append(d)
                self._send_json({"recordings": rows})
                return

            m_rec_peaks = re.fullmatch(r"/api/recordings/([^/]+)/peaks", path)
            if m_rec_peaks:
                rec = self.project.get_recording(m_rec_peaks.group(1))
                bins = max(100, min(4000, int(qs.get("bins", ["1000"])[0])))
                if rec.storage_mode == "stream_http":
                    remote_peaks = fetch_remote_recording_peaks(rec, bins=bins)
                    if remote_peaks is not None:
                        self._send_json(remote_peaks)
                        return
                u, a, _ = load_recording_tracks(self.project, rec)
                self._send_json(
                    {
                        "recording_id": rec.id,
                        "duration_ms": rec.duration_ms,
                        "channel_layout": rec.channel_layout,
                        "user_peaks": compute_peaks(u, bins=bins),
                        "assistant_peaks": compute_peaks(a, bins=bins) if rec.channel_layout != "mono" else [],
                    }
                )
                return

            m_rec_audio = re.fullmatch(r"/api/recordings/([^/]+)/audio", path)
            if m_rec_audio:
                track = qs.get("track", ["mix"])[0]
                wav_p = self.rt.render_recording_wav(m_rec_audio.group(1), track=track)
                self._serve_file_with_range(wav_p, "audio/wav")
                return

            m_rec = re.fullmatch(r"/api/recordings/([^/]+)", path)
            if m_rec:
                rec = self.project.get_recording(m_rec.group(1))
                rec_clips = [c.to_dict() for c in self.project.list_clips(recording_id=rec.id)]
                self._send_json({"recording": rec.to_dict(), "clips": rec_clips})
                return

            if path == "/api/clips":
                rec_map = {r.id: r for r in self.project.list_recordings()}
                rows = []
                for c in self.project.list_clips():
                    rec = rec_map.get(c.recording_id)
                    qc = self.rt.get_clip_qc(c, rec)
                    revs = self.project.list_clip_revisions(c.id)
                    d1_raw = c.d1_score if isinstance(c.d1_score, dict) else None
                    d1_summary = (
                        {
                            "composite_score": d1_raw.get("composite_score"),
                            "tier": d1_raw.get("tier"),
                            "stale": is_d1_score_stale(self.project, c),
                            "predicted_family": (d1_raw.get("predicted_family") or {}).get("choice"),
                            "family_mismatch": bool(d1_raw.get("family_mismatch")),
                            "training_ready_prob": d1_raw.get("training_ready_prob"),
                            "needs_fix_prob": d1_raw.get("needs_fix_prob"),
                        }
                        if d1_raw is not None
                        else None
                    )
                    rows.append(
                        {
                            "id": c.id,
                            "title": c.title,
                            "recording_id": c.recording_id,
                            "recording_name": rec.name if rec else c.recording_id,
                            "storage_mode": rec.storage_mode if rec else "local",
                            "channel_layout": rec.channel_layout if rec else "unknown",
                            "cluster_id": rec.cluster_id if rec else "",
                            "user_speaker_id": rec.user_speaker_id if rec else "",
                            "source_start_ms": c.source_start_ms,
                            "source_end_ms": c.source_end_ms,
                            "effective_duration_ms": c.effective_duration_ms,
                            "review_status": c.review_status,
                            "ignored": bool(c.ignored),
                            "revision_id": c.revision_id,
                            "revision_count": len(revs),
                            "last_actor": c.last_actor,
                            "locked_split": c.locked_split or (rec.locked_split if rec else None),
                            "primary_family": infer_primary_family(c),
                            "span_count": len(c.track_spans),
                            "event_count": len(c.events),
                            "compacted_count": len(c.compacted_segments),
                            "qc_passed": qc["passed"],
                            "blocker_count": len(qc["blockers"]),
                            "warning_count": len(qc["warnings"]),
                            "d1_score": d1_summary,
                            "updated_at": c.updated_at,
                        }
                    )
                total_clips = len(rows)
                if "limit" in qs or "offset" in qs:
                    off = max(0, int(qs.get("offset", ["0"])[0]))
                    lim = max(1, min(500, int(qs.get("limit", ["100"])[0])))
                    page = rows[off : off + lim]
                    self._send_json(
                        {
                            "clips": page,
                            "total": total_clips,
                            "offset": off,
                            "limit": lim,
                            "has_more": (off + len(page)) < total_clips,
                        }
                    )
                else:
                    self._send_json({"clips": rows, "total": total_clips})
                return

            m_clip_peaks = re.fullmatch(r"/api/clips/([^/]+)/peaks", path)
            if m_clip_peaks:
                clip = self.project.get_clip(m_clip_peaks.group(1))
                rec = self.project.get_recording(clip.recording_id)
                bins = max(120, min(4000, int(qs.get("bins", ["1200"])[0])))
                u16, a24 = extract_clip_tracks(self.project, clip, apply_assistant_mask=False)
                self._send_json(
                    {
                        "clip_id": clip.id,
                        "effective_duration_ms": clip.effective_duration_ms,
                        "leading_noise_prepend_ms": clip.leading_noise_prepend_ms,
                        "channel_layout": rec.channel_layout,
                        "user_peaks": compute_peaks(u16, bins=bins),
                        "assistant_peaks": compute_peaks(a24, bins=bins) if rec.channel_layout != "mono" else compute_peaks(a24, bins=bins),
                    }
                )
                return

            m_clip_audio = re.fullmatch(r"/api/clips/([^/]+)/audio", path)
            if m_clip_audio:
                clip = self.project.get_clip(m_clip_audio.group(1))
                track = qs.get("track", ["mix"])[0]
                wav_p = self.rt.render_clip_wav(clip, track=track)
                self._serve_file_with_range(wav_p, "audio/wav")
                return

            m_clip_revs = re.fullmatch(r"/api/clips/([^/]+)/revisions", path)
            if m_clip_revs:
                cid = m_clip_revs.group(1)
                self.project.get_clip(cid)
                inc_snap = qs.get("include_snapshots", ["false"])[0].lower() == "true"
                self._send_json(
                    {
                        "clip_id": cid,
                        "revisions": self.project.list_clip_revisions(cid, include_snapshots=inc_snap),
                        "agent_diff": self.project.compute_clip_agent_diff(cid),
                    }
                )
                return

            m_clip = re.fullmatch(r"/api/clips/([^/]+)", path)
            if m_clip:
                clip = self.project.get_clip(m_clip.group(1))
                rec = self.project.get_recording(clip.recording_id)
                preview = preview_clip_grid(self.project, clip)
                self._send_json(
                    {
                        "clip": clip.to_dict(),
                        "recording": rec.to_dict(),
                        "preview": preview,
                        "d1_score_stale": is_d1_score_stale(self.project, clip),
                        "revisions": self.project.list_clip_revisions(clip.id),
                        "agent_diff": self.project.compute_clip_agent_diff(clip.id),
                    }
                )
                return

            if path == "/api/splits/preview":
                include_drafts = qs.get("include_drafts", ["false"])[0].lower() == "true"
                all_clips = self.project.list_clips()
                ignored_count = sum(1 for c in all_clips if c.ignored)
                eligible = [
                    c for c in all_clips
                    if (not c.ignored)
                    and (c.review_status == "reviewed" or (include_drafts and c.review_status == "draft"))
                ]
                qc_blocked = []
                for c in eligible:
                    qc = evaluate_clip_qc(self.project, c, allow_remote_audio=False, include_audio=False)
                    if not qc["passed"]:
                        qc_blocked.append({"clip_id": c.id, "title": c.title, "blockers": qc["blockers"]})
                conflict_err: Optional[str] = None
                assignment: Dict[str, str] = {}
                try:
                    assignment = assign_disjoint_splits(self.project, eligible)
                except SplitConflictError as exc:
                    conflict_err = str(exc)
                counts = {"train": 0, "val": 0, "test": 0}
                fam_matrix: Dict[str, Dict[str, int]] = {"train": {}, "val": {}, "test": {}}
                for c in eligible:
                    sp = assignment.get(c.id)
                    if sp:
                        counts[sp] += 1
                        fam = infer_primary_family(c)
                        fam_matrix[sp][fam] = fam_matrix[sp].get(fam, 0) + 1
                self._send_json(
                    {
                        "eligible_count": len(eligible),
                        "ignored_count": ignored_count,
                        "qc_blocked": qc_blocked,
                        "split_conflict": conflict_err,
                        "assignment": assignment,
                        "split_counts": counts,
                        "family_matrix": fam_matrix,
                    }
                )
                return

            self._send_error_json(f"Unknown endpoint: {path}", HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self._send_error_json(str(exc), HTTPStatus.NOT_FOUND)
        except (ValueError, AnnotationSchemaError) as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_error_json(f"Internal error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    # ------------------------------------------------------------------
    # POST / PUT / PATCH / DELETE routes
    # ------------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path == "/api/recordings/scan-dir":
                body = self._read_json()
                directory = body.get("directory")
                if not directory:
                    raise ValueError("请提供本地音频目录路径 (directory)")
                self._send_json(scan_audio_directory(directory))
                return

            if path == "/api/jobs/import-dir":
                body = self._read_json()
                directory = body.get("directory")
                if not directory:
                    raise ValueError("请提供本地音频目录路径 (directory)")
                job = self.rt.jobs.submit_import_directory(
                    directory,
                    cluster_prefix=str(body.get("cluster_prefix", "")).strip(),
                    user_speaker_prefix=str(body.get("user_speaker_prefix") or "spk_u").strip(),
                    assistant_speaker_id=str(body.get("assistant_speaker_id") or "spk_asst_01").strip(),
                    swap_channels=bool(body.get("swap_channels", False)),
                    auto_create_clip=bool(body.get("auto_create_clip", True)),
                    distinct_speakers=bool(body.get("distinct_speakers", True)),
                )
                self._send_json({"job": job}, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/jobs/preannotate":
                body = self._read_json()
                clip_ids = body.get("clip_ids") or []
                job = self.rt.jobs.submit_preannotate_batch(
                    clip_ids,
                    run_asr=bool(body.get("run_asr", True)),
                    vad_threshold_db=float(body.get("vad_threshold_db", -36.0)),
                    overwrite=bool(body.get("overwrite", False)),
                )
                self._send_json({"job": job}, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/jobs/codec-diagnostic":
                body = self._read_json()
                clip_ids = body.get("clip_ids") or []
                if not clip_ids:
                    raise ValueError("请指定至少一条 clip_id")
                job = self.rt.jobs.submit_codec_diagnostic(clip_ids)
                self._send_json({"job": job}, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/jobs/d1-score":
                body = self._read_json()
                clip_ids = body.get("clip_ids") or []
                job = self.rt.jobs.submit_d1_score_batch(
                    clip_ids,
                    force=bool(body.get("force", False)),
                    include_audio=bool(body.get("include_audio", True)),
                    evaluator=getattr(self.rt, "d1_evaluator", None),
                )
                self._send_json({"job": job}, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/jobs/stream-load":
                body = self._read_json()
                url = str(body.get("url") or self.project.get_stream_url()).strip()
                job = self.rt.jobs.submit_stream_load_batch(
                    url,
                    source=str(body.get("source") or "all"),
                    subset=str(body.get("subset") or "all"),
                    channels=str(body.get("channels") or "all"),
                    q=str(body.get("q") or ""),
                    count=max(1, min(100, int(body.get("count", 10)))),
                    clips_per_recording=max(1, min(6, int(body.get("clips_per_recording", 2)))),
                    auto_d1_score=bool(body.get("auto_d1_score", False)),
                    d1_evaluator=getattr(self.rt, "d1_evaluator", None),
                )
                self._send_json({"job": job}, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/stream/load":
                body = self._read_json()
                item_id = str(body.get("item_id") or "").strip()
                if not item_id:
                    raise ValueError("缺少 item_id")
                url = str(body.get("url") or self.project.get_stream_url()).strip()
                res = stream_load_item(
                    self.project,
                    url,
                    item_id,
                    clips_per_recording=max(1, min(6, int(body.get("clips_per_recording", 2)))),
                    auto_d1_score=bool(body.get("auto_d1_score", False)),
                    d1_evaluator=getattr(self.rt, "d1_evaluator", None),
                )
                self._send_json(res, status=HTTPStatus.OK if res["already_loaded"] else HTTPStatus.CREATED)
                return

            if path == "/api/stream/cache/clear":
                self._send_json(clear_stream_cache(self.project))
                return

            if path == "/api/jobs/export":
                body = self._read_json()
                ratios_raw = body.get("ratios") or [0.8, 0.1, 0.1]
                ratios = (float(ratios_raw[0]), float(ratios_raw[1]), float(ratios_raw[2]))
                job = self.rt.jobs.submit_export_dataset(
                    name=body.get("name") or None,
                    codec_mode=str(body.get("codec_mode", "smoke")),
                    include_drafts=bool(body.get("include_drafts", False)),
                    ratios=ratios,
                    seed=int(body.get("seed", 20261218)),
                )
                self._send_json({"job": job}, status=HTTPStatus.ACCEPTED)
                return

            m_job_cancel = re.fullmatch(r"/api/jobs/([^/]+)/cancel", path)
            if m_job_cancel:
                self._send_json({"job": self.rt.jobs.cancel_job(m_job_cancel.group(1))})
                return

            if path == "/api/recordings/import":
                ctype = self.headers.get("Content-Type", "")
                if ctype.startswith("multipart/form-data"):
                    fields, files = _parse_multipart(ctype, self._read_body())
                    if "primary_file" not in files:
                        raise ValueError("请提供主音频文件 (primary_file)")
                    with tempfile.TemporaryDirectory() as td:
                        p_name, p_bytes = files["primary_file"]
                        p_tmp = Path(td) / p_name
                        p_tmp.write_bytes(p_bytes)
                        a_tmp: Optional[Path] = None
                        if "assistant_file" in files:
                            a_name, a_bytes = files["assistant_file"]
                            a_tmp = Path(td) / f"asst_{a_name}"
                            a_tmp.write_bytes(a_bytes)
                        rec, clip = import_source_recording(
                            self.project,
                            p_tmp,
                            assistant_file=a_tmp,
                            name=fields.get("name") or Path(p_name).stem,
                            cluster_id=fields.get("cluster_id") or None,
                            user_speaker_id=fields.get("user_speaker_id") or "spk_user_01",
                            assistant_speaker_id=fields.get("assistant_speaker_id") or "spk_asst_01",
                            swap_channels=fields.get("swap_channels", "false").lower() == "true",
                            locked_split=fields.get("locked_split") or None,
                            notes=fields.get("notes", ""),
                            auto_create_clip=fields.get("auto_create_clip", "true").lower() != "false",
                        )
                else:
                    body = self._read_json()
                    primary_path = body.get("primary_path")
                    if not primary_path:
                        raise ValueError("缺少 primary_path")
                    rec, clip = import_source_recording(
                        self.project,
                        primary_path,
                        assistant_file=body.get("assistant_path") or None,
                        name=body.get("name"),
                        cluster_id=body.get("cluster_id") or None,
                        user_speaker_id=body.get("user_speaker_id") or "spk_user_01",
                        assistant_speaker_id=body.get("assistant_speaker_id") or "spk_asst_01",
                        swap_channels=bool(body.get("swap_channels", False)),
                        locked_split=body.get("locked_split") or None,
                        notes=str(body.get("notes", "")),
                        auto_create_clip=bool(body.get("auto_create_clip", True)),
                    )
                self._send_json(
                    {
                        "recording": rec.to_dict(),
                        "clip": clip.to_dict() if clip else None,
                    },
                    status=HTTPStatus.CREATED,
                )
                return

            m_slice = re.fullmatch(r"/api/recordings/([^/]+)/clips", path)
            if m_slice:
                rec = self.project.get_recording(m_slice.group(1))
                body = self._read_json()
                s_ms = int(body.get("source_start_ms", 0))
                e_ms = int(body.get("source_end_ms", rec.duration_ms))
                existing = self.project.list_clips(recording_id=rec.id)
                default_title = f"{rec.name} #{len(existing) + 1}"
                clip = DuplexClip(
                    id=make_id("clip"),
                    title=str(body.get("title") or default_title),
                    recording_id=rec.id,
                    source_start_ms=s_ms,
                    source_end_ms=e_ms,
                    topic=str(body.get("topic") or body.get("title") or default_title),
                )
                self.project.save_clip(clip, actor="human", reason="slice_from_recording")
                preview = preview_clip_grid(self.project, clip)
                self._send_json(
                    {"clip": clip.to_dict(), "recording": rec.to_dict(), "preview": preview},
                    status=HTTPStatus.CREATED,
                )
                return

            m_fix = re.fullmatch(r"/api/clips/([^/]+)/quick-fix", path)
            if m_fix:
                clip = self.project.get_clip(m_fix.group(1))
                rec = self.project.get_recording(clip.recording_id)
                body = self._read_json()
                action = str(body.get("action", ""))
                if action == "extend_from_recording":
                    delta = max(160, int(body.get("delta_ms", 1600)))
                    actual = min(delta, clip.source_start_ms)
                    if actual <= 0:
                        raise ValueError("当前片段已在原录音 0.00s 起点，无法继续前扩，请使用「前置房底噪」。")
                    clip.source_start_ms -= actual
                    clip.shift_timeline(actual)
                    self.project.save_clip(clip, actor="quick_fix:extend_from_recording", reason="quick_fix")
                elif action == "prepend_room_noise":
                    delta = max(160, int(body.get("delta_ms", 1600)))
                    mode = str(body.get("mode", "sampled_room_floor"))
                    clip.leading_noise_prepend_ms += delta
                    clip.leading_noise_mode = mode
                    clip.shift_timeline(delta)
                    self.project.save_clip(clip, actor="quick_fix:prepend_room_noise", reason="quick_fix")
                elif action == "split_span_at_pause":
                    span_id = str(body["span_id"])
                    p_s = int(body["pause_start_ms"])
                    p_e = int(body["pause_end_ms"])
                    sp = next((s for s in clip.track_spans if s.id == span_id), None)
                    if sp is None:
                        raise KeyError(f"Span not found: {span_id}")
                    if not (sp.start_ms < p_s < p_e < sp.end_ms):
                        raise ValueError("停顿区间不在目标发声段内部")
                    mid_ms = (p_s + p_e) // 2
                    ratio = (mid_ms - sp.start_ms) / float(max(sp.duration_ms, 1))
                    txt_l, txt_r = _split_text_at_ratio(sp.text, ratio)
                    left_span = TrackSpan(
                        id=sp.id,
                        track=sp.track,
                        kind=sp.kind,
                        start_ms=sp.start_ms,
                        end_ms=p_s,
                        text=txt_l,
                        anchors=[a for a in sp.anchors if a.char_index <= len(txt_l) and a.offset_ms <= (p_s - sp.start_ms)],
                        asr_draft=sp.asr_draft,
                    )
                    right_span = TrackSpan(
                        id=make_id("sp"),
                        track=sp.track,
                        kind=sp.kind,
                        start_ms=p_e,
                        end_ms=sp.end_ms,
                        text=txt_r,
                        anchors=[
                            TextAnchor(char_index=a.char_index - len(txt_l), offset_ms=a.offset_ms - (p_e - sp.start_ms))
                            for a in sp.anchors
                            if a.char_index > len(txt_l) and a.offset_ms >= (p_e - sp.start_ms)
                        ],
                    )
                    clip.track_spans = [s for s in clip.track_spans if s.id != span_id] + [left_span, right_span]
                    self.project.save_clip(clip, actor="quick_fix:split_span_at_pause", reason="quick_fix")
                elif action == "append_eos_punct":
                    span_id = str(body["span_id"])
                    punct = str(body.get("punct") or "。")
                    sp = next((s for s in clip.track_spans if s.id == span_id), None)
                    if sp is None:
                        raise KeyError(f"Span not found: {span_id}")
                    s_txt = sp.text.rstrip()
                    if s_txt and s_txt[-1] not in "。！？!?":
                        sp.text = s_txt + punct
                    self.project.save_clip(clip, actor="quick_fix:append_eos_punct", reason="quick_fix")
                elif action == "append_eos_punct_all":
                    punct = str(body.get("punct") or "。")
                    barge_ins = [e for e in clip.events if e.kind == "barge_in"]
                    changed = 0
                    for sp in clip.track_spans:
                        if sp.track != "assistant" or sp.kind != "speech":
                            continue
                        is_cut = any(
                            abs((ev.end_ms if ev.end_ms is not None else ev.time_ms) - sp.end_ms) <= 320
                            or (sp.start_ms <= ev.time_ms <= sp.end_ms)
                            for ev in barge_ins
                        )
                        s_txt = sp.text.rstrip()
                        if s_txt and s_txt[-1] not in "。！？!?" and not is_cut:
                            sp.text = s_txt + punct
                            changed += 1
                    self.project.save_clip(clip, actor="quick_fix:append_eos_punct_all", reason=f"quick_fix:{changed}")
                elif action == "split_span_at_ms":
                    span_id = str(body.get("span_id") or "")
                    if not span_id:
                        raise ValueError("Missing required field: span_id")
                    raw_split = body.get("split_ms", body.get("at_ms"))
                    if raw_split is None:
                        raise ValueError("Missing required field: split_ms")
                    split_ms = int(raw_split)
                    sp = next((s for s in clip.track_spans if s.id == span_id), None)
                    if sp is None:
                        raise KeyError(f"Span not found: {span_id}")
                    if not (sp.start_ms + 80 <= split_ms <= sp.end_ms - 80):
                        raise ValueError("切分点必须在区间内部且两侧各留 ≥ 80 ms")
                    snapped = int(round(split_ms / 160.0)) * 160
                    if sp.start_ms + 80 <= snapped <= sp.end_ms - 80:
                        split_ms = snapped
                    ratio = (split_ms - sp.start_ms) / float(max(sp.duration_ms, 1))
                    txt_l, txt_r = _split_text_at_ratio(sp.text, ratio)
                    left_span = TrackSpan(
                        id=sp.id,
                        track=sp.track,
                        kind=sp.kind,
                        start_ms=sp.start_ms,
                        end_ms=split_ms,
                        text=txt_l,
                        anchors=[a for a in sp.anchors if a.char_index <= len(txt_l) and a.offset_ms <= (split_ms - sp.start_ms)],
                        asr_draft=sp.asr_draft,
                    )
                    right_span = TrackSpan(
                        id=make_id("sp"),
                        track=sp.track,
                        kind=sp.kind,
                        start_ms=split_ms,
                        end_ms=sp.end_ms,
                        text=txt_r,
                        anchors=[
                            TextAnchor(char_index=a.char_index - len(txt_l), offset_ms=a.offset_ms - (split_ms - sp.start_ms))
                            for a in sp.anchors
                            if a.char_index > len(txt_l) and a.offset_ms >= (split_ms - sp.start_ms)
                        ],
                    )
                    clip.track_spans = [s for s in clip.track_spans if s.id != span_id] + [left_span, right_span]
                    self.project.save_clip(clip, actor="quick_fix:split_span_at_ms", reason="quick_fix")
                elif action == "expand_span_to_override":
                    span_id = str(body.get("span_id") or "")
                    if not span_id:
                        raise ValueError("Missing required field: span_id")
                    sp = next((s for s in clip.track_spans if s.id == span_id), None)
                    if sp is None:
                        raise KeyError(f"Span not found: {span_id}")
                    if body.get("target_end_ms") is not None:
                        target_end = int(body["target_end_ms"])
                    elif sp.audio_override and (self.project.root / sp.audio_override.rel_path).exists():
                        import wave as _wave

                        with _wave.open(str(self.project.root / sp.audio_override.rel_path), "rb") as _wf:
                            _fr = _wf.getframerate()
                            _dur_ms = int(round((_wf.getnframes() / float(_fr)) * 1000.0)) if _fr > 0 else 0
                        target_end = sp.start_ms + max(sp.duration_ms, _dur_ms)
                    else:
                        target_end = sp.end_ms
                    target_end = max(sp.start_ms + 80, min(clip.effective_duration_ms, target_end))
                    # Ensure no collision with later spans on the same track
                    for other in clip.track_spans:
                        if other.id != sp.id and other.track == sp.track and other.start_ms >= sp.end_ms:
                            target_end = min(target_end, other.start_ms)
                    sp.end_ms = target_end
                    self.project.save_clip(clip, actor="quick_fix:expand_span_to_override", reason="quick_fix")
                elif action == "swap_channels":
                    rec.swap_channels = not rec.swap_channels
                    self.project.save_recording(rec)
                else:
                    raise ValueError(f"Unsupported quick-fix action: {action!r}")
                preview = preview_clip_grid(self.project, clip)
                self._send_json(
                    {
                        "clip": clip.to_dict(),
                        "recording": rec.to_dict(),
                        "preview": preview,
                        "revisions": self.project.list_clip_revisions(clip.id),
                        "agent_diff": self.project.compute_clip_agent_diff(clip.id),
                    }
                )
                return

            m_ignore = re.fullmatch(r"/api/clips/([^/]+)/ignore", path)
            if m_ignore:
                clip = self.project.get_clip(m_ignore.group(1))
                rec = self.project.get_recording(clip.recording_id)
                body = self._read_json()
                clip.ignored = bool(body.get("ignored", not clip.ignored))
                self.project.save_clip(
                    clip,
                    actor=str(body.get("_actor") or "human"),
                    reason="ignore" if clip.ignored else "unignore",
                    force_revision=True,
                )
                preview = preview_clip_grid(self.project, clip)
                self._send_json(
                    {
                        "clip": clip.to_dict(),
                        "recording": rec.to_dict(),
                        "preview": preview,
                        "revisions": self.project.list_clip_revisions(clip.id),
                        "agent_diff": self.project.compute_clip_agent_diff(clip.id),
                    }
                )
                return

            m_restore = re.fullmatch(r"/api/clips/([^/]+)/revisions/([^/]+)/restore", path)
            if m_restore:
                cid, rev_id = m_restore.group(1), m_restore.group(2)
                restored = self.project.restore_clip_revision(cid, rev_id, actor="human:restore")
                rec = self.project.get_recording(restored.recording_id)
                preview = preview_clip_grid(self.project, restored)
                self._send_json(
                    {
                        "clip": restored.to_dict(),
                        "recording": rec.to_dict(),
                        "preview": preview,
                        "revisions": self.project.list_clip_revisions(cid),
                        "agent_diff": self.project.compute_clip_agent_diff(cid),
                    }
                )
                return

            m_pre = re.fullmatch(r"/api/clips/([^/]+)/preannotate", path)
            if m_pre:
                clip = self.project.get_clip(m_pre.group(1))
                body = self._read_json()
                res = preannotate_clip(
                    self.project,
                    clip,
                    run_asr=bool(body.get("run_asr", True)),
                    vad_threshold_db=float(body.get("vad_threshold_db", -36.0)),
                    overwrite=bool(body.get("overwrite", False)),
                )
                updated_clip = self.project.get_clip(clip.id)
                res["preview"] = preview_clip_grid(self.project, updated_clip)
                self._send_json(res)
                return

            m_span_asr = re.fullmatch(r"/api/clips/([^/]+)/spans/([^/]+)/transcribe", path)
            if m_span_asr:
                clip = self.project.get_clip(m_span_asr.group(1))
                span_id = m_span_asr.group(2)
                res = transcribe_single_span(self.project, clip, span_id)
                updated = self.project.get_clip(clip.id)
                res["preview"] = preview_clip_grid(self.project, updated)
                res["revisions"] = self.project.list_clip_revisions(clip.id)
                res["agent_diff"] = self.project.compute_clip_agent_diff(clip.id)
                self._send_json(res)
                return

            m_ov = re.fullmatch(r"/api/clips/([^/]+)/spans/([^/]+)/override", path)
            if m_ov:
                clip = self.project.get_clip(m_ov.group(1))
                span_id = m_ov.group(2)
                target = next((s for s in clip.track_spans if s.id == span_id), None)
                if target is None:
                    raise KeyError(f"TrackSpan not found: {span_id}")
                ctype = self.headers.get("Content-Type", "")
                if ctype.startswith("multipart/form-data"):
                    _, files = _parse_multipart(ctype, self._read_body())
                    if "file" not in files:
                        raise ValueError("缺少替换音频文件 (file)")
                    fname, fbytes = files["file"]
                    with tempfile.TemporaryDirectory() as td:
                        raw_p = Path(td) / fname
                        raw_p.write_bytes(fbytes)
                        norm_p = Path(td) / "override.wav"
                        normalize_to_wav(raw_p, norm_p, max_channels=1)
                        rel = self.project.store_override_wav(clip.id, span_id, norm_p)
                    target.audio_override = AudioOverride(kind="wav_upload", rel_path=rel, source_text=target.text)
                    self.project.save_clip(clip, actor="human:override_upload", reason=f"override:{span_id}")
                    preview = preview_clip_grid(self.project, clip)
                    self._send_json({"clip": clip.to_dict(), "preview": preview})
                else:
                    body = self._read_json()
                    act = str(body.get("action", ""))
                    if act == "clear":
                        target.audio_override = None
                        self.project.save_clip(clip, actor="human:override_clear", reason=f"clear_override:{span_id}")
                        preview = preview_clip_grid(self.project, clip)
                        self._send_json({"clip": clip.to_dict(), "preview": preview})
                    elif act in ("tts_breeze", "tts_lfm3"):
                        res = synthesize_span_override(
                            self.project, clip, span_id, engine=act, text=body.get("text")
                        )
                        updated = self.project.get_clip(clip.id)
                        res["preview"] = preview_clip_grid(self.project, updated)
                        self._send_json(res)
                    else:
                        raise ValueError(f"Unsupported override action: {act!r}")
                return

            m_diag = re.fullmatch(r"/api/clips/([^/]+)/codec-diagnostic", path)
            if m_diag:
                clip = self.project.get_clip(m_diag.group(1))
                res = run_codec_roundtrip_diagnostic(self.project, clip)
                self._send_json(res)
                return

            m_d1 = re.fullmatch(r"/api/clips/([^/]+)/d1-score", path)
            if m_d1:
                clip = self.project.get_clip(m_d1.group(1))
                body = self._read_json()
                if body.get("clear"):
                    saved = self.project.save_clip_d1_score(clip.id, None)
                    preview = preview_clip_grid(self.project, saved)
                    self._send_json(
                        {
                            "clip": saved.to_dict(),
                            "d1_score": None,
                            "d1_score_stale": False,
                            "preview": preview,
                            "skipped": False,
                        }
                    )
                else:
                    res = score_clip_with_d1(
                        self.project,
                        clip,
                        force=bool(body.get("force", True)),
                        include_audio=bool(body.get("include_audio", True)),
                        evaluator=getattr(self.rt, "d1_evaluator", None),
                    )
                    updated = self.project.get_clip(clip.id)
                    res["d1_score_stale"] = is_d1_score_stale(self.project, updated)
                    res["preview"] = preview_clip_grid(self.project, updated)
                    self._send_json(res)
                return

            m_rollout = re.fullmatch(r"/api/clips/([^/]+)/import-rollout", path)
            if m_rollout:
                clip = self.project.get_clip(m_rollout.group(1))
                body = self._read_json()
                if body.get("clear"):
                    clip.rollout_overlay = None
                    self.project.save_clip(clip, actor="human", reason="clear_rollout_overlay")
                else:
                    raw_chunks = body.get("chunks")
                    if not isinstance(raw_chunks, list) or not raw_chunks:
                        raise ValueError("Rollout payload must include a non-empty 'chunks' array")
                    norm_chunks = [
                        {
                            "chunk_index": int(c["chunk_index"]),
                            "is_silent": bool(c.get("is_silent", True)),
                            "spoken_text": str(c.get("spoken_text") or ""),
                            "latency_ms": float(c["latency_ms"]) if c.get("latency_ms") is not None else None,
                        }
                        for c in raw_chunks
                        if isinstance(c, dict) and "chunk_index" in c
                    ]
                    if not norm_chunks:
                        raise ValueError("No valid chunk predictions found in rollout payload")
                    clip.rollout_overlay = {
                        "arm_name": str(body.get("arm_name") or "rollout"),
                        "episode_id": str(body.get("episode_id") or clip.id),
                        "imported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "chunks": norm_chunks,
                    }
                    self.project.save_clip(clip, actor="agent:rollout_import", reason="import_rollout_overlay")
                rec = self.project.get_recording(clip.recording_id)
                preview = preview_clip_grid(self.project, clip)
                self._send_json(
                    {
                        "clip": clip.to_dict(),
                        "recording": rec.to_dict(),
                        "preview": preview,
                        "revisions": self.project.list_clip_revisions(clip.id),
                        "agent_diff": self.project.compute_clip_agent_diff(clip.id),
                    }
                )
                return

            if path == "/api/export":
                body = self._read_json()
                codec_mode = str(body.get("codec_mode", "smoke"))
                include_drafts = bool(body.get("include_drafts", False))
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                name = sanitize_slug(str(body.get("name") or f"export_{codec_mode}_{ts}"))
                out_dir = self.project.exports_dir / name
                ratios_raw = body.get("ratios") or [0.8, 0.1, 0.1]
                ratios = (float(ratios_raw[0]), float(ratios_raw[1]), float(ratios_raw[2]))
                manifest = export_dataset(
                    self.project,
                    out_dir,
                    codec_mode=codec_mode,
                    include_drafts=include_drafts,
                    ratios=ratios,
                    seed=int(body.get("seed", 20261218)),
                )
                rel_audition = (out_dir / "audition.html").relative_to(self.project.root).as_posix()
                self._send_json(
                    {
                        "manifest": manifest,
                        "export_name": name,
                        "audition_url": f"/files/{rel_audition}",
                    },
                    status=HTTPStatus.CREATED,
                )
                return

            self._send_error_json(f"Unknown POST endpoint: {path}", HTTPStatus.NOT_FOUND)
        except CompilationBlockedError as exc:
            self._send_error_json(str(exc), HTTPStatus.UNPROCESSABLE_ENTITY, {"blockers": exc.blockers})
        except SplitConflictError as exc:
            self._send_error_json(str(exc), HTTPStatus.CONFLICT)
        except KeyError as exc:
            self._send_error_json(str(exc), HTTPStatus.NOT_FOUND)
        except (ValueError, AnnotationSchemaError, FileNotFoundError) as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_error_json(f"Internal error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_PUT(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path == "/api/guidelines":
                body = self._read_json()
                content = save_guidelines(self.project, str(body.get("content", "")))
                self._send_json({"content": content, "path": str(self.project.guidelines_path)})
                return

            if path == "/api/stream/config":
                body = self._read_json()
                saved_url = self.project.set_stream_url(str(body.get("stream_url", "")))
                st_info = probe_stream_source(saved_url, force_refresh=True) if saved_url else {"ok": False, "url": ""}
                st_info["cache"] = stream_cache_stats(self.project)
                self._send_json({"stream_url": saved_url, "status": st_info})
                return

            m_clip = re.fullmatch(r"/api/clips/([^/]+)", path)
            if m_clip:
                clip_id = m_clip.group(1)
                existing = self.project.get_clip(clip_id)
                body = self._read_json()
                actor = str(body.pop("_actor", "human") or "human")
                reason = str(body.pop("_reason", "edit") or "edit")
                record_revision = bool(body.pop("_record_revision", True))
                body["id"] = clip_id
                body.setdefault("recording_id", existing.recording_id)
                body.setdefault("created_at", existing.created_at)
                if "d1_score" not in body and existing.d1_score is not None:
                    body["d1_score"] = existing.d1_score
                updated = DuplexClip.from_dict(body)
                self.project.save_clip(updated, actor=actor, reason=reason, record_revision=record_revision)
                rec = self.project.get_recording(updated.recording_id)
                preview = preview_clip_grid(self.project, updated)
                self._send_json(
                    {
                        "clip": updated.to_dict(),
                        "recording": rec.to_dict(),
                        "preview": preview,
                        "d1_score_stale": is_d1_score_stale(self.project, updated),
                        "revisions": self.project.list_clip_revisions(clip_id),
                        "agent_diff": self.project.compute_clip_agent_diff(clip_id),
                    }
                )
                return
            self._send_error_json(f"Unknown PUT endpoint: {path}", HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self._send_error_json(str(exc), HTTPStatus.NOT_FOUND)
        except (ValueError, AnnotationSchemaError) as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_error_json(f"Internal error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_PATCH(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            m_rec = re.fullmatch(r"/api/recordings/([^/]+)", path)
            if m_rec:
                rec = self.project.get_recording(m_rec.group(1))
                body = self._read_json()
                for field_name in (
                    "name",
                    "cluster_id",
                    "user_speaker_id",
                    "assistant_speaker_id",
                    "acoustic_scene",
                    "notes",
                ):
                    if field_name in body:
                        setattr(rec, field_name, str(body[field_name]))
                if "swap_channels" in body:
                    rec.swap_channels = bool(body["swap_channels"])
                if "locked_split" in body:
                    rec.locked_split = body["locked_split"] or None
                self.project.save_recording(rec)
                self._send_json({"recording": rec.to_dict()})
                return
            self._send_error_json(f"Unknown PATCH endpoint: {path}", HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self._send_error_json(str(exc), HTTPStatus.NOT_FOUND)
        except (ValueError, AnnotationSchemaError) as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_error_json(f"Internal error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        try:
            m_clip = re.fullmatch(r"/api/clips/([^/]+)", path)
            if m_clip:
                self.project.delete_clip(m_clip.group(1))
                self._send_json({"deleted": m_clip.group(1)})
                return
            m_rec = re.fullmatch(r"/api/recordings/([^/]+)", path)
            if m_rec:
                del_clips = qs.get("delete_clips", ["false"])[0].lower() == "true"
                self.project.delete_recording(m_rec.group(1), delete_clips=del_clips)
                self._send_json({"deleted": m_rec.group(1)})
                return
            self._send_error_json(f"Unknown DELETE endpoint: {path}", HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self._send_error_json(str(exc), HTTPStatus.NOT_FOUND)
        except (ValueError, AnnotationSchemaError) as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_error_json(f"Internal error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(
    project_dir: Union[str, Path],
    *,
    host: str = "127.0.0.1",
    port: int = 8870,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    project = StudioProject(project_dir)
    httpd = ThreadingHTTPServer((host, int(port)), DuplexStudioHandler)
    httpd.daemon_threads = True
    httpd.runtime = StudioRuntime(project)  # type: ignore[attr-defined]
    httpd.quiet = quiet  # type: ignore[attr-defined]
    return httpd


def serve_forever(
    project_dir: Union[str, Path],
    *,
    host: str = "127.0.0.1",
    port: int = 8870,
) -> None:
    httpd = create_server(project_dir, host=host, port=port)
    actual_port = httpd.server_address[1]
    print(f"Duplex Studio listening on http://{host}:{actual_port}  (project: {Path(project_dir).resolve()})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Duplex Studio.", flush=True)
    finally:
        httpd.server_close()
