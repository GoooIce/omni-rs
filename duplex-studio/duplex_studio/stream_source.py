"""LAN/HTTP streaming corpus client and zero-copy materializer for Duplex Studio.

Connects Duplex Studio to a read-only `nas_stream_server.py` endpoint (e.g.
`http://192.168.1.145:8875` serving `devnas:/volume1/dataset/lfm3_duplex_raw`) so users can:
  - Browse 2,500+ sessions (100+ hours) via paginated infinite-scroll queries
  - Audition any remote session/slice immediately with zero local copying
  - Zero-copy stream-load selected sessions or batches into `duplex-corpus` as
    `storage_mode="stream_http"` recordings + pre-annotated `DuplexClip` windows
    (including 3ch/4ch bystander channels mapped as real `side_talk` spans!)
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote, urlencode, urlparse
from urllib.request import ProxyHandler, Request, build_opener

from .audio import register_stream_recording, stream_cache_stats
from .d1_judge import score_clip_with_d1
from .schema import (
    DuplexClip,
    DuplexEvent,
    SourceRecording,
    StudioProject,
    TrackSpan,
    is_remote_media_ref,
    make_id,
)

_HTTP_OPENER = build_opener(ProxyHandler({}))
_STREAM_HEALTH_CACHE: Optional[Tuple[str, float, Dict[str, Any]]] = None

_PUNCT_END = ("。", "！", "？", "…", ".", "!", "?")
_SHORT_BC_WORDS = {
    "嗯", "嗯嗯", "哦", "哦哦", "对", "对对", "对的", "是", "是的", "好", "好的", "行",
    "明白", "了解", "知道了", "没问题", "确实", "有道理", "没错", "啊", "呃", "哈", "哈哈",
}


def _http_get_json(url: str, *, timeout: float = 8.0) -> Any:
    req = Request(url, method="GET")
    with _HTTP_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_bytes(url: str, *, timeout: float = 15.0) -> Tuple[bytes, str]:
    req = Request(url, method="GET")
    with _HTTP_OPENER.open(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type") or "application/octet-stream"
        return resp.read(), ctype


def probe_stream_source(url: str, *, force_refresh: bool = False) -> Dict[str, Any]:
    """Fast cached health probe for the configured NAS streaming server."""
    global _STREAM_HEALTH_CACHE
    clean = str(url or "").strip().rstrip("/")
    if not clean or not is_remote_media_ref(clean):
        return {"ok": False, "url": clean, "error": "未配置有效的流式源 URL"}
    now = time.monotonic()
    if not force_refresh and _STREAM_HEALTH_CACHE is not None:
        c_url, ts, cached = _STREAM_HEALTH_CACHE
        if c_url == clean and (now - ts) < 12.0:
            return dict(cached)
    try:
        data = _http_get_json(f"{clean}/health", timeout=1.2)
        out = {
            "ok": bool(data.get("ok")),
            "url": clean,
            "root": data.get("root"),
            "total_items": int(data.get("total_items", 0)),
            "total_duration_h": float(data.get("total_duration_h", 0.0)),
            "total_gb": float(data.get("total_gb", 0.0)),
            "subsets": data.get("subsets") or [],
            "error": "",
        }
    except Exception as exc:
        out = {
            "ok": False,
            "url": clean,
            "total_items": 0,
            "total_duration_h": 0.0,
            "total_gb": 0.0,
            "subsets": [],
            "error": str(exc),
        }
    _STREAM_HEALTH_CACHE = (clean, now, dict(out))
    return out


def _loaded_index(project: StudioProject) -> Tuple[Dict[str, SourceRecording], Dict[str, SourceRecording], Dict[str, List[str]]]:
    recs = project.list_recordings()
    clips = project.list_clips()
    by_source_id: Dict[str, SourceRecording] = {}
    by_cluster: Dict[str, SourceRecording] = {}
    clips_by_rec: Dict[str, List[str]] = {}
    for r in recs:
        if r.stream_source_id:
            by_source_id[r.stream_source_id] = r
        by_cluster[r.cluster_id] = r
    for c in clips:
        clips_by_rec.setdefault(c.recording_id, []).append(c.id)
    return by_source_id, by_cluster, clips_by_rec


def fetch_stream_catalog(
    project: StudioProject,
    url: str,
    *,
    source: str = "all",
    subset: str = "all",
    channels: str = "all",
    q: str = "",
    offset: int = 0,
    limit: int = 40,
    unloaded_only: bool = False,
) -> Dict[str, Any]:
    """Fetch a paginated catalog slice from the NAS stream server and annotate local load status."""
    clean = str(url or "").strip().rstrip("/")
    by_sid, by_cl, clips_by_rec = _loaded_index(project)

    def _enrich(raw_items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for it in raw_items:
            rec = by_sid.get(it["item_id"]) or by_cl.get(it["cluster_id"])
            rec_id = rec.id if rec else None
            cids = clips_by_rec.get(rec_id, []) if rec_id else []
            row = dict(it)
            row["loaded"] = rec is not None
            row["loaded_recording_id"] = rec_id
            row["loaded_clip_ids"] = cids
            row["loaded_storage_mode"] = rec.storage_mode if rec else None
            out.append(row)
        return out

    if not unloaded_only:
        qs = urlencode(
            {
                "source": source,
                "subset": subset,
                "channels": channels,
                "q": q,
                "offset": max(0, int(offset)),
                "limit": max(1, min(100, int(limit))),
            }
        )
        res = _http_get_json(f"{clean}/catalog?{qs}", timeout=10.0)
        items = _enrich(res.get("items") or [])
        return {
            "url": clean,
            "total": int(res.get("total", len(items))),
            "offset": int(res.get("offset", offset)),
            "limit": int(res.get("limit", limit)),
            "has_more": bool(res.get("has_more", False)),
            "loaded_total": len(by_sid) + sum(1 for k, r in by_cl.items() if not r.stream_source_id and (k.startswith("magichub_") or k.startswith("sc_"))),
            "items": items,
            "subsets": res.get("subsets") or [],
            "cache": stream_cache_stats(project),
        }

    # Stream pages from NAS until we gather `limit` unloaded items starting from `offset`
    wanted = max(1, min(100, int(limit)))
    collected: List[Dict[str, Any]] = []
    cur_off = max(0, int(offset))
    total = 0
    subsets: List[Dict[str, Any]] = []
    has_more = False
    for _ in range(15):
        qs = urlencode(
            {
                "source": source,
                "subset": subset,
                "channels": channels,
                "q": q,
                "offset": cur_off,
                "limit": 100,
            }
        )
        res = _http_get_json(f"{clean}/catalog?{qs}", timeout=10.0)
        total = int(res.get("total", 0))
        subsets = res.get("subsets") or subsets
        batch = _enrich(res.get("items") or [])
        if not batch:
            has_more = False
            break
        consumed = 0
        for row in batch:
            consumed += 1
            if not row["loaded"]:
                collected.append(row)
                if len(collected) >= wanted:
                    break
        cur_off += consumed
        has_more = cur_off < total
        if len(collected) >= wanted or not has_more:
            break

    return {
        "url": clean,
        "total": total,
        "offset": offset,
        "next_offset": cur_off,
        "limit": wanted,
        "has_more": has_more,
        "loaded_total": len(by_sid) + sum(1 for k, r in by_cl.items() if not r.stream_source_id and (k.startswith("magichub_") or k.startswith("sc_"))),
        "items": collected,
        "subsets": subsets,
        "cache": stream_cache_stats(project),
    }


def _ensure_eos_punct(text: str, *, is_backchannel: bool) -> str:
    t = text.strip()
    if not t or is_backchannel:
        return t
    if t.endswith(_PUNCT_END):
        return t
    if t.endswith(("吗", "呢", "吧", "嘛", "么")):
        return t + "？"
    return t + "。"


def _is_short_backchannel(text: str, dur_ms: int, turn_hint: str) -> bool:
    if turn_hint == "backchannel":
        return dur_ms <= 1600
    if dur_ms > 1050:
        return False
    stripped = re.sub(r"[，。！？、,.!? ]+", "", text)
    return len(stripped) <= 4 and (stripped in _SHORT_BC_WORDS or len(stripped) <= 2)


def _select_best_windows(
    u_segs: List[Dict[str, Any]],
    a_segs: List[Dict[str, Any]],
    side_segs: List[Dict[str, Any]],
    duration_ms: int,
    *,
    max_clips: int = 2,
    min_win_ms: int = 12_000,
    max_win_ms: int = 24_000,
    min_start_ms: int = 0,
) -> List[Dict[str, Any]]:
    """Select up to `max_clips` non-overlapping 12-24s windows richest in full-duplex interaction."""
    all_segs = sorted(
        [(s["start_ms"], s["end_ms"], "user", s) for s in u_segs if s["start_ms"] >= min_start_ms]
        + [(s["start_ms"], s["end_ms"], "assistant", s) for s in a_segs if s["start_ms"] >= min_start_ms]
        + [(s["start_ms"], s["end_ms"], "side", s) for s in side_segs if s["start_ms"] >= min_start_ms],
        key=lambda x: x[0],
    )
    if not all_segs:
        # Fallback: single clip from head if transcript is empty
        if duration_ms >= 2000:
            return [
                {
                    "win_start_ms": 0,
                    "win_end_ms": min(duration_ms, 20_000),
                    "u_segs": [],
                    "a_segs": [],
                    "side_segs": [],
                    "score": 0.1,
                    "tag": "idle_wait",
                }
            ]
        return []

    candidates: List[Dict[str, Any]] = []
    anchors = [all_segs[i][0] for i in range(0, len(all_segs), 2)]
    seen_starts: set[int] = set()

    for anchor_ms in anchors:
        win_start = max(min_start_ms, anchor_ms - 1400)
        for s_ms, e_ms, _, _ in all_segs:
            if s_ms < win_start < e_ms:
                win_start = max(min_start_ms, s_ms - 300)
                break
        bucket = win_start // 4000
        if bucket in seen_starts:
            continue
        seen_starts.add(bucket)

        target_end = min(duration_ms, win_start + 19_000)
        win_end = target_end
        for s_ms, e_ms, _, _ in all_segs:
            if win_start <= s_ms < win_end < e_ms:
                if e_ms + 400 <= min(duration_ms, win_start + max_win_ms):
                    win_end = e_ms + 400
                else:
                    win_end = max(win_start + min_win_ms, s_ms - 120)
                break
        win_end = min(duration_ms, max(win_start + min_win_ms, win_end))
        if win_end - win_start < 5000 or win_end > duration_ms:
            continue

        sub_u = [s for s in u_segs if s["start_ms"] >= win_start and s["end_ms"] <= win_end and (s["end_ms"] - s["start_ms"]) >= 80]
        sub_a = [s for s in a_segs if s["start_ms"] >= win_start and s["end_ms"] <= win_end and (s["end_ms"] - s["start_ms"]) >= 80]
        sub_side = [s for s in side_segs if s["start_ms"] >= win_start and s["end_ms"] <= win_end and (s["end_ms"] - s["start_ms"]) >= 80]
        if not sub_u and not sub_side:
            continue
        if not sub_a and not sub_side:
            continue

        if sub_a:
            first_a_rel = sub_a[0]["start_ms"] - win_start
            if first_a_rel < 1050:
                shift = 1200 - first_a_rel
                if win_start - shift >= min_start_ms:
                    new_start = win_start - shift
                    earlier_a = [s for s in a_segs if new_start <= s["end_ms"] and s["start_ms"] < win_start]
                    if not earlier_a:
                        win_start = new_start
                        sub_u = [s for s in u_segs if s["start_ms"] >= win_start and s["end_ms"] <= win_end]
                        sub_a = [s for s in a_segs if s["start_ms"] >= win_start and s["end_ms"] <= win_end]
                        sub_side = [s for s in side_segs if s["start_ms"] >= win_start and s["end_ms"] <= win_end]

        has_barge = False
        has_asst_bc = False
        has_user_bc = False
        has_side = bool(sub_side)
        tight_turns = 0
        for u in sub_u:
            u_dur = u["end_ms"] - u["start_ms"]
            for a in sub_a:
                if a["start_ms"] + 150 <= u["start_ms"] <= a["end_ms"] - 80:
                    if u["end_ms"] <= a["end_ms"] - 150 and _is_short_backchannel(u["text"], u_dur, u.get("turn", "")):
                        has_user_bc = True
                    elif a["end_ms"] - u["start_ms"] <= 1200 or a.get("turn") == "incomplete":
                        has_barge = True
                if 0 <= a["start_ms"] - u["end_ms"] <= 500:
                    tight_turns += 1
        for a in sub_a:
            a_dur = a["end_ms"] - a["start_ms"]
            for u in sub_u:
                if u["start_ms"] + 150 <= a["start_ms"] <= u["end_ms"] - 150 and _is_short_backchannel(
                    a["text"], a_dur, a.get("turn", "")
                ):
                    has_asst_bc = True

        score = (
            (5.5 if has_side else 0.0)
            + (5.0 if has_barge else 0.0)
            + (4.0 if has_asst_bc else 0.0)
            + (4.0 if has_user_bc else 0.0)
            + min(3.0, tight_turns * 0.9)
            + min(2.0, (len(sub_u) + len(sub_a) + len(sub_side)) * 0.25)
        )
        tag = (
            "side_talk"
            if (has_side and not sub_a) or (has_side and len(sub_side) >= len(sub_u))
            else (
                "barge_in"
                if has_barge
                else ("backchannel" if has_asst_bc else ("user_bc" if has_user_bc else "open_qa"))
            )
        )
        candidates.append(
            {
                "win_start_ms": int(win_start),
                "win_end_ms": int(win_end),
                "u_segs": sub_u,
                "a_segs": sub_a,
                "side_segs": sub_side,
                "score": score,
                "tag": tag,
            }
        )

    candidates.sort(key=lambda c: (-c["score"], c["win_start_ms"]))
    chosen: List[Dict[str, Any]] = []
    used_tags: set[str] = set()
    for pass_idx in (0, 1):
        for cand in candidates:
            if len(chosen) >= max_clips:
                break
            if pass_idx == 0 and cand["tag"] in used_tags:
                continue
            if any(
                not (cand["win_end_ms"] <= c["win_start_ms"] or cand["win_start_ms"] >= c["win_end_ms"])
                for c in chosen
            ):
                continue
            chosen.append(cand)
            used_tags.add(cand["tag"])
    return sorted(chosen, key=lambda c: c["win_start_ms"])


def _build_clip_from_stream_window(
    rec_id: str,
    title: str,
    topic: str,
    win: Dict[str, Any],
    *,
    auto_punct: bool,
    source_tag: str,
) -> DuplexClip:
    w0 = win["win_start_ms"]
    w1 = win["win_end_ms"]
    rel_u = [dict(s, start_ms=s["start_ms"] - w0, end_ms=s["end_ms"] - w0) for s in win["u_segs"]]
    rel_a = [dict(s, start_ms=s["start_ms"] - w0, end_ms=s["end_ms"] - w0) for s in win["a_segs"]]
    rel_side = [dict(s, start_ms=s["start_ms"] - w0, end_ms=s["end_ms"] - w0) for s in win.get("side_segs") or []]

    # Build user spans (`user_speech`, `backchannel`, and non-overlapping 3ch/4ch `side_talk`)
    u_objs: List[TrackSpan] = []
    for u in rel_u:
        u_dur = u["end_ms"] - u["start_ms"]
        is_u_bc = any(
            a["start_ms"] + 150 <= u["start_ms"]
            and u["end_ms"] <= a["end_ms"] - 150
            and _is_short_backchannel(u["text"], u_dur, u.get("turn", ""))
            for a in rel_a
        )
        u_objs.append(
            TrackSpan(
                id=make_id("sp"),
                track="user",
                kind="backchannel" if is_u_bc else "user_speech",
                start_ms=int(u["start_ms"]),
                end_ms=int(u["end_ms"]),
                text=u["text"],
                asr_draft=u["text"],
            )
        )

    # Add 3ch/4ch bystander segments as `side_talk` where they do not collide with user_speech on user track
    for sd in rel_side:
        s0, s1 = int(sd["start_ms"]), int(sd["end_ms"])
        if s1 - s0 < 80:
            continue
        collides = any(not (s1 <= ex.start_ms or s0 >= ex.end_ms) for ex in u_objs)
        if not collides:
            u_objs.append(
                TrackSpan(
                    id=make_id("sp"),
                    track="user",
                    kind="side_talk",
                    start_ms=s0,
                    end_ms=s1,
                    text=sd["text"],
                    asr_draft=sd["text"],
                )
            )

    a_objs: List[TrackSpan] = []
    for a in rel_a:
        a_dur = a["end_ms"] - a["start_ms"]
        is_a_bc = any(
            u["start_ms"] + 150 <= a["start_ms"]
            and a["end_ms"] <= u["end_ms"] - 150
            and _is_short_backchannel(a["text"], a_dur, a.get("turn", ""))
            for u in rel_u
        )
        if a.get("turn") == "backchannel" and a_dur <= 1500:
            is_a_bc = True
        txt = _ensure_eos_punct(a["text"], is_backchannel=is_a_bc) if auto_punct else a["text"]
        a_objs.append(
            TrackSpan(
                id=make_id("sp"),
                track="assistant",
                kind="backchannel" if is_a_bc else "speech",
                start_ms=int(a["start_ms"]),
                end_ms=int(a["end_ms"]),
                text=txt,
                asr_draft=a["text"],
            )
        )

    events: List[DuplexEvent] = []
    used_barge_asst: set[str] = set()
    for u_sp in u_objs:
        if u_sp.kind != "user_speech":
            continue
        for a_sp in a_objs:
            if a_sp.kind != "speech" or a_sp.id in used_barge_asst:
                continue
            if a_sp.start_ms + 150 <= u_sp.start_ms < a_sp.end_ms - 80 and (a_sp.end_ms - u_sp.start_ms) <= 1200:
                used_barge_asst.add(a_sp.id)
                events.append(
                    DuplexEvent(
                        id=make_id("ev"),
                        kind="barge_in",
                        time_ms=int(u_sp.start_ms),
                        end_ms=int(a_sp.end_ms),
                        payload={"note": f"auto-detected from {source_tag} human timestamps"},
                    )
                )
                break

    spans = sorted(u_objs + a_objs, key=lambda x: (x.start_ms, x.track))
    clip = DuplexClip(
        id=make_id("clip"),
        title=title,
        recording_id=rec_id,
        source_start_ms=int(w0),
        source_end_ms=int(w1),
        review_status="draft",
        topic=topic,
        mute_assistant_outside_spans=True,
        track_spans=spans,
        events=events,
        notes=f"stream={source_tag}; win={w0}-{w1}ms; tag={win['tag']}",
    )
    first_speech_ms = min((sp.start_ms for sp in clip.track_spans), default=1200)
    if first_speech_ms < 1050:
        pad_ms = ((1120 - first_speech_ms + 159) // 160) * 160
        clip.leading_noise_prepend_ms = int(pad_ms)
        clip.leading_noise_mode = "sampled_room_floor"
        clip.shift_timeline(int(pad_ms))
    return clip


def stream_load_item(
    project: StudioProject,
    url: str,
    item_id: str,
    *,
    clips_per_recording: int = 2,
    auto_d1_score: bool = False,
    d1_evaluator: Optional[Any] = None,
) -> Dict[str, Any]:
    """Zero-copy stream-load one NAS session into `project` and create candidate `DuplexClip`s."""
    clean = str(url or "").strip().rstrip("/")
    detail = _http_get_json(f"{clean}/item/{quote(item_id, safe='')}", timeout=15.0)
    by_sid, by_cl, clips_by_rec = _loaded_index(project)
    existing = by_sid.get(item_id) or by_cl.get(detail["cluster_id"])
    if existing is not None:
        existing_clips = [project.get_clip(cid).to_dict() for cid in clips_by_rec.get(existing.id, [])]
        return {
            "already_loaded": True,
            "recording": existing.to_dict(),
            "clips": existing_clips,
            "primary_clip_id": existing_clips[0]["id"] if existing_clips else None,
        }

    primary_url = f"{clean}/raw/{quote(detail['primary_rel'], safe='/')}"
    asst_url = f"{clean}/raw/{quote(detail['assistant_rel'], safe='/')}" if detail.get("assistant_rel") else None
    env_hint = str(detail.get("env_hint") or "").strip()

    rec = register_stream_recording(
        project,
        primary_url,
        assistant_url=asst_url,
        name=detail["name"],
        cluster_id=detail["cluster_id"],
        user_speaker_id=detail["user_speaker_id"],
        assistant_speaker_id=detail["assistant_speaker_id"],
        sample_rate=int(detail["sample_rate"]),
        channels=int(detail["channels"]),
        duration_ms=int(detail["duration_ms"]),
        user_channel=int(detail.get("user_channel", 0)),
        assistant_channel=int(detail.get("assistant_channel", 1)),
        side_channels=detail.get("side_channels") or [],
        stream_source_id=item_id,
        notes=f"NAS stream {detail['subset']}/{detail['primary_rel']}; env={env_hint or 'auto'}",
        probe_acoustics=False,
    )

    u_segs = detail.get("u_segs") or []
    a_segs = detail.get("a_segs") or []
    side_segs = detail.get("side_segs") or []
    min_start = 5000 if detail["source"] == "magichub" else 0
    windows = _select_best_windows(
        u_segs,
        a_segs,
        side_segs,
        rec.duration_ms,
        max_clips=max(1, int(clips_per_recording)),
        min_start_ms=min_start,
    )
    if not windows:
        windows = [
            {
                "win_start_ms": 0,
                "win_end_ms": min(rec.duration_ms, 20_000),
                "u_segs": [s for s in u_segs if s["end_ms"] <= 20_000],
                "a_segs": [s for s in a_segs if s["end_ms"] <= 20_000],
                "side_segs": [s for s in side_segs if s["end_ms"] <= 20_000],
                "score": 0.0,
                "tag": "open_qa",
            }
        ]

    created_clips: List[Dict[str, Any]] = []
    auto_punct = detail["source"] == "smoothconv"
    for idx, win in enumerate(windows, 1):
        clip = _build_clip_from_stream_window(
            rec.id,
            title=f"{detail['title']}#{idx} ({win['tag']})",
            topic=detail["topic"],
            win=win,
            auto_punct=auto_punct,
            source_tag=f"nas:{detail['subset']}",
        )
        project.save_clip(clip, actor="agent:nas_stream", reason=f"stream_load:{detail['subset']}", force_revision=True)
        if auto_d1_score:
            try:
                res = score_clip_with_d1(project, clip, force=True, include_audio=True, evaluator=d1_evaluator)
                created_clips.append(res["clip"])
                continue
            except Exception:
                pass
        created_clips.append(clip.to_dict())

    return {
        "already_loaded": False,
        "recording": rec.to_dict(),
        "clips": created_clips,
        "primary_clip_id": created_clips[0]["id"] if created_clips else None,
    }


def stream_load_batch(
    project: StudioProject,
    url: str,
    *,
    source: str = "all",
    subset: str = "all",
    channels: str = "all",
    q: str = "",
    count: int = 10,
    clips_per_recording: int = 2,
    auto_d1_score: bool = False,
    d1_evaluator: Optional[Any] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Stream-load the next `count` unloaded NAS sessions into `project` with zero raw WAV copy."""
    page = fetch_stream_catalog(
        project,
        url,
        source=source,
        subset=subset,
        channels=channels,
        q=q,
        offset=0,
        limit=max(1, min(100, int(count))),
        unloaded_only=True,
    )
    targets = page["items"]
    loaded_recs = 0
    loaded_clips = 0
    errors: List[Dict[str, str]] = []
    clip_ids: List[str] = []

    for idx, it in enumerate(targets):
        if cancel_check is not None and cancel_check():
            break
        if progress_cb is not None:
            progress_cb(idx, len(targets), f"({idx + 1}/{len(targets)}) 零拷贝载入「{it['title']}」…")
        try:
            res = stream_load_item(
                project,
                url,
                it["item_id"],
                clips_per_recording=clips_per_recording,
                auto_d1_score=auto_d1_score,
                d1_evaluator=d1_evaluator,
            )
            if not res["already_loaded"]:
                loaded_recs += 1
                loaded_clips += len(res["clips"])
            for c in res["clips"]:
                clip_ids.append(c["id"])
        except Exception as exc:
            errors.append({"item_id": it["item_id"], "title": it["title"], "error": str(exc)})

    return {
        "requested": len(targets),
        "loaded_recordings": loaded_recs,
        "loaded_clips": loaded_clips,
        "clip_ids": clip_ids,
        "errors": errors,
    }


def fetch_remote_recording_peaks(rec: SourceRecording, bins: int = 1000) -> Optional[Dict[str, Any]]:
    """Fast NAS-side peaks lookup when `rec.primary_rel_path` points at a `nas_stream_server` `/raw/` URL."""
    if not is_remote_media_ref(rec.primary_rel_path):
        return None
    parsed = urlparse(rec.primary_rel_path)
    if "/raw/" not in parsed.path:
        return None
    base = f"{parsed.scheme}://{parsed.netloc}"
    rel = parsed.path.split("/raw/", 1)[1]
    params: Dict[str, Any] = {
        "bins": max(100, min(4000, int(bins))),
        "ch_user": int(rec.user_channel),
        "ch_asst": int(rec.assistant_channel),
        "swap": "true" if rec.swap_channels else "false",
    }
    if rec.side_channels:
        params["side"] = ",".join(str(c) for c in rec.side_channels)
    if rec.assistant_rel_path and "/raw/" in urlparse(rec.assistant_rel_path).path:
        params["assistant_rel"] = urlparse(rec.assistant_rel_path).path.split("/raw/", 1)[1]
    try:
        data = _http_get_json(f"{base}/peaks/{rel}?{urlencode(params)}", timeout=12.0)
        return {
            "recording_id": rec.id,
            "duration_ms": int(data.get("duration_ms", rec.duration_ms)),
            "channel_layout": rec.channel_layout,
            "user_peaks": data.get("user_peaks") or [],
            "assistant_peaks": data.get("assistant_peaks") or [],
        }
    except Exception:
        return None


def proxy_stream_preview_wav(
    url: str,
    item_id: str,
    *,
    start_ms: int = 0,
    duration_ms: int = 25_000,
    track: str = "mix",
) -> Tuple[bytes, str]:
    """Fetch a compact 16-bit WAV audition preview directly from NAS without importing."""
    clean = str(url or "").strip().rstrip("/")
    detail = _http_get_json(f"{clean}/item/{quote(item_id, safe='')}", timeout=10.0)
    # Default preview start around first real dialogue turn (skip intro slate)
    s_ms = max(0, int(start_ms))
    if s_ms == 0:
        u_segs = detail.get("u_segs") or []
        min_t = 5000 if detail["source"] == "magichub" else 0
        first_seg = next((s for s in u_segs if s["start_ms"] >= min_t), None)
        if first_seg:
            s_ms = max(0, int(first_seg["start_ms"]) - 1000)
    e_ms = min(int(detail["duration_ms"]), s_ms + max(2000, min(60_000, int(duration_ms))))
    params: Dict[str, Any] = {
        "start_ms": s_ms,
        "end_ms": e_ms,
        "track": track,
    }
    if detail.get("assistant_rel"):
        params["assistant_rel"] = detail["assistant_rel"]
    if detail.get("side_channels"):
        params["side"] = ",".join(str(c) for c in detail["side_channels"])
    slice_url = f"{clean}/slice/{quote(detail['primary_rel'], safe='/')}?{urlencode(params)}"
    return _http_get_bytes(slice_url, timeout=20.0)
