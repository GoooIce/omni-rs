#!/usr/bin/env python3
"""Download and preprocess public Chinese dual-track full-duplex corpora into Duplex Studio.

Supports two ungated, natively dual-channel / dual-track Hugging Face datasets:
  1. `MagicHub/multi-stream-spontaneous-conversation-training-datasets_chinese`
     - 27 isolated dual-track 16 kHz Chinese conversation pairs (~1.21 GB total)
     - Includes speaker metadata (`SPKINFO.txt`), topic (`UTTERANCEINFO.txt`), and human timestamps/transcripts (`TXT/*.txt`).
  2. `qualialabsAI/SmoothConv`
     - 48 kHz 2-channel stereo Chinese natural conversations (`none_edu_20h_2ch` social chat, `edu_10_2ch` tutoring, etc.)
     - Includes expert human JSON timestamps, transcripts, and explicit `turn` labels (`complete`, `incomplete`, `backchannel`, `wait`).

Examples:
  # Default starter ingest into local gitignored duplex-corpus/ (and raw cache in duplex-corpus/_external_raw):
  python3 duplex-studio/scripts/ingest_public_corpora.py

  # Download full archives onto a mounted NAS and ingest a balanced subset into local SSD studio project:
  python3 duplex-studio/scripts/ingest_public_corpora.py \
      --raw-dir /Volumes/NAS/duplex_raw \
      --project duplex-corpus \
      --magichub-max-pairs 27 \
      --smoothconv-max-per-dir 10 \
      --clips-per-recording 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

SCRIPT_DIR = Path(__file__).resolve().parent
STUDIO_ROOT = SCRIPT_DIR.parent
REPO_ROOT = STUDIO_ROOT.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from duplex_studio.audio import import_source_recording  # noqa: E402
from duplex_studio.compiler import evaluate_clip_qc  # noqa: E402
from duplex_studio.schema import (  # noqa: E402
    DEFAULT_PROJECT_DIR,
    DuplexClip,
    DuplexEvent,
    StudioProject,
    TrackSpan,
    make_id,
)

MAGICHUB_REPO = "MagicHub/multi-stream-spontaneous-conversation-training-datasets_chinese"
SMOOTHCONV_REPO = "qualialabsAI/SmoothConv"

_MAGICHUB_LINE_RE = re.compile(r"^\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]\s+(\S+)\s+(\S+)\s+(.*)$")
_INLINE_TAG_RE = re.compile(r"(\[\+\]|\[LAUGHTER\]|\[SONANT\]|\[ENS\]|\[MUSIC\]|\[SYSTEM\]|\[PII\]|\[\*\]|<[^>]+>)")
_PUNCT_END = ("。", "！", "？", "…", ".", "!", "?")
_SHORT_BC_WORDS = {
    "嗯", "嗯嗯", "哦", "哦哦", "对", "对对", "对的", "是", "是的", "好", "好的", "行",
    "明白", "了解", "知道了", "没问题", "确实", "有道理", "没错", "啊", "呃", "哈", "哈哈",
}


def _curl_json(url: str, timeout: int = 30) -> Any:
    proc = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--retry-delay",
            "2",
            "--retry-all-errors",
            "--connect-timeout",
            "20",
            "--max-time",
            str(timeout),
            url,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _download_file_resumable(url: str, dst: Path, expected_size: Optional[int] = None) -> Tuple[Path, bool, int]:
    """Download URL to dst atomically with curl resume (`-C -`). Returns (path, downloaded_now, bytes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        cur_sz = dst.stat().st_size
        if expected_size is None and cur_sz > 0:
            return dst, False, cur_sz
        if expected_size is not None and abs(cur_sz - expected_size) <= 16 and cur_sz > 0:
            return dst, False, cur_sz

    part = dst.with_suffix(dst.suffix + ".part")
    cmd = [
        "curl",
        "-fsSL",
        "-C",
        "-",
        "--retry",
        "5",
        "--retry-delay",
        "2",
        "--retry-all-errors",
        "--connect-timeout",
        "20",
        "--max-time",
        "600",
        "-o",
        str(part),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Retry clean from byte 0 if range resume failed on server
        if part.exists():
            part.unlink()
        cmd_fresh = [c for c in cmd if c not in ("-C", "-")]
        proc2 = subprocess.run(cmd_fresh, capture_output=True, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(f"curl failed for {url}: {proc2.stderr.strip()[-300:]}")
    part.replace(dst)
    return dst, True, dst.stat().st_size


def _hf_resolve_url(repo: str, rel_path: str) -> str:
    quoted = "/".join(quote(seg, safe="") for seg in rel_path.split("/"))
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{quoted}"


def _clean_text(raw: str) -> str:
    if not raw:
        return ""
    s = raw.strip().lstrip("\ufeff")
    # Drop pure non-speech / unclear markers
    cleaned = _INLINE_TAG_RE.sub("", s)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Skip leftover pure punctuation
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", cleaned):
        return ""
    return cleaned


def _ensure_eos_punct(text: str, *, is_backchannel: bool) -> str:
    t = text.strip()
    if not t or is_backchannel:
        return t
    if t.endswith(_PUNCT_END):
        return t
    if t.endswith(("吗", "呢", "吧", "嘛", "么")):
        return t + "？"
    return t + "。"


def _dedup_and_merge_track(segs: List[Dict[str, Any]], max_gap_ms: int = 160) -> List[Dict[str, Any]]:
    """Sort segments on one track, resolve slight overlaps, and merge tiny gaps of identical kind."""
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
            # Overlap on the same channel -> merge if short overlap or clamp start
            if prev["turn"] == seg["turn"] and (prev["end_ms"] - s) <= 400:
                prev["end_ms"] = max(prev["end_ms"], e)
                if seg["text"] and seg["text"] not in prev["text"]:
                    prev["text"] = (prev["text"] + " " + seg["text"]).strip() if prev["text"] else seg["text"]
                continue
            s = prev["end_ms"] + 10
            if e - s < 80:
                continue
        elif (
            s - prev["end_ms"] <= max_gap_ms
            and prev["turn"] == seg["turn"]
            and prev["turn"] != "backchannel"
            and (e - prev["start_ms"]) <= 9000
        ):
            prev["end_ms"] = e
            if seg["text"]:
                prev["text"] = (prev["text"] + "，" + seg["text"]).strip("，") if prev["text"] else seg["text"]
            continue
        out.append(dict(seg, start_ms=s, end_ms=e))
    return out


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
        + [(s["start_ms"], s["end_ms"], "assistant", s) for s in a_segs if s["start_ms"] >= min_start_ms],
        key=lambda x: x[0],
    )
    if not all_segs:
        return []

    candidates: List[Dict[str, Any]] = []
    # Anchor candidate windows around assistant turns or overlap events
    anchors: List[int] = []
    for i in range(0, len(all_segs), 2):
        anchors.append(all_segs[i][0])

    seen_starts = set()
    for anchor_ms in anchors:
        win_start = max(min_start_ms, anchor_ms - 1400)
        # Snap start backwards slightly out of any active span if possible
        for s_ms, e_ms, _, _ in all_segs:
            if s_ms < win_start < e_ms:
                win_start = max(min_start_ms, s_ms - 300)
                break
        bucket = win_start // 4000
        if bucket in seen_starts:
            continue
        seen_starts.add(bucket)

        target_end = min(duration_ms, win_start + 19_000)
        # Snap end cleanly past any utterance started inside the window (up to max_win_ms)
        win_end = target_end
        for s_ms, e_ms, _, _ in all_segs:
            if win_start <= s_ms < win_end < e_ms:
                if e_ms + 400 <= min(duration_ms, win_start + max_win_ms):
                    win_end = e_ms + 400
                else:
                    win_end = max(win_start + min_win_ms, s_ms - 120)
                break
        win_end = min(duration_ms, max(win_start + min_win_ms, win_end))
        if win_end - win_start < 6000 or win_end > duration_ms:
            continue

        # Collect spans strictly contained (or >=85% contained) inside [win_start, win_end]
        sub_u = [
            s
            for s in u_segs
            if s["start_ms"] >= win_start and s["end_ms"] <= win_end and (s["end_ms"] - s["start_ms"]) >= 80
        ]
        sub_a = [
            s
            for s in a_segs
            if s["start_ms"] >= win_start and s["end_ms"] <= win_end and (s["end_ms"] - s["start_ms"]) >= 80
        ]
        if not sub_u or not sub_a:
            continue
        # Ensure leading silence before first assistant span >= 1050 ms (clean Gate 1 compliance)
        first_a_rel = sub_a[0]["start_ms"] - win_start
        if first_a_rel < 1050:
            shift = 1200 - first_a_rel
            if win_start - shift >= min_start_ms:
                # Verify we don't accidentally include an earlier assistant span
                new_start = win_start - shift
                earlier_a = [s for s in a_segs if new_start <= s["end_ms"] and s["start_ms"] < win_start]
                if not earlier_a:
                    win_start = new_start
                    sub_u = [s for s in u_segs if s["start_ms"] >= win_start and s["end_ms"] <= win_end]
                    sub_a = [s for s in a_segs if s["start_ms"] >= win_start and s["end_ms"] <= win_end]
        if not sub_a or (sub_a[0]["start_ms"] - win_start) < 1000:
            continue

        # Score interaction richness: barge_in, backchannel, user:backchannel, tight response gap
        has_barge = False
        has_asst_bc = False
        has_user_bc = False
        tight_turns = 0
        for u in sub_u:
            u_dur = u["end_ms"] - u["start_ms"]
            for a in sub_a:
                if a["start_ms"] + 150 <= u["start_ms"] <= a["end_ms"] - 80:
                    if u["end_ms"] <= a["end_ms"] - 150 and _is_short_backchannel(u["text"], u_dur, u["turn"]):
                        has_user_bc = True
                    elif a["end_ms"] - u["start_ms"] <= 1200 or a["turn"] == "incomplete":
                        has_barge = True
                if 0 <= a["start_ms"] - u["end_ms"] <= 500:
                    tight_turns += 1
        for a in sub_a:
            a_dur = a["end_ms"] - a["start_ms"]
            for u in sub_u:
                if u["start_ms"] + 150 <= a["start_ms"] <= u["end_ms"] - 150 and _is_short_backchannel(
                    a["text"], a_dur, a["turn"]
                ):
                    has_asst_bc = True

        score = (
            (5.0 if has_barge else 0.0)
            + (4.0 if has_asst_bc else 0.0)
            + (4.0 if has_user_bc else 0.0)
            + min(3.0, tight_turns * 0.9)
            + min(2.0, (len(sub_u) + len(sub_a)) * 0.25)
        )
        tag = (
            "barge_in"
            if has_barge
            else ("backchannel" if has_asst_bc else ("user_bc" if has_user_bc else "open_qa"))
        )
        candidates.append(
            {
                "win_start_ms": int(win_start),
                "win_end_ms": int(win_end),
                "u_segs": sub_u,
                "a_segs": sub_a,
                "score": score,
                "tag": tag,
            }
        )

    # Greedily pick diverse, non-overlapping top-scoring windows
    candidates.sort(key=lambda c: (-c["score"], c["win_start_ms"]))
    chosen: List[Dict[str, Any]] = []
    used_tags: set = set()
    # First pass: prefer distinct interaction tags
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


def _build_clip_from_window(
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
    spans: List[TrackSpan] = []
    events: List[DuplexEvent] = []

    rel_u = [
        dict(s, start_ms=s["start_ms"] - w0, end_ms=s["end_ms"] - w0)
        for s in win["u_segs"]
    ]
    rel_a = [
        dict(s, start_ms=s["start_ms"] - w0, end_ms=s["end_ms"] - w0)
        for s in win["a_segs"]
    ]

    # Classify user spans (`user_speech` vs `backchannel`)
    u_objs: List[TrackSpan] = []
    for u in rel_u:
        u_dur = u["end_ms"] - u["start_ms"]
        is_u_bc = False
        for a in rel_a:
            if a["start_ms"] + 150 <= u["start_ms"] and u["end_ms"] <= a["end_ms"] - 150:
                if _is_short_backchannel(u["text"], u_dur, u["turn"]):
                    is_u_bc = True
                    break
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

    # Classify assistant spans (`speech` vs `backchannel`)
    a_objs: List[TrackSpan] = []
    for a in rel_a:
        a_dur = a["end_ms"] - a["start_ms"]
        is_a_bc = False
        for u in rel_u:
            if u["start_ms"] + 150 <= a["start_ms"] and a["end_ms"] <= u["end_ms"] - 150:
                if _is_short_backchannel(a["text"], a_dur, a["turn"]):
                    is_a_bc = True
                    break
        if a["turn"] == "backchannel" and a_dur <= 1500:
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

    # Detect barge_in events (user speech starts during active assistant speech and assistant yields)
    used_barge_asst = set()
    for u_sp in u_objs:
        if u_sp.kind != "user_speech":
            continue
        for a_sp in a_objs:
            if a_sp.kind != "speech" or a_sp.id in used_barge_asst:
                continue
            if a_sp.start_ms + 150 <= u_sp.start_ms < a_sp.end_ms - 80:
                yield_gap = a_sp.end_ms - u_sp.start_ms
                if yield_gap <= 1200:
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
        notes=f"source={source_tag}; win={w0}-{w1}ms; tag={win['tag']}",
    )
    # Guarantee Gate 1 >= 1.0s leading room tone before earliest speech on either track
    first_speech_ms = min((sp.start_ms for sp in clip.track_spans), default=1200)
    if first_speech_ms < 1050:
        pad_ms = ((1120 - first_speech_ms + 159) // 160) * 160
        clip.leading_noise_prepend_ms = int(pad_ms)
        clip.leading_noise_mode = "sampled_room_floor"
        clip.shift_timeline(int(pad_ms))
    return clip


# ---------------------------------------------------------------------------
# Dataset 1: MagicHub Chinese Multi-Stream Spontaneous Conversation
# ---------------------------------------------------------------------------


def download_magichub(raw_root: Path, max_pairs: int, workers: int) -> Dict[str, Any]:
    out_dir = raw_root / "magichub_zh"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fetch metadata files first
    for meta in ("README.txt", "SPKINFO.txt", "UTTERANCEINFO.txt"):
        _download_file_resumable(_hf_resolve_url(MAGICHUB_REPO, meta), out_dir / meta)

    wav_tree = _curl_json(f"https://huggingface.co/api/datasets/{MAGICHUB_REPO}/tree/main/WAV")
    txt_tree = _curl_json(f"https://huggingface.co/api/datasets/{MAGICHUB_REPO}/tree/main/TXT")
    txt_map = {Path(x["path"]).stem: x for x in txt_tree if x.get("path", "").endswith(".txt")}

    # Group WAVs into conversation pairs by prefix `GroupID_ConversationID_0`
    pairs: Dict[str, List[Dict[str, Any]]] = {}
    for item in wav_tree:
        p = item.get("path", "")
        if not p.endswith(".wav"):
            continue
        stem = Path(p).stem
        parts = stem.split("_")
        if len(parts) < 4:
            continue
        conv_key = "_".join(parts[:3])
        pairs.setdefault(conv_key, []).append(item)

    valid_keys = sorted(k for k, v in pairs.items() if len(v) == 2)
    if max_pairs > 0:
        valid_keys = valid_keys[:max_pairs]

    tasks: List[Tuple[str, Path, Optional[int]]] = []
    for k in valid_keys:
        for item in sorted(pairs[k], key=lambda x: x["path"]):
            rel = item["path"]
            stem = Path(rel).stem
            tasks.append((_hf_resolve_url(MAGICHUB_REPO, rel), out_dir / rel, item.get("size")))
            if stem in txt_map:
                t_rel = txt_map[stem]["path"]
                tasks.append((_hf_resolve_url(MAGICHUB_REPO, t_rel), out_dir / t_rel, txt_map[stem].get("size")))

    downloaded = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_download_file_resumable, u, d, sz) for u, d, sz in tasks]
        for f in as_completed(futs):
            _, did_dl, nbytes = f.result()
            if did_dl:
                downloaded += 1
            total_bytes += nbytes

    return {
        "dataset": "magichub_zh",
        "dir": str(out_dir),
        "pairs_selected": len(valid_keys),
        "files_checked": len(tasks),
        "files_downloaded_now": downloaded,
        "total_mb": round(total_bytes / 1e6, 1),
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


def ingest_magichub(
    project: StudioProject,
    raw_root: Path,
    *,
    max_pairs: int,
    clips_per_recording: int,
) -> Dict[str, Any]:
    base = raw_root / "magichub_zh"
    wav_dir = base / "WAV"
    txt_dir = base / "TXT"
    if not wav_dir.is_dir():
        return {"imported_recordings": 0, "imported_clips": 0, "skipped_existing": 0}

    # Parse UTTERANCEINFO.txt for real Chinese topic per conversation
    topic_by_wav: Dict[str, str] = {}
    utt_info = base / "UTTERANCEINFO.txt"
    if utt_info.is_file():
        for ln in utt_info.read_text(encoding="utf-8-sig", errors="replace").splitlines()[1:]:
            cols = ln.split("\t")
            if len(cols) >= 4:
                topic_by_wav[cols[1].strip()] = cols[3].strip()

    existing_clusters = {r.cluster_id for r in project.list_recordings()}
    pairs: Dict[str, List[Path]] = {}
    for w in sorted(wav_dir.glob("*.wav")):
        parts = w.stem.split("_")
        if len(parts) >= 4:
            pairs.setdefault("_".join(parts[:3]), []).append(w)

    keys = sorted(k for k, v in pairs.items() if len(v) == 2)
    if max_pairs > 0:
        keys = keys[:max_pairs]

    imp_recs = 0
    imp_clips = 0
    skipped = 0
    for conv_key in keys:
        cluster_id = f"magichub_{conv_key}"
        if cluster_id in existing_clusters:
            skipped += 1
            continue
        w_a, w_b = sorted(pairs[conv_key])
        spk_u = w_a.stem.split("_")[-1]
        spk_a = w_b.stem.split("_")[-1]
        topic = topic_by_wav.get(w_a.name) or topic_by_wav.get(w_b.name) or "日常对话"

        t_a = txt_dir / f"{w_a.stem}.txt"
        t_b = txt_dir / f"{w_b.stem}.txt"
        if not t_a.is_file() or not t_b.is_file():
            continue
        u_segs = _parse_magichub_txt(t_a)
        a_segs = _parse_magichub_txt(t_b)
        if not u_segs or not a_segs:
            continue

        rec, _ = import_source_recording(
            project,
            w_a,
            assistant_file=w_b,
            name=f"MH_{conv_key}_{topic}",
            cluster_id=cluster_id,
            user_speaker_id=f"mh_{spk_u}",
            assistant_speaker_id=f"mh_{spk_a}",
            notes=f"MagicHub dual-track {w_a.name} + {w_b.name}; topic={topic}",
            auto_create_clip=False,
        )
        imp_recs += 1
        windows = _select_best_windows(
            u_segs,
            a_segs,
            rec.duration_ms,
            max_clips=clips_per_recording,
            min_start_ms=5000,  # skip intro slate
        )
        for idx, win in enumerate(windows, 1):
            clip = _build_clip_from_window(
                rec.id,
                title=f"MH·{topic}·{conv_key}#{idx} ({win['tag']})",
                topic=f"mh_{topic}_{conv_key}",
                win=win,
                auto_punct=False,  # MagicHub already has human punctuation
                source_tag="magichub_zh",
            )
            project.save_clip(clip, actor="agent:public_corpus_import", reason="ingest_magichub", force_revision=True)
            imp_clips += 1

    return {"imported_recordings": imp_recs, "imported_clips": imp_clips, "skipped_existing": skipped}


# ---------------------------------------------------------------------------
# Dataset 2: qualialabsAI/SmoothConv (48 kHz 2ch stereo)
# ---------------------------------------------------------------------------


def download_smoothconv(
    raw_root: Path,
    subdirs: Sequence[str],
    max_per_dir: int,
    workers: int,
) -> Dict[str, Any]:
    out_dir = raw_root / "smoothconv"
    out_dir.mkdir(parents=True, exist_ok=True)
    _download_file_resumable(_hf_resolve_url(SMOOTHCONV_REPO, "README.md"), out_dir / "README.md")

    tasks: List[Tuple[str, Path, Optional[int]]] = []
    selected_sessions = 0
    for sub in subdirs:
        tree = _curl_json(f"https://huggingface.co/api/datasets/{SMOOTHCONV_REPO}/tree/main/{sub}")
        json_map = {Path(x["path"]).stem: x for x in tree if x.get("path", "").endswith(".json")}
        wavs = [x for x in tree if x.get("path", "").endswith(".wav") and Path(x["path"]).stem in json_map]
        # Prefer compact 60-150s files first for fast starter iteration, deterministic sort
        wavs.sort(key=lambda x: (x.get("size") or 0, x["path"]))
        if max_per_dir > 0:
            wavs = wavs[:max_per_dir]
        selected_sessions += len(wavs)
        for w in wavs:
            rel_w = w["path"]
            rel_j = json_map[Path(rel_w).stem]["path"]
            tasks.append((_hf_resolve_url(SMOOTHCONV_REPO, rel_w), out_dir / rel_w, w.get("size")))
            tasks.append((_hf_resolve_url(SMOOTHCONV_REPO, rel_j), out_dir / rel_j, json_map[Path(rel_w).stem].get("size")))

    downloaded = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_download_file_resumable, u, d, sz) for u, d, sz in tasks]
        for f in as_completed(futs):
            _, did_dl, nbytes = f.result()
            if did_dl:
                downloaded += 1
            total_bytes += nbytes

    return {
        "dataset": "smoothconv",
        "dir": str(out_dir),
        "subdirs": list(subdirs),
        "sessions_selected": selected_sessions,
        "files_checked": len(tasks),
        "files_downloaded_now": downloaded,
        "total_mb": round(total_bytes / 1e6, 1),
    }


def _parse_smoothconv_json(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    ch0: List[Dict[str, Any]] = []
    ch1: List[Dict[str, Any]] = []
    env_hint = ""
    for inst in obj.get("instances") or []:
        ch = inst.get("channelIndex")
        if ch not in (0, 1):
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
        }
        if ch == 0:
            ch0.append(seg)
        else:
            ch1.append(seg)
    return _dedup_and_merge_track(ch0), _dedup_and_merge_track(ch1), env_hint


def ingest_smoothconv(
    project: StudioProject,
    raw_root: Path,
    subdirs: Sequence[str],
    *,
    max_per_dir: int,
    clips_per_recording: int,
) -> Dict[str, Any]:
    base = raw_root / "smoothconv"
    if not base.is_dir():
        return {"imported_recordings": 0, "imported_clips": 0, "skipped_existing": 0}

    existing_clusters = {r.cluster_id for r in project.list_recordings()}
    imp_recs = 0
    imp_clips = 0
    skipped = 0

    for sub in subdirs:
        sub_dir = base / sub
        if not sub_dir.is_dir():
            continue
        domain = "辅导答疑" if sub.lower().startswith("edu") else "自然闲聊"
        wavs = sorted(sub_dir.glob("*.wav"))
        if max_per_dir > 0:
            wavs = wavs[:max_per_dir]
        for w in wavs:
            j = w.with_suffix(".json")
            if not j.is_file():
                continue
            short_id = w.stem[:26]
            cluster_id = f"sc_{sub}_{short_id}"
            if cluster_id in existing_clusters:
                skipped += 1
                continue
            ch0_segs, ch1_segs, env_hint = _parse_smoothconv_json(j)
            if not ch0_segs or not ch1_segs:
                continue

            rec, _ = import_source_recording(
                project,
                w,
                name=f"SC_{domain}_{short_id}",
                cluster_id=cluster_id,
                user_speaker_id=f"sc_{short_id}_ch0",
                assistant_speaker_id=f"sc_{short_id}_ch1",
                notes=f"SmoothConv {sub}/{w.name}; env={env_hint or 'auto'}",
                auto_create_clip=False,
            )
            imp_recs += 1
            windows = _select_best_windows(
                ch0_segs,
                ch1_segs,
                rec.duration_ms,
                max_clips=clips_per_recording,
                min_start_ms=0,
            )
            for idx, win in enumerate(windows, 1):
                clip = _build_clip_from_window(
                    rec.id,
                    title=f"SC·{domain}·{short_id[:16]}#{idx} ({win['tag']})",
                    topic=f"sc_{sub}_{short_id}",
                    win=win,
                    auto_punct=True,  # SmoothConv human transcripts omit terminal Chinese punctuation
                    source_tag=f"smoothconv:{sub}",
                )
                project.save_clip(
                    clip,
                    actor="agent:public_corpus_import",
                    reason="ingest_smoothconv",
                    force_revision=True,
                )
                imp_clips += 1

    return {"imported_recordings": imp_recs, "imported_clips": imp_clips, "skipped_existing": skipped}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Download & preprocess public Chinese dual-track corpora for Duplex Studio.")
    ap.add_argument("--project", type=Path, default=DEFAULT_PROJECT_DIR, help="Duplex Studio project dir")
    ap.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Raw corpus download cache (defaults to <project>/_external_raw; point to /Volumes/NAS/... when mounted)",
    )
    ap.add_argument(
        "--sources",
        nargs="+",
        choices=("magichub", "smoothconv"),
        default=["magichub", "smoothconv"],
        help="Which public corpora to process",
    )
    ap.add_argument("--magichub-max-pairs", type=int, default=10, help="Max MagicHub pairs to download/ingest (0 = all 27)")
    ap.add_argument(
        "--smoothconv-dirs",
        nargs="+",
        default=["none_edu_20h_2ch", "edu_10_2ch"],
        help="SmoothConv 2-channel subdirectories on Hugging Face",
    )
    ap.add_argument("--smoothconv-max-per-dir", type=int, default=8, help="Max SmoothConv sessions per subdir (0 = all)")
    ap.add_argument("--clips-per-recording", type=int, default=2, help="Max sliced 12-24s clips per source recording")
    ap.add_argument("--workers", type=int, default=4, help="Parallel resumable download workers")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--ingest-only", action="store_true")
    args = ap.parse_args(argv)

    project = StudioProject(args.project)
    raw_dir = args.raw_dir or (project.root / "_external_raw")
    report: Dict[str, Any] = {"project": str(project.root), "raw_dir": str(raw_dir), "downloads": [], "ingests": []}

    if not args.ingest_only:
        if "magichub" in args.sources:
            report["downloads"].append(download_magichub(raw_dir, args.magichub_max_pairs, args.workers))
        if "smoothconv" in args.sources:
            report["downloads"].append(
                download_smoothconv(raw_dir, args.smoothconv_dirs, args.smoothconv_max_per_dir, args.workers)
            )

    if not args.download_only:
        if "magichub" in args.sources:
            report["ingests"].append(
                {
                    "dataset": "magichub_zh",
                    **ingest_magichub(
                        project,
                        raw_dir,
                        max_pairs=args.magichub_max_pairs,
                        clips_per_recording=args.clips_per_recording,
                    ),
                }
            )
        if "smoothconv" in args.sources:
            report["ingests"].append(
                {
                    "dataset": "smoothconv",
                    **ingest_smoothconv(
                        project,
                        raw_dir,
                        args.smoothconv_dirs,
                        max_per_dir=args.smoothconv_max_per_dir,
                        clips_per_recording=args.clips_per_recording,
                    ),
                }
            )

        # Quick QC pass over all clips in project
        fam_counts: Dict[str, int] = {}
        qc_passed = 0
        qc_blocked = 0
        for c in project.list_clips():
            qc = evaluate_clip_qc(project, c)
            fam = qc["primary_family"]
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            if qc["passed"]:
                qc_passed += 1
            else:
                qc_blocked += 1
        report["project_totals"] = {
            "recordings": len(project.list_recordings()),
            "clips": len(project.list_clips()),
            "qc_zero_blockers": qc_passed,
            "qc_with_blockers": qc_blocked,
            "family_counts": fam_counts,
        }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
