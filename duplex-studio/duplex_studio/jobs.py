"""Persistent local background Action & Agent runner for Duplex Studio (Ellf execution model).

Long-running local workloads (`preannotate_batch`, `import_directory`, `codec_diagnostic_batch`,
`export_dataset`) run asynchronously on worker threads with disk-persisted progress, logs,
cooperative cancellation, and reload-safe recovery.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .assist import preannotate_clip, run_codec_roundtrip_diagnostic
from .audio import import_source_recording
from .compiler import export_dataset
from .d1_judge import is_d1_score_stale, score_clips_batch_with_d1
from .schema import StudioProject, atomic_write_json, make_id, sanitize_slug, utc_now_iso
from .stream_source import stream_load_batch

AUDIO_EXTS = frozenset({".wav", ".flac", ".mp3", ".m4a", ".ogg", ".webm", ".mp4"})


def scan_audio_directory(directory: Union[str, Path]) -> Dict[str, Any]:
    """Scan a local directory and auto-pair dual-track user/assistant files + standalone audio."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"目录不存在：{root}")

    audio_files = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith(".")
    )
    by_lower_stem: Dict[str, Path] = {p.stem.lower(): p for p in audio_files}
    used: set[Path] = set()
    items: List[Dict[str, Any]] = []

    # Pattern 1: user_<key> + assistant_<key> (e.g. v7b_preview layout)
    # Pattern 2: <key>_user + <key>_assistant (or _u / _a)
    pair_patterns = (
        (re.compile(r"^user[_\-\.](.+)$", re.I), lambda k: (f"assistant_{k}", f"assistant-{k}", f"asst_{k}")),
        (re.compile(r"^(.+)[_\-\.]user$", re.I), lambda k: (f"{k}_assistant", f"{k}-assistant", f"{k}_asst")),
        (re.compile(r"^(.+)[_\-\.]u$", re.I), lambda k: (f"{k}_a", f"{k}-a")),
    )

    for p in audio_files:
        if p in used:
            continue
        stem = p.stem
        matched_asst: Optional[Path] = None
        base_label = stem
        for pat, cand_fn in pair_patterns:
            m = pat.match(stem)
            if not m:
                continue
            key = m.group(1)
            for cand in cand_fn(key):
                hit = by_lower_stem.get(cand.lower())
                if hit is not None and hit != p and hit not in used:
                    matched_asst = hit
                    base_label = key
                    break
            if matched_asst is not None:
                break
        if matched_asst is not None:
            used.add(p)
            used.add(matched_asst)
            items.append(
                {
                    "mode": "paired_dual",
                    "name": base_label,
                    "primary_path": str(p),
                    "assistant_path": str(matched_asst),
                    "primary_name": p.name,
                    "assistant_name": matched_asst.name,
                }
            )

    # Skip orphan mix_* preview files if matching paired_dual already captured the stem
    paired_names = {it["name"].lower() for it in items}
    for p in audio_files:
        if p in used:
            continue
        low = p.stem.lower()
        if low.startswith("mix_") and low[4:] in paired_names:
            continue
        used.add(p)
        items.append(
            {
                "mode": "single_file",
                "name": p.stem,
                "primary_path": str(p),
                "assistant_path": None,
                "primary_name": p.name,
                "assistant_name": None,
            }
        )

    return {
        "directory": str(root),
        "total_audio_files": len(audio_files),
        "planned_imports": len(items),
        "paired_count": sum(1 for it in items if it["mode"] == "paired_dual"),
        "single_count": sum(1 for it in items if it["mode"] == "single_file"),
        "items": items,
    }


class JobManager:
    """Thread-safe local background job runner persisted under `project/jobs/`."""

    def __init__(self, project: StudioProject) -> None:
        self.project = project
        self._lock = threading.RLock()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._active_recs: Dict[str, Dict[str, Any]] = {}
        self._recover_interrupted_jobs()

    def _job_path(self, job_id: str) -> Path:
        return self.project.jobs_dir / f"{job_id}.json"

    def _recover_interrupted_jobs(self) -> None:
        for p in sorted(self.project.jobs_dir.glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                if rec.get("status") in ("queued", "running"):
                    rec["status"] = "interrupted"
                    rec["message"] = "服务重启导致上次后台任务中断，可重新触发。"
                    rec["finished_at"] = utc_now_iso()
                    atomic_write_json(p, rec)
            except Exception:
                pass

    def _save(self, rec: Dict[str, Any]) -> None:
        with self._lock:
            atomic_write_json(self._job_path(rec["id"]), rec)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        p = self._job_path(job_id)
        if not p.is_file():
            raise KeyError(f"Job not found: {job_id}")
        return json.loads(p.read_text(encoding="utf-8"))

    def list_jobs(self, *, limit: int = 30) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for p in sorted(self.project.jobs_dir.glob("*.json")):
            try:
                rows.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        rows.sort(key=lambda r: (r.get("created_at", ""), r.get("id", "")), reverse=True)
        return rows[:limit]

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            rec = self._active_recs.get(job_id) or self.get_job(job_id)
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            if rec["status"] in ("queued", "running"):
                rec["cancel_requested"] = True
                rec["message"] = "正在响应取消请求…"
                self._save(rec)
            return dict(rec)

    def submit(
        self,
        *,
        kind: str,
        title: str,
        actor: str,
        params: Dict[str, Any],
        worker_fn: Callable[[Dict[str, Any], Callable[..., None], Callable[[], bool]], Dict[str, Any]],
    ) -> Dict[str, Any]:
        job_id = make_id("job")
        cancel_ev = threading.Event()
        self._cancel_events[job_id] = cancel_ev
        rec: Dict[str, Any] = {
            "id": job_id,
            "kind": kind,
            "title": title,
            "actor": actor,
            "status": "queued",
            "done": 0,
            "total": 0,
            "message": "排队中…",
            "params": params,
            "logs": [],
            "result": None,
            "error": None,
            "cancel_requested": False,
            "created_at": utc_now_iso(),
            "started_at": None,
            "finished_at": None,
        }
        with self._lock:
            self._active_recs[job_id] = rec
            self._save(rec)

        def update_progress(*, done: Optional[int] = None, total: Optional[int] = None, message: Optional[str] = None, log: Optional[str] = None) -> None:
            with self._lock:
                if done is not None:
                    rec["done"] = int(done)
                if total is not None:
                    rec["total"] = int(total)
                if message is not None:
                    rec["message"] = str(message)
                if log:
                    rec["logs"].append(f"[{utc_now_iso()[11:19]}Z] {log}")
                    if len(rec["logs"]) > 80:
                        rec["logs"] = rec["logs"][-80:]
                self._save(rec)

        def is_cancelled() -> bool:
            return cancel_ev.is_set()

        def _run() -> None:
            with self._lock:
                rec["status"] = "running"
                rec["started_at"] = utc_now_iso()
                rec["message"] = "执行中…"
                self._save(rec)
            try:
                res = worker_fn(rec, update_progress, is_cancelled)
                with self._lock:
                    if is_cancelled():
                        rec["status"] = "cancelled"
                        rec["result"] = res
                        rec["message"] = f"已取消（已完成 {rec['done']}/{rec['total']}）"
                    else:
                        rec["status"] = "completed"
                        rec["result"] = res
                        if rec["total"] > 0 and rec["done"] < rec["total"]:
                            rec["done"] = rec["total"]
                        rec["message"] = res.get("summary_message") or "已完成"
            except Exception as exc:
                with self._lock:
                    rec["status"] = "failed"
                    rec["error"] = str(exc)
                    rec["message"] = f"失败：{exc}"
                    rec["logs"].append(f"[{utc_now_iso()[11:19]}Z] ERROR: {exc}")
            finally:
                with self._lock:
                    rec["finished_at"] = utc_now_iso()
                    self._save(rec)
                    self._cancel_events.pop(job_id, None)
                    self._active_recs.pop(job_id, None)

        th = threading.Thread(target=_run, name=f"studio-job-{job_id}", daemon=True)
        th.start()
        return rec

    # ------------------------------------------------------------------
    # Concrete Ellf Action & Agent Jobs
    # ------------------------------------------------------------------

    def submit_preannotate_batch(
        self,
        clip_ids: Sequence[str],
        *,
        run_asr: bool = True,
        vad_threshold_db: float = -36.0,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        if clip_ids:
            ids = list(clip_ids)
        else:
            ids = [
                c.id
                for c in self.project.list_clips()
                if not c.ignored
                and (
                    overwrite
                    or not c.track_spans
                    or (run_asr and any(not sp.text.strip() for sp in c.track_spans))
                )
            ]
        actor = "agent:vad_r2t2" if run_asr else "agent:vad_only"

        def _work(_rec: Dict[str, Any], prog: Callable[..., None], cancelled: Callable[[], bool]) -> Dict[str, Any]:
            prog(done=0, total=len(ids), message=f"准备预标注 {len(ids)} 条片段…")
            processed: List[Dict[str, Any]] = []
            for idx, cid in enumerate(ids):
                if cancelled():
                    break
                clip = self.project.get_clip(cid)
                prog(done=idx, total=len(ids), message=f"({idx + 1}/{len(ids)}) 预标「{clip.title}」…", log=f"开始预标 {clip.title} ({cid})")

                def _span_cb(done_s: int, total_s: int, label: str) -> None:
                    prog(message=f"({idx + 1}/{len(ids)}) {clip.title} · {label} ({done_s}/{total_s})")

                res = preannotate_clip(
                    self.project,
                    clip,
                    run_asr=run_asr,
                    vad_threshold_db=vad_threshold_db,
                    overwrite=overwrite,
                    progress_cb=_span_cb,
                    cancel_check=cancelled,
                )
                processed.append(
                    {
                        "clip_id": cid,
                        "title": clip.title,
                        "detected_user_spans": res["detected_user_spans"],
                        "detected_assistant_spans": res["detected_assistant_spans"],
                        "detected_barge_ins": res["detected_barge_ins"],
                        "asr_used": res["asr_used"],
                        "asr_errors": res["asr_errors"],
                    }
                )
                prog(
                    done=idx + 1,
                    total=len(ids),
                    log=f"完成 {clip.title}: 用户{res['detected_user_spans']}段 / 助手{res['detected_assistant_spans']}段 / 候选打断{res['detected_barge_ins']}处",
                )
            return {
                "processed": processed,
                "count": len(processed),
                "summary_message": f"已完成 {len(processed)}/{len(ids)} 条片段预标注",
            }

        return self.submit(
            kind="preannotate_batch",
            title=f"AI 预标注 ({len(ids)} 条 · {'VAD+r2t2' if run_asr else '仅VAD'})",
            actor=actor,
            params={"clip_ids": ids, "run_asr": run_asr, "vad_threshold_db": vad_threshold_db, "overwrite": overwrite},
            worker_fn=_work,
        )

    def submit_import_directory(
        self,
        directory: Union[str, Path],
        *,
        cluster_prefix: str = "",
        user_speaker_prefix: str = "spk_u",
        assistant_speaker_id: str = "spk_asst_01",
        swap_channels: bool = False,
        auto_create_clip: bool = True,
        distinct_speakers: bool = True,
    ) -> Dict[str, Any]:
        scan = scan_audio_directory(directory)
        planned = scan["items"]

        def _work(_rec: Dict[str, Any], prog: Callable[..., None], cancelled: Callable[[], bool]) -> Dict[str, Any]:
            prog(done=0, total=len(planned), message=f"准备导入 {len(planned)} 组音频…")
            imported: List[Dict[str, Any]] = []
            for idx, item in enumerate(planned):
                if cancelled():
                    break
                name = item["name"]
                cl_id = f"{cluster_prefix}_{sanitize_slug(name)}" if cluster_prefix else f"cl_{sanitize_slug(name)}"
                u_spk = f"{user_speaker_prefix}_{idx + 1:02d}" if distinct_speakers else user_speaker_prefix
                prog(done=idx, total=len(planned), message=f"({idx + 1}/{len(planned)}) 导入 {name}…")
                rec, clip = import_source_recording(
                    self.project,
                    item["primary_path"],
                    assistant_file=item["assistant_path"],
                    name=name,
                    cluster_id=cl_id,
                    user_speaker_id=u_spk,
                    assistant_speaker_id=assistant_speaker_id,
                    swap_channels=swap_channels,
                    auto_create_clip=auto_create_clip,
                )
                imported.append(
                    {
                        "recording_id": rec.id,
                        "clip_id": clip.id if clip else None,
                        "name": rec.name,
                        "channel_layout": rec.channel_layout,
                        "duration_ms": rec.duration_ms,
                    }
                )
                prog(done=idx + 1, total=len(planned), log=f"已导入 {rec.name} ({rec.channel_layout}, {rec.duration_ms/1000:.1f}s)")
            return {
                "imported": imported,
                "count": len(imported),
                "summary_message": f"批量导入完成：{len(imported)}/{len(planned)} 组音频",
            }

        return self.submit(
            kind="import_directory",
            title=f"目录批量导入 ({len(planned)} 组)",
            actor="human:batch_import",
            params={"directory": str(directory), "planned_imports": len(planned)},
            worker_fn=_work,
        )

    def submit_codec_diagnostic(self, clip_ids: Sequence[str]) -> Dict[str, Any]:
        ids = list(clip_ids)

        def _work(_rec: Dict[str, Any], prog: Callable[..., None], cancelled: Callable[[], bool]) -> Dict[str, Any]:
            prog(done=0, total=len(ids), message=f"准备诊断 {len(ids)} 条片段 LiquidCodec 往返…")
            reports = []
            for idx, cid in enumerate(ids):
                if cancelled():
                    break
                clip = self.project.get_clip(cid)
                prog(done=idx, total=len(ids), message=f"({idx + 1}/{len(ids)}) LiquidCodec 诊断 {clip.title}…")
                rep = run_codec_roundtrip_diagnostic(self.project, clip)
                reports.append(rep)
                prog(done=idx + 1, total=len(ids), log=f"完成 {clip.title}: mean_cer={rep.get('mean_cer')}")
            return {
                "reports": reports,
                "summary_message": f"完成 {len(reports)}/{len(ids)} 条 LiquidCodec 往返诊断",
            }

        return self.submit(
            kind="codec_diagnostic",
            title=f"LiquidCodec 往返体检 ({len(ids)} 条)",
            actor="action:codec_diag",
            params={"clip_ids": ids},
            worker_fn=_work,
        )

    def submit_d1_score_batch(
        self,
        clip_ids: Sequence[str],
        *,
        force: bool = False,
        include_audio: bool = True,
        evaluator: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if clip_ids:
            ids = list(clip_ids)
        else:
            ids = [
                c.id
                for c in self.project.list_clips()
                if not c.ignored and (force or c.d1_score is None or is_d1_score_stale(self.project, c))
            ]

        def _work(_rec: Dict[str, Any], prog: Callable[..., None], cancelled: Callable[[], bool]) -> Dict[str, Any]:
            prog(done=0, total=len(ids), message=f"准备用 d1-Omni-2B 自动打分 {len(ids)} 条片段…")

            def _cb(done_i: int, total_i: int, msg: str) -> None:
                prog(done=done_i, total=total_i, message=msg, log=msg)

            res = score_clips_batch_with_d1(
                self.project,
                ids,
                force=force,
                include_audio=include_audio,
                evaluator=evaluator,
                progress_cb=_cb,
                cancel_check=cancelled,
            )
            mean_s = res.get("mean_score")
            mean_txt = f" · 均分 {mean_s}" if mean_s is not None else ""
            err_txt = f" · 失败 {len(res['errors'])} 条" if res["errors"] else ""
            res["summary_message"] = (
                f"d1-Omni 打分完成：新评 {res['scored']} / 跳过 {res['skipped']}{mean_txt}{err_txt}"
            )
            prog(done=len(res["items"]), total=len(ids), log=res["summary_message"])
            return res

        return self.submit(
            kind="d1_score_batch",
            title=f"d1-Omni-2B 自动打分 ({len(ids)} 条{' · 含音频' if include_audio else ' · 仅标注'})",
            actor="agent:d1_omni",
            params={"clip_ids": ids, "force": force, "include_audio": include_audio},
            worker_fn=_work,
        )

    def submit_stream_load_batch(
        self,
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
    ) -> Dict[str, Any]:
        def _work(_rec: Dict[str, Any], prog: Callable[..., None], cancelled: Callable[[], bool]) -> Dict[str, Any]:
            prog(done=0, total=max(1, int(count)), message=f"准备从 NAS 流式载入最多 {count} 组会话…")

            def _cb(done_i: int, total_i: int, msg: str) -> None:
                prog(done=done_i, total=max(1, total_i), message=msg, log=msg)

            res = stream_load_batch(
                self.project,
                url,
                source=source,
                subset=subset,
                channels=channels,
                q=q,
                count=count,
                clips_per_recording=clips_per_recording,
                auto_d1_score=auto_d1_score,
                d1_evaluator=d1_evaluator,
                progress_cb=_cb,
                cancel_check=cancelled,
            )
            err_txt = f" · 失败 {len(res['errors'])} 条" if res["errors"] else ""
            res["summary_message"] = (
                f"NAS 零拷贝流式载入完成：{res['loaded_recordings']} 组录音 / {res['loaded_clips']} 条片段{err_txt}"
            )
            prog(done=max(1, res["requested"]), total=max(1, res["requested"]), log=res["summary_message"])
            return res

        sub_label = subset if subset != "all" else (source if source != "all" else "全部子集")
        return self.submit(
            kind="stream_load_batch",
            title=f"NAS 流式载入 ({sub_label} · {count} 组{' + d1打分' if auto_d1_score else ''})",
            actor="agent:nas_stream",
            params={
                "url": url,
                "source": source,
                "subset": subset,
                "channels": channels,
                "q": q,
                "count": count,
                "clips_per_recording": clips_per_recording,
                "auto_d1_score": auto_d1_score,
            },
            worker_fn=_work,
        )

    def submit_export_dataset(
        self,
        *,
        name: Optional[str] = None,
        codec_mode: str = "smoke",
        include_drafts: bool = False,
        ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        seed: int = 20261218,
    ) -> Dict[str, Any]:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        exp_name = sanitize_slug(str(name or f"export_{codec_mode}_{ts}"))
        out_dir = self.project.exports_dir / exp_name

        def _work(_rec: Dict[str, Any], prog: Callable[..., None], cancelled: Callable[[], bool]) -> Dict[str, Any]:
            prog(done=0, total=1, message=f"正在编译导出 lfm3-duplex-v1 ({codec_mode})…", log=f"目标目录: {out_dir}")

            def _exp_prog(done_i: int, total_i: int, msg: str) -> None:
                prog(done=done_i, total=total_i, message=msg, log=msg)

            manifest = export_dataset(
                self.project,
                out_dir,
                codec_mode=codec_mode,
                include_drafts=include_drafts,
                ratios=ratios,
                seed=seed,
                progress_cb=_exp_prog,
                cancel_check=cancelled,
            )
            if manifest.get("cancelled"):
                return {"cancelled": True, "summary_message": "导出已取消"}
            rel_audition = (out_dir / "audition.html").relative_to(self.project.root).as_posix()
            prog(done=max(1, _rec.get("total", 1)), total=max(1, _rec.get("total", 1)), log=f"导出完成: leakage_passed={manifest['leakage_passed']}")
            return {
                "manifest": manifest,
                "export_name": exp_name,
                "audition_url": f"/files/{rel_audition}",
                "summary_message": f"导出成功：{exp_name} ({codec_mode})",
            }

        return self.submit(
            kind="export_dataset",
            title=f"编译导出 {exp_name} ({codec_mode})",
            actor="action:export",
            params={"name": exp_name, "codec_mode": codec_mode, "include_drafts": include_drafts, "seed": seed},
            worker_fn=_work,
        )
