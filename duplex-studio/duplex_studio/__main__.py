"""CLI entrypoint for Duplex Studio (`python3 -m duplex_studio` or `python3 duplex-studio/run.py`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from .analytics import build_review_queue, compute_corpus_dashboard, read_or_init_guidelines
from .assist import local_capabilities, preannotate_clip
from .audio import import_source_recording
from .compiler import evaluate_clip_qc, export_dataset
from .d1_judge import is_d1_score_stale, score_clips_batch_with_d1
from .jobs import JobManager, scan_audio_directory
from .schema import DEFAULT_PROJECT_DIR, StudioProject
from .server import serve_forever
from .stream_source import stream_load_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="duplex-studio",
        description="lfm3-duplex Chinese full-duplex corpus annotation studio & compiler (ADR-0018).",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=DEFAULT_PROJECT_DIR,
        help=f"Corpus project directory (default: {DEFAULT_PROJECT_DIR})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the local Web annotation studio server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8870)

    p_imp = sub.add_parser("import", help="Import one audio file (or paired user + assistant WAVs)")
    p_imp.add_argument("primary", type=Path, help="Stereo/mono audio file (or User track WAV when --assistant is given)")
    p_imp.add_argument("--assistant", type=Path, default=None, help="Optional paired Assistant track audio file")
    p_imp.add_argument("--name", default=None)
    p_imp.add_argument("--cluster-id", default=None)
    p_imp.add_argument("--user-speaker", default="spk_user_01")
    p_imp.add_argument("--assistant-speaker", default="spk_asst_01")
    p_imp.add_argument(
        "--acoustic-scene",
        choices=("unknown", "quiet_room", "indoor_ambience", "street_car", "multi_speaker_noise"),
        default=None,
    )
    p_imp.add_argument("--swap-channels", action="store_true")
    p_imp.add_argument("--locked-split", choices=("train", "val", "test"), default=None)
    p_imp.add_argument("--no-auto-clip", action="store_true")

    p_pre = sub.add_parser("preannotate", help="Run local VAD + optional r2t2 ASR pre-annotation on clips")
    p_pre.add_argument("--clip-id", default=None, help="Target clip ID (omit to run on all draft clips without spans)")
    p_pre.add_argument("--no-asr", action="store_true", help="VAD only without calling r2t2 ASR")
    p_pre.add_argument("--vad-db", type=float, default=-36.0)
    p_pre.add_argument("--overwrite", action="store_true")

    p_qc = sub.add_parser("qc", help="Run acoustic & contract QC across project clips")
    p_qc.add_argument("--clip-id", default=None)

    p_score = sub.add_parser("score", help="Run local LiquidAI/d1-Omni-2B zero-token auto-scoring on clips")
    p_score.add_argument("--clip-id", default=None, help="Target clip ID (omit to score unscored/stale clips)")
    p_score.add_argument("--force", action="store_true", help="Re-score clips even when cached d1_score is fresh")
    p_score.add_argument("--text-only", action="store_true", help="Evaluate annotation JSON without attaching clip audio")
    p_score.add_argument("--limit", type=int, default=0, help="Optional maximum number of clips to score (0 = all)")

    p_sl = sub.add_parser("stream-load", help="Zero-copy stream-load a batch of sessions from the LAN NAS stream server")
    p_sl.add_argument("--url", default=None, help="NAS stream server URL (defaults to project stream_url / DUPLEX_STREAM_URL)")
    p_sl.add_argument("--source", choices=("all", "magichub", "smoothconv"), default="all")
    p_sl.add_argument("--subset", default="all")
    p_sl.add_argument("--channels", choices=("all", "2", "3+", "3", "4"), default="all")
    p_sl.add_argument("--query", default="")
    p_sl.add_argument("--count", type=int, default=10)
    p_sl.add_argument("--clips-per-recording", type=int, default=2)
    p_sl.add_argument("--d1-score", action="store_true", help="Also run d1-Omni-2B auto-scoring right after stream-loading")

    p_exp = sub.add_parser("export", help="Compile reviewed clips into a ready-to-train lfm3-duplex-v1 dataset")
    p_exp.add_argument("--out", type=Path, required=True, help="Output directory for contract.json + train/val/test.jsonl")
    p_exp.add_argument("--codec-mode", choices=("smoke", "real"), default="smoke")
    p_exp.add_argument("--include-drafts", action="store_true")
    p_exp.add_argument("--seed", type=int, default=20261218)

    p_imp_dir = sub.add_parser("import-dir", help="Auto-pair and batch-import a local directory of audio files")
    p_imp_dir.add_argument("directory", type=Path, help="Local directory containing stereo/mono or paired user/assistant audio")
    p_imp_dir.add_argument("--cluster-prefix", default="")
    p_imp_dir.add_argument("--user-speaker-prefix", default="spk_u")
    p_imp_dir.add_argument("--same-speaker", action="store_true", help="Assign the same user_speaker_id to every file")
    p_imp_dir.add_argument("--swap-channels", action="store_true")
    p_imp_dir.add_argument("--no-auto-clip", action="store_true")
    p_imp_dir.add_argument("--dry-run", action="store_true", help="Preview detected pairs without importing")

    sub.add_parser("dashboard", help="Print JSON corpus health, 7-family blind spots & Gate 1 readiness (for coding agents)")
    p_q = sub.add_parser("queue", help="List prioritized clips waiting for human review")
    p_q.add_argument(
        "--mode",
        choices=("pending", "agent_unreviewed", "blocked", "d1_low_score", "d1_mismatch", "ignored", "all_active"),
        default="pending",
    )
    p_q.add_argument("--family", default="all")
    sub.add_parser("guidelines", help="Initialize and print project GUIDELINES.md")
    sub.add_parser("jobs", help="List persisted background studio jobs")
    p_ro = sub.add_parser("import-rollout", help="Attach a model rollout prediction JSON onto a clip for RSI failure review")
    p_ro.add_argument("--clip-id", required=True)
    p_ro.add_argument("--rollout-json", type=Path, required=True, help="Prediction JSON with chunks or episode_id -> {chunks}")
    p_ro.add_argument("--arm-name", default="rollout")
    p_ro.add_argument("--episode-id", default=None, help="Optional episode_id key when file holds predictions_by_id map")
    sub.add_parser("status", help="Show project summary and detected local capabilities")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    project = StudioProject(args.project)

    if args.command == "serve":
        serve_forever(project.root, host=args.host, port=args.port)
        return 0

    if args.command == "status":
        print(json.dumps({"summary": project.summary(), "capabilities": local_capabilities(project)}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "dashboard":
        print(json.dumps(compute_corpus_dashboard(project), ensure_ascii=False, indent=2))
        return 0

    if args.command == "queue":
        print(json.dumps(build_review_queue(project, mode=args.mode, family=args.family), ensure_ascii=False, indent=2))
        return 0

    if args.command == "guidelines":
        print(read_or_init_guidelines(project))
        return 0

    if args.command == "jobs":
        print(json.dumps({"jobs": JobManager(project).list_jobs()}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "import-rollout":
        from .compiler import preview_clip_grid

        clip = project.get_clip(args.clip_id)
        raw = json.loads(args.rollout_json.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "chunks" in raw:
            pred = raw
        elif isinstance(raw, dict) and args.episode_id and args.episode_id in raw:
            pred = raw[args.episode_id]
        elif isinstance(raw, dict):
            first_match = next((v for v in raw.values() if isinstance(v, dict) and "chunks" in v), None)
            if first_match is None:
                raise SystemExit("No chunk predictions found in rollout JSON")
            pred = first_match
        else:
            raise SystemExit("Unsupported rollout JSON structure")
        clip.rollout_overlay = {
            "arm_name": args.arm_name,
            "episode_id": str(pred.get("episode_id") or args.episode_id or clip.id),
            "chunks": [
                {
                    "chunk_index": int(c["chunk_index"]),
                    "is_silent": bool(c.get("is_silent", True)),
                    "spoken_text": str(c.get("spoken_text") or ""),
                    "latency_ms": float(c["latency_ms"]) if c.get("latency_ms") is not None else None,
                }
                for c in pred["chunks"]
            ],
        }
        project.save_clip(clip, actor="agent:rollout_import", reason="import_rollout_overlay")
        prev = preview_clip_grid(project, clip)
        print(json.dumps({"clip_id": clip.id, "rollout_summary": prev.get("rollout_summary")}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "import-dir":
        scan = scan_audio_directory(args.directory)
        if args.dry_run:
            print(json.dumps(scan, ensure_ascii=False, indent=2))
            return 0
        imported = []
        for idx, item in enumerate(scan["items"]):
            name = item["name"]
            cl_id = f"{args.cluster_prefix}_{name}" if args.cluster_prefix else f"cl_{name}"
            u_spk = args.user_speaker_prefix if args.same_speaker else f"{args.user_speaker_prefix}_{idx + 1:02d}"
            rec, clip = import_source_recording(
                project,
                item["primary_path"],
                assistant_file=item["assistant_path"],
                name=name,
                cluster_id=cl_id,
                user_speaker_id=u_spk,
                swap_channels=args.swap_channels,
                auto_create_clip=not args.no_auto_clip,
            )
            imported.append({"recording_id": rec.id, "clip_id": clip.id if clip else None, "name": rec.name, "layout": rec.channel_layout})
        print(json.dumps({"imported_count": len(imported), "items": imported}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "import":
        rec, clip = import_source_recording(
            project,
            args.primary,
            assistant_file=args.assistant,
            name=args.name,
            cluster_id=args.cluster_id,
            user_speaker_id=args.user_speaker,
            assistant_speaker_id=args.assistant_speaker,
            acoustic_scene=args.acoustic_scene,
            swap_channels=args.swap_channels,
            locked_split=args.locked_split,
            auto_create_clip=not args.no_auto_clip,
        )
        print(
            json.dumps(
                {"recording": rec.to_dict(), "clip": clip.to_dict() if clip else None},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "preannotate":
        targets = [project.get_clip(args.clip_id)] if args.clip_id else [
            c for c in project.list_clips() if args.overwrite or not c.track_spans
        ]
        results = []
        for clip in targets:
            res = preannotate_clip(
                project,
                clip,
                run_asr=not args.no_asr,
                vad_threshold_db=args.vad_db,
                overwrite=args.overwrite,
            )
            results.append(
                {
                    "clip_id": clip.id,
                    "detected_user_spans": res["detected_user_spans"],
                    "detected_assistant_spans": res["detected_assistant_spans"],
                    "detected_barge_ins": res["detected_barge_ins"],
                    "asr_used": res["asr_used"],
                    "asr_errors": res["asr_errors"],
                }
            )
        print(json.dumps({"preannotated": results}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "qc":
        targets = [project.get_clip(args.clip_id)] if args.clip_id else project.list_clips()
        reports = [evaluate_clip_qc(project, c) for c in targets]
        passed = sum(1 for r in reports if r["passed"])
        print(json.dumps({"total": len(reports), "passed": passed, "reports": reports}, ensure_ascii=False, indent=2))
        return 0 if passed == len(reports) else 1

    if args.command == "score":
        if args.clip_id:
            target_ids = [args.clip_id]
        else:
            target_ids = [
                c.id
                for c in project.list_clips()
                if not c.ignored and (args.force or c.d1_score is None or is_d1_score_stale(project, c))
            ]
        if args.limit and args.limit > 0:
            target_ids = target_ids[: args.limit]
        res = score_clips_batch_with_d1(
            project,
            target_ids,
            force=args.force or bool(args.clip_id),
            include_audio=not args.text_only,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if not res["errors"] else 1

    if args.command == "stream-load":
        url = args.url or project.get_stream_url()
        res = stream_load_batch(
            project,
            url,
            source=args.source,
            subset=args.subset,
            channels=args.channels,
            q=args.query,
            count=args.count,
            clips_per_recording=args.clips_per_recording,
            auto_d1_score=args.d1_score,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if not res["errors"] else 1

    if args.command == "export":
        manifest = export_dataset(
            project,
            args.out,
            codec_mode=args.codec_mode,
            include_drafts=args.include_drafts,
            seed=args.seed,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
