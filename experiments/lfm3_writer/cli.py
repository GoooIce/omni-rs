"""CLI orchestration & summary progress viewer for LFM3 writer Stage 1 manifest, LeakGuard, and REER cache.

Subcommands:
- build-manifest: Stream-scan NAS Stage 1 (7 sources), freeze corpus_manifest_v1 + LeakGuard + Inputs fingerprint.
- pilot: Run 5-book x 10-chapter (50 chapters) causal REER pilot across all 5 webnovel sources.
- pilot-review: Randomly sample 20 pilot chapters for heterogeneous review (deepseek/deepseek-flash primary with automatic fallback)
                and emit sanitized Markdown/JSON dossier for HITL sign-off.
- run-cache: Resume-safe scale-out REER metadata generation (dual-write local + NAS, optional sealed blind_holdout).
- verify-cache: Audit cached files for schema validity, zero prose persistence, SHA-256 consistency, and LeakGuard.
- status: Print concise summary progress table (or --json) without exposing prose or blind_holdout contents.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Mapping, Sequence

from experiments.lfm3_writer.cleaning import (
    cluster_and_split_books,
    compute_inputs_fingerprint,
)
from experiments.lfm3_writer.leak_guard import LeakGuard
from experiments.lfm3_writer.nas_stream import (
    DEFAULT_NAS_CORPUS_ROOT,
    DEFAULT_NAS_HOST,
    DEFAULT_NAS_REER_CACHE_ROOT,
    NasCorpusReader,
)
from experiments.lfm3_writer.reer import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_REER_MODEL,
    DEFAULT_REVIEW_FALLBACK_MODELS,
    MagpieChatClient,
    ReerPipeline,
    atomic_write_json,
    render_sanitized_pilot_markdown,
    run_heterogeneous_review,
)
from experiments.lfm3_writer.schema import validate_beats, validate_state_card

DEFAULT_ARTIFACTS_DIR = Path("artifacts/lfm3_writer")
DEFAULT_MODEL_DIR = Path.home() / "models/LiquidAI/LFM3-1.7B-Base"


def _write_progress(artifacts_dir: Path, state: Mapping[str, Any]) -> None:
    payload = dict(state)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(artifacts_dir / "progress.json", payload)


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def build_status_summary(artifacts_dir: Path) -> dict[str, Any]:
    """Assemble non-prose, blind-safe summary progress snapshot for `status` command."""
    root = Path(artifacts_dir)
    cache_dir = root / "reer_cache"
    manifest_path = root / "corpus_manifest_v1.json"
    guard_path = root / "leak_guard_v1.json"
    fp_path = root / "inputs_fingerprint.json"
    progress_path = root / "progress.json"
    pilot_path = root / "pilot_summary.json"
    review_path = root / "pilot_review_report.json"

    cache_counts: dict[str, int] = {}
    for sub in ("train", "val", "dev_holdout", "blind_holdout_sealed", "refusals"):
        d = cache_dir / sub
        cache_counts[sub] = sum(1 for f in d.glob("*.json")) if d.is_dir() else 0

    manifest_targets: dict[str, int] = {}
    inputs_fp_digest: str | None = None
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        for sp, rows in m.get("splits", {}).items():
            manifest_targets[sp] = len(rows)
    if fp_path.is_file():
        fp = json.loads(fp_path.read_text(encoding="utf-8"))
        inputs_fp_digest = fp.get("digest")

    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.is_file() else {}
    pilot = json.loads(pilot_path.read_text(encoding="utf-8")) if pilot_path.is_file() else {}
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else {}

    # Compute blind sealed digest (hash of sorted filenames + sizes only; never reads contents!)
    blind_dir = cache_dir / "blind_holdout_sealed"
    blind_seal_digest = None
    if blind_dir.is_dir():
        entries = sorted((p.name, p.stat().st_size) for p in blind_dir.glob("*.json"))
        if entries:
            blind_seal_digest = hashlib.sha256(json.dumps(entries).encode("utf-8")).hexdigest()[:16]

    return {
        "artifacts_dir": str(root),
        "manifest_frozen": manifest_path.is_file(),
        "leak_guard_ready": guard_path.is_file(),
        "inputs_fingerprint_short": inputs_fp_digest[:16] if inputs_fp_digest else None,
        "manifest_targets": manifest_targets,
        "cache_counts": cache_counts,
        "blind_sealed_digest_short": blind_seal_digest,
        "active_progress": progress,
        "pilot_gate": {
            "hard_pass_rate": pilot.get("hard_pass_rate"),
            "hard_pass_chapters": pilot.get("hard_pass_chapters"),
            "total_chapters": pilot.get("total_chapters"),
            "refused_books": pilot.get("refused_books"),
            "review_fatal_or_spoiler_rate": review.get("fatal_or_spoiler_rate"),
            "review_gate_passed": review.get("gate_passed"),
            "review_model_counts": review.get("model_counts"),
            "review_fallback_count": review.get("fallback_count"),
        }
        if (pilot or review)
        else None,
    }


def format_status_table(summary: Mapping[str, Any]) -> str:
    """Render a compact, readable summary progress view for terminal monitoring."""
    lines = [
        "=== LFM3 Writer Stage 1 Progress Summary ===",
        f"Manifest frozen : {'YES' if summary['manifest_frozen'] else 'NO'}"
        + (f" (inputs_fp={summary['inputs_fingerprint_short']}...)" if summary["inputs_fingerprint_short"] else ""),
        f"LeakGuard ready : {'YES' if summary['leak_guard_ready'] else 'NO'}",
    ]
    prog = summary.get("active_progress") or {}
    if prog:
        b_done = int(prog.get("books_done", 0))
        b_tot = int(prog.get("books_total", 0))
        c_done = int(prog.get("chapters_done", 0))
        c_tot = int(prog.get("chapters_total", 0))
        elapsed = float(prog.get("elapsed_sec", 0.0))
        pct = (100.0 * c_done / c_tot) if c_tot else (100.0 * b_done / b_tot if b_tot else 0.0)
        bar_filled = int(round(pct / 5.0))
        bar = "#" * bar_filled + "-" * (20 - bar_filled)
        rate = (c_done / (elapsed / 60.0)) if elapsed > 1.0 and c_done else 0.0
        eta = ((c_tot - c_done) / (c_done / elapsed)) if c_done > 0 and c_tot > c_done and elapsed > 0 else 0.0
        lines.append(
            f"Active phase    : {prog.get('phase', 'idle')} [{bar}] {pct:5.1f}% "
            f"(books {b_done}/{b_tot}, chapters {c_done}/{c_tot})"
        )
        lines.append(
            f"Timing & health : elapsed={_format_duration(elapsed)}, "
            f"rate={rate:.1f} ch/min, eta={_format_duration(eta)}, "
            f"hard_pass={prog.get('hard_pass_chapters', 0)}, "
            f"hard_fail={prog.get('hard_fail_chapters', 0)}, "
            f"refused={prog.get('refused_books', 0)}"
        )
        if prog.get("updated_at"):
            lines.append(f"Last heartbeat  : {prog['updated_at']}")

    targets = summary.get("manifest_targets") or {}
    counts = summary.get("cache_counts") or {}
    lines.append("")
    lines.append("Split cache coverage (zero-prose metadata):")
    for split, cache_key, note in (
        ("train", "train", ""),
        ("val", "val", ""),
        ("dev_holdout", "dev_holdout", ""),
        ("blind_holdout", "blind_holdout_sealed", " [SEALED]"),
    ):
        tgt = targets.get(split, 0)
        done = counts.get(cache_key, 0)
        lines.append(f"  - {split:<14}: {done:>4}/{tgt:<4}{note}")
    lines.append(f"  - refusals      : {counts.get('refusals', 0):>4} (deterministic whole-book skips)")
    if targets.get("prot_fit") or targets.get("prot_holdout"):
        lines.append(
            f"  - protection    : prot_fit={targets.get('prot_fit', 0)}, "
            f"prot_holdout={targets.get('prot_holdout', 0)} (manifest+LeakGuard only)"
        )
    if summary.get("blind_sealed_digest_short"):
        lines.append(f"  - blind seal id : {summary['blind_sealed_digest_short']}...")

    pg = summary.get("pilot_gate")
    if pg:
        lines.append("")
        hp = pg.get("hard_pass_rate")
        rr = pg.get("review_fatal_or_spoiler_rate")
        lines.append(
            "Pilot 3-check   : "
            + (f"hard_pass={hp * 100:.2f}% ({pg.get('hard_pass_chapters')}/{pg.get('total_chapters')})" if hp is not None else "hard_pass=N/A")
            + " | "
            + (
                f"hetero_review={rr * 100:.2f}% (pass={pg.get('review_gate_passed')}, "
                f"fallback={pg.get('review_fallback_count', 0)}, models={pg.get('review_model_counts')})"
                if rr is not None
                else "hetero_review=PENDING"
            )
        )
    return "\n".join(lines)


def _cmd_build_manifest(args: argparse.Namespace) -> int:
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    _write_progress(
        artifacts_dir,
        {"phase": "build_manifest:scanning_nas", "books_done": 0, "books_total": 7, "chapters_done": 0, "chapters_total": 0, "elapsed_sec": 0.0},
    )

    reader = NasCorpusReader(
        host=args.nas_host,
        nas_root=args.nas_root,
        nas_cache_root=args.nas_cache_root,
    )

    # Start with strict Stage 1 scope; only expand lainka0o0/zmxieli deterministically if needed for <=25% quotas
    zmxieli_shards = tuple(args.zmxieli_shards.split(",")) if args.zmxieli_shards else ("data/train-00000-of-00083.parquet",)
    lainka_limit = int(args.lainka_max_files)
    scan = reader.scan_stage1(lainka_max_files=lainka_limit, zmxieli_shards=zmxieli_shards)

    try:
        manifest = cluster_and_split_books(
            scan["webnovel_candidates"],
            scan["protection_candidates"],
            seed=args.seed,
            source_files=scan["source_files"],
        )
    except ValueError as first_err:
        if not args.allow_stage1_expand:
            raise
        print(f"[build-manifest] Strict Stage 1 40-file lainka0o0 insufficient ({first_err}); deterministically expanding lainka0o0 to 160 files...", flush=True)
        scan = reader.scan_stage1(lainka_max_files=160, zmxieli_shards=zmxieli_shards)
        manifest = cluster_and_split_books(
            scan["webnovel_candidates"],
            scan["protection_candidates"],
            seed=args.seed,
            source_files=scan["source_files"],
        )

    manifest["nas_root"] = args.nas_root
    manifest["reject_counts"] = scan.get("reject_counts", {})
    fp = compute_inputs_fingerprint(
        Path(args.model_dir),
        manifest,
        extra_config={"seed": args.seed, "stage": "stage1_frozen"},
    )
    manifest["inputs_fingerprint"] = fp

    guard_fps = reader.extract_fingerprints_for_manifest(manifest)
    guard = LeakGuard.from_manifest_and_fingerprints(manifest, guard_fps)
    manifest["leak_guard_summary"] = guard.summary()

    m_bytes = atomic_write_json(artifacts_dir / "corpus_manifest_v1.json", manifest)
    fp_bytes = atomic_write_json(artifacts_dir / "inputs_fingerprint.json", fp)
    guard.save(artifacts_dir / "leak_guard_v1.json")
    g_bytes = (artifacts_dir / "leak_guard_v1.json").read_bytes()

    if not args.no_nas_sync:
        reader.sync_cache_bytes("corpus_manifest_v1.json", m_bytes)
        reader.sync_cache_bytes("inputs_fingerprint.json", fp_bytes)
        reader.sync_cache_bytes("leak_guard_v1.json", g_bytes)

    elapsed = time.monotonic() - t0
    _write_progress(
        artifacts_dir,
        {
            "phase": "build_manifest:done",
            "books_done": sum(len(v) for v in manifest["splits"].values()),
            "books_total": sum(len(v) for v in manifest["splits"].values()),
            "chapters_done": 0,
            "chapters_total": 0,
            "elapsed_sec": round(elapsed, 2),
        },
    )
    print(json.dumps({
        "inputs_fingerprint": fp["digest"],
        "dedup_stats": manifest["dedup_stats"],
        "split_summary": manifest["split_summary"],
        "leak_guard_summary": manifest["leak_guard_summary"],
        "elapsed_sec": round(elapsed, 2),
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_pilot(args: argparse.Namespace) -> int:
    artifacts_dir = Path(args.artifacts_dir)
    manifest = json.loads((artifacts_dir / "corpus_manifest_v1.json").read_text(encoding="utf-8"))
    guard = LeakGuard.load(artifacts_dir / "leak_guard_v1.json")

    # Pick 5 diverse opening books; if zmxieli triggers content refusal during pilot, replace with next
    # zmxieli opening book so pilot still produces 5 completed books (50 chapters) while recording refusals!
    train_opening = [b for b in manifest["splits"]["train"] if b["track"] == "opening"]
    by_src: dict[str, list[dict[str, Any]]] = {}
    for b in train_opening:
        by_src.setdefault(b["source"], []).append(b)

    t0 = time.monotonic()
    state = {
        "phase": "pilot",
        "books_done": 0,
        "books_total": args.num_books,
        "chapters_done": 0,
        "chapters_total": args.num_books * 10,
        "hard_pass_chapters": 0,
        "hard_fail_chapters": 0,
        "refused_books": 0,
        "elapsed_sec": 0.0,
    }
    _write_progress(artifacts_dir, state)

    lock = threading.Lock()

    def on_progress(ev: dict[str, Any]) -> None:
        with lock:
            state["chapters_done"] += 1
            if ev.get("passed"):
                state["hard_pass_chapters"] += 1
            else:
                state["hard_fail_chapters"] += 1
            state["elapsed_sec"] = round(time.monotonic() - t0, 2)
            _write_progress(artifacts_dir, state)

    completed_books: list[dict[str, Any]] = []
    refused_books: list[dict[str, Any]] = []
    sources_order = sorted(by_src.keys())[: args.num_books]

    def run_source_slot(src: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        local_reader = NasCorpusReader(
            host=args.nas_host,
            nas_root=args.nas_root,
            nas_cache_root=args.nas_cache_root,
        )
        local_client = MagpieChatClient(
            base_url=args.api_base,
            timeout_sec=args.timeout_sec,
            min_interval_sec=args.rate_limit_sec,
        )
        pipe = ReerPipeline(
            client=local_client,
            local_cache_dir=artifacts_dir / "reer_cache",
            model=args.reer_model,
            max_tokens=args.max_tokens,
            nas_sync_fn=None if args.no_nas_sync else local_reader.sync_cache_bytes,
            leak_guard=guard,
            progress_cb=on_progress,
        )
        local_refusals: list[dict[str, Any]] = []
        for book in by_src[src]:
            chapters = local_reader.fetch_book_chapters(book)
            outcome = pipe.run_book(book, chapters, force=args.force)
            if outcome["status"] == "refused_skipped":
                local_refusals.append(outcome)
                with lock:
                    state["refused_books"] += 1
                    state["elapsed_sec"] = round(time.monotonic() - t0, 2)
                    _write_progress(artifacts_dir, state)
                print(
                    f"[pilot] {book['book_id']} ({src}) refused at slot {outcome['refusal_chapter_slot']}; trying next {src} book...",
                    flush=True,
                )
                continue
            with lock:
                state["books_done"] += 1
                if outcome.get("reused_from_cache"):
                    state["chapters_done"] += len(outcome.get("chapters", []))
                    state["hard_pass_chapters"] += int(outcome.get("hard_pass_chapters", 0))
                    state["hard_fail_chapters"] += int(outcome.get("hard_fail_chapters", 0))
                state["elapsed_sec"] = round(time.monotonic() - t0, 2)
                _write_progress(artifacts_dir, state)
            print(
                f"[pilot] done {state['books_done']}/{args.num_books}: {book['book_id']} ({src}) "
                f"pass={outcome['hard_pass_chapters']}/{len(outcome['chapters'])}",
                flush=True,
            )
            return outcome, local_refusals
        return None, local_refusals

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(sources_order)))) as pool:
        futs = [pool.submit(run_source_slot, src) for src in sources_order]
        for fut in as_completed(futs):
            done_doc, refs = fut.result()
            refused_books.extend(refs)
            if done_doc is not None:
                completed_books.append(done_doc)
    completed_books.sort(key=lambda d: (d.get("source", ""), d.get("book_id", "")))

    total_ch = sum(len(b["chapters"]) for b in completed_books)
    hard_pass = sum(int(b["hard_pass_chapters"]) for b in completed_books)
    hard_fail = sum(int(b["hard_fail_chapters"]) for b in completed_books)
    pass_rate = (hard_pass / total_ch) if total_ch else 0.0

    pilot_summary = {
        "version": "pilot_summary_v1",
        "model": args.reer_model,
        "completed_book_ids": [b["book_id"] for b in completed_books],
        "completed_books": len(completed_books),
        "refused_books": len(refused_books),
        "refused_book_ids": [r["book_id"] for r in refused_books],
        "total_chapters": total_ch,
        "hard_pass_chapters": hard_pass,
        "hard_fail_chapters": hard_fail,
        "hard_pass_rate": round(pass_rate, 4),
        "hard_gate_min_rate": 0.98,
        "hard_gate_passed": pass_rate >= 0.98,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(artifacts_dir / "pilot_summary.json", pilot_summary)
    state["phase"] = "pilot:done"
    state["elapsed_sec"] = pilot_summary["elapsed_sec"]
    _write_progress(artifacts_dir, state)
    print(json.dumps(pilot_summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_pilot_review(args: argparse.Namespace) -> int:
    artifacts_dir = Path(args.artifacts_dir)
    manifest = json.loads((artifacts_dir / "corpus_manifest_v1.json").read_text(encoding="utf-8"))
    pilot_summary = json.loads((artifacts_dir / "pilot_summary.json").read_text(encoding="utf-8"))
    reader = NasCorpusReader(
        host=args.nas_host,
        nas_root=args.nas_root,
        nas_cache_root=args.nas_cache_root,
    )
    client = MagpieChatClient(
        base_url=args.api_base,
        timeout_sec=args.timeout_sec,
        min_interval_sec=args.rate_limit_sec,
    )

    book_index = {b["book_id"]: b for sp in manifest["splits"].values() for b in sp}
    all_pairs: list[tuple[str, int]] = []
    loaded_books: dict[str, dict[str, Any]] = {}
    for bid in pilot_summary["completed_book_ids"]:
        entry = book_index[bid]
        cache_file = artifacts_dir / "reer_cache" / entry["split"] / f"{bid}.json"
        doc = json.loads(cache_file.read_text(encoding="utf-8"))
        loaded_books[bid] = doc
        for ch_rec in doc["chapters"]:
            if ch_rec.get("validation", {}).get("passed"):
                all_pairs.append((bid, int(ch_rec["chapter_slot_idx"])))

    rng = random.Random(args.seed)
    rng.shuffle(all_pairs)
    chosen = sorted(all_pairs[: args.sample_size])

    # Stream chapters per needed book into RAM only during review
    needed_bids = sorted({bid for bid, _ in chosen})
    chapters_ram: dict[str, list[Any]] = {
        bid: reader.fetch_book_chapters(book_index[bid]) for bid in needed_bids
    }
    sampled_items = []
    for bid, slot_idx in chosen:
        doc = loaded_books[bid]
        rec = doc["chapters"][slot_idx]
        ch = chapters_ram[bid][slot_idx]
        sampled_items.append(
            {
                "book_id": bid,
                "source": doc["source"],
                "chapter_slot_idx": slot_idx,
                "chapter_num": rec.get("chapter_num"),
                "chapter_text": ch.body,
                "record": rec,
            }
        )

    models = tuple(m.strip() for m in args.review_models.split(",") if m.strip())
    t0 = time.monotonic()
    _write_progress(
        artifacts_dir,
        {
            "phase": "pilot_review",
            "books_done": len(needed_bids),
            "books_total": len(needed_bids),
            "chapters_done": 0,
            "chapters_total": len(sampled_items),
            "hard_pass_chapters": pilot_summary["hard_pass_chapters"],
            "hard_fail_chapters": pilot_summary["hard_fail_chapters"],
            "refused_books": pilot_summary["refused_books"],
            "elapsed_sec": 0.0,
        },
    )
    review = run_heterogeneous_review(
        sampled_items,
        client=client,
        models=models,
        max_tokens=args.max_tokens,
    )
    # Discard raw prose from RAM immediately
    sampled_items.clear()
    chapters_ram.clear()

    review_bytes = atomic_write_json(artifacts_dir / "pilot_review_report.json", review)
    md = render_sanitized_pilot_markdown(pilot_summary, review)
    md_path = artifacts_dir / "pilot_review_report.md"
    md_path.write_text(md, encoding="utf-8")
    if not args.no_nas_sync:
        reader.sync_cache_bytes("pilot_review_report.json", review_bytes)
        reader.sync_cache_bytes("pilot_review_report.md", md.encode("utf-8"))

    _write_progress(
        artifacts_dir,
        {
            "phase": "pilot_review:awaiting_hitl",
            "books_done": pilot_summary["completed_books"],
            "books_total": pilot_summary["completed_books"],
            "chapters_done": review["total_reviewed"],
            "chapters_total": review["total_reviewed"],
            "hard_pass_chapters": pilot_summary["hard_pass_chapters"],
            "hard_fail_chapters": pilot_summary["hard_fail_chapters"],
            "refused_books": pilot_summary["refused_books"],
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
    )
    print(json.dumps({
        "total_reviewed": review["total_reviewed"],
        "fatal_hallucination_count": review["fatal_hallucination_count"],
        "spoiler_leak_count": review["spoiler_leak_count"],
        "fatal_or_spoiler_rate": review["fatal_or_spoiler_rate"],
        "gate_passed": review["gate_passed"],
        "model_counts": review["model_counts"],
        "fallback_count": review["fallback_count"],
        "sanitized_report": str(md_path),
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_run_cache(args: argparse.Namespace) -> int:
    artifacts_dir = Path(args.artifacts_dir)
    manifest = json.loads((artifacts_dir / "corpus_manifest_v1.json").read_text(encoding="utf-8"))
    guard = LeakGuard.load(artifacts_dir / "leak_guard_v1.json")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if args.include_blind_sealed and "blind_holdout" not in splits:
        splits.append("blind_holdout")

    jobs: list[tuple[dict[str, Any], bool]] = []
    for sp in splits:
        if sp == "blind_holdout" and not args.include_blind_sealed:
            raise ValueError("blind_holdout requires explicit --include-blind-sealed after template freeze")
        for b in manifest["splits"][sp]:
            jobs.append((b, sp == "blind_holdout"))
    if args.max_books and args.max_books > 0:
        jobs = jobs[: args.max_books]

    t0 = time.monotonic()
    lock = threading.Lock()
    state = {
        "phase": "run_cache:" + "+".join(splits),
        "books_done": 0,
        "books_total": len(jobs),
        "chapters_done": 0,
        "chapters_total": sum(len(b["chapter_indices"]) for b, _ in jobs),
        "hard_pass_chapters": 0,
        "hard_fail_chapters": 0,
        "refused_books": 0,
        "elapsed_sec": 0.0,
    }
    _write_progress(artifacts_dir, state)

    refusal_by_source: Counter[str] = Counter()
    attempted_by_source: Counter[str] = Counter()
    error_books: list[dict[str, Any]] = []

    def worker(book: dict[str, Any], sealed: bool) -> dict[str, Any]:
        reader = NasCorpusReader(
            host=args.nas_host,
            nas_root=args.nas_root,
            nas_cache_root=args.nas_cache_root,
        )
        client = MagpieChatClient(
            base_url=args.api_base,
            timeout_sec=args.timeout_sec,
            min_interval_sec=args.rate_limit_sec,
        )

        def on_chapter(ev: dict[str, Any]) -> None:
            with lock:
                state["chapters_done"] += 1
                if ev.get("passed"):
                    state["hard_pass_chapters"] += 1
                else:
                    state["hard_fail_chapters"] += 1
                state["elapsed_sec"] = round(time.monotonic() - t0, 2)
                _write_progress(artifacts_dir, state)

        pipe = ReerPipeline(
            client=client,
            local_cache_dir=artifacts_dir / "reer_cache",
            model=args.reer_model,
            max_tokens=args.max_tokens,
            nas_sync_fn=None if args.no_nas_sync else reader.sync_cache_bytes,
            leak_guard=guard,
            progress_cb=on_chapter,
        )
        # Fast path: skip NAS chapter streaming if already cached locally and not --force
        rel = pipe.cache_rel_path(book["split"], book["book_id"], sealed=sealed)
        local_f = artifacts_dir / "reer_cache" / rel
        ref_f = artifacts_dir / "reer_cache" / "refusals" / f"{book['book_id']}.json"
        if not args.force and local_f.is_file():
            doc = json.loads(local_f.read_text(encoding="utf-8"))
            doc["reused_from_cache"] = True
            return doc
        if not args.force and ref_f.is_file():
            doc = json.loads(ref_f.read_text(encoding="utf-8"))
            doc["reused_from_cache"] = True
            return doc

        chapters = reader.fetch_book_chapters(book)
        return pipe.run_book(book, chapters, sealed=sealed, force=args.force)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {pool.submit(worker, b, s): (b, s) for b, s in jobs}
        for fut in as_completed(future_map):
            book, sealed = future_map[fut]
            src = book["source"]
            try:
                outcome = fut.result()
            except Exception as exc:
                with lock:
                    error_books.append(
                        {
                            "book_id": "[SEALED]" if sealed else book["book_id"],
                            "split": book["split"],
                            "error": str(exc)[:200],
                        }
                    )
                    state["books_done"] += 1
                    state["elapsed_sec"] = round(time.monotonic() - t0, 2)
                    _write_progress(artifacts_dir, state)
                continue
            with lock:
                attempted_by_source[src] += 1
                state["books_done"] += 1
                if outcome.get("status") == "refused_skipped":
                    state["refused_books"] += 1
                    refusal_by_source[src] += 1
                    if outcome.get("reused_from_cache"):
                        skipped_ch = len(book["chapter_indices"])
                    else:
                        skipped_ch = max(0, len(book["chapter_indices"]) - int(outcome.get("refusal_chapter_slot", 0)))
                    state["chapters_total"] = max(state["chapters_done"], state["chapters_total"] - skipped_ch)
                elif outcome.get("reused_from_cache"):
                    state["chapters_done"] += len(outcome.get("chapters", []))
                    state["hard_pass_chapters"] += int(outcome.get("hard_pass_chapters", 0))
                    state["hard_fail_chapters"] += int(outcome.get("hard_fail_chapters", 0))
                state["elapsed_sec"] = round(time.monotonic() - t0, 2)
                _write_progress(artifacts_dir, state)
                if state["books_done"] % 10 == 0 or state["books_done"] == state["books_total"]:
                    # Never print blind_holdout book IDs or contents
                    label = "[SEALED]" if sealed else book["book_id"]
                    print(
                        f"[run-cache] {state['books_done']}/{state['books_total']} books "
                        f"({state['chapters_done']}/{state['chapters_total']} ch, "
                        f"pass={state['hard_pass_chapters']}, fail={state['hard_fail_chapters']}, "
                        f"refused={state['refused_books']}, elapsed={_format_duration(state['elapsed_sec'])}) last={label}",
                        flush=True,
                    )

    run_summary = {
        "version": "reer_run_summary_v1",
        "splits": splits,
        "books_total": state["books_total"],
        "books_done": state["books_done"],
        "chapters_done": state["chapters_done"],
        "hard_pass_chapters": state["hard_pass_chapters"],
        "hard_fail_chapters": state["hard_fail_chapters"],
        "hard_pass_rate": round(
            state["hard_pass_chapters"] / max(1, state["hard_pass_chapters"] + state["hard_fail_chapters"]), 4
        ),
        "refused_books": state["refused_books"],
        "refusal_by_source": dict(refusal_by_source),
        "attempted_by_source": dict(attempted_by_source),
        "zmxieli_refusal_rate": round(
            refusal_by_source.get("zmxieli", 0) / max(1, attempted_by_source.get("zmxieli", 0)), 4
        ),
        "error_books": error_books,
        "elapsed_sec": state["elapsed_sec"],
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(artifacts_dir / "reer_run_summary.json", run_summary)
    state["phase"] = "run_cache:done"
    _write_progress(artifacts_dir, state)
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))
    return 0 if not error_books else 1


def _cmd_verify_cache(args: argparse.Namespace) -> int:
    artifacts_dir = Path(args.artifacts_dir)
    manifest = json.loads((artifacts_dir / "corpus_manifest_v1.json").read_text(encoding="utf-8"))
    guard = LeakGuard.load(artifacts_dir / "leak_guard_v1.json")
    cache_dir = artifacts_dir / "reer_cache"

    checked_books = 0
    checked_chapters = 0
    schema_errors = 0
    sha_mismatch_errors = 0
    book_tag_errors = 0
    leak_errors = 0
    prose_field_errors = 0
    refusals = 0
    missing_books: list[str] = []

    forbidden_prose_keys = {"body", "raw_text", "chapter_text", "prose", "prev_tail"}

    for sp in ("train", "val", "dev_holdout", "blind_holdout"):
        folder = "blind_holdout_sealed" if sp == "blind_holdout" else sp
        for entry in manifest["splits"][sp]:
            bid = entry["book_id"]
            fpath = cache_dir / folder / f"{bid}.json"
            rpath = cache_dir / "refusals" / f"{bid}.json"
            if rpath.is_file():
                refusals += 1
                continue
            if not fpath.is_file():
                missing_books.append(f"{sp}:{bid if sp != 'blind_holdout' else 'SEALED'}")
                continue
            doc = json.loads(fpath.read_text(encoding="utf-8"))
            checked_books += 1
            tags = doc.get("book_tags") or {}
            if not all(k in tags for k in ("genre", "pov", "dialogue_ratio", "nsfw_source")):
                book_tag_errors += 1
            expected_shas = entry.get("chapter_sha256s") or []
            cached_chapters = doc.get("chapters", [])
            if expected_shas and len(cached_chapters) != len(expected_shas):
                sha_mismatch_errors += 1
            for idx, ch in enumerate(cached_chapters):
                checked_chapters += 1
                if forbidden_prose_keys & set(ch.keys()):
                    prose_field_errors += 1
                if idx < len(expected_shas) and ch.get("chapter_sha256") != expected_shas[idx]:
                    sha_mismatch_errors += 1
                try:
                    validate_state_card(ch["state_card_before"])
                    validate_state_card(ch["state_card_after"])
                    if ch.get("train_sample", True) and ch.get("validation", {}).get("passed"):
                        validate_beats(ch["beats"], num_paragraphs=ch["num_paragraphs"])
                except Exception:
                    schema_errors += 1
                if sp == "train":
                    try:
                        guard.verify_record(
                            f"verify:{bid}",
                            {
                                "beats": ch.get("beats"),
                                "state_after": ch.get("state_card_after"),
                                "recap_after": ch.get("recap_after"),
                            },
                            allowed_book_id=bid,
                            check_proper_nouns=False,
                        )
                    except Exception:
                        leak_errors += 1

    report = {
        "checked_books": checked_books,
        "checked_chapters": checked_chapters,
        "refusals": refusals,
        "missing_count": len(missing_books),
        "schema_errors": schema_errors,
        "sha_mismatch_errors": sha_mismatch_errors,
        "book_tag_errors": book_tag_errors,
        "leak_errors": leak_errors,
        "prose_field_errors": prose_field_errors,
        "ok": (
            schema_errors == 0
            and sha_mismatch_errors == 0
            and book_tag_errors == 0
            and leak_errors == 0
            and prose_field_errors == 0
            and len(missing_books) == 0
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def _cmd_status(args: argparse.Namespace) -> int:
    summary = build_status_summary(Path(args.artifacts_dir))
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_status_table(summary))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LFM3 writer Stage 1 corpus manifest, LeakGuard, and REER cache CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
        sp.add_argument("--nas-host", default=DEFAULT_NAS_HOST)
        sp.add_argument("--nas-root", default=DEFAULT_NAS_CORPUS_ROOT)
        sp.add_argument("--nas-cache-root", default=DEFAULT_NAS_REER_CACHE_ROOT)
        sp.add_argument("--no-nas-sync", action="store_true")

    bm = sub.add_parser("build-manifest", help="Stream-scan Stage 1 corpus on NAS and freeze corpus_manifest_v1 + LeakGuard")
    add_common(bm)
    bm.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    bm.add_argument("--seed", type=int, default=20261217)
    bm.add_argument("--lainka-max-files", type=int, default=40)
    bm.add_argument("--zmxieli-shards", default="data/train-00000-of-00083.parquet")
    bm.add_argument("--allow-stage1-expand", action=argparse.BooleanOptionalAction, default=False)
    bm.set_defaults(func=_cmd_build_manifest)

    pl = sub.add_parser("pilot", help="Run 5-book x 10-chapter causal REER pilot")
    add_common(pl)
    pl.add_argument("--num-books", type=int, default=5)
    pl.add_argument("--workers", type=int, default=5)
    pl.add_argument("--api-base", default=None)
    pl.add_argument("--reer-model", default=DEFAULT_REER_MODEL)
    pl.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    pl.add_argument("--timeout-sec", type=float, default=120.0)
    pl.add_argument("--rate-limit-sec", type=float, default=0.2)
    pl.add_argument("--force", action="store_true")
    pl.set_defaults(func=_cmd_pilot)

    pr = sub.add_parser("pilot-review", help="Run 20-chapter heterogeneous review (deepseek/deepseek-flash primary with automatic fallback)")
    add_common(pr)
    pr.add_argument("--sample-size", type=int, default=20)
    pr.add_argument("--seed", type=int, default=20261217)
    pr.add_argument("--api-base", default=None)
    pr.add_argument("--review-models", default=",".join(DEFAULT_REVIEW_FALLBACK_MODELS))
    pr.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    pr.add_argument("--timeout-sec", type=float, default=120.0)
    pr.add_argument("--rate-limit-sec", type=float, default=0.3)
    pr.set_defaults(func=_cmd_pilot_review)

    rc = sub.add_parser("run-cache", help="Scale out zero-prose REER metadata cache (resume-safe)")
    add_common(rc)
    rc.add_argument("--splits", default="train,val,dev_holdout")
    rc.add_argument("--include-blind-sealed", action="store_true")
    rc.add_argument("--workers", type=int, default=4)
    rc.add_argument("--max-books", type=int, default=0)
    rc.add_argument("--api-base", default=None)
    rc.add_argument("--reer-model", default=DEFAULT_REER_MODEL)
    rc.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    rc.add_argument("--timeout-sec", type=float, default=120.0)
    rc.add_argument("--rate-limit-sec", type=float, default=0.1)
    rc.add_argument("--force", action="store_true")
    rc.set_defaults(func=_cmd_run_cache)

    vc = sub.add_parser("verify-cache", help="Verify cached REER metadata integrity, schema, zero prose, and LeakGuard")
    vc.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    vc.set_defaults(func=_cmd_verify_cache)

    st = sub.add_parser("status", help="Show concise summary progress view")
    st.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=_cmd_status)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
