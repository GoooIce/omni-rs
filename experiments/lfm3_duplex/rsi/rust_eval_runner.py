#!/usr/bin/env python3
"""Native Rust `lfm3-duplex eval-p1a` execution runner with Metal 32 KiB fallback & paired multi-seed scheduling.

Deep module isolating:
  1. `P1aRunSpec` -> `lfm3-duplex eval-p1a` command construction.
  2. Locally replaceable command-execution seam (`CommandExecutor`, defaulting to
     `subprocess.run`) and ASR backfill seam (`AsrBackfillFn`, defaulting to Frozen-Stock
     LFM3 Python ASR), enabling 100% GPU-free, subprocess-free unit testing.
  3. Automatic Apple Metal 32 KiB threadgroup shared-memory overflow detection
     (`"Too much shared memory requested"`): strips `--asr-model`, retries native Rust
     `eval-p1a`, and backfills `asr_transcript` into `preds.jsonl` via `stock_py` ASR.
  4. Paired deterministic multi-seed scheduling (`run_paired_seeds`) shared by locked
     `E01-E10` and rotating unseen canary benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

RSI_DIR = Path(__file__).resolve().parent
EXP_DUPLEX_DIR = RSI_DIR.parent
for _p in (str(EXP_DUPLEX_DIR), str(RSI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .p1a_run_spec import (
        AUTHORITATIVE_CONTRACT,
        P1aRunSpec,
        resolve_run_spec,
        validate_contract_dict,
    )
    from .rsi_ledger import MODEL_DIR, RELEASE_BINARY
except ImportError:
    from p1a_run_spec import (
        AUTHORITATIVE_CONTRACT,
        P1aRunSpec,
        resolve_run_spec,
        validate_contract_dict,
    )
    from rsi_ledger import MODEL_DIR, RELEASE_BINARY

METAL_SHARED_MEM_ERROR_MARKER = "Too much shared memory requested"
METAL_LONG_EPISODE_CHUNK_THRESHOLD = 135


@dataclass(frozen=True)
class CommandResult:
    """Captured result of a local command execution."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


CommandExecutor = Callable[[Sequence[str]], CommandResult]
AsrBackfillFn = Callable[[Sequence[Tuple[str, Path]]], Dict[str, str]]


def default_subprocess_executor(cmd: Sequence[str]) -> CommandResult:
    """Production command executor backed by `subprocess.run`."""
    proc = subprocess.run(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return CommandResult(
        returncode=int(proc.returncode),
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
    )


def default_stock_py_asr_backfill(
    wav_items: Sequence[Tuple[str, Path]],
    *,
    device: str = "mps",
    model_dir: Path = MODEL_DIR,
) -> Dict[str, str]:
    """Production Frozen-Stock LFM3 Python ASR backfill adapter (lazy-imported)."""
    if not wav_items:
        return {}
    try:
        from .multi_axis_judge import transcribe_wavs_with_stock_asr
    except ImportError:
        from multi_axis_judge import transcribe_wavs_with_stock_asr
    return transcribe_wavs_with_stock_asr(list(wav_items), device=device, model_dir=model_dir)


def is_metal_shared_mem_error(stderr: str) -> bool:
    """Return True when Rust Metal stderr indicates the 32 KiB threadgroup shared-memory cap."""
    return METAL_SHARED_MEM_ERROR_MARKER in (stderr or "")


def strip_asr_model_flag(cmd: Sequence[str]) -> List[str]:
    """Return a copy of `cmd` with `--asr-model <path>` removed."""
    out: List[str] = []
    skip_next = False
    for token in cmd:
        if skip_next:
            skip_next = False
            continue
        if token == "--asr-model":
            skip_next = True
            continue
        out.append(token)
    return out


def select_canary_asr_mode(
    episodes: Sequence[Mapping[str, Any]],
    *,
    max_chunks_threshold: int = METAL_LONG_EPISODE_CHUNK_THRESHOLD,
) -> str:
    """Choose `stock_py` up-front for long episodes (>135 chunks / >21.6 s) to avoid Metal 32 KiB overflow."""
    max_chunks = max((len(ep.get("chunks", [])) for ep in episodes), default=0)
    return "stock_py" if max_chunks > int(max_chunks_threshold) else "rust_with_fallback"


def load_rust_run_spec_contract(
    *,
    binary: Path = RELEASE_BINARY,
    executor: Optional[CommandExecutor] = None,
    allow_snapshot_fallback: bool = True,
) -> Dict[str, Any]:
    """Load the authoritative `p1a-run-spec-v1` contract from `lfm3-duplex run-spec-contract`.

    When `executor` is explicitly provided (e.g., unit tests), always invokes it directly.
    Otherwise invokes `binary` when present on disk, and falls back to the locked
    `AUTHORITATIVE_CONTRACT` snapshot only when `allow_snapshot_fallback=True` and the
    compiled binary is absent (offline pure-Python environments).
    """
    binary_path = Path(binary)
    if executor is None and not binary_path.is_file():
        if allow_snapshot_fallback:
            return validate_contract_dict(AUTHORITATIVE_CONTRACT)
        raise FileNotFoundError(f"lfm3-duplex binary not found for contract export: {binary_path}")

    exec_fn = executor if executor is not None else default_subprocess_executor
    res = exec_fn([str(binary_path), "run-spec-contract"])
    if res.returncode != 0:
        raise RuntimeError(
            f"lfm3-duplex run-spec-contract failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout[-1000:]}\nSTDERR:\n{res.stderr[-1000:]}"
        )
    return validate_contract_dict(json.loads(res.stdout))


def load_authoritative_run_spec(
    *,
    binary: Path = RELEASE_BINARY,
    executor: Optional[CommandExecutor] = None,
    allow_snapshot_fallback: bool = True,
) -> P1aRunSpec:
    """Instantiate the default `P1aRunSpec` from the authoritative Rust contract."""
    contract = load_rust_run_spec_contract(
        binary=binary,
        executor=executor,
        allow_snapshot_fallback=allow_snapshot_fallback,
    )
    return P1aRunSpec.from_contract_dict(contract)


def build_eval_p1a_command(
    model_dir: Path,
    gates_path: Path,
    test_jsonl: Path,
    out_dir: Path,
    *,
    run_spec: P1aRunSpec,
    seed: Optional[int] = None,
    dataset_dir: Optional[Path] = None,
    sample_prefix: str = "p1a_rsi",
    asr_model_dir: Optional[Path] = None,
    binary: Path = RELEASE_BINARY,
) -> Tuple[List[str], Dict[str, Path]]:
    """Assemble the complete `lfm3-duplex eval-p1a` CLI command from `P1aRunSpec` and return artifact paths."""
    out_dir = Path(out_dir)
    preds_jsonl = out_dir / "preds.jsonl"
    summary_json = out_dir / "latency_summary.json"
    events_json = out_dir / "events_telemetry.json"
    samples_dir = out_dir / "pred_wavs"
    effective_seed = int(run_spec.seed if seed is None else seed)

    cmd = [
        str(binary),
        "eval-p1a",
        "--model", str(model_dir),
        "--gates", str(gates_path),
        "--test-jsonl", str(test_jsonl),
        "--dataset-dir", str(dataset_dir or Path(test_jsonl).parent),
        "--output-preds", str(preds_jsonl),
        "--samples-dir", str(samples_dir),
        "--sample-prefix", str(sample_prefix),
        "--summary-json", str(summary_json),
        "--events-json", str(events_json),
        *run_spec.to_eval_cli_args(seed=effective_seed),
    ]
    if asr_model_dir is not None:
        cmd.extend(["--asr-model", str(asr_model_dir)])

    paths = {
        "preds_jsonl": preds_jsonl,
        "summary_json": summary_json,
        "events_json": events_json,
        "samples_dir": samples_dir,
    }
    return cmd, paths


def backfill_preds_asr_transcripts(
    preds_jsonl: Path,
    asr_backfill: AsrBackfillFn,
) -> int:
    """Score spoken episode WAVs via `asr_backfill` and write `asr_transcript` back to `preds_jsonl`."""
    if not preds_jsonl.is_file():
        return 0
    rows = [json.loads(line) for line in preds_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    wav_items: List[Tuple[str, Path]] = []
    for row in rows:
        has_spoken = any(not c.get("is_silent", True) for c in row.get("chunks", []))
        dw = row.get("decoded_audio_wav")
        if has_spoken and dw and Path(dw).is_file():
            wav_items.append((str(row["episode_id"]), Path(dw)))
    asr_map = asr_backfill(wav_items)
    updated = 0
    for row in rows:
        eid = str(row.get("episode_id", ""))
        if eid in asr_map:
            row["asr_transcript"] = asr_map[eid]
            updated += 1
    preds_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return updated


class RustEvalRunner:
    """Testable runner for native Rust `lfm3-duplex eval-p1a` with Metal 32 KiB fallback and multi-seed scheduling."""

    def __init__(
        self,
        *,
        binary: Path = RELEASE_BINARY,
        asr_model_dir: Path = MODEL_DIR,
        executor: CommandExecutor = default_subprocess_executor,
        asr_backfill: Optional[AsrBackfillFn] = None,
        asr_device: str = "mps",
        verbose: bool = True,
    ) -> None:
        self.binary = Path(binary)
        self.asr_model_dir = Path(asr_model_dir)
        self.executor = executor
        self.asr_backfill = asr_backfill
        self.asr_device = str(asr_device)
        self.verbose = bool(verbose)

    def _resolve_asr_backfill(self) -> AsrBackfillFn:
        if self.asr_backfill is not None:
            return self.asr_backfill
        return lambda items: default_stock_py_asr_backfill(
            items,
            device=self.asr_device,
            model_dir=self.asr_model_dir,
        )

    def run_single_seed(
        self,
        model_dir: Path,
        gates_path: Path,
        test_jsonl: Path,
        out_dir: Path,
        *,
        run_spec: Optional[P1aRunSpec] = None,
        dataset_dir: Optional[Path] = None,
        seed: Optional[int] = None,
        run_asr: bool = True,
        asr_mode: str = "rust_with_fallback",
        sample_prefix: str = "p1a_rsi",
        backend: Optional[str] = None,
        precision: Optional[str] = None,
        audio_temperature: Optional[float] = None,
        audio_rep_penalty: Optional[float] = None,
        audio_rep_window: Optional[int] = None,
        text_repetition_penalty: Optional[float] = None,
        speak_mode: Optional[str] = None,
        first_clause_max_chars: Optional[int] = None,
        clause_max_chars: Optional[int] = None,
        allow_experimental_loop: Optional[bool] = None,
        max_loop_passes: Optional[int] = None,
        loop_depth: Optional[int] = None,
        decision_base_url: Optional[str] = None,
        decision_model: Optional[str] = None,
        tool_routing_mode: Optional[str] = None,
        escalation_base_url: Optional[str] = None,
        escalation_model: Optional[str] = None,
        escalation_first_clause_timeout_ms: Optional[int] = None,
        escalation_total_timeout_ms: Optional[int] = None,
        escalation_max_chars: Optional[int] = None,
        no_escalation_filler: Optional[bool] = None,
        bc_cooldown_chunks: Optional[int] = None,
        harness_profile: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run one `lfm3-duplex eval-p1a` invocation, retrying without `--asr-model` on Metal 32 KiB overflow."""
        spec = resolve_run_spec(
            run_spec,
            backend=backend,
            precision=precision,
            audio_temperature=audio_temperature,
            audio_rep_penalty=audio_rep_penalty,
            audio_rep_window=audio_rep_window,
            text_rep_penalty=text_repetition_penalty,
            speak_mode=speak_mode,
            first_clause_max_chars=first_clause_max_chars,
            clause_max_chars=clause_max_chars,
            allow_experimental_loop=allow_experimental_loop,
            max_loop_passes=max_loop_passes,
            loop_depth=loop_depth,
            decision_base_url=decision_base_url,
            decision_model=decision_model,
            tool_routing_mode=tool_routing_mode,
            escalation_base_url=escalation_base_url,
            escalation_model=escalation_model,
            escalation_first_clause_timeout_ms=escalation_first_clause_timeout_ms,
            escalation_total_timeout_ms=escalation_total_timeout_ms,
            escalation_max_chars=escalation_max_chars,
            no_escalation_filler=no_escalation_filler,
            bc_cooldown_chunks=bc_cooldown_chunks,
            harness_profile=harness_profile,
        )
        effective_seed = int(spec.seed if seed is None else seed)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        use_rust_asr = bool(run_asr and asr_mode != "stock_py")
        cmd, paths = build_eval_p1a_command(
            model_dir,
            gates_path,
            test_jsonl,
            out_dir,
            run_spec=spec,
            seed=effective_seed,
            dataset_dir=dataset_dir,
            sample_prefix=sample_prefix,
            asr_model_dir=(self.asr_model_dir if use_rust_asr else None),
            binary=self.binary,
        )
        paths["samples_dir"].mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        if self.verbose:
            print(f"[Gate] Running native Rust/Metal eval-p1a on {Path(test_jsonl).name} (asr_mode={asr_mode})...", flush=True)

        executed_cmd = cmd
        res = self.executor(executed_cmd)
        used_py_asr_fallback = bool(run_asr and asr_mode == "stock_py")
        metal_fallback_triggered = False

        if res.returncode != 0 and use_rust_asr and is_metal_shared_mem_error(res.stderr):
            if self.verbose:
                print(
                    "[Gate] Native Rust --asr-model hit Apple Metal 32KB shared-mem limit on long WAV; "
                    "re-running native Rust/Metal eval-p1a without --asr-model and scoring spoken WAVs with Frozen-Stock LFM3 ASR...",
                    flush=True,
                )
            executed_cmd = strip_asr_model_flag(cmd)
            res = self.executor(executed_cmd)
            used_py_asr_fallback = True
            metal_fallback_triggered = True

        elapsed = round(time.perf_counter() - t0, 2)
        if res.returncode != 0:
            raise RuntimeError(
                f"lfm3-duplex eval-p1a failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
            )

        backfilled_count = 0
        if used_py_asr_fallback and paths["preds_jsonl"].is_file():
            backfilled_count = backfill_preds_asr_transcripts(
                paths["preds_jsonl"],
                self._resolve_asr_backfill(),
            )

        return {
            "preds_jsonl": str(paths["preds_jsonl"]),
            "summary_json": str(paths["summary_json"]),
            "events_json": str(paths["events_json"]),
            "samples_dir": str(paths["samples_dir"]),
            "elapsed_seconds": elapsed,
            "py_asr_fallback": used_py_asr_fallback,
            "metal_32kib_fallback_triggered": metal_fallback_triggered,
            "asr_backfilled_episodes": backfilled_count,
            "seed": effective_seed,
            "command": list(executed_cmd),
        }

    def run_paired_seeds(
        self,
        model_dir: Path,
        gates_path: Path,
        test_jsonl: Path,
        out_dir: Path,
        eval_seeds: Sequence[int],
        *,
        run_spec: P1aRunSpec,
        dataset_dir: Optional[Path] = None,
        run_asr: bool = True,
        asr_mode: str = "rust_with_fallback",
        sample_prefix: str = "p1a_rsi",
        single_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Schedule paired deterministic multi-seed runs (`out_dir` for seed 0, `out_dir/seed_<N>` thereafter)."""
        seeds_tuple = tuple(int(s) for s in eval_seeds)
        if not seeds_tuple:
            raise ValueError("eval_seeds must be non-empty")

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        runner_fn = single_runner if single_runner is not None else self.run_single_seed

        results: List[Dict[str, Any]] = []
        for s_idx, cur_seed in enumerate(seeds_tuple):
            run_out = out_dir if s_idx == 0 else (out_dir / f"seed_{cur_seed}")
            cur_prefix = f"{sample_prefix}_s{s_idx}" if s_idx > 0 else sample_prefix
            info = runner_fn(
                model_dir,
                gates_path,
                test_jsonl,
                run_out,
                run_spec=run_spec,
                dataset_dir=dataset_dir,
                seed=cur_seed,
                run_asr=run_asr,
                asr_mode=asr_mode,
                sample_prefix=cur_prefix,
            )
            results.append(info)
        return results


def run_rust_eval_p1a(
    model_dir: Path,
    gates_path: Path,
    test_jsonl: Path,
    out_dir: Path,
    *,
    run_spec: Optional[P1aRunSpec] = None,
    dataset_dir: Optional[Path] = None,
    backend: Optional[str] = None,
    precision: Optional[str] = None,
    audio_temperature: Optional[float] = None,
    audio_rep_penalty: Optional[float] = None,
    audio_rep_window: Optional[int] = None,
    text_repetition_penalty: Optional[float] = None,
    seed: Optional[int] = None,
    run_asr: bool = True,
    asr_mode: str = "rust_with_fallback",
    sample_prefix: str = "p1a_rsi",
    speak_mode: Optional[str] = None,
    first_clause_max_chars: Optional[int] = None,
    clause_max_chars: Optional[int] = None,
    allow_experimental_loop: Optional[bool] = None,
    max_loop_passes: Optional[int] = None,
    loop_depth: Optional[int] = None,
    decision_base_url: Optional[str] = None,
    decision_model: Optional[str] = None,
    tool_routing_mode: Optional[str] = None,
    escalation_base_url: Optional[str] = None,
    escalation_model: Optional[str] = None,
    escalation_first_clause_timeout_ms: Optional[int] = None,
    escalation_total_timeout_ms: Optional[int] = None,
    escalation_max_chars: Optional[int] = None,
    no_escalation_filler: Optional[bool] = None,
    bc_cooldown_chunks: Optional[int] = None,
    harness_profile: Optional[str] = None,
    executor: Optional[CommandExecutor] = None,
    asr_backfill: Optional[AsrBackfillFn] = None,
    binary: Path = RELEASE_BINARY,
    asr_model_dir: Path = MODEL_DIR,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Convenience entry point wrapping `RustEvalRunner.run_single_seed`."""
    runner = RustEvalRunner(
        binary=binary,
        asr_model_dir=asr_model_dir,
        executor=(executor if executor is not None else default_subprocess_executor),
        asr_backfill=asr_backfill,
        verbose=verbose,
    )
    return runner.run_single_seed(
        model_dir,
        gates_path,
        test_jsonl,
        out_dir,
        run_spec=run_spec,
        dataset_dir=dataset_dir,
        seed=seed,
        run_asr=run_asr,
        asr_mode=asr_mode,
        sample_prefix=sample_prefix,
        backend=backend,
        precision=precision,
        audio_temperature=audio_temperature,
        audio_rep_penalty=audio_rep_penalty,
        audio_rep_window=audio_rep_window,
        text_repetition_penalty=text_repetition_penalty,
        speak_mode=speak_mode,
        first_clause_max_chars=first_clause_max_chars,
        clause_max_chars=clause_max_chars,
        allow_experimental_loop=allow_experimental_loop,
        max_loop_passes=max_loop_passes,
        loop_depth=loop_depth,
        decision_base_url=decision_base_url,
        decision_model=decision_model,
        tool_routing_mode=tool_routing_mode,
        escalation_base_url=escalation_base_url,
        escalation_model=escalation_model,
        escalation_first_clause_timeout_ms=escalation_first_clause_timeout_ms,
        escalation_total_timeout_ms=escalation_total_timeout_ms,
        escalation_max_chars=escalation_max_chars,
        no_escalation_filler=no_escalation_filler,
        bc_cooldown_chunks=bc_cooldown_chunks,
        harness_profile=harness_profile,
    )


def run_paired_rust_eval_p1a(
    model_dir: Path,
    gates_path: Path,
    test_jsonl: Path,
    out_dir: Path,
    eval_seeds: Sequence[int],
    *,
    run_spec: P1aRunSpec,
    dataset_dir: Optional[Path] = None,
    run_asr: bool = True,
    asr_mode: str = "rust_with_fallback",
    sample_prefix: str = "p1a_rsi",
    executor: Optional[CommandExecutor] = None,
    asr_backfill: Optional[AsrBackfillFn] = None,
    binary: Path = RELEASE_BINARY,
    asr_model_dir: Path = MODEL_DIR,
    single_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Convenience entry point wrapping `RustEvalRunner.run_paired_seeds`."""
    runner = RustEvalRunner(
        binary=binary,
        asr_model_dir=asr_model_dir,
        executor=(executor if executor is not None else default_subprocess_executor),
        asr_backfill=asr_backfill,
        verbose=verbose,
    )
    return runner.run_paired_seeds(
        model_dir,
        gates_path,
        test_jsonl,
        out_dir,
        eval_seeds,
        run_spec=run_spec,
        dataset_dir=dataset_dir,
        run_asr=run_asr,
        asr_mode=asr_mode,
        sample_prefix=sample_prefix,
        single_runner=single_runner,
    )
