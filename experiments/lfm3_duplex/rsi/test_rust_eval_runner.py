#!/usr/bin/env python3
"""GPU-free, subprocess-free unit tests for `rust_eval_runner` & `promotion_gate` thin orchestration (refs #132).

Uses the locally replaceable `CommandExecutor` and `AsrBackfillFn` seams to cover:
  1. Normal execution (full `P1aRunSpec` CLI flag verification + paired multi-seed scheduling).
  2. Apple Metal 32 KiB shared-memory overflow fallback (strip `--asr-model`, retry, and `stock_py` ASR backfill).
  3. Unexpected non-zero exit codes raise `RuntimeError` explicitly without retry or swallowing.
  4. Thin `promotion_gate.evaluate_locked_e01_e10_rust` end-to-end orchestration through fake executor seam.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Sequence, Tuple
import unittest

RSI_DIR = Path(__file__).resolve().parent
EXP_DUPLEX_DIR = RSI_DIR.parent
for _p in (str(RSI_DIR), str(EXP_DUPLEX_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from p1a_run_spec import P1aRunSpec
from pareto_decision import PAIRED_LOCKED_EVAL_SEEDS
import promotion_gate as PG
from rust_eval_runner import (
    METAL_SHARED_MEM_ERROR_MARKER,
    CommandResult,
    RustEvalRunner,
    build_eval_p1a_command,
    is_metal_shared_mem_error,
    load_authoritative_run_spec,
    load_rust_run_spec_contract,
    run_rust_eval_p1a,
    select_canary_asr_mode,
    strip_asr_model_flag,
)


def _flag_value(cmd: Sequence[str], flag: str) -> str:
    idx = list(cmd).index(flag)
    return str(cmd[idx + 1])


class TestRustEvalRunnerSeam(unittest.TestCase):
    def test_normal_execution_consumes_p1a_run_spec_and_skips_py_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = P1aRunSpec(
                speak_mode="clause-audio",
                first_clause_max_chars=14,
                clause_max_chars=26,
                audio_temperature=0.35,
                audio_rep_penalty=1.25,
                audio_rep_window=48,
                text_rep_penalty=1.15,
                backend="metal",
                precision="f16",
                loop_depth=2,
                live_mic_conditioner=False,
            )
            recorded_cmds: List[List[str]] = []
            asr_calls: List[List[Tuple[str, Path]]] = []

            def fake_exec(cmd: Sequence[str]) -> CommandResult:
                recorded_cmds.append(list(cmd))
                preds_p = Path(_flag_value(cmd, "--output-preds"))
                preds_p.write_text(
                    json.dumps({"episode_id": "ep_01", "asr_transcript": "原生转写", "chunks": []}, ensure_ascii=False)
                    + "\n",
                    encoding="utf-8",
                )
                return CommandResult(returncode=0, stdout="ok", stderr="")

            def fake_asr(items: Sequence[Tuple[str, Path]]) -> Dict[str, str]:
                asr_calls.append(list(items))
                return {}

            runner = RustEvalRunner(
                binary=root / "bin" / "lfm3-duplex",
                asr_model_dir=root / "stock_lfm3",
                executor=fake_exec,
                asr_backfill=fake_asr,
                verbose=False,
            )
            info = runner.run_single_seed(
                root / "merged_model",
                root / "gates.safetensors",
                root / "data" / "test.jsonl",
                root / "out_normal",
                run_spec=spec,
                seed=20261225,
                run_asr=True,
                asr_mode="rust_with_fallback",
                sample_prefix="unit_arm",
            )

            self.assertEqual(len(recorded_cmds), 1)
            cmd = recorded_cmds[0]
            self.assertEqual(cmd[0], str(root / "bin" / "lfm3-duplex"))
            self.assertEqual(cmd[1], "eval-p1a")
            self.assertEqual(_flag_value(cmd, "--backend"), "metal")
            self.assertEqual(_flag_value(cmd, "--precision"), "f16")
            self.assertEqual(_flag_value(cmd, "--speak-mode"), "clause-audio")
            self.assertEqual(_flag_value(cmd, "--first-clause-max-chars"), "14")
            self.assertEqual(_flag_value(cmd, "--clause-max-chars"), "26")
            self.assertEqual(_flag_value(cmd, "--audio-temperature"), "0.35")
            self.assertEqual(_flag_value(cmd, "--audio-rep-penalty"), "1.25")
            self.assertEqual(_flag_value(cmd, "--audio-rep-window"), "48")
            self.assertEqual(_flag_value(cmd, "--text-rep-penalty"), "1.15")
            self.assertEqual(spec.first_clause_max_chars, 14)
            self.assertEqual(_flag_value(cmd, "--decision-base-url"), "http://127.0.0.1:3425")
            self.assertEqual(_flag_value(cmd, "--decision-model"), "devnas/spark-nv35/nemotron-3.5-decision-8b")
            self.assertEqual(_flag_value(cmd, "--tool-routing-mode"), "unified-pre-speak")
            self.assertEqual(_flag_value(cmd, "--escalation-model"), "auto/deepseek-flash")
            self.assertEqual(_flag_value(cmd, "--escalation-first-clause-timeout-ms"), "6000")
            self.assertEqual(_flag_value(cmd, "--escalation-total-timeout-ms"), "30000")
            self.assertEqual(_flag_value(cmd, "--escalation-max-chars"), "450")
            self.assertNotIn("--escalation-base-url", cmd)
            self.assertNotIn("--no-escalation-filler", cmd)
            self.assertNotIn("--bc-cooldown-chunks", cmd)
            self.assertEqual(_flag_value(cmd, "--seed"), "20261225")
            self.assertEqual(_flag_value(cmd, "--asr-model"), str(root / "stock_lfm3"))
            self.assertIn("--allow-experimental-loop", cmd)
            self.assertEqual(_flag_value(cmd, "--max-loop-passes"), "2")
            # Offline eval-p1a never passes live-mic flag
            self.assertNotIn("--no-live-mic-conditioner", cmd)

            self.assertEqual(asr_calls, [], "stock_py ASR backfill must not run when native Rust ASR succeeds")
            self.assertFalse(info["py_asr_fallback"])
            self.assertFalse(info["metal_32kib_fallback_triggered"])
            self.assertEqual(info["asr_backfilled_episodes"], 0)
            self.assertEqual(info["seed"], 20261225)

    def test_paired_multi_seed_scheduling_layout_and_prefixes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = P1aRunSpec(speak_mode="clause-audio", precision="f16")
            seen_seeds: List[int] = []
            seen_preds: List[Path] = []
            seen_prefixes: List[str] = []

            def fake_exec(cmd: Sequence[str]) -> CommandResult:
                seen_seeds.append(int(_flag_value(cmd, "--seed")))
                seen_preds.append(Path(_flag_value(cmd, "--output-preds")))
                seen_prefixes.append(_flag_value(cmd, "--sample-prefix"))
                return CommandResult(returncode=0)

            runner = RustEvalRunner(
                binary=root / "lfm3-duplex",
                asr_model_dir=root / "stock",
                executor=fake_exec,
                asr_backfill=lambda items: {},
                verbose=False,
            )
            results = runner.run_paired_seeds(
                root / "model",
                root / "gates.safetensors",
                root / "test.jsonl",
                root / "eval_out",
                PAIRED_LOCKED_EVAL_SEEDS,
                run_spec=spec,
                asr_mode="stock_py",
                sample_prefix="cand",
            )

            self.assertEqual(len(results), 3)
            self.assertEqual(tuple(seen_seeds), PAIRED_LOCKED_EVAL_SEEDS)
            self.assertEqual(seen_prefixes, ["cand", "cand_s1", "cand_s2"])
            self.assertEqual(seen_preds[0], root / "eval_out" / "preds.jsonl")
            self.assertEqual(seen_preds[1], root / "eval_out" / f"seed_{PAIRED_LOCKED_EVAL_SEEDS[1]}" / "preds.jsonl")
            self.assertEqual(seen_preds[2], root / "eval_out" / f"seed_{PAIRED_LOCKED_EVAL_SEEDS[2]}" / "preds.jsonl")
            for res in results:
                self.assertNotIn("--asr-model", res["command"])
                self.assertTrue(res["py_asr_fallback"])

            with self.assertRaises(ValueError):
                runner.run_paired_seeds(
                    root / "model",
                    root / "gates.safetensors",
                    root / "test.jsonl",
                    root / "eval_out",
                    (),
                    run_spec=spec,
                )

    def test_metal_32kib_shared_mem_error_strips_asr_retries_and_backfills_stock_py(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = P1aRunSpec(speak_mode="clause-audio", text_rep_penalty=1.12)
            spoken_wav = root / "spoken_e04.wav"
            spoken_wav.write_bytes(b"RIFF0000WAVE")
            silent_wav = root / "silent_e08.wav"
            silent_wav.write_bytes(b"RIFF0000WAVE")

            calls: List[List[str]] = []
            asr_inputs: List[List[Tuple[str, Path]]] = []

            def fake_exec(cmd: Sequence[str]) -> CommandResult:
                calls.append(list(cmd))
                if "--asr-model" in cmd:
                    return CommandResult(
                        returncode=101,
                        stdout="",
                        stderr=f"Metal kernel launch failed: {METAL_SHARED_MEM_ERROR_MARKER} (36864 > 32768 bytes)",
                    )
                # Retry without --asr-model writes preds.jsonl with empty asr_transcript
                preds_p = Path(_flag_value(cmd, "--output-preds"))
                rows = [
                    {
                        "episode_id": "test_E04_backchannel",
                        "decoded_audio_wav": str(spoken_wav),
                        "asr_transcript": "",
                        "chunks": [{"chunk_index": 0, "is_silent": False, "spoken_text": "嗯好的。"}],
                    },
                    {
                        "episode_id": "test_E08_idle_wait",
                        "decoded_audio_wav": str(silent_wav),
                        "asr_transcript": "",
                        "chunks": [{"chunk_index": 0, "is_silent": True, "spoken_text": ""}],
                    },
                ]
                preds_p.write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8",
                )
                return CommandResult(returncode=0, stdout="retry ok", stderr="")

            def fake_asr(items: Sequence[Tuple[str, Path]]) -> Dict[str, str]:
                asr_inputs.append(list(items))
                return {"test_E04_backchannel": "嗯好的。"}

            info = run_rust_eval_p1a(
                root / "model",
                root / "gates.safetensors",
                root / "test.jsonl",
                root / "out_fallback",
                run_spec=spec,
                seed=20270001,
                run_asr=True,
                asr_mode="rust_with_fallback",
                executor=fake_exec,
                asr_backfill=fake_asr,
                binary=root / "lfm3-duplex",
                asr_model_dir=root / "stock_lfm3",
                verbose=False,
            )

            self.assertEqual(len(calls), 2, "Must execute once with --asr-model then retry once without it")
            self.assertIn("--asr-model", calls[0])
            self.assertNotIn("--asr-model", calls[1])
            self.assertEqual(_flag_value(calls[1], "--speak-mode"), "clause-audio")
            self.assertEqual(_flag_value(calls[1], "--text-rep-penalty"), "1.12")

            # Backfill callback received ONLY the spoken episode (silent episode skipped)
            self.assertEqual(asr_inputs, [[("test_E04_backchannel", spoken_wav)]])
            self.assertTrue(info["py_asr_fallback"])
            self.assertTrue(info["metal_32kib_fallback_triggered"])
            self.assertEqual(info["asr_backfilled_episodes"], 1)

            # Verify preds.jsonl persisted the backfilled transcript cleanly
            persisted = [
                json.loads(line)
                for line in Path(info["preds_jsonl"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            by_id = {r["episode_id"]: r for r in persisted}
            self.assertEqual(by_id["test_E04_backchannel"]["asr_transcript"], "嗯好的。")
            self.assertEqual(by_id["test_E08_idle_wait"]["asr_transcript"], "")

    def test_unexpected_nonzero_exit_raises_explicitly_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            calls: List[List[str]] = []
            asr_called = False

            def fake_exec(cmd: Sequence[str]) -> CommandResult:
                calls.append(list(cmd))
                return CommandResult(
                    returncode=2,
                    stdout="loading gates...",
                    stderr="fatal: gates safetensors checksum mismatch",
                )

            def fake_asr(_items: Sequence[Tuple[str, Path]]) -> Dict[str, str]:
                nonlocal asr_called
                asr_called = True
                return {}

            with self.assertRaises(RuntimeError) as ctx:
                run_rust_eval_p1a(
                    root / "model",
                    root / "gates.safetensors",
                    root / "test.jsonl",
                    root / "out_err",
                    run_spec=P1aRunSpec(),
                    executor=fake_exec,
                    asr_backfill=fake_asr,
                    binary=root / "lfm3-duplex",
                    asr_model_dir=root / "stock_lfm3",
                    verbose=False,
                )

            self.assertEqual(len(calls), 1, "Non-Metal failure must NOT trigger silent retry")
            self.assertFalse(asr_called)
            err_msg = str(ctx.exception)
            self.assertIn("rc=2", err_msg)
            self.assertIn("checksum mismatch", err_msg)

            # If Metal fallback retry itself fails with non-zero rc, MUST still raise explicitly
            retry_calls: List[List[str]] = []

            def fake_exec_double_fail(cmd: Sequence[str]) -> CommandResult:
                retry_calls.append(list(cmd))
                if "--asr-model" in cmd:
                    return CommandResult(returncode=101, stderr=METAL_SHARED_MEM_ERROR_MARKER)
                return CommandResult(returncode=137, stderr="killed by OOM")

            with self.assertRaises(RuntimeError) as ctx2:
                run_rust_eval_p1a(
                    root / "model",
                    root / "gates.safetensors",
                    root / "test.jsonl",
                    root / "out_err2",
                    run_spec=P1aRunSpec(),
                    executor=fake_exec_double_fail,
                    asr_backfill=fake_asr,
                    binary=root / "lfm3-duplex",
                    asr_model_dir=root / "stock_lfm3",
                    verbose=False,
                )
            self.assertEqual(len(retry_calls), 2)
            self.assertIn("rc=137", str(ctx2.exception))
            self.assertIn("killed by OOM", str(ctx2.exception))

    def test_helpers_and_promotion_gate_thin_orchestration_seam(self) -> None:
        # 1. Pure helpers
        self.assertTrue(is_metal_shared_mem_error("err: Too much shared memory requested"))
        self.assertFalse(is_metal_shared_mem_error("err: out of memory"))
        stripped = strip_asr_model_flag(["bin", "eval-p1a", "--asr-model", "/m", "--seed", "7"])
        self.assertEqual(stripped, ["bin", "eval-p1a", "--seed", "7"])
        self.assertEqual(select_canary_asr_mode([{"chunks": [0] * 135}]), "rust_with_fallback")
        self.assertEqual(select_canary_asr_mode([{"chunks": [0] * 136}]), "stock_py")

        # 2. promotion_gate.py no longer imports subprocess directly (delegated to rust_eval_runner)
        pg_path = RSI_DIR / "promotion_gate.py"
        pg_tree = ast.parse(pg_path.read_text(encoding="utf-8"), filename=str(pg_path))
        for node in ast.walk(pg_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "subprocess", "promotion_gate.py should delegate subprocess to rust_eval_runner")

        # 3. End-to-end promotion_gate.evaluate_locked_e01_e10_rust over 3 paired seeds with fake command seam
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ood_dir = root / "ood"
            ood_dir.mkdir(parents=True, exist_ok=True)
            episodes = [
                {
                    "episode_id": "test_E08_idle_wait",
                    "family": "idle_wait",
                    "user_voice": "v1",
                    "audio_in_wav": "wavs/e08.wav",
                    "annotations": {"leading_silence_chunks": [0, 1, 2], "expected_eos_chunk": 2},
                    "chunks": [{"chunk_index": i, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}} for i in range(3)],
                },
                {
                    "episode_id": "test_E09_open_qa",
                    "family": "open_qa",
                    "user_voice": "v1",
                    "audio_in_wav": "wavs/e09.wav",
                    "annotations": {"leading_silence_chunks": [0], "user_active_chunks": [1], "expected_eos_chunk": 3},
                    "chunks": [
                        {"chunk_index": 0, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}},
                        {"chunk_index": 1, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}},
                        {"chunk_index": 2, "output": {"audio": {"kind": "spoken"}, "spoken_text": "可以洗。"}},
                        {"chunk_index": 3, "output": {"audio": {"kind": "silent"}, "spoken_text": ""}},
                    ],
                },
            ]
            (ood_dir / "test.jsonl").write_text(
                "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes),
                encoding="utf-8",
            )

            seen_cmds: List[List[str]] = []

            def fake_eval_exec(cmd: Sequence[str]) -> CommandResult:
                seen_cmds.append(list(cmd))
                preds_p = Path(_flag_value(cmd, "--output-preds"))
                sum_p = Path(_flag_value(cmd, "--summary-json"))
                ev_p = Path(_flag_value(cmd, "--events-json"))
                wav_p = Path(_flag_value(cmd, "--samples-dir")) / "e09.wav"
                wav_p.write_bytes(b"RIFF0000WAVE")
                preds = [
                    {
                        "episode_id": "test_E08_idle_wait",
                        "asr_transcript": "",
                        "chunks": [{"chunk_index": i, "is_silent": True, "spoken_text": "", "latency_ms": 10.0} for i in range(3)],
                    },
                    {
                        "episode_id": "test_E09_open_qa",
                        "decoded_audio_wav": str(wav_p),
                        "asr_transcript": "",
                        "chunks": [
                            {"chunk_index": 0, "is_silent": True, "spoken_text": "", "latency_ms": 10.0},
                            {"chunk_index": 1, "is_silent": True, "spoken_text": "", "latency_ms": 11.0},
                            {"chunk_index": 2, "is_silent": False, "spoken_text": "可以洗。", "latency_ms": 22.0},
                            {"chunk_index": 3, "is_silent": True, "spoken_text": "", "latency_ms": 12.0},
                        ],
                    },
                ]
                preds_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in preds), encoding="utf-8")
                sum_p.write_text(
                    json.dumps({"rtf_overall_mean": 0.12, "rtf_p95": 0.19, "ttfa_first_audio_ms_mean": 115.0}),
                    encoding="utf-8",
                )
                ev_p.write_text(
                    json.dumps(
                        {
                            "wall_seconds": 1.0,
                            "events_by_ep": {
                                "test_E08_idle_wait": [],
                                "test_E09_open_qa": [{"event": "SPEAK_ONSET", "chunk": 2, "ms": 320}],
                            },
                            "ttfas_by_ep": {},
                        }
                    ),
                    encoding="utf-8",
                )
                return CommandResult(returncode=0)

            rep = PG.evaluate_locked_e01_e10_rust(
                root / "model",
                root / "gates.safetensors",
                root / "gate_out",
                run_spec=P1aRunSpec(speak_mode="clause-audio", text_rep_penalty=1.1),
                arm_name="SeamTest",
                eval_seeds=PAIRED_LOCKED_EVAL_SEEDS,
                ood_eval_dir=ood_dir,
                v10_report_path=root / "missing_v10.json",
                executor=fake_eval_exec,
                asr_backfill=lambda items: {eid: "可以洗。" for eid, _ in items},
            )
            self.assertEqual(len(seen_cmds), 3)
            for cmd in seen_cmds:
                self.assertEqual(_flag_value(cmd, "--speak-mode"), "clause-audio")
                self.assertNotIn("--asr-model", cmd)
            self.assertTrue(rep["metrics"]["guardrail_pass"])
            self.assertEqual(rep["metrics"]["eval_seeds"], list(PAIRED_LOCKED_EVAL_SEEDS))
            self.assertAlmostEqual(rep["metrics"]["align_cer_mean"], 0.0, places=4)
            self.assertTrue((root / "gate_out" / "e01_e10_eval_report.json").is_file())

    def test_authoritative_defaults_and_adr0022_0023_flags_passthrough(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Default P1aRunSpec passes authoritative 12/28 (never stale 16/24) and auto backend
            cmd_default, _ = build_eval_p1a_command(
                root / "model",
                root / "gates.safetensors",
                root / "test.jsonl",
                root / "out_default",
                run_spec=P1aRunSpec(),
                binary=root / "lfm3-duplex",
            )
            self.assertEqual(_flag_value(cmd_default, "--backend"), "auto")
            self.assertEqual(_flag_value(cmd_default, "--first-clause-max-chars"), "12")
            self.assertEqual(_flag_value(cmd_default, "--clause-max-chars"), "28")
            self.assertEqual(_flag_value(cmd_default, "--seed"), "20261225")
            self.assertEqual(_flag_value(cmd_default, "--tool-routing-mode"), "unified-pre-speak")

            # All 10 ADR-0022/0023 overrides pass through run_rust_eval_p1a cleanly
            captured: List[List[str]] = []

            def fake_exec(cmd: Sequence[str]) -> CommandResult:
                captured.append(list(cmd))
                return CommandResult(returncode=0)

            info = run_rust_eval_p1a(
                root / "model",
                root / "gates.safetensors",
                root / "test.jsonl",
                root / "out_adr",
                run_asr=False,
                decision_base_url="http://127.0.0.1:4444",
                decision_model="off",
                tool_routing_mode="two-stage",
                escalation_base_url="http://127.0.0.1:5555/v1",
                escalation_model="off",
                escalation_first_clause_timeout_ms=4200,
                escalation_total_timeout_ms=18000,
                escalation_max_chars=300,
                no_escalation_filler=True,
                bc_cooldown_chunks=18,
                harness_profile="profiles/candidate_v1.json",
                executor=fake_exec,
                binary=root / "lfm3-duplex",
                verbose=False,
            )
            self.assertEqual(len(captured), 1)
            cmd = captured[0]
            self.assertEqual(_flag_value(cmd, "--decision-base-url"), "http://127.0.0.1:4444")
            self.assertEqual(_flag_value(cmd, "--decision-model"), "off")
            self.assertEqual(_flag_value(cmd, "--tool-routing-mode"), "two-stage")
            self.assertEqual(_flag_value(cmd, "--escalation-base-url"), "http://127.0.0.1:5555/v1")
            self.assertEqual(_flag_value(cmd, "--escalation-model"), "off")
            self.assertEqual(_flag_value(cmd, "--escalation-first-clause-timeout-ms"), "4200")
            self.assertEqual(_flag_value(cmd, "--escalation-total-timeout-ms"), "18000")
            self.assertEqual(_flag_value(cmd, "--escalation-max-chars"), "300")
            self.assertIn("--no-escalation-filler", cmd)
            self.assertEqual(_flag_value(cmd, "--bc-cooldown-chunks"), "18")
            self.assertEqual(_flag_value(cmd, "--harness-profile"), "profiles/candidate_v1.json")
            self.assertEqual(info["seed"], 20261225)

            # Contract loader falls back cleanly to locked snapshot when binary is absent
            contract = load_rust_run_spec_contract(binary=root / "nonexistent_bin")
            self.assertEqual(contract["defaults"]["first_clause_max_chars"], 12)
            self.assertEqual(contract["defaults"]["clause_max_chars"], 28)
            self.assertEqual(load_authoritative_run_spec(binary=root / "nonexistent_bin"), P1aRunSpec())


if __name__ == "__main__":
    unittest.main()
