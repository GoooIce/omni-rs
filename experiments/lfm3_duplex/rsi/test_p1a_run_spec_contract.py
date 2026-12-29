#!/usr/bin/env python3
"""Cross-language contract parity tests locking Rust `P1aRunSpec` and Python RSI adapter 1:1 (refs #148).

Verifies:
  1. Exact 1:1 field-name, default-value, enum, bound, and CLI-flag parity between Rust sources
     (`crates/lfm3-duplex/src/{p1a_run_spec,clause_audio,tool_router,model_escalation,p1a_gate}.rs`)
     and Python `experiments/lfm3_duplex/rsi/p1a_run_spec.py` (works offline without compiled binary).
  2. Live Rust CLI export (`lfm3-duplex run-spec-contract`) parity whenever a compiled binary exists
     in this checkout (`target/debug/lfm3-duplex` or `target/release/lfm3-duplex`), plus seam tests
     for `load_rust_run_spec_contract` / `load_authoritative_run_spec`.
  3. Rust doc comments in `p1a_run_spec.rs` match authoritative `12 / 28` defaults (no stale `16 / 24`).
  4. Backward compatibility for legacy `champion.json` (Round 0/11 & M3 without ADR-0022/0023 fields)
     and lossless round-trip persistence for new `champion.json` carrying all 22 Rust fields.
  5. Strict validation parity with Rust `P1aRunSpec::validate()`.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List

RSI_DIR = Path(__file__).resolve().parent
EXP_DUPLEX_DIR = RSI_DIR.parent
REPO_ROOT = RSI_DIR.parents[2]
DUPLEX_SRC = REPO_ROOT / "crates" / "lfm3-duplex" / "src"

for _p in (str(RSI_DIR), str(EXP_DUPLEX_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p1a_run_spec as PRS
from p1a_run_spec import (
    AUTHORITATIVE_CONTRACT,
    AUTHORITATIVE_CONTRACT_JSON,
    CLI_FLAGS,
    CONTRACT_FORMAT,
    CONTRACT_VERSION,
    RUST_RUN_SPEC_FIELDS,
    P1aRunSpec,
    validate_contract_dict,
)
from rust_eval_runner import (
    CommandResult,
    build_eval_p1a_command,
    load_authoritative_run_spec,
    load_rust_run_spec_contract,
)


def _parse_rust_str_const(src: str, name: str) -> str:
    m = re.search(rf'pub const {name}:\s*&str\s*=\s*"([^"]+)"\s*;', src)
    if m is None:
        raise AssertionError(f"Failed to parse Rust &str const {name}")
    return m.group(1)


def _parse_rust_int_const(src: str, name: str) -> int:
    m = re.search(rf"pub const {name}:\s*(?:u32|u64|usize)\s*=\s*([0-9_]+)\s*;", src)
    if m is None:
        raise AssertionError(f"Failed to parse Rust integer const {name}")
    return int(m.group(1).replace("_", ""))


def _parse_rust_float_const(src: str, name: str) -> float:
    m = re.search(rf"pub const {name}:\s*(?:f32|f64)\s*=\s*([0-9_]+(?:\.[0-9_]+)?)\s*;", src)
    if m is None:
        raise AssertionError(f"Failed to parse Rust float const {name}")
    return float(m.group(1).replace("_", ""))


def _extract_rust_struct_pub_fields(src: str, struct_name: str) -> List[str]:
    m = re.search(rf"pub struct {struct_name}\s*\{{(.*?)^\}}", src, re.S | re.M)
    if m is None:
        raise AssertionError(f"Failed to locate `pub struct {struct_name}` in Rust source")
    body = m.group(1)
    return re.findall(r"^\s*pub\s+([a-z0-9_]+)\s*:", body, re.M)


class TestP1aRunSpecCrossLanguageContract(unittest.TestCase):
    def test_rust_source_fields_defaults_bounds_and_doc_comments_parity(self) -> None:
        run_spec_rs = (DUPLEX_SRC / "p1a_run_spec.rs").read_text(encoding="utf-8")
        clause_rs = (DUPLEX_SRC / "clause_audio.rs").read_text(encoding="utf-8")
        router_rs = (DUPLEX_SRC / "tool_router.rs").read_text(encoding="utf-8")
        esc_rs = (DUPLEX_SRC / "model_escalation.rs").read_text(encoding="utf-8")
        gate_rs = (DUPLEX_SRC / "p1a_gate.rs").read_text(encoding="utf-8")

        # 1. Exact field list & order parity with `pub struct P1aRunSpec`
        rust_fields = _extract_rust_struct_pub_fields(run_spec_rs, "P1aRunSpec")
        self.assertEqual(len(rust_fields), 23)
        self.assertEqual(tuple(rust_fields), RUST_RUN_SPEC_FIELDS)
        self.assertEqual(tuple(P1aRunSpec().to_rust_dict().keys()), tuple(rust_fields))
        self.assertEqual(set(CLI_FLAGS.keys()), set(rust_fields))

        # 2. Contract format/version parity
        self.assertEqual(CONTRACT_FORMAT, _parse_rust_str_const(run_spec_rs, "P1A_RUN_SPEC_CONTRACT_FORMAT"))
        self.assertEqual(CONTRACT_VERSION, _parse_rust_int_const(run_spec_rs, "P1A_RUN_SPEC_CONTRACT_VERSION"))

        # 3. Authoritative default value parity across all 22 Rust fields
        expected_defaults: Dict[str, Any] = {
            "backend": "auto",
            "precision": "f16",
            "audio_temperature": _parse_rust_float_const(run_spec_rs, "DEFAULT_P1A_AUDIO_TEMPERATURE"),
            "audio_rep_penalty": _parse_rust_float_const(run_spec_rs, "DEFAULT_P1A_AUDIO_REP_PENALTY"),
            "audio_rep_window": _parse_rust_int_const(run_spec_rs, "DEFAULT_P1A_AUDIO_REP_WINDOW"),
            "text_rep_penalty": _parse_rust_float_const(run_spec_rs, "DEFAULT_P1A_TEXT_REP_PENALTY"),
            "speak_mode": "interleaved",
            "first_clause_max_chars": _parse_rust_int_const(clause_rs, "DEFAULT_FIRST_CLAUSE_MAX_CHARS"),
            "clause_max_chars": _parse_rust_int_const(clause_rs, "DEFAULT_CLAUSE_MAX_CHARS"),
            "seed": _parse_rust_int_const(run_spec_rs, "DEFAULT_P1A_SEED"),
            "allow_experimental_loop": False,
            "max_loop_passes": _parse_rust_int_const(run_spec_rs, "DEFAULT_P1A_MAX_LOOP_PASSES"),
            "decision_base_url": _parse_rust_str_const(router_rs, "DEFAULT_DECISION_BASE_URL"),
            "decision_model": _parse_rust_str_const(router_rs, "DEFAULT_DECISION_MODEL"),
            "tool_routing_mode": "unified-pre-speak",
            "escalation_base_url": None,
            "escalation_model": _parse_rust_str_const(esc_rs, "DEFAULT_ESCALATION_MODEL"),
            "escalation_first_clause_timeout_ms": _parse_rust_int_const(
                esc_rs, "DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS"
            ),
            "escalation_total_timeout_ms": _parse_rust_int_const(esc_rs, "DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS"),
            "escalation_max_chars": _parse_rust_int_const(esc_rs, "DEFAULT_ESCALATION_MAX_CHARS"),
            "no_escalation_filler": False,
            "bc_cooldown_chunks": None,
            "harness_profile": None,
        }
        self.assertEqual(AUTHORITATIVE_CONTRACT["defaults"], expected_defaults)
        self.assertEqual(P1aRunSpec().to_rust_dict(), expected_defaults)

        # Explicitly guard against the historical 16/24 drift
        self.assertEqual(expected_defaults["first_clause_max_chars"], 12)
        self.assertEqual(expected_defaults["clause_max_chars"], 28)
        self.assertEqual(PRS.DEFAULT_FIRST_CLAUSE_MAX_CHARS, 12)
        self.assertEqual(PRS.DEFAULT_CLAUSE_MAX_CHARS, 28)
        self.assertEqual(PRS.DEFAULT_BACKEND, "auto")

        # 4. Bounds & backchannel cooldown policy parity
        bounds = AUTHORITATIVE_CONTRACT["bounds"]
        self.assertAlmostEqual(
            bounds["audio_temperature"]["min"],
            _parse_rust_float_const(run_spec_rs, "MIN_P1A_AUDIO_TEMPERATURE"),
        )
        self.assertAlmostEqual(
            bounds["audio_temperature"]["max"],
            _parse_rust_float_const(run_spec_rs, "MAX_P1A_AUDIO_TEMPERATURE"),
        )
        self.assertAlmostEqual(
            bounds["audio_rep_penalty"]["min"],
            _parse_rust_float_const(run_spec_rs, "MIN_P1A_REP_PENALTY"),
        )
        self.assertAlmostEqual(
            bounds["audio_rep_penalty"]["max"],
            _parse_rust_float_const(run_spec_rs, "MAX_P1A_REP_PENALTY"),
        )
        self.assertEqual(
            bounds["audio_rep_window"]["min"],
            _parse_rust_int_const(run_spec_rs, "MIN_P1A_AUDIO_REP_WINDOW"),
        )
        self.assertEqual(
            bounds["audio_rep_window"]["max"],
            _parse_rust_int_const(run_spec_rs, "MAX_P1A_AUDIO_REP_WINDOW"),
        )
        self.assertEqual(
            bounds["first_clause_max_chars"]["min"],
            _parse_rust_int_const(clause_rs, "MIN_FIRST_CLAUSE_MAX_CHARS"),
        )
        self.assertEqual(
            bounds["first_clause_max_chars"]["max"],
            _parse_rust_int_const(clause_rs, "MAX_CLAUSE_MAX_CHARS"),
        )
        self.assertEqual(
            bounds["clause_max_chars"]["min"],
            _parse_rust_int_const(clause_rs, "MIN_CLAUSE_MAX_CHARS"),
        )
        self.assertEqual(
            bounds["clause_max_chars"]["max"],
            _parse_rust_int_const(clause_rs, "MAX_CLAUSE_MAX_CHARS"),
        )
        self.assertEqual(
            bounds["escalation_first_clause_timeout_ms_min"],
            _parse_rust_int_const(run_spec_rs, "MIN_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS"),
        )
        self.assertEqual(
            bounds["escalation_max_chars_min"],
            _parse_rust_int_const(run_spec_rs, "MIN_ESCALATION_MAX_CHARS"),
        )
        self.assertEqual(
            bounds["bc_cooldown_chunks"]["max"],
            _parse_rust_int_const(gate_rs, "MAX_BC_COOLDOWN_CHUNKS"),
        )
        self.assertEqual(
            bounds["bc_cooldown_chunks"]["offline_default"],
            _parse_rust_int_const(gate_rs, "DEFAULT_OFFLINE_BC_COOLDOWN_CHUNKS"),
        )
        self.assertEqual(
            bounds["bc_cooldown_chunks"]["live_default"],
            _parse_rust_int_const(gate_rs, "DEFAULT_LIVE_BC_COOLDOWN_CHUNKS"),
        )

        # 5. Stale Rust doc comments (`default: 16` / `default: 24`) must stay fixed
        self.assertNotIn("first clause in `clause-audio` mode (default: 16)", run_spec_rs)
        self.assertNotIn("subsequent clauses in `clause-audio` mode (default: 24)", run_spec_rs)
        self.assertIn("first clause in `clause-audio` mode (default: 12)", run_spec_rs)
        self.assertIn("subsequent clauses in `clause-audio` mode (default: 28)", run_spec_rs)

        # 6. `p1a_run_spec.py` must derive all DEFAULT_* from AUTHORITATIVE_CONTRACT (no hand-copied 16/24 literals)
        py_src = (RSI_DIR / "p1a_run_spec.py").read_text(encoding="utf-8")
        tree = ast.parse(py_src, filename="p1a_run_spec.py")
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name = node.target.id
                if name.startswith("DEFAULT_") and name not in ("DEFAULT_LIVE_MIC_CONDITIONER",):
                    self.assertFalse(
                        isinstance(node.value, ast.Constant),
                        f"{name} must be derived from AUTHORITATIVE_CONTRACT, not a hand-copied literal",
                    )

    def test_live_rust_cli_export_matches_python_snapshot_when_binary_present(self) -> None:
        candidates = [
            REPO_ROOT / "target" / "debug" / "lfm3-duplex",
            REPO_ROOT / "target" / "release" / "lfm3-duplex",
        ]
        existing = [p for p in candidates if p.is_file()]
        for binary in existing:
            proc = subprocess.run(
                [str(binary), "run-spec-contract"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"{binary} run-spec-contract failed: {proc.stderr}",
            )
            exported = json.loads(proc.stdout)
            self.assertEqual(exported, AUTHORITATIVE_CONTRACT)
            self.assertEqual(proc.stdout.strip(), AUTHORITATIVE_CONTRACT_JSON.strip())
            self.assertEqual(P1aRunSpec.from_contract_json(proc.stdout), P1aRunSpec())
            self.assertEqual(load_authoritative_run_spec(binary=binary, allow_snapshot_fallback=False), P1aRunSpec())

    def test_contract_loader_seam_and_drift_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "lfm3-duplex"

            # Valid CLI output parses cleanly
            spec = load_authoritative_run_spec(
                binary=fake_bin,
                executor=lambda cmd: CommandResult(returncode=0, stdout=AUTHORITATIVE_CONTRACT_JSON),
            )
            self.assertEqual(spec, P1aRunSpec())

            # Missing field in Rust export immediately fails validation
            drifted_missing = json.loads(AUTHORITATIVE_CONTRACT_JSON)
            del drifted_missing["defaults"]["bc_cooldown_chunks"]
            del drifted_missing["cli_flags"]["bc_cooldown_chunks"]
            with self.assertRaises(ValueError):
                validate_contract_dict(drifted_missing)
            with self.assertRaises(ValueError):
                load_rust_run_spec_contract(
                    binary=fake_bin,
                    executor=lambda cmd: CommandResult(returncode=0, stdout=json.dumps(drifted_missing)),
                )

            # Extra field in Rust export immediately fails validation
            drifted_extra = json.loads(AUTHORITATIVE_CONTRACT_JSON)
            drifted_extra["defaults"]["new_untracked_knob"] = 42
            drifted_extra["cli_flags"]["new_untracked_knob"] = "--new-untracked-knob"
            with self.assertRaises(ValueError):
                validate_contract_dict(drifted_extra)

            # Non-zero CLI exit raises RuntimeError
            with self.assertRaises(RuntimeError):
                load_rust_run_spec_contract(
                    binary=fake_bin,
                    executor=lambda cmd: CommandResult(returncode=2, stderr="boom"),
                )

            # Absent binary with allow_snapshot_fallback=False raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                load_rust_run_spec_contract(binary=fake_bin, allow_snapshot_fallback=False)

    def test_legacy_champion_compat_and_new_champion_lossless_roundtrip(self) -> None:
        # 1. Legacy Round 11 champion missing speak_mode + all 10 ADR-0022/0023 fields
        legacy_r11 = {
            "schema_version": 1,
            "round_id": 11,
            "label": "Round11_RSI_GatesOnly_Promoted",
        }
        parsed_r11 = P1aRunSpec.from_champion_dict(legacy_r11)
        self.assertEqual(parsed_r11, P1aRunSpec())
        self.assertEqual(parsed_r11.first_clause_max_chars, 12)
        self.assertEqual(parsed_r11.clause_max_chars, 28)
        self.assertEqual(parsed_r11.backend, "auto")

        # 2. Legacy M3 champion with explicit 16/24 preserved, missing 10 ADR-0022/0023 fields filled from contract
        legacy_m3 = {
            "schema_version": 2,
            "round_id": 19,
            "label": "V19_M3_Legacy",
            "inference_defaults": {
                "speak_mode": "clause-audio",
                "first_clause_max_chars": 16,
                "clause_max_chars": 24,
                "audio_temperature": 0.4,
                "audio_rep_penalty": 1.2,
                "audio_rep_window": 64,
                "text_rep_penalty": 1.1,
                "backend": "metal",
                "precision": "f16",
                "loop_depth": 2,
                "live_mic_conditioner": False,
            },
        }
        parsed_m3 = P1aRunSpec.from_champion_dict(legacy_m3)
        self.assertEqual(parsed_m3.first_clause_max_chars, 16)
        self.assertEqual(parsed_m3.clause_max_chars, 24)
        self.assertEqual(parsed_m3.backend, "metal")
        self.assertTrue(parsed_m3.allow_experimental_loop)
        self.assertEqual(parsed_m3.max_loop_passes, 2)
        self.assertEqual(parsed_m3.loop_depth, 2)
        self.assertFalse(parsed_m3.live_mic_conditioner)
        # Missing ADR-0022/0023 fields populated from authoritative defaults
        self.assertEqual(parsed_m3.decision_base_url, "http://127.0.0.1:3425")
        self.assertEqual(parsed_m3.decision_model, "devnas/spark-nv35/nemotron-3.5-decision-8b")
        self.assertEqual(parsed_m3.tool_routing_mode, "unified-pre-speak")
        self.assertIsNone(parsed_m3.escalation_base_url)
        self.assertEqual(parsed_m3.escalation_model, "auto/deepseek-flash")
        self.assertEqual(parsed_m3.escalation_first_clause_timeout_ms, 6000)
        self.assertEqual(parsed_m3.escalation_total_timeout_ms, 30000)
        self.assertEqual(parsed_m3.escalation_max_chars, 450)
        self.assertFalse(parsed_m3.no_escalation_filler)
        self.assertIsNone(parsed_m3.bc_cooldown_chunks)
        self.assertIsNone(parsed_m3.harness_profile)

        # 3. Full new champion with all 23 Rust fields + adapter fields round-trips losslessly through JSON
        full_spec = P1aRunSpec(
            backend="cpu",
            precision="f32",
            audio_temperature=0.55,
            audio_rep_penalty=1.35,
            audio_rep_window=96,
            text_rep_penalty=1.15,
            speak_mode="clause-audio",
            first_clause_max_chars=14,
            clause_max_chars=30,
            seed=42,
            allow_experimental_loop=True,
            max_loop_passes=3,
            decision_base_url="http://127.0.0.1:4444",
            decision_model="devnas/spark-thx02/THX-02",
            tool_routing_mode="post-arbitrate",
            escalation_base_url="http://127.0.0.1:5555/v1",
            escalation_model="off",
            escalation_first_clause_timeout_ms=4500,
            escalation_total_timeout_ms=20000,
            escalation_max_chars=320,
            no_escalation_filler=True,
            bc_cooldown_chunks=20,
            harness_profile="profiles/candidate_harness.json",
            live_mic_conditioner=False,
        )
        champ_payload = {
            "schema_version": 3,
            "round_id": 20,
            "label": "Full_Contract_Roundtrip",
            "inference_defaults": full_spec.to_champion_inference_defaults(),
        }
        reloaded = P1aRunSpec.from_champion_dict(json.loads(json.dumps(champ_payload)))
        self.assertEqual(reloaded, full_spec)
        self.assertEqual(set(full_spec.to_rust_dict().keys()), set(RUST_RUN_SPEC_FIELDS))
        self.assertEqual(P1aRunSpec.from_rust_dict(full_spec.to_rust_dict()).to_rust_dict(), full_spec.to_rust_dict())

    def test_validation_matches_rust_bounds_and_eval_cli_preserves_12_28(self) -> None:
        invalid_kwargs_list: List[Dict[str, Any]] = [
            {"audio_temperature": float("nan")},
            {"audio_temperature": 2.01},
            {"audio_rep_penalty": 0.99},
            {"audio_rep_penalty": 10.1},
            {"audio_rep_window": 0},
            {"audio_rep_window": 4097},
            {"text_rep_penalty": 0.99},
            {"first_clause_max_chars": 5},
            {"first_clause_max_chars": 257},
            {"clause_max_chars": 7},
            {"clause_max_chars": 257},
            {"tool_routing_mode": "unknown-mode"},
            {"escalation_first_clause_timeout_ms": 99},
            {"escalation_first_clause_timeout_ms": 5000, "escalation_total_timeout_ms": 4999},
            {"escalation_max_chars": 31},
            {"bc_cooldown_chunks": -1},
            {"bc_cooldown_chunks": 601},
            {"allow_experimental_loop": True, "max_loop_passes": 1},
            {"allow_experimental_loop": True, "max_loop_passes": 3, "loop_depth": 2},
        ]
        for bad in invalid_kwargs_list:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad}"):
                P1aRunSpec(**bad)

        # Eval CLI never silently overrides 12/28 with stale 16/24
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cmd, _ = build_eval_p1a_command(
                root / "m",
                root / "g.safetensors",
                root / "test.jsonl",
                root / "out",
                run_spec=P1aRunSpec(),
                binary=root / "lfm3-duplex",
            )
            self.assertEqual(cmd[cmd.index("--first-clause-max-chars") + 1], "12")
            self.assertEqual(cmd[cmd.index("--clause-max-chars") + 1], "28")


if __name__ == "__main__":
    unittest.main()
