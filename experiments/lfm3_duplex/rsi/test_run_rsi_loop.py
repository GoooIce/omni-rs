#!/usr/bin/env python3
"""Zero-GPU end-to-end orchestration regression tests for `run_rsi_loop` (refs #147).

Uses fake training/eval adapters + real `evaluate_acoustic_promotion_gate`, real
`load_historical_baselines`, real `evaluate_pareto_promotion`, and real disk/ledger
persistence in a temporary directory. Zero network, zero subprocess, zero GPU/torch,
and 100% compatible with both bare stdlib Python 3.11 and numpy-enabled Python.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Callable, Dict, Optional

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from harness_ppc import (
    DECISION_KEEP_BASE,
    compute_harness_fingerprint,
    default_execution_harness_snapshot,
    load_harness_snapshot_from_file,
    snapshot_to_rust_overlay,
)
from pareto_decision import (
    BARGE_IN_SCORER_VERSION,
    DECISION_PENDING_HUMAN_SIGNOFF,
    DECISION_PROMOTED,
    DECISION_ROLLED_BACK,
    PAIRED_LOCKED_EVAL_SEEDS,
    derive_canary_eval_seeds,
)
from promotion_gate import compute_blind_composite
from rsi_ledger import (
    DEFAULT_TEXT_REPETITION_PENALTY,
    RELEASE_BINARY,
    approve_pending_signoff,
    init_round0_champion,
    list_pending_signoffs,
    load_champion,
    load_historical_baselines,
    read_ledger,
    reject_pending_signoff,
    resolve_round_mode,
    save_champion,
)
from run_rsi_loop import (
    HARNESS_REPLAY_FORMAT,
    RsiLoopAdapters,
    main as rsi_cli_main,
    run_replay_harness_cli,
    run_single_round,
)
from test_acoustic_gate import _synth_clean_multiclause, _write_wav


def _make_blind_metrics(
    *,
    samples_dir: Path,
    align_cer: float = 0.28,
    all10_cer: float = 0.24,
    tts5_cer: float = 0.18,
    silence_f1: float = 0.9100,
    bc_hits: int = 3,
) -> Dict[str, Any]:
    e01 = {
        "guardrail_pass": True,
        "voiced_active": 7,
        "voiced_total": 7,
        "silence_f1": silence_f1,
        "idle_wait_false_speak_rate": 0.0,
        "side_talk_win_false_speak_rate": 0.0,
        "e05_legit_asst_recall": 0.50,
        "bc_span_hits": bc_hits,
        "bc_span_total": 4,
        "bc_overtalk": 0,
        "barge_in_yield_ms_p95": 160.0,
        "align_cer_mean": align_cer,
        "rtf_p95": 0.24,
        "eval_seed": PAIRED_LOCKED_EVAL_SEEDS[0],
        "eval_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
        "asr_mode": "stock_py",
        "text_repetition_penalty": DEFAULT_TEXT_REPETITION_PENALTY,
        "samples_dir": str(samples_dir),
    }
    aux = {
        "text_qa_passed": 7,
        "text_qa_total": 7,
        "e09_asr_cer": 0.15,
        "human3_asr_cer_mean": 0.32,
        "all10_align_cer": all10_cer,
        "tts5_align_cer": tts5_cer,
        "gibberish_count": 0,
        "ood7_rule_on_topic": 6,
        "human3_rule_on_topic": 3,
        "eval_seeds": list(PAIRED_LOCKED_EVAL_SEEDS),
        "agg_mode": "per_item_median",
        "text_repetition_penalty": DEFAULT_TEXT_REPETITION_PENALTY,
    }
    return {
        "e01_e10": e01,
        "aux": aux,
        "blind_composite": compute_blind_composite(e01, aux),
    }


def _make_canary_report(
    out_dir: Path,
    eval_seeds: tuple[int, ...],
    *,
    timing_score: float = 0.88,
    semantic_score: float = 0.68,
    composite_canary: float = 0.76,
    early_onset_count: int = 2,
    n_wav_items: int = 8,
) -> Dict[str, Any]:
    wav_dir = out_dir / "pred_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    clean_pcm = _synth_clean_multiclause(sr=16000)
    per_ep = []
    for i in range(n_wav_items):
        eid = f"can_{i:02d}"
        wp = _write_wav(wav_dir / f"{eid}.wav", clean_pcm, sr=16000)
        per_ep.append({
            "episode_id": eid,
            "rsi_family": "multi_constraint_qa" if i % 2 == 0 else "long_narrative_bc",
            "topic": f"topic_{i}",
            "assistant_text": "今天我们来测试全双工韵律连续性。",
            "decoded_audio_wav": str(wp),
            "timing_score": timing_score,
            "semantic": {"semantic_score": semantic_score, "judge_backend": "auto/deepseek-v4.1-flash"},
        })
    metrics = {
        "timing_score": timing_score,
        "semantic_score": semantic_score,
        "align_cer_mean": 0.25,
        "early_onset_count": early_onset_count,
        "composite_canary": composite_canary,
        "dominant_judge_backend": "auto/deepseek-v4.1-flash",
        "semantic_score_comparable": True,
        "judge_drift_warnings": [],
        "barge_in_scorer_version": BARGE_IN_SCORER_VERSION,
        "agg_mode": "per_item_median",
        "text_repetition_penalty": DEFAULT_TEXT_REPETITION_PENALTY,
        "eval_seed": int(eval_seeds[0]),
        "eval_seeds": list(eval_seeds),
        "samples_dir": str(wav_dir),
    }
    return {"metrics": metrics, "per_episode": per_ep}


def _ok_thx02_transport(url: str, payload: Dict[str, Any], timeout_s: float):
    return (
        200,
        {
            "model": "THX-02",
            "latency_ms": 14.0,
            "answers": {
                "continuity_choice": {"choice": "opt_1", "probabilities": {"opt_1": 0.62, "opt_2": 0.38}},
                "naturalness_choice": {"choice": "opt_1", "probabilities": {"opt_1": 0.60, "opt_2": 0.40}},
                "opt_1_continuity": {"score": 3.4},
                "opt_2_continuity": {"score": 3.1},
                "opt_1_naturalness": {"score": 3.3},
                "opt_2_naturalness": {"score": 3.1},
            },
        },
        14.0,
    )


def _failing_thx02_transport(url: str, payload: Dict[str, Any], timeout_s: float):
    raise RuntimeError("THX-02 service unreachable")


class _DummyClient:
    available = False


class TestRunRsiLoopClosedGates(unittest.TestCase):
    def _setup_workspace(
        self,
        root: Path,
        *,
        champ_e01_wav_count: int = 2,
        champ_align_cer: float = 0.28,
        champ_all10_cer: float = 0.24,
        champ_silence_f1: float = 0.9100,
    ) -> Dict[str, Path]:
        rsi_root = root / "rsi_engine"
        r0_merged = root / "baseline_v14c_merged"
        r0_merged.mkdir(parents=True, exist_ok=True)
        (r0_merged / "model.safetensors").write_bytes(b"R0_BASE_WEIGHTS" * 64)
        r0_gates = root / "baseline_gates.safetensors"
        r0_gates.write_bytes(b"R0_GATES")
        r0_ckpt = root / "baseline_ckpt"
        r0_ckpt.mkdir(parents=True, exist_ok=True)

        champ_wav_dir = rsi_root / "rounds" / "round_00_baseline" / "eval_e01_e10" / "pred_wavs"
        clean_pcm = _synth_clean_multiclause(sr=16000)
        for i in range(champ_e01_wav_count):
            _write_wav(champ_wav_dir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)

        blind0 = _make_blind_metrics(
            samples_dir=champ_wav_dir,
            align_cer=champ_align_cer,
            all10_cer=champ_all10_cer,
            silence_f1=champ_silence_f1,
        )
        init_round0_champion(
            blind0,
            rsi_root=rsi_root,
            merged_model_dir=r0_merged,
            gates_path=r0_gates,
            ckpt_dir=r0_ckpt,
        )
        return {
            "rsi_root": rsi_root,
            "r0_merged": r0_merged,
            "r0_gates": r0_gates,
            "r0_ckpt": r0_ckpt,
            "champ_wav_dir": champ_wav_dir,
        }

    def _build_adapters(
        self,
        *,
        cand_e01_builder: Callable[[Path], Dict[str, Any]],
        cand_aux_metrics: Dict[str, Any],
        champ_canary_kwargs: Optional[Dict[str, Any]] = None,
        cand_canary_kwargs: Optional[Dict[str, Any]] = None,
        thx02_transport: Optional[Callable[..., Any]] = _ok_thx02_transport,
        eval_acoustic_override: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> RsiLoopAdapters:
        ch_can_kw = dict(champ_canary_kwargs or {})
        ca_can_kw = dict(cand_canary_kwargs or {"timing_score": 0.93, "semantic_score": 0.78, "composite_canary": 0.82, "early_onset_count": 1})

        def build_canary(out_dir: Path, **kw: Any) -> Dict[str, Any]:
            out_dir.mkdir(parents=True, exist_ok=True)
            return {
                "dataset_dir": str(out_dir),
                "test_jsonl": str(out_dir / "test.jsonl"),
                "canary_norm_texts": [],
            }

        def eval_canary(model_dir: Path, gates_path: Path, canary_meta: Dict[str, Any], out_dir: Path, **kw: Any) -> Dict[str, Any]:
            seeds = tuple(kw["eval_seeds"])
            arm_name = str(kw.get("arm_name", ""))
            use_kw = ca_can_kw if "Cand" in arm_name else ch_can_kw
            return _make_canary_report(out_dir, seeds, **use_kw)

        def run_sim(model_dir: Path, gates_path: Path, out_dir: Path, **kw: Any) -> Dict[str, Any]:
            out_dir.mkdir(parents=True, exist_ok=True)
            return {"episodes": []}

        def judge_sim(sim_manifest: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
            mode = str(kw.get("mode", "full"))
            if mode == "gates-only":
                phases = {"phase_a": False, "phase_b": False, "phase_c": True, "routing_reason": "gates-only"}
            else:
                phases = {"phase_a": True, "phase_b": True, "phase_c": True, "routing_reason": f"{mode}"}
            return {
                "summary": {"composite_4axis": 0.72},
                "failure_clusters": [
                    {"cluster_id": "multi_constraint_semantic_drop", "axis": "axis2_semantics", "count": 2, "severity": 0.6}
                ],
                "phases_to_trigger": phases,
            }

        def synth_backbone(out_dir: Path, **kw: Any) -> Dict[str, Any]:
            out_dir.mkdir(parents=True, exist_ok=True)
            return {"count": 12, "long_context_count": 4, "long_context_share": 0.33}

        def synth_timing(out_dir: Path, **kw: Any) -> Dict[str, Any]:
            out_dir.mkdir(parents=True, exist_ok=True)
            return {"count": 8}

        def train_phase_ab(champ_ckpt: Path, backbone_meta: Dict[str, Any], out_dir: Path, **kw: Any) -> Dict[str, Any]:
            best = out_dir / "best"
            best.mkdir(parents=True, exist_ok=True)
            (best / "v13_config.json").write_text("{}", encoding="utf-8")
            return {"best_ckpt_dir": str(best)}

        def export_merged(ckpt_dir: Path, out_dir: Path) -> Dict[str, Any]:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "model.safetensors").write_bytes(b"CAND_WEIGHTS" * 128)
            return {"merged_model_dir": str(out_dir)}

        def train_phase_c(ckpt_dir: Path, timing_meta: Any, out_dir: Path, **kw: Any) -> Dict[str, Any]:
            out_dir.mkdir(parents=True, exist_ok=True)
            gp = out_dir / "candidate_p1a_gates_v2_postproj.safetensors"
            gp.write_bytes(b"CAND_GATES")
            return {"gates_path": str(gp)}

        def eval_e01(model_dir: Path, gates_path: Path, out_dir: Path, **kw: Any) -> Dict[str, Any]:
            return {"metrics": cand_e01_builder(out_dir)}

        def eval_aux(ckpt_dir: Path, out_dir: Path, **kw: Any) -> Dict[str, Any]:
            return {"metrics": dict(cand_aux_metrics)}

        return RsiLoopAdapters(
            build_canary=build_canary,
            eval_canary=eval_canary,
            run_sim=run_sim,
            judge_sim=judge_sim,
            synth_backbone=synth_backbone,
            synth_timing=synth_timing,
            train_phase_ab=train_phase_ab,
            export_merged=export_merged,
            train_phase_c=train_phase_c,
            eval_e01=eval_e01,
            eval_aux=eval_aux,
            eval_acoustic_gate=eval_acoustic_override,
            thx02_transport=thx02_transport,
            check_disk_space_fn=lambda **kw: 100.0,
        )

    def test_acoustic_dsp_failure_rolls_back_and_cleans_candidate_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root)
            rsi_root = ws["rsi_root"]
            champ_before = load_champion(rsi_root)
            assert champ_before is not None

            def cand_e01_clipped(out_dir: Path) -> Dict[str, Any]:
                wdir = out_dir / "pred_wavs"
                bad_pcm = _synth_clean_multiclause(sr=16000, digital_zero_pauses=True)
                for idx in range(2000, 2020):
                    bad_pcm[idx] = 0.995  # triggers DSP clipping + zero_gap hard guardrail failure!
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", bad_pcm, sr=16000)
                return _make_blind_metrics(samples_dir=wdir, align_cer=0.22, all10_cer=0.20, bc_hits=4)["e01_e10"]

            cand_aux = _make_blind_metrics(samples_dir=root, align_cer=0.22, all10_cer=0.20)["aux"]
            adapters = self._build_adapters(cand_e01_builder=cand_e01_clipped, cand_aux_metrics=cand_aux)

            entry = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="full",
                adapters=adapters,
            )

            self.assertEqual(entry["decision"], DECISION_ROLLED_BACK)
            self.assertTrue(entry["acoustic_gate"]["evaluated"])
            self.assertFalse(entry["acoustic_gate"]["passed"])
            self.assertFalse(entry["acoustic_gate"]["dsp_passed"])
            self.assertEqual(entry["human_signoff"]["status"], "BLOCKED_BY_ROLLBACK")
            # Champion untouched & candidate weights cleaned up
            self.assertEqual(load_champion(rsi_root), champ_before)
            self.assertTrue((ws["r0_merged"] / "model.safetensors").is_file())
            self.assertFalse((rsi_root / "rounds" / "round_01" / "candidate_merged_model" / "model.safetensors").exists())

    def test_acoustic_non_comparable_blocks_auto_promotion_even_in_gates_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root)
            rsi_root = ws["rsi_root"]
            champ_before = load_champion(rsi_root)

            def cand_e01_clean(out_dir: Path) -> Dict[str, Any]:
                wdir = out_dir / "pred_wavs"
                clean_pcm = _synth_clean_multiclause(sr=16000)
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                return _make_blind_metrics(samples_dir=wdir, align_cer=0.22, all10_cer=0.20, bc_hits=4)["e01_e10"]

            cand_aux = _make_blind_metrics(samples_dir=root, align_cer=0.22, all10_cer=0.20)["aux"]
            adapters = self._build_adapters(
                cand_e01_builder=cand_e01_clean,
                cand_aux_metrics=cand_aux,
                thx02_transport=_failing_thx02_transport,
            )

            entry = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="gates-only",
                adapters=adapters,
            )
            self.assertEqual(entry["decision"], DECISION_ROLLED_BACK)
            self.assertTrue(entry["acoustic_gate"]["evaluated"])
            self.assertFalse(entry["acoustic_gate"]["comparable"])
            self.assertFalse(entry["acoustic_gate"]["passed"])
            self.assertEqual(entry["acoustic_gate"]["thx02_status"], "unavailable")
            self.assertEqual(load_champion(rsi_root), champ_before)

    def test_missing_acoustic_wavs_honestly_blocks_auto_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root, champ_e01_wav_count=0)
            rsi_root = ws["rsi_root"]
            champ_before = load_champion(rsi_root)

            def cand_e01_no_wavs(out_dir: Path) -> Dict[str, Any]:
                wdir = out_dir / "pred_wavs"
                wdir.mkdir(parents=True, exist_ok=True)
                return _make_blind_metrics(samples_dir=wdir, align_cer=0.20, all10_cer=0.18, bc_hits=4)["e01_e10"]

            cand_aux = _make_blind_metrics(samples_dir=root, align_cer=0.20, all10_cer=0.18)["aux"]
            adapters = self._build_adapters(
                cand_e01_builder=cand_e01_no_wavs,
                cand_aux_metrics=cand_aux,
                champ_canary_kwargs={"n_wav_items": 0},
                cand_canary_kwargs={"n_wav_items": 0, "timing_score": 0.96, "composite_canary": 0.85, "early_onset_count": 0},
            )

            entry = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="gates-only",
                adapters=adapters,
            )
            self.assertEqual(entry["decision"], DECISION_ROLLED_BACK)
            self.assertTrue(entry["acoustic_gate"]["evaluated"])
            self.assertFalse(entry["acoustic_gate"]["passed"])
            self.assertFalse(entry["acoustic_gate"]["comparable"])
            self.assertEqual(load_champion(rsi_root), champ_before)

    def test_historical_baseline_regression_blocks_creeping_drift_in_loop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Round 0 historical anchor has all10_align_cer = 0.2400
            ws = self._setup_workspace(root, champ_all10_cer=0.2400)
            rsi_root = ws["rsi_root"]

            # Simulate active champion that already drifted +0.015 (all10_align_cer = 0.2550)
            champ = load_champion(rsi_root)
            assert champ is not None
            champ["round_id"] = 1
            champ["label"] = "Round1_DriftedChamp"
            champ["readonly_anchor"] = False
            champ["locked_blind_metrics"]["aux"]["all10_align_cer"] = 0.2550
            champ["locked_blind_metrics"]["blind_composite"] = compute_blind_composite(
                champ["locked_blind_metrics"]["e01_e10"],
                champ["locked_blind_metrics"]["aux"],
            )
            save_champion(champ, rsi_root)

            # Candidate drifts another +0.012 vs Round1 (0.2670 <= 0.2550 + 0.020 -> passes single-step!),
            # but cumulatively +0.027 vs Round 0 anchor (0.2670 > 0.2400 + 0.020 -> MUST be blocked!)
            def cand_e01_clean(out_dir: Path) -> Dict[str, Any]:
                wdir = out_dir / "pred_wavs"
                clean_pcm = _synth_clean_multiclause(sr=16000)
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                return _make_blind_metrics(samples_dir=wdir, align_cer=0.26, all10_cer=0.2670, bc_hits=4)["e01_e10"]

            cand_aux = _make_blind_metrics(samples_dir=root, align_cer=0.26, all10_cer=0.2670)["aux"]
            adapters = self._build_adapters(cand_e01_builder=cand_e01_clean, cand_aux_metrics=cand_aux)

            entry = run_single_round(
                2,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="backbone-only",
                adapters=adapters,
            )
            self.assertEqual(entry["decision"], DECISION_ROLLED_BACK)
            self.assertFalse(entry["historical_regression"]["passed"])
            self.assertIn("Round0_V14c_P1aV2_PostProj", entry["historical_regression"]["checked_anchors"])
            self.assertTrue(any("historical regression" in r for r in entry["decision_reasons"]))
            self.assertEqual(load_champion(rsi_root)["label"], "Round1_DriftedChamp")

    def test_weight_change_enters_pending_signoff_then_human_approve_switches_champion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root, champ_e01_wav_count=2)
            rsi_root = ws["rsi_root"]

            # Create a non-readonly RSI champion (Round 1) so we also verify superseded cleanup on approval
            r1_merged = rsi_root / "rounds" / "round_01_prior" / "merged_model"
            r1_merged.mkdir(parents=True, exist_ok=True)
            (r1_merged / "model.safetensors").write_bytes(b"R1_SUPERSEDED_WEIGHTS" * 64)
            champ_before = load_champion(rsi_root)
            assert champ_before is not None
            champ_before["merged_model_dir"] = str(r1_merged.resolve())
            champ_before["readonly_anchor"] = False
            save_champion(champ_before, rsi_root)

            def cand_e01_gain(out_dir: Path) -> Dict[str, Any]:
                wdir = out_dir / "pred_wavs"
                clean_pcm = _synth_clean_multiclause(sr=16000)
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                return _make_blind_metrics(samples_dir=wdir, align_cer=0.22, all10_cer=0.20, bc_hits=4)["e01_e10"]

            cand_aux = _make_blind_metrics(samples_dir=root, align_cer=0.22, all10_cer=0.20)["aux"]
            adapters = self._build_adapters(cand_e01_builder=cand_e01_gain, cand_aux_metrics=cand_aux)

            entry = run_single_round(
                2,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="backbone-only",
                adapters=adapters,
            )

            # 1. Must enter PENDING_HUMAN_SIGNOFF, NEVER overwrite champion.json or delete old weights!
            self.assertEqual(entry["decision"], DECISION_PENDING_HUMAN_SIGNOFF)
            self.assertTrue(entry["acoustic_gate"]["passed"])
            self.assertTrue(entry["historical_regression"]["passed"])
            self.assertEqual(entry["human_signoff"]["status"], DECISION_PENDING_HUMAN_SIGNOFF)
            self.assertGreaterEqual(entry["human_signoff"]["blind_checklist_count"], 8)
            self.assertLessEqual(entry["human_signoff"]["blind_checklist_count"], 10)

            self.assertEqual(load_champion(rsi_root), champ_before)
            self.assertTrue((r1_merged / "model.safetensors").is_file())
            cand_weights = rsi_root / "rounds" / "round_02" / "candidate_merged_model" / "model.safetensors"
            self.assertTrue(cand_weights.is_file())

            pkg_path = Path(entry["human_signoff"]["pending_package_path"])
            self.assertTrue(pkg_path.is_file())
            pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
            self.assertEqual(pkg["status"], DECISION_PENDING_HUMAN_SIGNOFF)
            checklist = pkg["blind_audition_checklist"]
            self.assertGreaterEqual(len(checklist["items"]), 8)
            self.assertLessEqual(len(checklist["items"]), 10)
            self.assertEqual(len(checklist["blind_answer_key"]), len(checklist["items"]))
            self.assertEqual(len(list_pending_signoffs(rsi_root)), 1)

            # 2. Explicit CLI approval atomically switches champion.json and cleans superseded weights
            rc = rsi_cli_main([
                "--rsi-root", str(rsi_root),
                "--approve-pending", "2",
                "--reviewer", "ear_auditor",
                "--signoff-note", "8/10 blind A/B clean",
            ])
            self.assertEqual(rc, 0)
            champ_after = load_champion(rsi_root)
            assert champ_after is not None
            self.assertEqual(champ_after["round_id"], 2)
            self.assertEqual(champ_after["human_signoff"]["status"], "APPROVED")
            self.assertEqual(champ_after["human_signoff"]["reviewer"], "ear_auditor")
            self.assertTrue(cand_weights.is_file())
            self.assertFalse((r1_merged / "model.safetensors").exists())
            # Read-only baseline anchor weights are NEVER deleted
            self.assertTrue((ws["r0_merged"] / "model.safetensors").is_file())
            self.assertEqual(list_pending_signoffs(rsi_root), [])

            # Historical baselines now include both Round 0 and Round 2 human-approved anchor
            anchors = load_historical_baselines(rsi_root)
            self.assertTrue(any(a["decision"] == "HUMAN_APPROVED" and a["round_id"] == 2 for a in anchors))

            # Re-approving an already resolved package must fail deterministically
            with self.assertRaises(ValueError):
                approve_pending_signoff(rsi_root, 2)

    def test_human_reject_keeps_champion_cleans_candidate_and_protects_readonly_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root)
            rsi_root = ws["rsi_root"]
            champ_before = load_champion(rsi_root)

            def cand_e01_gain(out_dir: Path) -> Dict[str, Any]:
                wdir = out_dir / "pred_wavs"
                clean_pcm = _synth_clean_multiclause(sr=16000)
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                return _make_blind_metrics(samples_dir=wdir, align_cer=0.22, all10_cer=0.20, bc_hits=4)["e01_e10"]

            cand_aux = _make_blind_metrics(samples_dir=root, align_cer=0.22, all10_cer=0.20)["aux"]
            adapters = self._build_adapters(cand_e01_builder=cand_e01_gain, cand_aux_metrics=cand_aux)

            entry = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="full",
                adapters=adapters,
            )
            self.assertEqual(entry["decision"], DECISION_PENDING_HUMAN_SIGNOFF)
            cand_weights = rsi_root / "rounds" / "round_01" / "candidate_merged_model" / "model.safetensors"
            self.assertTrue(cand_weights.is_file())

            rc = rsi_cli_main([
                "--rsi-root", str(rsi_root),
                "--reject-pending", str(entry["human_signoff"]["pending_package_path"]),
                "--reviewer", "ear_auditor",
                "--signoff-note", "metallic timbre on clause 2",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(load_champion(rsi_root), champ_before)
            self.assertFalse(cand_weights.exists())
            self.assertTrue((ws["r0_merged"] / "model.safetensors").is_file())
            ledger = read_ledger(rsi_root)
            self.assertEqual(ledger[-1]["decision"], "HUMAN_REJECTED")
            self.assertEqual(list_pending_signoffs(rsi_root), [])

            with self.assertRaises(ValueError):
                reject_pending_signoff(rsi_root, 1)

    def test_gates_only_passing_all_closed_gates_auto_promotes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root)
            rsi_root = ws["rsi_root"]

            def cand_e01_clean(out_dir: Path) -> Dict[str, Any]:
                wdir = out_dir / "pred_wavs"
                clean_pcm = _synth_clean_multiclause(sr=16000)
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                return _make_blind_metrics(samples_dir=wdir, align_cer=0.28, all10_cer=0.24, bc_hits=3)["e01_e10"]

            cand_aux = _make_blind_metrics(samples_dir=root, align_cer=0.28, all10_cer=0.24)["aux"]
            adapters = self._build_adapters(
                cand_e01_builder=cand_e01_clean,
                cand_aux_metrics=cand_aux,
                champ_canary_kwargs={"timing_score": 0.88, "early_onset_count": 3, "composite_canary": 0.76},
                cand_canary_kwargs={"timing_score": 0.94, "early_onset_count": 1, "composite_canary": 0.79},
            )

            entry = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="gates-only",
                adapters=adapters,
            )
            self.assertEqual(entry["decision"], DECISION_PROMOTED)
            self.assertTrue(entry["acoustic_gate"]["passed"])
            self.assertTrue(entry["historical_regression"]["passed"])
            self.assertEqual(entry["human_signoff"]["status"], "NOT_REQUIRED")
            champ_after = load_champion(rsi_root)
            assert champ_after is not None
            self.assertEqual(champ_after["round_id"], 1)
            self.assertEqual(champ_after["mode"], "gates-only")


class TestRunRsiLoopHarnessOnlyMode(unittest.TestCase):
    """End-to-end integration tests for `--mode harness-only` offline track (#150)."""

    def _setup_workspace(self, root: Path) -> Dict[str, Path]:
        rsi_root = root / "rsi_engine"
        r0_merged = root / "baseline_v14c_merged"
        r0_merged.mkdir(parents=True, exist_ok=True)
        weights_file = r0_merged / "model.safetensors"
        weights_file.write_bytes(b"FROZEN_WEIGHTS_SENTINEL" * 64)
        r0_gates = root / "baseline_gates.safetensors"
        r0_gates.write_bytes(b"FROZEN_GATES_SENTINEL")
        r0_ckpt = root / "baseline_ckpt"
        r0_ckpt.mkdir(parents=True, exist_ok=True)

        champ_wav_dir = rsi_root / "rounds" / "round_00_baseline" / "eval_e01_e10" / "pred_wavs"
        clean_pcm = _synth_clean_multiclause(sr=16000)
        for i in range(2):
            _write_wav(champ_wav_dir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)

        blind0 = _make_blind_metrics(samples_dir=champ_wav_dir, align_cer=0.28, all10_cer=0.24, bc_hits=3)
        init_round0_champion(
            blind0,
            rsi_root=rsi_root,
            merged_model_dir=r0_merged,
            gates_path=r0_gates,
            ckpt_dir=r0_ckpt,
        )
        return {
            "rsi_root": rsi_root,
            "r0_merged": r0_merged,
            "weights_file": weights_file,
            "r0_gates": r0_gates,
            "r0_ckpt": r0_ckpt,
        }

    def _write_raw_flywheel_dir(self, fw_dir: Path) -> Path:
        fw_dir.mkdir(parents=True, exist_ok=True)
        events = [
            {
                "ts_utc": "2026-12-29T10:00:00.000Z",
                "ws_epoch": 1,
                "event": "user_asr",
                "data": {
                    "turn_id": 1,
                    "turn_epoch": 1,
                    "text": "请帮我介绍一下 Rust 和 CUDA 怎么配合，说话太播音腔了，自然一点。",
                    "audio_ms": 2400,
                    "mean_rms_db": -24.0,
                },
            },
            {
                "ts_utc": "2026-12-29T10:00:01.000Z",
                "ws_epoch": 1,
                "event": "unified_route_trace",
                "data": {"turn_id": 1, "turn_epoch": 1, "resolved_route": "escalate_foreground"},
            },
            {
                "ts_utc": "2026-12-29T10:00:02.000Z",
                "ws_epoch": 1,
                "event": "clause_emit",
                "data": {
                    "turn_id": 1,
                    "turn_epoch": 1,
                    "clause_index": 0,
                    "response_source": "escalate_foreground",
                    "text": "好的，Rust 配合 CUDA 可以高效调用内核，平时写底层加速很方便。",
                },
            },
            {
                "ts_utc": "2026-12-29T10:00:03.000Z",
                "ws_epoch": 1,
                "event": "speak_done",
                "data": {"turn_id": 1, "turn_epoch": 1, "response_source": "escalate_foreground"},
            },
            {
                "ts_utc": "2026-12-29T10:00:05.000Z",
                "ws_epoch": 1,
                "event": "user_asr",
                "data": {
                    "turn_id": 2,
                    "turn_epoch": 2,
                    "text": "刚才读错了，以后把 CUDA 读成库达，另外语速慢一点。",
                    "audio_ms": 1800,
                    "mean_rms_db": -25.0,
                },
            },
            {
                "ts_utc": "2026-12-29T10:00:06.000Z",
                "ws_epoch": 1,
                "event": "clause_emit",
                "data": {
                    "turn_id": 2,
                    "turn_epoch": 2,
                    "clause_index": 0,
                    "response_source": "front_direct",
                    "text": "好的，后面我会把 CUDA 读成库达，并放慢说话节奏。",
                },
            },
            {
                "ts_utc": "2026-12-29T10:00:07.000Z",
                "ws_epoch": 1,
                "event": "speak_done",
                "data": {"turn_id": 2, "turn_epoch": 2, "response_source": "front_direct"},
            },
        ]
        (fw_dir / "events.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
            encoding="utf-8",
        )
        return fw_dir

    def _make_replay_report(
        self,
        *,
        turns_replayed: int = 2,
        divergent_turns: int = 2,
        violations: Optional[list] = None,
    ) -> Dict[str, Any]:
        viols = list(violations or [])
        return {
            "format": HARNESS_REPLAY_FORMAT,
            "version": 1,
            "input_path": "flywheel/events.jsonl",
            "events_loaded": 7,
            "turns_replayed": turns_replayed,
            "base_harness": {"name": "builtin-default", "schema_version": 1, "fingerprint": "0" * 64},
            "candidate_harness": {"name": "candidate", "schema_version": 1, "fingerprint": "1" * 64},
            "summary": {
                "zero_diff_turns": max(0, turns_replayed - divergent_turns),
                "divergent_turns": divergent_turns,
                "context_drift_turns": 0,
                "escalation_prompt_changed_turns": 1 if divergent_turns > 0 else 0,
                "tool_router_changed_turns": 0,
                "clause_split_evaluated_turns": turns_replayed,
                "clause_split_changed_turns": 1 if divergent_turns > 0 else 0,
                "clause_split_change_rate": 0.5 if divergent_turns > 0 else 0.0,
                "pronunciation_changed_turns": 1 if divergent_turns > 0 else 0,
                "pronunciation_hit_total": 2 if divergent_turns > 0 else 0,
                "violation_count": len(viols),
                "violations_by_kind": {},
            },
            "violations": viols,
            "turns": [],
        }

    def test_harness_only_flywheel_driven_promotion_updates_pointer_without_touching_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root)
            rsi_root = ws["rsi_root"]
            fw_dir = self._write_raw_flywheel_dir(root / "daily_flywheel")
            weights_before = ws["weights_file"].read_bytes()
            observed_harness_profiles: list[Optional[str]] = []
            replay_calls: list[str] = []

            def fake_replay(replay_input, cand_harness_path, *, base_harness_path=None, out_path=None):
                replay_calls.append(Path(cand_harness_path).name)
                return self._make_replay_report(turns_replayed=2, divergent_turns=2, violations=[])

            def fake_e01(model_dir, gates_path, out_dir, **kwargs):
                spec = kwargs["run_spec"]
                observed_harness_profiles.append(spec.harness_profile)
                arm_name = kwargs["arm_name"]
                wdir = Path(out_dir) / "pred_wavs"
                clean_pcm = _synth_clean_multiclause(sr=16000)
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                # Candidate arms improve align_cer while base stays at baseline
                is_base = arm_name.endswith("_base")
                cer = 0.28 if is_base else (0.24 if "composed" in arm_name else 0.26)
                return {"metrics": _make_blind_metrics(samples_dir=wdir, align_cer=cer, all10_cer=0.24, bc_hits=3)["e01_e10"]}

            def fake_canary(model_dir, gates_path, canary_meta, out_dir, **kwargs):
                arm_name = kwargs["arm_name"]
                seeds = tuple(kwargs["eval_seeds"])
                if arm_name.endswith("_base_Canary"):
                    return _make_canary_report(Path(out_dir), seeds, timing_score=0.88, semantic_score=0.70, composite_canary=0.76)
                if "composed" in arm_name:
                    return _make_canary_report(Path(out_dir), seeds, timing_score=0.93, semantic_score=0.78, composite_canary=0.84)
                return _make_canary_report(Path(out_dir), seeds, timing_score=0.91, semantic_score=0.75, composite_canary=0.81)

            def forbidden_training(*args, **kwargs):
                raise AssertionError("Weight training / export must NEVER be called in --mode harness-only")

            adapters = RsiLoopAdapters(
                build_canary=lambda d, **kw: {"dataset_dir": str(d), "test_jsonl": str(d / "test.jsonl"), "canary_norm_texts": []},
                eval_e01=fake_e01,
                eval_canary=fake_canary,
                replay_harness=fake_replay,
                thx02_transport=_ok_thx02_transport,
                synth_backbone=forbidden_training,
                synth_timing=forbidden_training,
                train_phase_ab=forbidden_training,
                export_merged=forbidden_training,
                train_phase_c=forbidden_training,
                check_disk_space_fn=lambda **kw: 100.0,
            )

            entry = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="harness-only",
                flywheel_dir=fw_dir,
                adapters=adapters,
            )
            self.assertEqual(resolve_round_mode("harness-only", 0), "harness-only")
            self.assertEqual(entry["mode"], "harness-only")
            self.assertEqual(entry["track"], "harness-only")
            self.assertTrue(entry["weights_frozen"])
            self.assertEqual(entry["decision"], DECISION_PROMOTED)
            self.assertEqual(entry["ppc_decision"], "ADOPT_COMPOSED")
            self.assertTrue(entry["adopted"])
            self.assertEqual(entry["phases_triggered"], [])
            self.assertTrue(entry["cleanup"]["weights_untouched"])
            self.assertGreaterEqual(len(replay_calls), 2)
            # Base arm ran with None harness_profile; candidate arms ran with materialized profile paths
            self.assertIsNone(observed_harness_profiles[0])
            self.assertTrue(all(p is not None and Path(p).is_file() for p in observed_harness_profiles[1:]))

            # Verify versioned Execution Harness snapshot/overlay/diff & champion pointer update
            champ_after = load_champion(rsi_root)
            assert champ_after is not None
            self.assertEqual(champ_after["mode"], "harness-only")
            self.assertEqual(champ_after["merged_model_dir"], str(ws["r0_merged"].resolve()))
            self.assertEqual(champ_after["gates_path"], str(ws["r0_gates"].resolve()))
            self.assertEqual(champ_after["ckpt_dir"], str(ws["r0_ckpt"].resolve()))
            self.assertEqual(ws["weights_file"].read_bytes(), weights_before)
            hp_path = Path(champ_after["harness_profile"])
            self.assertTrue(hp_path.is_file())
            self.assertTrue(Path(champ_after["harness_overlay_path"]).is_file())
            self.assertTrue(Path(champ_after["harness_diff_path"]).is_file())
            self.assertEqual(len(champ_after["harness_history"]), 1)
            reloaded = load_harness_snapshot_from_file(hp_path)
            self.assertEqual(reloaded["pronunciation"].get("CUDA"), "库达")

            # Live binary check when compiled release binary exists
            if RELEASE_BINARY.is_file():
                live_rep = run_replay_harness_cli(fw_dir, hp_path, binary=RELEASE_BINARY)
                self.assertEqual(live_rep["format"], HARNESS_REPLAY_FORMAT)
                self.assertEqual(live_rep["turns_replayed"], 2)
                self.assertGreaterEqual(live_rep["summary"]["pronunciation_changed_turns"], 1)
                self.assertEqual(live_rep["summary"]["violation_count"], 0)

    def test_stage1_replay_prescreen_blocks_violations_and_zero_diff_without_running_stage2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root)
            rsi_root = ws["rsi_root"]
            fw_dir = self._write_raw_flywheel_dir(root / "daily_flywheel")
            champ_before = load_champion(rsi_root)
            stage2_e01_arms: list[str] = []

            def fake_replay_reject(replay_input, cand_harness_path, *, base_harness_path=None, out_path=None):
                name = Path(cand_harness_path).name
                if name.startswith("invariant_"):
                    return self._make_replay_report(
                        turns_replayed=2,
                        divergent_turns=1,
                        violations=[{"ws_epoch": 1, "turn_id": 1, "kind": "overlong_clause", "detail": "len=60 > 48"}],
                    )
                return self._make_replay_report(turns_replayed=2, divergent_turns=0, violations=[])

            def fake_e01(model_dir, gates_path, out_dir, **kwargs):
                stage2_e01_arms.append(kwargs["arm_name"])
                wdir = Path(out_dir) / "pred_wavs"
                clean_pcm = _synth_clean_multiclause(sr=16000)
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                return {"metrics": _make_blind_metrics(samples_dir=wdir)["e01_e10"]}

            def fake_canary(model_dir, gates_path, canary_meta, out_dir, **kwargs):
                return _make_canary_report(Path(out_dir), tuple(kwargs["eval_seeds"]))

            adapters = RsiLoopAdapters(
                build_canary=lambda d, **kw: {"dataset_dir": str(d), "test_jsonl": str(d / "test.jsonl"), "canary_norm_texts": []},
                eval_e01=fake_e01,
                eval_canary=fake_canary,
                replay_harness=fake_replay_reject,
                thx02_transport=_ok_thx02_transport,
                check_disk_space_fn=lambda **kw: 100.0,
            )

            entry = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="harness-only",
                flywheel_dir=fw_dir,
                adapters=adapters,
            )
            self.assertEqual(entry["decision"], DECISION_KEEP_BASE)
            self.assertEqual(entry["ppc_decision"], DECISION_KEEP_BASE)
            self.assertFalse(entry["adopted"])
            # Only `base` ran Stage 2; both `invariant` (violation) and `domain` (zero_diff) were stopped at Stage 1!
            self.assertEqual(entry["stage2_arms_evaluated"], ["base"])
            self.assertEqual(len(stage2_e01_arms), 1)
            self.assertTrue(stage2_e01_arms[0].endswith("_base"))
            self.assertEqual(load_champion(rsi_root), champ_before)

    def test_no_gain_keep_base_streak_emits_weight_track_escalation_signal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root)
            rsi_root = ws["rsi_root"]
            fw_dir = self._write_raw_flywheel_dir(root / "daily_flywheel")
            champ_before = load_champion(rsi_root)

            def fake_replay_ok(replay_input, cand_harness_path, *, base_harness_path=None, out_path=None):
                return self._make_replay_report(turns_replayed=2, divergent_turns=1, violations=[])

            def fake_e01_flat(model_dir, gates_path, out_dir, **kwargs):
                wdir = Path(out_dir) / "pred_wavs"
                clean_pcm = _synth_clean_multiclause(sr=16000)
                for i in range(2):
                    _write_wav(wdir / f"test_E{i+1:02d}.wav", clean_pcm, sr=16000)
                return {"metrics": _make_blind_metrics(samples_dir=wdir, align_cer=0.28)["e01_e10"]}

            def fake_canary_flat(model_dir, gates_path, canary_meta, out_dir, **kwargs):
                return _make_canary_report(Path(out_dir), tuple(kwargs["eval_seeds"]), composite_canary=0.76)

            adapters = RsiLoopAdapters(
                build_canary=lambda d, **kw: {"dataset_dir": str(d), "test_jsonl": str(d / "test.jsonl"), "canary_norm_texts": []},
                eval_e01=fake_e01_flat,
                eval_canary=fake_canary_flat,
                replay_harness=fake_replay_ok,
                thx02_transport=_ok_thx02_transport,
                check_disk_space_fn=lambda **kw: 100.0,
            )

            r1 = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="harness-only",
                flywheel_dir=fw_dir,
                keep_base_escalation_threshold=2,
                adapters=adapters,
            )
            self.assertEqual(r1["decision"], DECISION_KEEP_BASE)
            self.assertFalse(r1["weight_track_recommendation"]["recommend_weight_track"])
            self.assertEqual(r1["weight_track_recommendation"]["consecutive_keep_base_rounds"], 1)

            r2 = run_single_round(
                2,
                rsi_root=rsi_root,
                chat_client=_DummyClient(),  # type: ignore[arg-type]
                tts_client=_DummyClient(),  # type: ignore[arg-type]
                mode="harness-only",
                flywheel_dir=fw_dir,
                keep_base_escalation_threshold=2,
                adapters=adapters,
            )
            self.assertEqual(r2["decision"], DECISION_KEEP_BASE)
            self.assertTrue(r2["weight_track_recommendation"]["recommend_weight_track"])
            self.assertEqual(r2["weight_track_recommendation"]["consecutive_keep_base_rounds"], 2)
            self.assertEqual(r2["weight_track_recommendation"]["recommended_mode"], "alternating")
            self.assertEqual(load_champion(rsi_root), champ_before)

    def test_cli_harness_only_dry_run_is_side_effect_free(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = self._setup_workspace(root)
            rsi_root = ws["rsi_root"]
            fw_dir = self._write_raw_flywheel_dir(root / "daily_flywheel")
            champ_before = load_champion(rsi_root)
            ledger_before = read_ledger(rsi_root)

            rc = rsi_cli_main([
                "--mode", "harness-only",
                "--rsi-root", str(rsi_root),
                "--flywheel-dir", str(fw_dir),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(load_champion(rsi_root), champ_before)
            self.assertEqual(read_ledger(rsi_root), ledger_before)


if __name__ == "__main__":
    unittest.main()
