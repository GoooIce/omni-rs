#!/usr/bin/env python3
"""Unit tests for ADR-0013 aligned `CostBudget` ledger & `FailureKind` taxonomy (refs #152).

Pure in-memory & TemporaryDirectory tests with zero network, zero subprocess, zero GPU/ML
dependencies — passes on both bare stdlib Python 3.11 and numpy-enabled Python.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Dict

RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from cost_budget import (
    CostBudget,
    CostBudgetExhaustedError,
    CostBudgetLedger,
    estimate_tokens,
)
import magpie_client as mc
from magpie_client import MagpieChatClient, MagpieTtsClient
from multi_axis_judge import (
    FAILURE_KIND_DETERMINISTIC_ERROR,
    FAILURE_KIND_SILENT_WRONG_ANSWER,
    build_failure_clusters,
    classify_episode_failure_kind,
    judge_simulation_suite,
    summarize_failure_taxonomy,
)
from rsi_ledger import init_round0_champion, load_champion, read_ledger
from run_rsi_loop import RsiLoopAdapters, run_single_round


class _FakeHttpResp:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> "_FakeHttpResp":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def read(self) -> bytes:
        return self._payload


class TestCostBudgetLedger(unittest.TestCase):
    def test_schema_isomorphism_with_omni_rsi_and_atomic_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cost_budget.json"
            b = CostBudget.load_or_create(p, budget_calls=5, budget_tokens=1000)
            self.assertEqual(
                set(b.to_dict().keys()),
                {
                    "spent_calls",
                    "budget_calls",
                    "spent_tokens",
                    "budget_tokens",
                    "remaining_calls",
                    "remaining_tokens",
                },
            )
            self.assertTrue(b.can_spend(1, 500))
            b.record_spend(2, 350)
            b.save_atomic(p)
            self.assertTrue(p.is_file())

            # Reloading preserves spent counts and updates remaining deterministically
            reloaded = CostBudget.load_or_create(p, budget_calls=5, budget_tokens=1000)
            self.assertEqual(reloaded.spent_calls, 2)
            self.assertEqual(reloaded.remaining_calls, 3)
            self.assertEqual(reloaded.spent_tokens, 350)
            self.assertEqual(reloaded.remaining_tokens, 650)

            # Lower budget cap never underflows below already-spent counts
            clamped = CostBudget.load_or_create(p, budget_calls=1, budget_tokens=100)
            self.assertEqual(clamped.budget_calls, 2)
            self.assertEqual(clamped.remaining_calls, 0)
            self.assertEqual(clamped.budget_tokens, 350)
            self.assertEqual(clamped.remaining_tokens, 0)
            self.assertFalse(clamped.can_spend(1, 0))

    def test_magpie_chat_client_charges_usage_and_blocks_before_http_on_exhaustion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            budget_path = Path(td) / "cost_budget.json"
            ledger = CostBudgetLedger.load_or_create(budget_path, budget_calls=2, budget_tokens=200)
            client = MagpieChatClient(cost_budget=ledger)
            client.available = True
            client.model_id = "auto/deepseek-v4.1-flash"
            client.supports_reasoning_none = True

            http_calls = {"count": 0}

            def fake_open(req: Any, timeout: float = 15.0) -> _FakeHttpResp:
                http_calls["count"] += 1
                body = json.dumps({
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 45, "total_tokens": 75},
                }).encode("utf-8")
                return _FakeHttpResp(body)

            orig_open = mc._NO_PROXY_OPENER.open
            try:
                mc._NO_PROXY_OPENER.open = fake_open  # type: ignore[assignment]
                out1 = client.chat("sys", "user prompt 1", retries=2)
                self.assertEqual(out1, '{"ok": true}')
                self.assertEqual(http_calls["count"], 1)

                out2 = client.chat("sys", "user prompt 2", retries=2)
                self.assertEqual(out2, '{"ok": true}')
                self.assertEqual(http_calls["count"], 2)

                # 3rd call MUST raise CostBudgetExhaustedError BEFORE opening HTTP socket
                with self.assertRaises(CostBudgetExhaustedError):
                    client.chat("sys", "user prompt 3", retries=3)
                self.assertEqual(http_calls["count"], 2)
                self.assertTrue(client.budget_exhausted)
            finally:
                mc._NO_PROXY_OPENER.open = orig_open  # type: ignore[assignment]

            # Persisted disk state retains exact prior progress
            persisted = json.loads(budget_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["spent_calls"], 2)
            self.assertEqual(persisted["remaining_calls"], 0)
            self.assertEqual(persisted["spent_tokens"], 150)
            self.assertEqual(persisted["remaining_tokens"], 50)

    def test_magpie_tts_client_skips_budget_on_cache_hit_and_halts_on_exhaustion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            budget_path = root / "cost_budget.json"
            text_a = "今天测试原子预算止损。"
            est_a = estimate_tokens(text_a)
            ledger = CostBudgetLedger.load_or_create(budget_path, budget_calls=1, budget_tokens=est_a + 10)
            tts = MagpieTtsClient(
                cache_dir=root / "tts_cache",
                readonly_cache_dirs=(),
                cost_budget=ledger,
            )

            http_calls = {"count": 0}

            def fake_open(req: Any, timeout: float = 45.0) -> _FakeHttpResp:
                http_calls["count"] += 1
                return _FakeHttpResp(b"ID3" + b"\x00" * 512)

            orig_open = mc._NO_PROXY_OPENER.open
            try:
                mc._NO_PROXY_OPENER.open = fake_open  # type: ignore[assignment]
                # 1st synth: cache miss -> 1 external call, budget exhausted after
                p1 = tts.synthesize_mp3(text_a, "Casual_Guy")
                self.assertTrue(p1.is_file())
                self.assertEqual(http_calls["count"], 1)
                self.assertEqual(ledger.budget.spent_calls, 1)
                self.assertEqual(ledger.budget.remaining_calls, 0)

                # Repeated same text: cache hit -> 0 external calls, succeeds even with 0 remaining!
                p1_cached = tts.synthesize_mp3(text_a, "Casual_Guy")
                self.assertEqual(p1_cached, p1)
                self.assertEqual(http_calls["count"], 1)
                self.assertEqual(tts.stats["cache_hits"], 1)

                # New uncached text: deterministically blocked BEFORE HTTP call!
                with self.assertRaises(CostBudgetExhaustedError):
                    tts.synthesize_mp3("第二条未缓存的合成请求。", "Casual_Guy")
                self.assertEqual(http_calls["count"], 1)
                self.assertEqual(tts.stats["budget_blocks"], 1)
            finally:
                mc._NO_PROXY_OPENER.open = orig_open  # type: ignore[assignment]

    def test_run_single_round_gracefully_halts_on_budget_exhaustion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rsi_root = root / "rsi_engine"
            r0_merged = root / "r0_merged"
            r0_merged.mkdir(parents=True, exist_ok=True)
            r0_gates = root / "r0_gates.safetensors"
            r0_gates.write_bytes(b"GATES")
            r0_ckpt = root / "r0_ckpt"
            r0_ckpt.mkdir(parents=True, exist_ok=True)
            init_round0_champion(
                {"e01_e10": {"silence_f1": 0.91}, "aux": {"all10_align_cer": 0.24}},
                rsi_root=rsi_root,
                merged_model_dir=r0_merged,
                gates_path=r0_gates,
                ckpt_dir=r0_ckpt,
            )
            champ_before = load_champion(rsi_root)

            budget_path = rsi_root / "cost_budget.json"
            ledger = CostBudgetLedger.load_or_create(budget_path, budget_calls=1, budget_tokens=100)
            ledger.charge(calls=1, tokens=80)  # already exhausted

            chat = MagpieChatClient(cost_budget=ledger)
            tts = MagpieTtsClient(cache_dir=rsi_root / "tts_cache", readonly_cache_dirs=(), cost_budget=ledger)

            def exhausting_canary(out_dir: Path, **kw: Any) -> Dict[str, Any]:
                ledger.preflight(1, 10, operation="build_canary")
                return {}

            entry = run_single_round(
                1,
                rsi_root=rsi_root,
                chat_client=chat,
                tts_client=tts,
                mode="full",
                adapters=RsiLoopAdapters(
                    build_canary=exhausting_canary,
                    check_disk_space_fn=lambda **kw: 100.0,
                ),
            )
            self.assertEqual(entry["decision"], "BUDGET_EXHAUSTED")
            self.assertTrue(entry["budget_exhausted"])
            self.assertEqual(entry["cost_budget"]["spent_calls"], 1)
            self.assertEqual(entry["cost_budget"]["remaining_calls"], 0)
            self.assertEqual(load_champion(rsi_root), champ_before)
            self.assertEqual(read_ledger(rsi_root)[-1]["decision"], "BUDGET_EXHAUSTED")
            self.assertTrue((rsi_root / "rounds" / "round_01" / "round_report.json").is_file())


class TestFailureKindTaxonomy(unittest.TestCase):
    def _base_ep(
        self,
        eid: str,
        family: str = "multi_constraint_qa",
        *,
        asst_text: str = "建议先检查网络配置，再重启服务。",
        sem_score: float = 0.90,
        chr_score: float = 1.0,
        on_topic: bool = True,
        align_cer: float = 0.12,
        early_trunc: bool = False,
        gibberish: bool = False,
        rep_loop: bool = False,
        hes_false: bool = False,
    ) -> Dict[str, Any]:
        return {
            "episode_id": eid,
            "family": family,
            "topic": "ops",
            "user_intent": "给出两条具体建议",
            "assistant_text": asst_text,
            "axis1": {
                "axis1_score": 0.95 if not hes_false else 0.40,
                "idle_wait_false_speak": None,
                "side_talk_win_false_speak": None,
                "hesitation_false_onset": hes_false,
                "barge_in_yield_chunks": None,
                "bc_span_hits": 0,
                "bc_span_total": 0,
                "bc_overtalk": 0,
                "missed_expected_reply": False,
                "ttfa_ms": 220.0,
                "rtf_p95": 0.25,
                "spoken_chunks": 8,
            },
            "axis2": {
                "semantic_score": sem_score,
                "constraint_hit_rate": chr_score,
                "on_topic": on_topic,
                "repetition_loop": rep_loop,
                "off_topic_diagnosis": "" if on_topic else "答非所问",
                "judge_backend": "auto/deepseek-v4.1-flash",
            },
            "axis3": {
                "align_cer": align_cer,
                "early_truncation": early_trunc,
                "gibberish": gibberish,
                "repetition_loop": rep_loop,
                "axis3_score": 0.88,
            },
            "axis4": {"user_asr_hyp": "", "user_asr_cer": None},
        }

    def test_distinguishes_deterministic_error_vs_silent_wrong_answer(self) -> None:
        clean = self._base_ep("ep_clean")
        self.assertIsNone(classify_episode_failure_kind(clean))

        # Deterministic errors: truncation, gibberish, repetition loop, empty reply, hesitation false onset, CER >= 0.85
        ep_trunc = self._base_ep("ep_trunc", early_trunc=True)
        ep_gibb = self._base_ep("ep_gibb", gibberish=True, asst_text="<tool_call>broken")
        ep_rep = self._base_ep("ep_rep", rep_loop=True)
        ep_empty = self._base_ep("ep_empty", asst_text="")
        ep_hes = self._base_ep("ep_hes", family="hesitation_false_pause", hes_false=True)
        ep_severe_cer = self._base_ep("ep_cer", align_cer=0.90)
        for ep in (ep_trunc, ep_gibb, ep_rep, ep_empty, ep_hes, ep_severe_cer):
            self.assertEqual(
                classify_episode_failure_kind(ep),
                FAILURE_KIND_DETERMINISTIC_ERROR,
                f"{ep['episode_id']} should be deterministic_error",
            )

        # Silent wrong answer: fluent well-formed answer that misses constraints or goes off-topic
        ep_silent = self._base_ep(
            "ep_silent",
            asst_text="今天天气真不错，适合出去散散步。",
            sem_score=0.35,
            chr_score=0.0,
            on_topic=False,
        )
        self.assertEqual(classify_episode_failure_kind(ep_silent), FAILURE_KIND_SILENT_WRONG_ANSWER)

        # Cluster & taxonomy aggregation
        all_eps = [clean, ep_trunc, ep_hes, ep_silent]
        tax = summarize_failure_taxonomy(all_eps)
        self.assertEqual(tax["total_failed"], 3)
        self.assertEqual(tax["deterministic_errors"], 2)
        self.assertEqual(tax["silent_wrong_answers"], 1)
        self.assertEqual(tax["by_family"]["multi_constraint_qa"]["deterministic_errors"], 1)
        self.assertEqual(tax["by_family"]["multi_constraint_qa"]["silent_wrong_answers"], 1)
        self.assertEqual(tax["by_family"]["hesitation_false_pause"]["deterministic_errors"], 1)

        summary_stub = {
            "axis2_semantics": {"score": 0.65},
            "axis3_clarity": {"align_cer_mean": 0.15},
        }
        res = build_failure_clusters(all_eps, summary_stub, mode="full")
        by_cid = {c["cluster_id"]: c for c in res["clusters"]}
        self.assertEqual(by_cid["multi_constraint_semantic_drop"]["failure_kind"], FAILURE_KIND_SILENT_WRONG_ANSWER)
        self.assertEqual(by_cid["multi_constraint_semantic_drop"]["silent_wrong_answers"], 1)
        self.assertEqual(by_cid["speech_early_truncation"]["failure_kind"], FAILURE_KIND_DETERMINISTIC_ERROR)
        self.assertEqual(by_cid["hesitation_premature_onset"]["failure_kind"], FAILURE_KIND_DETERMINISTIC_ERROR)

    def test_judge_simulation_suite_preserves_4axis_backward_compat_with_failure_kind(self) -> None:
        class _MockChat:
            available = True
            model_id = "auto/deepseek-v4.1-flash"

            def chat_json(self, sys_p: str, usr_p: str, **kw: Any) -> Dict[str, Any]:
                if "离线偏题" in usr_p:
                    return {
                        "semantic_score": 0.25,
                        "constraint_hit_rate": 0.0,
                        "on_topic": False,
                        "repetition_loop": False,
                        "off_topic_diagnosis": "语义偏题",
                    }
                return {
                    "semantic_score": 0.92,
                    "constraint_hit_rate": 1.0,
                    "on_topic": True,
                    "repetition_loop": False,
                    "off_topic_diagnosis": "",
                }

        sim_manifest = {
            "episodes": [
                {
                    "episode_id": "ep1",
                    "family": "multi_constraint_qa",
                    "topic": "travel",
                    "user_voice": "Casual_Guy",
                    "user_intent": "离线偏题测试",
                    "constraints": ["给两条建议"],
                    "assistant_text": "今天天气很好，祝你愉快。",
                    "chunk_logs": [{"chunk": i, "state": "SPEAKING"} for i in range(3, 10)],
                    "expected_speak_after_chunk": 2,
                    "rtf_p95": 0.20,
                    "ttfas_ms": [210.0],
                },
                {
                    "episode_id": "ep2",
                    "family": "multi_constraint_qa",
                    "topic": "code",
                    "user_voice": "Casual_Guy",
                    "user_intent": "截断测试",
                    "constraints": ["简明回答"],
                    "assistant_text": "你可以先看下这个配置然后再",
                    "chunk_logs": [{"chunk": i, "state": "SPEAKING"} for i in range(3, 10)],
                    "expected_speak_after_chunk": 2,
                    "rtf_p95": 0.20,
                    "ttfas_ms": [210.0],
                },
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            out = judge_simulation_suite(
                sim_manifest,
                chat_client=_MockChat(),  # type: ignore[arg-type]
                out_dir=Path(td),
                run_stock_asr=False,
                mode="full",
            )
            # Backward-compatible 4-axis keys still intact
            s = out["summary"]
            for key in (
                "n_episodes",
                "axis1_timing",
                "axis2_semantics",
                "axis3_clarity",
                "axis4_auditory",
                "composite_4axis",
                "semantic_score_comparable",
                "failure_taxonomy",
            ):
                self.assertIn(key, s)

            by_eid = {r["episode_id"]: r for r in out["per_episode"]}
            self.assertEqual(by_eid["ep1"]["failure_kind"], FAILURE_KIND_SILENT_WRONG_ANSWER)
            self.assertEqual(by_eid["ep2"]["failure_kind"], FAILURE_KIND_DETERMINISTIC_ERROR)
            self.assertEqual(s["failure_taxonomy"]["deterministic_errors"], 1)
            self.assertEqual(s["failure_taxonomy"]["silent_wrong_answers"], 1)


if __name__ == "__main__":
    unittest.main()
