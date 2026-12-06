"""Deterministic guardrails for experiments/looplfm3 (stdlib-safe + optional torch/JEPA runtime checks).

Static AST tests run unconditionally under `./scripts/check quick` (Python 3.12 stdlib)
to catch mechanical regressions before any GPU job launches. Runtime PyTorch /
`jepa_anything_core` tests activate automatically when those packages are installed.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

DIR = Path(__file__).resolve().parent
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_JEPA = importlib.util.find_spec("jepa_anything_core") is not None


class LoopLfm3StaticContractTests(unittest.TestCase):
    def test_all_python_modules_parse(self):
        py_files = sorted(DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 6)
        for path in py_files:
            ast.parse(path.read_text(), filename=str(path))

    def test_load_lfm3_omni_full_does_not_hardcode_local_files_only_true(self):
        tree = ast.parse((DIR / "loop_lfm3.py").read_text())
        fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "load_lfm3_omni_full"
        )
        hardcoded_true = [
            kw
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            for kw in node.keywords
            if kw.arg == "local_files_only"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
        ]
        self.assertEqual(
            hardcoded_true,
            [],
            "load_lfm3_omni_full must derive local_files_only from Path(model_dir).exists() so HF repo IDs work on Colab",
        )

    def test_jepa_rollout_precomputes_pinv_outside_sequence_loop(self):
        tree = ast.parse((DIR / "jepa_opf.py").read_text())
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "LoopJepaOpfHead"
        )
        fn = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "eval_multi_horizon_rollout"
        )
        loops = [node for node in fn.body if isinstance(node, ast.For)]
        self.assertEqual(len(loops), 1, "expected one outer sequence loop in eval_multi_horizon_rollout")
        loop_calls = {
            node.func.attr
            for node in ast.walk(loops[0])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertNotIn("pinv", loop_calls, "torch.linalg.pinv must be precomputed once before seq_pairs loop")
        self.assertNotIn(
            "synthesize_state",
            loop_calls,
            "avoid calling synthesize_state (re-running pinv) inside per-sequence rollout loop",
        )
        all_calls = {
            node.func.attr
            for node in ast.walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertIn("pinv", all_calls, "eval_multi_horizon_rollout must still synthesize via Moore-Penrose pinv")

    def test_jepa_head_uses_float64_orthogonal_init(self):
        src = (DIR / "jepa_opf.py").read_text()
        self.assertIn("nn.init.orthogonal_", src)
        self.assertIn("torch.float64", src)

    def test_eval_omni_persists_report_before_audit_and_uses_valid_factor_keys(self):
        src = (DIR / "eval_omni_loop.py").read_text()
        self.assertNotIn("min_coordinate_standard_deviation", src)
        self.assertIn("coordinate_standard_deviations", src)
        first_write = src.find("out_path.write_text(")
        audit_block = src.find("jepa_cfg_path = adapter_dir")
        self.assertGreater(first_write, 0)
        self.assertGreater(audit_block, first_write, "persist 6-arm metrics before optional OPF audit")


@unittest.skipUnless(HAS_TORCH and HAS_JEPA, "requires torch and jepa_anything_core")
class LoopJepaRuntimeSmokeTests(unittest.TestCase):
    def test_d2048_init_full_rank_and_single_pinv_in_rollout(self):
        import torch

        if str(DIR) not in sys.path:
            sys.path.insert(0, str(DIR))
        from jepa_opf import LoopJepaOpfConfig, LoopJepaOpfHead

        head = LoopJepaOpfHead(LoopJepaOpfConfig(state_dim=2048, num_factors=8, factor_dim=256))
        basis = head.projection.analysis_basis().reshape(2048, 2048)
        err = float((basis @ basis.T - torch.eye(2048)).abs().max().item())
        self.assertLess(err, 1e-5)

        seq = torch.randn(1, 12, 2048)
        real_pinv = torch.linalg.pinv
        with patch("torch.linalg.pinv", wraps=real_pinv) as spy:
            res = head.eval_multi_horizon_rollout([(seq, seq), (seq, seq)], pass_depth=2)
            self.assertEqual(spy.call_count, 1)
        self.assertIn("h1", res)
        self.assertIn("h4", res)


if __name__ == "__main__":
    unittest.main()
