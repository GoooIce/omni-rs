import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from check import fingerprint, plan, prune_check_artifacts, run_steps


class CheckRunnerTests(unittest.TestCase):
    def test_recovery_notes_do_not_invalidate_source_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("source contract")
            before = fingerprint(root)
            (root / "NOTES.md").write_text("current progress")
            self.assertEqual(fingerprint(root), before)
            (root / "README.md").write_text("changed contract")
            self.assertNotEqual(fingerprint(root), before)

    def test_quick_resume_repeats_live_preflight_when_layout_changes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "artifacts").mkdir()
            state = root / "artifacts/layout"
            state.write_text("ok")
            script = f"from pathlib import Path; import sys; sys.exit(Path({str(state)!r}).read_text() != 'ok')"
            steps = [dict(id="target-layout", command=[sys.executable, "-c", script], timeout=2)]
            first = root / "artifacts/first"
            second = root / "artifacts/second"
            self.assertEqual(run_steps(root, steps, first, "quick"), 0)
            state.write_text("broken")
            self.assertEqual(run_steps(root, steps, second, "quick", first / "report.json"), 1)
            resumed = json.loads((second / "report.json").read_text())["steps"][0]
            self.assertEqual(resumed["status"], "failed")
            self.assertNotIn("reused_from", resumed)

    def test_low_disk_space_stops_before_cargo_is_started(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), patch("check.environment", return_value={}), \
                patch("check.shutil.disk_usage", return_value=SimpleNamespace(free=1024)), \
                patch("check.subprocess.Popen") as spawn:
            root = Path(tmp)
            steps = [dict(id="test", command=["cargo", "test"], timeout=2)]
            self.assertEqual(run_steps(root, steps, root / "artifacts/report", "metal"), 1)
            spawn.assert_not_called()

    def test_quick_plan_enforces_portable_dependency_graphs_and_compile_boundaries(self):
        root = Path(__file__).resolve().parents[1]
        steps = plan(root, "quick", root / "artifacts/unused-plan")
        names = [step["id"] for step in steps]
        self.assertIn("portable-dependency-graphs", names)
        self.assertIn("portable-omni-kernel-cpu", names)
        self.assertIn("portable-omni-kernel-wgpu", names)
        self.assertIn("portable-qwen-image-cpu", names)
        self.assertIn("portable-makepad-cpu", names)
        self.assertIn("portable-lfm3-omni-cpu", names)
        self.assertIn("experiments-python-tests", names)
        for pkg in ("lfm3-omni", "lfm3-duplex", "omni-api", "makepad"):
            step = next(s for s in steps if s["id"] == f"no-rsi-capture-{pkg}")
            self.assertIn("--no-default-features", step["command"])
            self.assertNotIn("rsi-capture", " ".join(step["command"]))
        lfm3_quick = next(s for s in steps if s["id"] == "portable-lfm3-omni-cpu")
        self.assertIn("native,cpu,rsi-capture", lfm3_quick["command"])
        graph_step = next(step for step in steps if step["id"] == "portable-dependency-graphs")
        self.assertIn("--portable", graph_step["command"])

    def test_metal_plan_enforces_rsi_capture_dual_gates(self):
        root = Path(__file__).resolve().parents[1]
        steps = plan(root, "metal", root / "artifacts/unused-plan")
        for step_id in ("clippy-lfm3-omni", "test-lfm3-omni"):
            step = next(s for s in steps if s["id"] == step_id)
            self.assertIn("--features", step["command"])
            self.assertIn("rsi-capture", step["command"])
        for pkg in ("lfm3-omni", "lfm3-duplex", "omni-api", "makepad"):
            step = next(s for s in steps if s["id"] == f"no-rsi-capture-{pkg}")
            self.assertIn("--no-default-features", step["command"])
            self.assertNotIn("rsi-capture", " ".join(step["command"]))

    def test_metal_plan_checks_local_wiring_and_lints_the_gpu_manifests(self):
        root = Path(__file__).resolve().parents[1]
        steps = plan(root, "metal", root / "artifacts/unused-plan")
        names = [step["id"] for step in steps]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[:3], ["target-layout", "build-policy", "local-hooks"])
        self.assertIn("repository", names)
        self.assertIn("python-tests", names)
        self.assertIn("fmt-root", names)
        self.assertIn("workspace-check", names)
        workspace_step = next(step for step in steps if step["id"] == "workspace-check")
        self.assertIn("--workspace", workspace_step["command"])
        self.assertIn("--all-targets", workspace_step["command"])
        for manifest in json.loads((root / "scripts/checks.json").read_text())["manifests"]:
            if not manifest["metal"]:
                continue
            name = Path(manifest["path"]).parent.name if "/" in manifest["path"] else "root"
            self.assertLess(names.index("clippy-" + name), names.index("test-" + name))
            for step in steps:
                if step["id"] in ("clippy-" + name, "test-" + name):
                    self.assertIn(manifest["path"], step["command"])
                    self.assertNotIn("--no-default-features", step["command"])
        self.assertLess(names.index("test-root"), names.index("attention-oracle"))

    def test_metal_plan_keeps_full_weight_ndarray_integrations_in_explicit_cpu_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "crates/demo/tests").mkdir(parents=True)
            (root / "crates/demo/Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n')
            (root / "crates/demo/tests/suite.rs").write_text("")
            (root / "crates/demo/tests/cpu_parity.rs").write_text("")
            (root / "crates/omni-rsi").mkdir(parents=True)
            (root / "crates/omni-rsi/Cargo.toml").write_text('[package]\nname = "omni-rsi"\nversion = "0.1.0"\n')
            (root / "crates/qwen-image").mkdir(parents=True)
            (root / "crates/qwen-image/Cargo.toml").write_text('[package]\nname = "qwen-image"\nversion = "0.1.0"\n')
            (root / "scripts/checks.json").write_text(json.dumps({
                "manifests": [
                    {
                        "path": "crates/demo/Cargo.toml",
                        "cpu_features": "native,cpu",
                        "target": "target",
                        "metal": True,
                        "cpu_only_tests": {"cpu_parity": "explicit CPU diagnostic"},
                    },
                    {
                        "path": "crates/omni-rsi/Cargo.toml",
                        "cpu_features": "native,cpu",
                        "target": "target",
                        "metal": True,
                    },
                    {
                        "path": "crates/qwen-image/Cargo.toml",
                        "cpu_features": "cpu",
                        "target": "target",
                        "metal": True,
                    },
                ]
            }))
            metal = next(step["command"] for step in plan(root, "metal", root / "artifacts/unused-plan")
                         if step["id"] == "test-demo")
            self.assertNotIn("--tests", metal)
            self.assertIn("suite", metal)
            self.assertNotIn("cpu_parity", metal)
            cpu = next(step["command"] for step in plan(root, "cpu", root / "artifacts/unused-plan")
                       if step["id"] == "test-demo")
            self.assertIn("--tests", cpu)

    def test_cpu_resume_reruns_tests_when_unrecorded_backend_flags_change(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch("check.shutil.which", return_value=None):
            root = Path(tmp)
            command = [sys.executable, "-c", "import os; print(os.environ['CFLAGS'])"]
            steps = [dict(id="clippy-omni-rsi", command=command, timeout=2),
                     dict(id="test-omni-rsi", command=command, timeout=2)]
            first = root / "artifacts/first"
            second = root / "artifacts/second"
            with patch.dict(os.environ, {"CARGO_HOME": str(root / "cargo"), "CFLAGS": "-DPROBE=1"}):
                self.assertEqual(run_steps(root, steps, first, "cpu"), 0)
            with patch.dict(os.environ, {"CARGO_HOME": str(root / "cargo"), "CFLAGS": "-DPROBE=2"}):
                self.assertEqual(run_steps(root, steps, second, "cpu", first / "report.json"), 0)
            resumed = json.loads((second / "report.json").read_text())["steps"]
            self.assertNotIn("reused_from", resumed[1])
            self.assertEqual(Path(resumed[1]["log"]).read_text().strip(), "-DPROBE=2")

    def test_cpu_resume_reruns_when_same_cargo_home_configuration_changes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch("check.shutil.which", return_value=None):
            root = Path(tmp)
            cargo_home = root / "artifacts/cargo-home"
            cargo_home.mkdir(parents=True)
            config = cargo_home / "config.toml"
            command = [sys.executable, "-c", "import os,pathlib; print(pathlib.Path(os.environ['CARGO_HOME'],'config.toml').read_text())"]
            steps = [dict(id="test-omni-rsi", command=command, timeout=2)]
            first = root / "artifacts/first"
            second = root / "artifacts/second"
            with patch.dict(os.environ, {"CARGO_HOME": str(cargo_home)}):
                config.write_text("config-a")
                self.assertEqual(run_steps(root, steps, first, "cpu"), 0)
                config.write_text("config-b")
                self.assertEqual(run_steps(root, steps, second, "cpu", first / "report.json"), 0)
            resumed = json.loads((second / "report.json").read_text())["steps"][0]
            self.assertNotIn("reused_from", resumed)
            self.assertEqual(Path(resumed["log"]).read_text().strip(), "config-b")

    def test_cpu_plan_tests_omni_rsi_without_legacy_training_features(self):
        root = Path(__file__).resolve().parents[1]
        steps = plan(root, "cpu", root / "artifacts/unused-plan")
        step = next(step for step in steps if step["id"] == "test-omni-rsi")
        self.assertIn("crates/omni-rsi/Cargo.toml", step["command"])
        self.assertIn("native,cpu", step["command"])
        self.assertNotIn("training", " ".join(step["command"]))

    def test_resuming_cpu_checks_reruns_all_steps(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            steps = [dict(id="clippy-omni-rsi", command=[sys.executable, "-c", "print('verified')"], timeout=2),
                     dict(id="other", command=[sys.executable, "-c", "print('other')"], timeout=2)]
            first = root / "artifacts/first"
            second = root / "artifacts/second"
            self.assertEqual(run_steps(root, steps, first, "cpu"), 0)
            self.assertEqual(run_steps(root, steps, second, "cpu", first / "report.json"), 0)
            resumed = json.loads((second / "report.json").read_text())["steps"]
            self.assertNotIn("reused_from", resumed[0])
            self.assertNotIn("reused_from", resumed[1])

    def test_cpu_resume_reruns_when_cargo_home_changes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch("check.shutil.which", return_value=None):
            root = Path(tmp)
            steps = [dict(id="test-omni-rsi", command=[sys.executable, "-c", "import os; print(os.environ['CARGO_HOME'])"], timeout=2)]
            first = root / "artifacts/first"
            second = root / "artifacts/second"
            with patch.dict(os.environ, {"CARGO_HOME": str(root / "cargo-a")}):
                self.assertEqual(run_steps(root, steps, first, "cpu"), 0)
            with patch.dict(os.environ, {"CARGO_HOME": str(root / "cargo-b")}):
                self.assertEqual(run_steps(root, steps, second, "cpu", first / "report.json"), 0)
            resumed = json.loads((second / "report.json").read_text())["steps"][0]
            self.assertNotIn("reused_from", resumed)
            self.assertEqual(Path(resumed["log"]).read_text().strip(), str(root / "cargo-b"))

    def test_cpu_resume_reruns_after_source_changes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            source = root / "source.txt"
            source.write_text("old")
            command = [sys.executable, "-c", "from pathlib import Path; print(Path('source.txt').read_text())"]
            steps = [dict(id="test-omni-rsi", command=command, timeout=2)]
            first = root / "artifacts/first"
            second = root / "artifacts/second"
            self.assertEqual(run_steps(root, steps, first, "cpu"), 0)
            source.write_text("new")
            self.assertEqual(run_steps(root, steps, second, "cpu", first / "report.json"), 0)
            resumed = json.loads((second / "report.json").read_text())["steps"][0]
            self.assertNotIn("reused_from", resumed)
            self.assertEqual(Path(resumed["log"]).read_text().strip(), "new")

    def test_failed_step_stops_run_and_only_passed_steps_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            source = root / "source.txt"
            source.write_text("original")
            steps = [dict(id="ok", command=[sys.executable, "-c", "print('ok')"], timeout=2),
                     dict(id="fail", command=[sys.executable, "-c", "raise SystemExit(7)"], timeout=2),
                     dict(id="unreached", command=[sys.executable, "-c", "print('late')"], timeout=2)]
            first = root / "artifacts/first"
            self.assertEqual(run_steps(root, steps, first, "quick"), 1)
            value = json.loads((first / "report.json").read_text())
            self.assertEqual([s["status"] for s in value["steps"]], ["passed", "failed"])
            self.assertIn(str(first / "report.json"), value["resume_command"])
            second = root / "artifacts/second"
            self.assertEqual(run_steps(root, steps, second, "quick", first / "report.json"), 1)
            resumed = json.loads((second / "report.json").read_text())["steps"]
            self.assertIn("reused_from", resumed[0])
            self.assertNotIn("reused_from", resumed[1])
            with self.assertRaisesRegex(ValueError, "profile"):
                run_steps(root, steps, root / "artifacts/wrong-profile", "cpu", first / "report.json")
            with patch("check.environment", return_value={"changed": True}), \
                    self.assertRaisesRegex(ValueError, "environment changed"):
                run_steps(root, steps, root / "artifacts/new-toolchain", "quick", first / "report.json")
            source.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Sources, profile or environment changed"):
                run_steps(root, steps, root / "artifacts/third", "quick", first / "report.json")

    def test_json_output_is_separate_from_compiler_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            output = root / "artifacts/separate"
            data = output / "data.jsonl"
            steps = [dict(id="json", command=[sys.executable, "-c",
                     "import sys; print('{\"ok\": true}'); print('compiler warning', file=sys.stderr)"],
                     timeout=2, stdout=str(data))]
            self.assertEqual(run_steps(root, steps, output, "metal"), 0)
            self.assertEqual(json.loads(data.read_text()), {"ok": True})
            self.assertEqual((output / "json.log").read_text().strip(), "compiler warning")

    def test_timeout_is_failed_and_leaves_a_report(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            steps = [dict(id="slow", command=[sys.executable, "-c", "import time; time.sleep(30)"], timeout=.05)]
            output = root / "artifacts/timeout"
            self.assertEqual(run_steps(root, steps, output, "cpu"), 1)
            self.assertEqual(json.loads((output / "report.json").read_text())["status"], "failed")

    def test_native_plan_excludes_retired_desktop_music_validator(self):
        root = Path(__file__).resolve().parents[1]
        steps = plan(root, "native", root / "artifacts/unused-plan")
        ids = [step["id"] for step in steps]
        self.assertNotIn("music", ids)
        self.assertFalse((root / "prototypes/makepad/validate-music.py").exists())
        for step in steps:
            for arg in step["command"]:
                if arg.startswith("prototypes/makepad/") and arg.endswith(".py"):
                    self.assertTrue((root / arg).is_file(), f"missing script referenced by native plan: {arg}")

    def test_all_makepad_validate_script_widget_ids_exist_in_main_dsl(self):
        root = Path(__file__).resolve().parents[1]
        main_rs = (root / "prototypes/makepad/src/main.rs").read_text()
        defined = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:=", main_rs))
        self.assertTrue(defined, "expected Makepad widget IDs in main.rs")

        makepad_dir = root / "prototypes/makepad"
        missing = []
        for script in sorted(makepad_dir.glob("validate-*.py")):
            source = script.read_text()
            self.assertNotIn("validate-music.py", source, f"stale reference to retired validate-music.py in {script.name}")
            tree = ast.parse(source, filename=str(script))

            # Collect widget IDs queried via widget/click/reveal/click_fixed/fill/fits calls,
            # plus disclosure/tab dictionaries inside validate-startup.py.
            def record(widget_id, lineno):
                if widget_id not in defined:
                    missing.append(f"{script.name}:{lineno}: {widget_id}")

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn_name = None
                    if isinstance(node.func, ast.Attribute):
                        fn_name = node.func.attr
                    elif isinstance(node.func, ast.Name):
                        fn_name = node.func.id

                    if fn_name in {"widget", "click", "reveal", "click_fixed", "fits"} and node.args:
                        arg = node.args[0]
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            record(arg.value, node.lineno)
                    elif fn_name == "fill" and len(node.args) >= 2:
                        arg = node.args[1] if len(node.args) >= 3 else node.args[0]
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            record(arg.value, node.lineno)

                if script.name == "validate-startup.py" and isinstance(node, ast.Assign):
                    targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                    if "groups" in targets or "fixed" in targets or "tab_pages" in targets:
                        for sub in ast.walk(node.value):
                            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                                record(sub.value, sub.lineno)

        self.assertEqual(
            missing,
            [],
            "Makepad validate-*.py references widget IDs missing from prototypes/makepad/src/main.rs:\n"
            + "\n".join(missing),
        )

    def test_prune_check_artifacts_keeps_latest_20_and_protected_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks = Path(tmp) / "checks"
            checks.mkdir()
            dirs = []
            for idx in range(25):
                d = checks / f"20261227-0000{idx:02d}-quick"
                d.mkdir()
                (d / "report.json").write_text("{}\n")
                os.utime(d, (1_700_000_000 + idx, 1_700_000_000 + idx))
                dirs.append(d)
            removed = prune_check_artifacts(checks, keep=20, protect=dirs[-1])
            self.assertEqual(removed, 5)
            remaining = sorted(p.name for p in checks.iterdir() if p.is_dir())
            self.assertEqual(len(remaining), 20)
            self.assertEqual(remaining[0], "20261227-000005-quick")
            self.assertEqual(remaining[-1], "20261227-000024-quick")


if __name__ == "__main__":
    unittest.main()
