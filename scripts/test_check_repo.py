import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_build_policy import POLICIES, PROFILE_TEXT


class RepositoryGateTests(unittest.TestCase):
    def test_cli_catches_new_manifests_and_aliased_runtime_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "Cargo.toml").write_text('[package]\nname="fixture"\nversion="0.1.0"\n' + PROFILE_TEXT)
            (root / "scripts/checks.json").write_text(json.dumps({"manifests": [{"path": "Cargo.toml", "target": "target"}],
                                                                  "profiles": POLICIES,
                                                                  "forbidden_runtime_packages": ["pyo3"]}))
            def run():
                return subprocess.run([sys.executable, str(Path(__file__).with_name("check_repo.py")),
                                       "--root", str(root)], capture_output=True, text=True)
            self.assertEqual(run().returncode, 0)
            with (root / "Cargo.toml").open("a") as manifest:
                manifest.write('[dependencies]\nbridge = { package="pyo3", version="1" }\n')
            result = run()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("introduces pyo3", result.stderr)
            (root / "crates/new").mkdir(parents=True)
            (root / "crates/new/Cargo.toml").write_text('[package]\nname="new"\nversion="0.1.0"\n')
            self.assertIn("manifest coverage", run().stderr)

    def test_remote_workflow_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "Cargo.toml").write_text('[package]\nname="fixture"\nversion="0.1.0"\n' + PROFILE_TEXT)
            (root / "scripts/checks.json").write_text(json.dumps({
                "manifests": [{"path": "Cargo.toml", "target": "target"}], "profiles": POLICIES,
                "forbidden_runtime_packages": [],
            }))
            workflows = root / ".github/workflows"
            workflows.mkdir(parents=True)
            for suffix in (".yml", ".yaml"):
                with self.subTest(suffix=suffix):
                    workflow = workflows / ("remote" + suffix)
                    workflow.write_text("name: remote\non: push\n")
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).with_name("check_repo.py")),
                         "--root", str(root)], capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("remote CI is disabled", result.stderr)
                    workflow.unlink()

    def test_experiments_python_and_readme_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "Cargo.toml").write_text('[package]\nname="fixture"\nversion="0.1.0"\n' + PROFILE_TEXT)
            (root / "scripts/checks.json").write_text(json.dumps({
                "manifests": [{"path": "Cargo.toml", "target": "target"}], "profiles": POLICIES,
                "forbidden_runtime_packages": [],
            }))
            exp = root / "experiments/demo"
            exp.mkdir(parents=True)
            bad_py = exp / "broken.py"
            bad_py.write_text("def broken(:\n    pass\n")
            res = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("check_repo.py")), "--root", str(root)],
                capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("invalid syntax", res.stderr)
            self.assertIn("broken.py", res.stderr)
            bad_py.write_text("x = 1\n")

            (exp / "README.md").write_text("```sh\nCARGO_TARGET_DIR=target/unregistered cargo check\n```\n")
            res2 = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("check_repo.py")), "--root", str(root)],
                capture_output=True, text=True)
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("unregistered CARGO_TARGET_DIR", res2.stderr)

    def test_steering_doc_links_and_single_metal_seam_are_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "crates/omni-kernel/src").mkdir(parents=True)
            (root / "crates/demo/src").mkdir(parents=True)
            (root / "Cargo.toml").write_text('[package]\nname="fixture"\nversion="0.1.0"\n' + PROFILE_TEXT)
            (root / "crates/omni-kernel/Cargo.toml").write_text(
                '[package]\nname="omni-kernel"\nversion="0.1.0"\n[dependencies]\nobjc2-metal="0.3"\n'
            )
            (root / "crates/omni-kernel/src/lib.rs").write_text(
                "pub fn metal_device() { let _ = Device::metal(Default::default()); }\n"
            )
            (root / "crates/demo/Cargo.toml").write_text('[package]\nname="demo"\nversion="0.1.0"\n')
            (root / "crates/demo/src/lib.rs").write_text("pub fn ok() {}\n")
            (root / "AGENTS.md").write_text("See [README](README.md).\n")
            (root / "README.md").write_text("# Fixture\n")
            (root / "scripts/checks.json").write_text(json.dumps({
                "manifests": [
                    {"path": "Cargo.toml", "target": "target"},
                    {"path": "crates/omni-kernel/Cargo.toml", "target": "target"},
                    {"path": "crates/demo/Cargo.toml", "target": "target"},
                ],
                "profiles": POLICIES,
                "forbidden_runtime_packages": [],
            }))
            def run():
                return subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("check_repo.py")), "--root", str(root)],
                    capture_output=True, text=True,
                )
            self.assertEqual(run().returncode, 0)

            # Broken relative link in AGENTS.md
            (root / "AGENTS.md").write_text("See [missing](docs/does-not-exist.md).\n")
            res = run()
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("broken relative link", res.stderr)
            (root / "AGENTS.md").write_text("See [README](README.md).\n")

            # Direct Device::metal(...) outside omni-kernel
            (root / "crates/demo/src/lib.rs").write_text("pub fn bad() { Device::metal(Default::default()); }\n")
            res = run()
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("omni_kernel::metal_device()", res.stderr)
            (root / "crates/demo/src/lib.rs").write_text("pub fn ok() {}\n")

            # Direct objc2-metal / cubecl-wgpu dependency outside omni-kernel
            (root / "crates/demo/Cargo.toml").write_text(
                '[package]\nname="demo"\nversion="0.1.0"\n[dependencies]\nobjc2-metal="0.3"\n'
            )
            res = run()
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("directly depends on objc2-metal", res.stderr)

    def test_personal_paths_binary_caps_p1a_ui_js_and_rsi_schema_are_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "crates/lfm3-duplex/src").mkdir(parents=True)
            (root / "artifacts/lfm3_duplex/rsi_engine").mkdir(parents=True)
            (root / "Cargo.toml").write_text('[package]\nname="fixture"\nversion="0.1.0"\n' + PROFILE_TEXT)
            (root / "crates/lfm3-duplex/Cargo.toml").write_text(
                '[package]\nname="lfm3-duplex"\nversion="0.1.0"\n'
            )
            (root / "crates/lfm3-duplex/src/p1a_ui.html").write_text(
                "<html><script>const cfg = { noiseSuppression: true }; const k = 'user_transcript';</script></html>\n"
            )
            (root / "artifacts/lfm3_duplex/rsi_engine/champion.json").write_text(json.dumps({
                "schema_version": "lfm3-duplex-rsi-champion-v1",
                "round_id": 1,
                "label": "TestChamp",
                "model_dir": "models/test",
                "gates_path": "gates.safetensors",
                "speak_mode": "clause-audio",
            }))
            (root / "artifacts/lfm3_duplex/rsi_engine/rsi_ledger.jsonl").write_text(
                json.dumps({"round_id": 1, "label": "TestChamp", "decision": "PROMOTED"}) + "\n"
            )
            (root / "scripts/checks.json").write_text(json.dumps({
                "manifests": [
                    {"path": "Cargo.toml", "target": "target"},
                    {"path": "crates/lfm3-duplex/Cargo.toml", "target": "target"},
                ],
                "profiles": POLICIES,
                "forbidden_runtime_packages": [],
            }))

            def run():
                return subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("check_repo.py")), "--root", str(root)],
                    capture_output=True, text=True,
                )

            self.assertEqual(run().returncode, 0)

            # 1. Personal absolute path rejected
            sample_py = root / "scripts/sample.py"
            sample_py.write_text('PATH = "/Users/" + "ok"\n')
            self.assertEqual(run().returncode, 0)
            sample_py.write_text('PATH = "' + '/Users/' + 'alice/secret.py"\n')
            res = run()
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("hardcoded personal absolute path", res.stderr)
            sample_py.unlink()

            # 2. Forbidden binary extension rejected
            bad_wav = root / "crates/lfm3-duplex/sample.wav"
            bad_wav.write_bytes(b"RIFF0000WAVE")
            res = run()
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("forbidden tracked weight/audio binary extension", res.stderr)
            bad_wav.unlink()

            # 3. Broken JS syntax in p1a_ui.html rejected
            ui_path = root / "crates/lfm3-duplex/src/p1a_ui.html"
            good_ui = ui_path.read_text()
            ui_path.write_text("<html><script>const noiseSuppression = { noiseSuppression: true }; 'user_transcript'; function ( {</script></html>\n")
            res = run()
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("node --check failed", res.stderr)
            ui_path.write_text(good_ui)

            # 4. Invalid champion.json schema rejected
            champ_path = root / "artifacts/lfm3_duplex/rsi_engine/champion.json"
            champ_path.write_text('{"round_id": 1}\n')
            res = run()
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("missing required keys", res.stderr)

    def test_artifacts_import_gate_allows_pure_data_and_archive_while_blocking_code_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "experiments/lfm3_duplex/archive").mkdir(parents=True)
            (root / "Cargo.toml").write_text('[package]\nname="fixture"\nversion="0.1.0"\n' + PROFILE_TEXT)
            (root / "scripts/checks.json").write_text(json.dumps({
                "manifests": [{"path": "Cargo.toml", "target": "target"}],
                "profiles": POLICIES,
                "forbidden_runtime_packages": [],
            }))

            def run():
                return subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("check_repo.py")), "--root", str(root)],
                    capture_output=True, text=True,
                )

            # Positive 1: Pure data paths under artifacts/ + tracked sys.path injection pass cleanly
            ok_py = root / "experiments/lfm3_duplex/clean_eval.py"
            ok_py.write_text(
                "from pathlib import Path\n"
                "import sys\n"
                "REPO_ROOT = Path(__file__).resolve().parents[2]\n"
                "EXP_DIR = Path(__file__).resolve().parent\n"
                'OOD_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10"\n'
                'CHAMP = REPO_ROOT / "artifacts" / "lfm3_duplex" / "rsi_engine" / "champion.json"\n'
                "for p in (str(EXP_DIR),):\n"
                "    if p not in sys.path:\n"
                "        sys.path.insert(0, p)\n"
                "for p in (OOD_DIR / 'test.jsonl', CHAMP):\n"
                "    _ = str(p)\n"
            )
            # Positive 2: Archived scripts under experiments/lfm3_duplex/archive/ are excluded
            arch_py = root / "experiments/lfm3_duplex/archive/legacy_archived.py"
            arch_py.write_text(
                "import sys\n"
                'sys.path.insert(0, "artifacts/lfm3_duplex/zh_qa_attribution_diag")\n'
            )
            # Positive 3: Docstring mentioning artifacts venv + script path is allowed
            doc_py = root / "experiments/lfm3_duplex/doc_example.py"
            doc_py.write_text(
                '"""Example: artifacts/looplfm3/.venv/bin/python experiments/lfm3_duplex/clean_eval.py"""\n'
                'NOTE = "Noisy audio with distracting artifacts or crosstalk"\n'
            )
            res_ok = run()
            self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr)

            # Negative cases: every pattern MUST fail with exact file and line number
            bad_py = root / "experiments/lfm3_duplex/bad_loader.py"
            negative_cases = [
                (
                    "direct_sys_path_insert",
                    "import sys\n"
                    'sys.path.insert(0, "artifacts/lfm3_duplex/zh_qa_attribution_diag")\n',
                    2,
                    "sys.path.insert()",
                ),
                (
                    "loop_var_sys_path_insert",
                    "from pathlib import Path\n"
                    "import sys\n"
                    "ROOT = Path('.')\n"
                    'DIAG_DIR = ROOT / "artifacts" / "lfm3_duplex" / "zh_qa_attribution_diag"\n'
                    "for p in (str(ROOT), str(DIAG_DIR)):\n"
                    "    sys.path.insert(0, p)\n",
                    6,
                    "sys.path.insert()",
                ),
                (
                    "sys_path_append_and_augassign",
                    "import sys\n"
                    'sys.path += ["artifacts/legacy"]\n',
                    2,
                    "sys.path augmentation",
                ),
                (
                    "direct_import_artifacts",
                    "import artifacts.lfm3_duplex.run_diag as RD\n",
                    1,
                    "direct import from gitignored artifacts/",
                ),
                (
                    "from_import_artifacts",
                    "from artifacts.lfm3_duplex import run_diag\n",
                    1,
                    "direct from-import from gitignored artifacts/",
                ),
                (
                    "importlib_spec_from_file_location",
                    "import importlib.util\n"
                    "from pathlib import Path\n"
                    'P = Path("artifacts/lfm3_duplex/zh_qa_attribution_diag/run_diag.py")\n'
                    'spec = importlib.util.spec_from_file_location("run_diag", P)\n',
                    4,
                    "spec_from_file_location()",
                ),
                (
                    "exec_code_from_artifacts_py",
                    "from pathlib import Path\n"
                    'src = (Path("artifacts") / "lfm3_duplex" / "run_diag.py").read_text()\n'
                    "exec(src)\n",
                    3,
                    "exec() executing code from gitignored artifacts/",
                ),
                (
                    "importlib_import_module_artifacts",
                    "import importlib\n"
                    'importlib.import_module("artifacts.lfm3_duplex.run_diag")\n',
                    2,
                    "import_module() targeting gitignored artifacts/",
                ),
            ]
            for name, code, expected_line, expected_msg in negative_cases:
                with self.subTest(case=name):
                    bad_py.write_text(code, encoding="utf-8")
                    res = run()
                    self.assertNotEqual(res.returncode, 0, msg=f"{name} unexpectedly passed")
                    self.assertIn(f"experiments/lfm3_duplex/bad_loader.py:{expected_line}:", res.stderr)
                    self.assertIn(expected_msg, res.stderr)
            bad_py.unlink()


if __name__ == "__main__":
    unittest.main()
