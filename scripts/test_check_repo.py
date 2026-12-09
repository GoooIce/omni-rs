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


if __name__ == "__main__":
    unittest.main()
