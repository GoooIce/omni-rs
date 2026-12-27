#!/usr/bin/env python3
"""Check manifest coverage and explicit production-runtime boundaries."""
import argparse
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib

from build_policy import profile_failures
from cargo_commands import document_failures
from dependency_policy import dependency_failures
from target_layout import integration_tests

ROOT = Path(__file__).resolve().parents[1]


STEERING_DOCS = (
    "AGENTS.md",
    "CODING_STANDARDS.md",
    "docs/agent-workflow.md",
    "docs/lfm3-duplex.md",
    "README.md",
)
OMNI_KERNEL_LIB = "crates/omni-kernel/src/lib.rs"
OMNI_KERNEL_MANIFEST = "crates/omni-kernel/Cargo.toml"
KERNEL_ONLY_GPU_PACKAGES = {"objc2-metal", "cubecl-wgpu"}

PERSONAL_PATH_EXTENSIONS = {".rs", ".py", ".sh", ".js", ".ts", ".html", ".toml", ".json"}
PERSONAL_PATH_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9_][A-Za-z0-9_.-]*/|/home/[A-Za-z0-9_][A-Za-z0-9_.-]*/)"
)
MAX_TRACKED_FILE_BYTES = 5 * 1024 * 1024
FORBIDDEN_BINARY_EXTENSIONS = {
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".npz",
    ".safetensors",
    ".wav",
    ".pcm",
    ".m4a",
    ".mp3",
}
ALLOWED_LARGE_TRACKED_FILES = {
    "prototypes/makepad/resources/fonts/NotoSansSC-VF.ttf",
}
ALLOWED_BINARY_FIXTURES = {
    "crates/lfm3-omni/tests/fixtures/audio_encoder/synthetic.bin",
    "crates/lfm3-omni/tests/fixtures/audio_encoder_128/synthetic.bin",
    "crates/lfm3-omni/tests/fixtures/codec/synthetic.bin",
    "crates/lfm3-omni/tests/fixtures/depth_decoder/synthetic.bin",
    "crates/lfm3-omni/tests/fixtures/loop/nonzero_adapter/adapter.bin",
    "crates/lfm3-omni/tests/fixtures/loop/zero_adapter/adapter.bin",
    "crates/lfm3-omni/tests/fixtures/text/synthetic.bin",
    "crates/lfm3-omni/tests/fixtures/umolt/synthetic.bin",
    "crates/lfm3-omni/tests/fixtures/vision_encoder/synthetic.bin",
    "docs/figures/rsi-3d/audio/ch0.m4a",
    "docs/figures/rsi-3d/audio/ch1.m4a",
    "docs/figures/rsi-3d/audio/ch2.m4a",
    "docs/figures/rsi-3d/audio/ch3.m4a",
    "docs/figures/rsi-3d/audio/ch4.m4a",
    "docs/figures/rsi-3d/audio/ch5.m4a",
    "docs/showcases/audio/abc_hold_01.m4a",
    "docs/showcases/audio/abc_hold_02.m4a",
    "docs/showcases/audio/abc_hold_03.m4a",
    "docs/showcases/audio/abc_hold_04.m4a",
    "docs/showcases/audio/abc_hold_05.m4a",
    "docs/showcases/audio/abc_hold_06.m4a",
}
SKIP_WALK_DIRS = {
    ".git",
    ".cache",
    "target",
    "artifacts",
    "models",
    "duplex-corpus",
    "node_modules",
    "__pycache__",
    "dist",
    "pkg",
}


def tracked_files(root):
    """Return tracked repo-relative POSIX paths (falling back to filtered walk outside git)."""
    if (root / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            return [line for line in res.stdout.splitlines() if line]
    found = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_WALK_DIRS or part.startswith(".venv") for part in rel.parts):
            continue
        found.append(rel.as_posix())
    return found


def personal_path_failures(root, files=None):
    """Reject hardcoded personal home paths (`/Users/<name>/` or `/home/<name>/`) in tracked sources."""
    failures = []
    for rel in files if files is not None else tracked_files(root):
        path = root / rel
        if path.suffix.lower() not in PERSONAL_PATH_EXTENSIONS or not path.is_file():
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            match = PERSONAL_PATH_RE.search(line)
            if match:
                failures.append(
                    f"{rel}:{lineno}: hardcoded personal absolute path {match.group(0)!r}; "
                    "use Path.home(), repo-relative paths, or an env var override"
                )
    return failures


def binary_and_size_failures(root, files=None):
    """Reject tracked files > 5 MiB or forbidden weight/audio binary extensions."""
    failures = []
    for rel in files if files is not None else tracked_files(root):
        path = root / rel
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > MAX_TRACKED_FILE_BYTES and rel not in ALLOWED_LARGE_TRACKED_FILES:
            failures.append(
                f"{rel}: tracked file size {size} bytes exceeds {MAX_TRACKED_FILE_BYTES} bytes (5 MiB) cap"
            )
        suffix = path.suffix.lower()
        if suffix in FORBIDDEN_BINARY_EXTENSIONS and rel not in ALLOWED_BINARY_FIXTURES:
            failures.append(
                f"{rel}: forbidden tracked weight/audio binary extension {suffix!r}"
            )
    return failures


def p1a_ui_js_failures(root):
    """Syntax-check inline `<script>` blocks in `p1a_ui.html` and verify core protocol invariants."""
    ui_path = root / "crates/lfm3-duplex/src/p1a_ui.html"
    if not ui_path.is_file():
        return []
    html = ui_path.read_text(encoding="utf-8")
    scripts = [
        m.group(1)
        for m in re.finditer(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S | re.I)
        if m.group(1).strip()
    ]
    if not scripts:
        return ["crates/lfm3-duplex/src/p1a_ui.html: missing inline <script> block"]

    combined = "\n;\n".join(scripts)
    failures = []
    for token in ("user_transcript", "noiseSuppression: true"):
        if token not in combined:
            failures.append(
                f"crates/lfm3-duplex/src/p1a_ui.html: missing required JS protocol/audio invariant {token!r}"
            )

    node_bin = shutil.which("node")
    if node_bin:
        with tempfile.TemporaryDirectory() as tmp:
            for idx, body in enumerate(scripts):
                js_file = Path(tmp) / f"p1a_ui_script_{idx}.js"
                js_file.write_text(body, encoding="utf-8")
                res = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
                if res.returncode != 0:
                    err = (res.stderr or res.stdout).strip().splitlines()[:6]
                    failures.append(
                        f"crates/lfm3-duplex/src/p1a_ui.html: script[{idx}] node --check failed: "
                        + " | ".join(err)
                    )
    return failures


def rsi_artifact_schema_failures(root):
    """Validate local RSI `champion.json` and `rsi_ledger.jsonl` schema when present."""
    failures = []
    rsi_dir = root / "artifacts/lfm3_duplex/rsi_engine"
    champ_path = rsi_dir / "champion.json"
    if champ_path.is_file():
        try:
            champ = json.loads(champ_path.read_text(encoding="utf-8"))
        except Exception as err:
            failures.append(f"artifacts/lfm3_duplex/rsi_engine/champion.json: invalid JSON ({err})")
        else:
            if not isinstance(champ, dict):
                failures.append("artifacts/lfm3_duplex/rsi_engine/champion.json: top-level must be a JSON object")
            else:
                required = {"schema_version", "round_id", "label", "model_dir", "gates_path", "speak_mode"}
                missing = sorted(required - set(champ.keys()))
                if missing:
                    failures.append(
                        f"artifacts/lfm3_duplex/rsi_engine/champion.json: missing required keys {missing}"
                    )
                if champ.get("speak_mode") not in (None, "interleaved", "clause-audio"):
                    failures.append(
                        f"artifacts/lfm3_duplex/rsi_engine/champion.json: invalid speak_mode {champ.get('speak_mode')!r}"
                    )

    ledger_path = rsi_dir / "rsi_ledger.jsonl"
    if ledger_path.is_file():
        for lineno, raw in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as err:
                failures.append(
                    f"artifacts/lfm3_duplex/rsi_engine/rsi_ledger.jsonl:{lineno}: invalid JSON ({err})"
                )
                continue
            if not isinstance(row, dict):
                failures.append(
                    f"artifacts/lfm3_duplex/rsi_engine/rsi_ledger.jsonl:{lineno}: row must be a JSON object"
                )
                continue
            for key in ("round_id", "label", "decision"):
                if key not in row:
                    failures.append(
                        f"artifacts/lfm3_duplex/rsi_engine/rsi_ledger.jsonl:{lineno}: missing required key {key!r}"
                    )
    return failures


def steering_doc_link_failures(root):
    failures = []
    for rel in STEERING_DOCS:
        doc = root / rel
        if not doc.is_file():
            continue
        in_fence = False
        for lineno, line in enumerate(doc.read_text().splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", line):
                target = match.group(1).strip()
                if not target or target.startswith(("http://", "https://", "mailto:", "file://", "#")):
                    continue
                path_part = target.split("#", 1)[0]
                if not path_part:
                    continue
                resolved = (doc.parent / path_part).resolve()
                if not resolved.exists():
                    failures.append(f"{rel}:{lineno}: broken relative link {target!r}")
    return failures


def single_metal_device_seam_failures(root):
    if not (root / OMNI_KERNEL_LIB).is_file():
        return []
    failures = []
    for parent in ("src", "crates", "prototypes"):
        base = root / parent
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel = path.relative_to(root).as_posix()
            if rel == OMNI_KERNEL_LIB:
                continue
            for lineno, line in enumerate(path.read_text().splitlines(), 1):
                code = line.split("//", 1)[0]
                if re.search(r"\bDevice::metal\s*\(", code):
                    failures.append(
                        f"{rel}:{lineno}: call omni_kernel::metal_device() / omni_r2t2::metal_device() "
                        f"instead of Device::metal(...) directly"
                    )
    return failures


def python_helper_failures(path, tree):
    relative = path.as_posix()
    if path.name.startswith("test_") or relative in {
        "scripts/check.py", "scripts/cargo_run.py", "scripts/cargo_commands.py", "scripts/check_repo.py",
    }:
        return []
    lines = {node.lineno for node in ast.walk(tree)
             if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                 and node.value.split("=", 1)[0] in ("--target-dir", "CARGO_TARGET_DIR"))
             or (isinstance(node, ast.keyword) and node.arg == "CARGO_TARGET_DIR")}
    return [f"{relative}:{line}: resolve Cargo output through scripts/cargo and target_layout.cargo_target"
            for line in sorted(lines)]


def check(root):
    config = json.loads((root / "scripts/checks.json").read_text())
    declared = [row["path"] for row in config["manifests"]]
    actual = {"Cargo.toml"} | {
        str(path.relative_to(root))
        for parent in ("crates", "prototypes")
        for path in (root / parent).glob("*/Cargo.toml")
    }
    files = tracked_files(root)
    failures = (profile_failures(root, config) + document_failures(root, config)
                + dependency_failures(root, config)
                + steering_doc_link_failures(root)
                + single_metal_device_seam_failures(root)
                + personal_path_failures(root, files)
                + binary_and_size_failures(root, files)
                + p1a_ui_js_failures(root)
                + rsi_artifact_schema_failures(root))
    for path in sorted((root / ".github/workflows").glob("*")):
        if path.suffix in (".yml", ".yaml"):
            failures.append(f"{path.relative_to(root)}: remote CI is disabled; "
                            "run ./scripts/check metal locally")
    if set(declared) != actual or len(declared) != len(set(declared)):
        failures.append(f"manifest coverage: missing={sorted(actual - set(declared))}, "
                        f"stale={sorted(set(declared) - actual)}; entries must be unique")
    for row in config["manifests"]:
        if row.get("cpu_only_tests") and (root / row["path"]).is_file():
            known = integration_tests(root, row)
            for target, reason in row["cpu_only_tests"].items():
                if target not in known or not reason.strip():
                    failures.append(f"{row['path']}: CPU-only integration {target} needs an existing target and reason")
    forbidden = set(config["forbidden_runtime_packages"])
    enforce_kernel_gpu_seam = (root / OMNI_KERNEL_MANIFEST).is_file()
    for manifest in sorted(actual):
        value = tomllib.loads((root / manifest).read_text())
        scopes = [value, *value.get("target", {}).values()]
        for scope in scopes:
            for kind in ("dependencies", "build-dependencies"):
                for alias, dep in scope.get(kind, {}).items():
                    package = dep.get("package", alias) if isinstance(dep, dict) else alias
                    if package in forbidden:
                        failures.append(f"{manifest}: {kind} {alias} introduces {package}")
                    if (
                        enforce_kernel_gpu_seam
                        and manifest != OMNI_KERNEL_MANIFEST
                        and package in KERNEL_ONLY_GPU_PACKAGES
                    ):
                        failures.append(
                            f"{manifest}: {kind} {alias} directly depends on {package}; "
                            f"route Apple GPU access through {OMNI_KERNEL_MANIFEST}"
                        )
        source = (root / manifest).parent / "src"
        for path in source.rglob("*.rs"):
            for match in re.finditer(r'Command\s*::\s*new\s*\(\s*"(?:python(?:3(?:\.\d+)?)?|mlx)"',
                                     path.read_text()):
                line = path.read_text()[:match.start()].count("\n") + 1
                failures.append(f"{path.relative_to(root)}:{line}: external inference runtime")
    for parent in ("scripts", "prototypes/makepad"):
        for path in (root / parent).glob("*.py"):
            try:
                tree = ast.parse(path.read_text(), filename=str(path))
                failures += python_helper_failures(path.relative_to(root), tree)
            except SyntaxError as error:
                failures.append(str(error))
    for extra_py_root in ("experiments", "duplex-studio"):
        extra_dir = root / extra_py_root
        if extra_dir.is_dir():
            for path in sorted(extra_dir.rglob("*.py")):
                if any(part.startswith(".venv") or part == "__pycache__" for part in path.parts):
                    continue
                try:
                    tree = ast.parse(path.read_text(), filename=str(path))
                    failures += python_helper_failures(path.relative_to(root), tree)
                except SyntaxError as error:
                    failures.append(str(error))
    if failures:
        raise ValueError("\n".join(failures))
    return len(actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(f"Runtime boundaries and {check(args.root)} manifest entries checked.")
