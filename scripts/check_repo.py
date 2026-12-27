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
ALLOWED_UPSTREAM_ORACLE_ARTIFACTS_IMPORTS = {
    "scripts/generate_postprocess_reference.py",
    "scripts/reference_breeze.py",
    "scripts/validate_music_reference.py",
}
ARTIFACTS_PATH_RE = re.compile(r"(?:^|[/\\])artifacts(?:[/\\]|$)")
ARTIFACTS_PY_PATH_RE = re.compile(r"(?:^|[/\\])artifacts[/\\][^\s'\"]*\.py$")
_PATH_OR_SOURCE_CALL_NAMES = {
    "str",
    "Path",
    "PurePath",
    "PosixPath",
    "WindowsPath",
    "fspath",
    "join",
    "abspath",
    "realpath",
    "normpath",
    "expanduser",
    "resolve",
    "joinpath",
    "with_name",
    "with_suffix",
    "read_text",
    "read_bytes",
    "open",
    "compile",
    "parse",
}
_DYNAMIC_LOADER_CALL_NAMES = {
    "spec_from_file_location",
    "SourceFileLoader",
    "load_source",
    "run_path",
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


def _call_leaf_name(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_sys_path_expr(node):
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "path"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _expr_refs_artifacts(node, tainted):
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(ARTIFACTS_PATH_RE.search(node.value))
    if isinstance(node, ast.Name):
        return node.id in tainted
    if isinstance(node, ast.BinOp):
        return _expr_refs_artifacts(node.left, tainted) or _expr_refs_artifacts(node.right, tainted)
    if isinstance(node, ast.JoinedStr):
        joined = "".join(
            v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
        )
        if ARTIFACTS_PATH_RE.search(joined):
            return True
        return any(
            isinstance(v, ast.FormattedValue) and _expr_refs_artifacts(v.value, tainted)
            for v in node.values
        )
    if isinstance(node, ast.Attribute):
        return _expr_refs_artifacts(node.value, tainted)
    if isinstance(node, ast.Subscript):
        return _expr_refs_artifacts(node.value, tainted)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_expr_refs_artifacts(elt, tainted) for elt in node.elts)
    if isinstance(node, ast.Call):
        leaf = _call_leaf_name(node.func)
        if leaf in _PATH_OR_SOURCE_CALL_NAMES:
            if isinstance(node.func, ast.Attribute) and _expr_refs_artifacts(node.func.value, tainted):
                return True
            if any(_expr_refs_artifacts(arg, tainted) for arg in node.args):
                return True
            if any(_expr_refs_artifacts(kw.value, tainted) for kw in node.keywords):
                return True
    return False


def _expr_is_artifacts_py_path(node, tainted):
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(ARTIFACTS_PY_PATH_RE.search(node.value))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        if _expr_refs_artifacts(node.left, tainted):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
                if node.right.value.endswith(".py"):
                    return True
            if isinstance(node.right, ast.JoinedStr):
                tail = "".join(
                    v.value for v in node.right.values
                    if isinstance(v, ast.Constant) and isinstance(v.value, str)
                )
                if tail.endswith(".py"):
                    return True
    if isinstance(node, ast.Call):
        leaf = _call_leaf_name(node.func)
        if leaf in {"Path", "PurePath", "PosixPath", "WindowsPath", "join", "joinpath"}:
            refs_art = (
                (isinstance(node.func, ast.Attribute) and _expr_refs_artifacts(node.func.value, tainted))
                or any(_expr_refs_artifacts(arg, tainted) for arg in node.args)
            )
            if refs_art and node.args:
                last = node.args[-1]
                if isinstance(last, ast.Constant) and isinstance(last.value, str) and last.value.endswith(".py"):
                    return True
    return False


def _target_names(target):
    names = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_target_names(elt))
    return names


def artifacts_import_failures(root, files=None):
    """Reject sys.path injection or Python script loading from gitignored `artifacts/` (ADR-0006)."""
    failures = []
    for rel in files if files is not None else tracked_files(root):
        path = root / rel
        if path.suffix.lower() != ".py" or not path.is_file():
            continue
        rel_parts = Path(rel).parts
        if "archive" in rel_parts or rel in ALLOWED_UPSTREAM_ORACLE_ARTIFACTS_IMPORTS:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"), filename=rel)
        except SyntaxError:
            continue

        seen_lines = set()

        def record(lineno, reason):
            key = (lineno, reason)
            if key not in seen_lines:
                seen_lines.add(key)
                failures.append(
                    f"{rel}:{lineno}: {reason}; move shared Python code into a tracked module "
                    "and pass artifacts/ paths strictly as read-only data (ADR-0006)"
                )

        def visit_stmts(stmts, inherited_tainted):
            tainted = set(inherited_tainted)
            for stmt in stmts:
                # 1. Direct `import artifacts...` / `from artifacts... import ...`
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        if alias.name == "artifacts" or alias.name.startswith("artifacts."):
                            record(stmt.lineno, f"direct import from gitignored artifacts/ ({alias.name!r})")
                elif isinstance(stmt, ast.ImportFrom):
                    mod = stmt.module or ""
                    if mod == "artifacts" or mod.startswith("artifacts."):
                        record(stmt.lineno, f"direct from-import from gitignored artifacts/ ({mod!r})")

                # 2. Check all expressions inside this statement (excluding nested bodies handled below)
                check_nodes = []
                if isinstance(stmt, ast.Assign):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Subscript) and _is_sys_path_expr(tgt.value):
                            if _expr_refs_artifacts(stmt.value, tainted):
                                record(stmt.lineno, "sys.path assignment referencing gitignored artifacts/")
                    check_nodes.append(stmt.value)
                    if _expr_refs_artifacts(stmt.value, tainted):
                        for tgt in stmt.targets:
                            tainted.update(_target_names(tgt))
                    else:
                        for tgt in stmt.targets:
                            for name in _target_names(tgt):
                                tainted.discard(name)
                elif isinstance(stmt, ast.AnnAssign):
                    if stmt.value is not None:
                        check_nodes.append(stmt.value)
                        if _expr_refs_artifacts(stmt.value, tainted):
                            tainted.update(_target_names(stmt.target))
                        else:
                            for name in _target_names(stmt.target):
                                tainted.discard(name)
                elif isinstance(stmt, ast.AugAssign):
                    if _is_sys_path_expr(stmt.target) and _expr_refs_artifacts(stmt.value, tainted):
                        record(stmt.lineno, "sys.path augmentation referencing gitignored artifacts/")
                    check_nodes.append(stmt.value)
                    if _expr_refs_artifacts(stmt.value, tainted):
                        tainted.update(_target_names(stmt.target))
                elif isinstance(stmt, ast.Expr):
                    # Skip module/class/function docstrings (bare string literal expression)
                    if not (isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)):
                        check_nodes.append(stmt.value)
                elif isinstance(stmt, ast.Return) and stmt.value is not None:
                    check_nodes.append(stmt.value)
                elif isinstance(stmt, ast.If):
                    check_nodes.append(stmt.test)
                elif isinstance(stmt, ast.While):
                    check_nodes.append(stmt.test)
                elif isinstance(stmt, ast.For):
                    check_nodes.append(stmt.iter)
                elif isinstance(stmt, ast.With):
                    for item in stmt.items:
                        check_nodes.append(item.context_expr)

                for root_expr in check_nodes:
                    for node in ast.walk(root_expr):
                        if isinstance(node, ast.Call):
                            leaf = _call_leaf_name(node.func)
                            # sys.path.insert / append / extend
                            if isinstance(node.func, ast.Attribute) and _is_sys_path_expr(node.func.value):
                                if leaf in {"insert", "append", "extend"} and any(
                                    _expr_refs_artifacts(arg, tainted) for arg in node.args
                                ):
                                    record(
                                        node.lineno,
                                        f"sys.path.{leaf}() injection referencing gitignored artifacts/",
                                    )
                            # site.addsitedir(...)
                            elif leaf == "addsitedir" and any(
                                _expr_refs_artifacts(arg, tainted) for arg in node.args
                            ):
                                record(node.lineno, "site.addsitedir() referencing gitignored artifacts/")
                            # importlib.import_module(...)
                            elif leaf == "import_module" and node.args:
                                arg0 = node.args[0]
                                is_art_mod = (
                                    isinstance(arg0, ast.Constant)
                                    and isinstance(arg0.value, str)
                                    and (arg0.value == "artifacts" or arg0.value.startswith("artifacts."))
                                )
                                if is_art_mod or _expr_refs_artifacts(arg0, tainted):
                                    record(node.lineno, "import_module() targeting gitignored artifacts/")
                            # spec_from_file_location / SourceFileLoader / load_source / run_path
                            elif leaf in _DYNAMIC_LOADER_CALL_NAMES and (
                                any(_expr_refs_artifacts(arg, tainted) for arg in node.args)
                                or any(_expr_refs_artifacts(kw.value, tainted) for kw in node.keywords)
                            ):
                                record(
                                    node.lineno,
                                    f"dynamic script loader {leaf}() targeting gitignored artifacts/",
                                )
                            # exec(...) / compile(...) referencing artifacts
                            elif leaf in {"exec", "compile"} and (
                                any(_expr_refs_artifacts(arg, tainted) for arg in node.args)
                                or any(_expr_refs_artifacts(kw.value, tainted) for kw in node.keywords)
                            ):
                                record(
                                    node.lineno,
                                    f"{leaf}() executing code from gitignored artifacts/",
                                )
                        if _expr_is_artifacts_py_path(node, tainted):
                            record(
                                getattr(node, "lineno", stmt.lineno),
                                "references a .py script inside gitignored artifacts/",
                            )

                # 3. Recurse into nested compound blocks with proper loop/scope isolation
                if isinstance(stmt, ast.For):
                    loop_tainted = set(tainted)
                    if _expr_refs_artifacts(stmt.iter, tainted):
                        loop_tainted.update(_target_names(stmt.target))
                    else:
                        for name in _target_names(stmt.target):
                            loop_tainted.discard(name)
                    visit_stmts(stmt.body, loop_tainted)
                    visit_stmts(stmt.orelse, tainted)
                elif isinstance(stmt, (ast.If, ast.While)):
                    visit_stmts(stmt.body, tainted)
                    visit_stmts(stmt.orelse, tainted)
                elif isinstance(stmt, ast.With):
                    with_tainted = set(tainted)
                    for item in stmt.items:
                        if item.optional_vars is not None:
                            if _expr_refs_artifacts(item.context_expr, tainted):
                                with_tainted.update(_target_names(item.optional_vars))
                            else:
                                for name in _target_names(item.optional_vars):
                                    with_tainted.discard(name)
                    visit_stmts(stmt.body, with_tainted)
                elif isinstance(stmt, ast.Try):
                    visit_stmts(stmt.body, tainted)
                    for handler in stmt.handlers:
                        visit_stmts(handler.body, tainted)
                    visit_stmts(stmt.orelse, tainted)
                    visit_stmts(stmt.finalbody, tainted)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    visit_stmts(stmt.body, tainted)

        visit_stmts(tree.body, set())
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
                + artifacts_import_failures(root, files)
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
