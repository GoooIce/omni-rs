# Checks and recovery

Use a login shell with `cargo`, `rustc` and `uv` on PATH. `./scripts/check` selects Python 3.12 via uv and `.python-version`. For one-off Python scripts that need Python 3.12+ stdlib modules (such as `tomllib`), run `uv run --no-project --python 3.12 python ...` instead of bare `python3`. Python dependencies for official model comparisons remain separate from the production runtime. Routine validation and default builds target Apple Silicon macOS with Metal, while portable compute backends (`wgpu` / `cpu`) stay decoupled from the Apple accelerator layer (`metal`, Neural Accelerator TensorOps, precompiled MSL) per [ADR-0007](adr/0007-platform-backend-and-provider-boundaries.md) and [ADR-0013](adr/0013-architecture-subtraction-and-deep-seams.md). WASM and browser WebGPU remain retired.

| Command | Coverage | Requirements |
| --- | --- | --- |
| `./scripts/check quick` | Live Cargo layout, profile policy, documented Cargo commands, steering-doc relative links, single `Device::metal()` / `omni-kernel` GPU seam, manifest coverage, runtime and portable-dependency boundaries (`cargo tree --offline --locked` for `cpu`/`wgpu` closures plus portable kernel/image/desktop/lfm3 unit tests), local-only workflow policy, Python tests, attention negative controls and formatting | Rust with rustfmt; no weights or device |
| `./scripts/check metal` | Hook wiring, quick checks, full `--workspace --all-targets` check, Clippy and tests for registered Metal manifests; production attention benchmark against the independent CPU f64 oracle | Real Apple Silicon Mac with rustfmt and clippy |
| `./scripts/check native` | Build native app and ASR harness; ASR matrix, native pause/resume, lifecycle, TTS and music checks, including long streams and muted device callbacks | Logged-in macOS desktop, local weights/recordings and an output device |
| `./scripts/check cpu` | Optional CPU diagnostics: quick checks, Clippy and library/integration tests for registered CPU-capable manifests | Rust with rustfmt and clippy; no weights |
| `./scripts/check status` | Latest five check reports and their resume commands | Existing reports |

Use `--list` to inspect a profile without executing it. The coverage source is `scripts/checks.json`; adding a crate without registering it fails the quick check. Remote CI is disabled; the repository gate rejects GitHub workflow YAML files. Run `metal` locally for routine GPU acceptance, and the affected `native` harness for desktop behavior. CPU checks remain an explicit diagnostic.

Install local commit checks with `./scripts/install-hooks.py`, then verify them with `./scripts/install-hooks.py --check`. The installer preserves an existing hook under `artifacts/hooks/` and installs a forwarder that resolves the current checkout at invocation time, honoring `core.hooksPath`. Updates to `scripts/pre-commit` take effect immediately in every checkout using that hook. The Metal profile checks this wiring before running. Before compiling, the hook checks the live layout and repository policy. It then uses `./scripts/cargo check --locked` for staged source owners and their transitive dependents, followed by quick. The root manifest optionally depends on `omni-kernel`, so a dependency change in `crates/omni-kernel/Cargo.toml` refreshes the unified root `Cargo.lock` in the same commit. The root `--locked` check fails until that root lock is current.

## Local artifacts and worktrees

Temporary worktrees belong under the primary checkout's ignored `artifacts/worktrees/`; keep their notes and evidence under `artifacts/`. Linked worktrees keep their own local `target/` (do not symlink into the primary `target/`). Before removing a finished worktree, check for active use and uncommitted or ignored files, preserve needed data, then use `git worktree remove`.

`artifacts/` stays gitignored and holds check logs, waveforms, upstream checkouts and one-off measurements. Durable contracts and decisions go in `docs/`. A note that exists only under `artifacts/` is local evidence, not something the next checkout can read.

Inspect storage on demand with `./scripts/storage-report`. It saves raw JSON and prints the largest groups, scan errors and observed open paths. `--path` selects directories, `--max-seconds` bounds traversal, and partial reports return exit 2. The scan skips symlinks and nested mounts and deduplicates hard links across the selection. Incremental bytes are part of their build group, and allocated bytes are not a promise of reclaimable disk space. An absent open-file observation does not establish that a path is unused.

Record ownership when creating a long-lived experiment or pinned baseline:

```sh
./scripts/storage-report --record artifacts/run-001 --owner issue-123 \
  --purpose "Development experiment" --keep active
```

Records live in the primary checkout's `artifacts/storage-retention.json`; `--keep pinned` marks a retained baseline, while `--keep review --review-after 2027-01-01` schedules a review date. Pin standalone ADR-0003 A/B executables under `artifacts/baselines/<tag>/` with `./scripts/storage-report --pin-baseline <binary> --tag <name> --purpose "..."` instead of keeping whole Cargo build trees under `target/`. Preview or execute retention-guarded cleanup of unregistered `target/*` trees, stale `.rcgu.o` files, old `deps/`/`examples/` artifacts and rotated check runs with `./scripts/storage-report --prune-dry-run` and `./scripts/storage-report --prune`.

## Compilation directories

All 11 manifests in `scripts/checks.json` belong to the unified root Cargo workspace (`resolver = "3"`, see [ADR-0006](adr/0006-unified-cargo-workspace-and-artifact-lifecycle.md)) and share one workspace `Cargo.lock`, one `[patch.crates-io]`, one `[profile.*]` and one checkout-local `target/`. Linked worktrees keep their own local `target/` instead of symlinking into the primary checkout so Cargo's absolute-path hashing never pollutes the primary `target/`.

`./scripts/check` and `./scripts/cargo` resolve output paths from `scripts/checks.json`. Use `./scripts/cargo` for builds, tests and runs; it checks the live layout before launching Cargo and keeps program arguments after `--` intact. Run `uv run --no-project --python 3.12 python scripts/share-target.py` to remove any obsolete member or cross-worktree `target` symlinks (`--check` is read-only and is the first step of each check profile and the commit hook). Setup rejects real member `target/` directories so their contents are reconciled before removal.

Routine `dev` and inherited `test` builds use `debug = "line-tables-only"`, `split-debuginfo = "off"`, `incremental = false`, `opt-level = 1`, and `[profile.dev.package."*"] opt-level = 2, debug = 0` in root `Cargo.toml`. Member manifests must not declare `[profile.*]` or `[patch.*]`. Local Cargo configuration and environment overrides are checked before routine acceptance. Full variable/type debugging is an explicit, separately named output (`split-debuginfo = "packed"`):

```sh
./scripts/cargo test --manifest-path crates/omni-kernel/Cargo.toml --profile debug-full
```

`debug-full` inherits the workspace's dev optimization, enables full packed DWARF debug information and incremental compilation, and writes under `target/debug-full/`. Release settings are independent. Shell examples in README/docs are checked for unregistered target overrides. Development-only Python reference oracles are declared in root `pyproject.toml` (`uv run --group <name> python scripts/...`) rather than per-model `.venv-*` directories.

The Metal profile leaves any explicitly registered full-weight CPU-only integration tests in the optional CPU diagnostic. Every exclusion has an existing target and reason in `cpu_only_tests`, checked by the repository gate. Newly added integration targets are included automatically. The Metal profile explicitly includes the normally ignored Breeze tensor and shared-kernel tests. Makepad's audible output-device unit test stays ignored there; the native profile exercises device timing, drain and cancellation through the existing muted TTS suite.

Clippy is strict for `hy-mt`, `omni-api`, `omni-hub`, and `omni-kernel`, whose existing checks enforce warning-free code. Other packages still have existing style warnings; those warnings remain visible in logs. `check_repo.py` catches named Python/MLX Cargo dependencies, aliases, literal subprocess launches, direct `Device::metal(...)` calls outside `omni-kernel`, direct `objc2-metal`/`cubecl-wgpu` dependencies outside `omni-kernel`, and broken relative links in steering docs. It does not prove the absence of every possible FFI or indirect runtime path; review that boundary using `CODING_STANDARDS.md`.

Changes to native streaming, pause/stop or playback require the affected native regression suite. These suites inject recorded PCM and automate production callbacks; physical microphone capture and subjective listening require separate evidence. For ASR variants, reference generation and model-specific performance gates, follow `VALIDATION.md` and the relevant module README. The common profiles do not replace those specialized checks.

The native suite uses the existing ASR, translation, TTS, image and four music model directories, `artifacts/breeze-design/ui-initial/design-reused.wav`, `artifacts/music-validation/composition.wav`, the upstream `resources/test.wav` under `artifacts/Confucius4-R2T2-upstream/`, and the audio pinned by `docs/eval/mandarin-v1.json`. These local recordings and weights are prerequisites, not downloaded automatically by the runner. Missing inputs fail the relevant step. Music checks cover the native entry, real analysis/transcription/two generation modes, edit protection, stereo exports and muted playback, cancellation and recovery.

The pause validator checks each tail once processing reaches three seconds into that pause, while capture is still open, with a bounded wait. Its report includes the processed-audio checkpoint and wall-time lag. This establishes tail correctness and records timing separately; the native pipeline document explains the latency limits of the stable-tail policy.

## Vendored dependencies

Burn backend, platform-decoupling, and architecture-subtraction dependency rules are recorded in
[ADR-0005](adr/0005-burn-dependency-boundaries.md),
[ADR-0007](adr/0007-platform-backend-and-provider-boundaries.md),
[ADR-0012](adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md), and
[ADR-0013](adr/0013-architecture-subtraction-and-deep-seams.md). Quick checks
validate direct versions, explicit features, aliases, target-specific
declarations, and locked portable (`cpu` / `wgpu`) `cargo tree --offline --locked`
graphs for every decoupled manifest (ensuring `objc2-metal` and `cubecl-cpp`
stay out of portable closures) alongside portable unit tests for
`omni-kernel`, `omni-qwen-image`, `r2t2-makepad`, and `omni-lfm3`. Metal checks
also inspect locked normal/build dependency graphs for every registered manifest
on Apple Silicon macOS, selected GPU features, aligned shared-library versions
and vendored patch routing. Dev/test graphs deliberately retain numerical
references; production default/metal/wgpu dependency graphs contain zero
`burn-autodiff`.

Patches under `[patch.crates-io]` live once in the root workspace `Cargo.toml` (ADR-0006); member manifests must not declare `[patch.*]`. Each vendored crate under `vendor/` documents its delta in a `LOCAL-CHANGES.md` next to its sources.

## Logs and interruptions

Each run writes `artifacts/checks/<timestamp>-<profile>/report.json` atomically and a separate log per step. Reports include commands, exit status, elapsed time, source hash and toolchain. The runner stops at the first failing step and prints a bounded log tail. The attention benchmark saves JSON stdout separately from compiler diagnostics.

Live layout, profile and hook preflights run again on resume, even when sources are unchanged. Reports record free space around each step; Cargo steps require at least 8 GiB free before launch. An interrupted or low-space run leaves existing outputs intact for inspection.

After interruption, inspect `./scripts/check status`, then use the report's `resume_command`. Resume writes a new report. A CPU resume reruns every step, even if the source and recorded environment are unchanged: the runner cannot fully establish that external Cargo configuration, compiler inputs and backend identity are unchanged. A quick resume may reuse passed steps only with unchanged sources, recorded environment and commands; missing logs and failed/running steps run again. Hardware checks always run anew. Model weights and hardware state are external inputs and are never certified by a reused CPU result.

Before a long operation, keep the current objective, branch, approved scope, accepted decisions, changed paths, last report path and next command in `artifacts/task-checkpoint.json`. Keep its top-level fields about the current task; put older task records under `artifacts/` and link them from `history`. `NOTES.md` is a short human-readable summary pointing to that checkpoint and its history. Refresh both when a phase completes or a blocker changes. On continuation, read the current checkpoint and reports before opening historical records. A model/server streaming failure may prevent a final message even after files were written: inspect artifacts and running processes first. This repository's runner preserves local work; it cannot retry the hosting assistant's failed model stream.

## Performance measurement

Absolute wall times on this machine swing with GPU thermal state (plain decode has measured 134→422 ms/token for the same workload). Performance claims therefore need an interleaved, same-state A/B:

- Run the two variants back to back, alternating (old, new, old, new), on identical prompts/inputs and output budgets, and compare only within one thermal window.
- Pin durable A/B release binaries under `artifacts/baselines/<tag>/` with `./scripts/storage-report --pin-baseline <binary> --tag <name> --purpose "..."`. Do not rely on source backups under `/tmp` — they are volatile.
- Per-kernel launch counts and approximate queue timings come from the CubeCL profiler logger: `CUBECL_DEBUG_OPTION=profile` (or `profile-medium`/`profile-full`) plus a sink from `CUBECL_DEBUG_LOG` (`stdout`, `stderr`, `1` for `/tmp/cubecl.log`, or a path). Output streams one `| duration | KernelName |` line per launch (count with grep); it slows execution, so use it for structure, not wall-time claims. Env must be set before the first GPU client initializes.
- Profiler per-kernel durations are queue-drain artifacts, not isolated execution times: under async batch submission the sync point charges the drain to whichever kernel it lands in. Launch counts stay exact. For per-kernel costs comparable across code variants, use an isolated micro-benchmark (one entry point in a loop with a single trailing sync).
- Perf claims written to `VALIDATION.md` or `artifacts/task-checkpoint.json` must name their source — isolated bench, profile log, or clean wall — and numbers from different sources are never compared or used as premises for each other.
- First-run numbers for a new shape pay one-time autotune compilation (cached persistently under `target/autotune`), so warm up before measuring. Historical evidence and A/B tables live in `VALIDATION.md`.
- Sustained GPU load can put the machine into a temporary degraded state (uniformly ~2.5× slower with no `pmset` thermal warning) that recovers after minutes idle. Never run tests and benchmarks concurrently: they contend for the GPU and pollute each other.
- Prefer a same-binary kill switch (env var) over cross-binary A/Bs when feasible, and confirm the benchmark binary was actually relinked before trusting numbers.

## Bounded inspection

This working copy may have no `.git` directory. Use `./scripts/rg` (or `rg --no-require-git`) so `.gitignore` still excludes build products, weights and artifacts. Narrow searches to likely directories and use file names before reading bodies. Keep full command output in the per-step logs; show a concise result and the relevant tail instead of dumping full logs, JSON histories or base64 data into the conversation.
