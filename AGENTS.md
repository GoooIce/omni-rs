# Working in omni-rs

- Start with [README.md](README.md) for entry points and [CODING_STANDARDS.md](CODING_STANDARDS.md) for design decisions.
- Use [docs/agent-workflow.md](docs/agent-workflow.md) for checks, compilation directories, temporary worktrees, bounded searches, one-off Python 3.12 scripts, and interruption recovery. All 12 manifests in [scripts/checks.json](scripts/checks.json) belong to the root Cargo workspace (`resolver = "3"`) and share root `target/` and root `Cargo.lock` (see [ADR-0006](docs/adr/0006-unified-cargo-workspace-and-artifact-lifecycle.md)).
- Native app behavior, desktop binary `./target/release/r2t2-makepad`, and regression commands: [prototypes/makepad/README.md](prototypes/makepad/README.md). Numerical and hardware evidence lives in [VALIDATION.md](VALIDATION.md) and the relevant module document under `docs/`.
- ConvRot int8 matmul and Apple10 precompiled MSL seam: [crates/omni-kernel/src/int8_matmul.rs](crates/omni-kernel/src/int8_matmul.rs), [crates/omni-kernel/src/int8_tile64.metal](crates/omni-kernel/src/int8_tile64.metal), and [crates/omni-kernel/src/apple.rs](crates/omni-kernel/src/apple.rs).
- Before writing or debugging a `#[cube]` kernel, read [docs/cube-dsl-pitfalls.md](docs/cube-dsl-pitfalls.md) (macro breaks, dtype defaults, weight layouts, GPU readback landmines). Performance A/B protocol and per-kernel profiling knobs: [docs/agent-workflow.md](docs/agent-workflow.md).
- LoopLFM3 recurrent adapter (`loop-lfm3-v1` contract, LFM3-Omni non-reasoning/WAV/fixture caveats): [docs/adr/0008-looplfm3-recurrent-adapter.md](docs/adr/0008-looplfm3-recurrent-adapter.md), Rust runtime in [crates/lfm3-omni](crates/lfm3-omni), offline PyTorch/JEPA-OPF training in [experiments/looplfm3/README.md](experiments/looplfm3/README.md).
- Full-duplex Chinese corpus annotation workbench & `lfm3-duplex-annotation-v1` compiler: [docs/adr/0018-lfm3-duplex-annotation-ir-and-studio.md](docs/adr/0018-lfm3-duplex-annotation-ir-and-studio.md), root project in [duplex-studio/README.md](duplex-studio/README.md) (default gitignored corpus dir `duplex-corpus/`).
- Full-duplex runtime (`crates/lfm3-duplex/`, `eval-p1a` / `serve-p1a` / `LiveP1aSession` / `p1a_ui.html`), Metal 24-token prefill cap, and `crates/lfm3-omni` zero-edit boundary: [docs/lfm3-duplex.md](docs/lfm3-duplex.md) (ADRs [0017](docs/adr/0017-lfm3-duplex-time-sliced-architecture.md), [0020](docs/adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md)).
- Full-duplex Python gates, V19 LiveMic training, RSI outer loop (`experiments/lfm3_duplex/rsi/`), and active champion (`artifacts/lfm3_duplex/rsi_engine/champion.json`): [docs/lfm3-duplex.md](docs/lfm3-duplex.md) and [experiments/lfm3_duplex/README.md](experiments/lfm3_duplex/README.md).

## Agent skills

### Issue tracker

Issues are tracked as GitHub issues in this repo, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default triage vocabulary: `needs-triage` / `needs-info` / `ready-for-agent` / `ready-for-human` / `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Local validation

Check profiles (`quick` / `metal` / `native` / `cpu`), Apple Silicon requirements, and commit-hook setup live in [docs/agent-workflow.md](docs/agent-workflow.md).

- Weight-free Metal smoke check: `./scripts/cargo run --locked --release -- --backend metal --precision f32 doctor` (must print `Backend OK`).
- Local HTTP API (`127.0.0.1:8848`): `./scripts/cargo run --manifest-path crates/omni-api/Cargo.toml -- --port 8848` (`/health` and `/v1/models` require no weights).
