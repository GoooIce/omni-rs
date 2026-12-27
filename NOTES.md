# Working Notes

Current checkpoint: `artifacts/task-checkpoint.json`.

## 2026-12-27 LFM3-Duplex V19 M3 LiveMic & repo hygiene

- Active full-duplex runtime lives in `crates/lfm3-duplex` (`eval-p1a` offline evaluation + `serve-p1a` live WebSocket server with `LiveP1aSession`, `clause_audio`, `live_mic`, and `p1a_ui.html`); see `docs/lfm3-duplex.md` and `docs/adr/0020-lfm3-duplex-p1a-continuous-stream-and-v14c-pipeline.md`.
- Promoted champion state is tracked locally in gitignored `artifacts/lfm3_duplex/rsi_engine/champion.json` (`V19_M3_ClauseAudio_LiveMic_Promoted`).

## 2026-12-09 architecture subtraction & deepening (C1–C7, ADR-0013)

Executed Candidates C1–C7 (`docs/adr/0013-architecture-subtraction-and-deep-seams.md`): slimmed `crates/omni-rsi`, retired `crates/resin-metal` / `crates/burn-ane` / WASM / legacy CoreML, unified Metal / `apple10` / `PrecompiledSource` MSL behind `crates/omni-kernel`, added zero-dep `omni-hub`, and unified `prototypes/makepad` config and readiness onto `omni-hub`. Workspace settled on stock `burn =0.22.1` with 3 minimal CubeCL patches under `vendor/` (currently 12 workspace members including `crates/lfm3-duplex`). Product design findings F1–F10 are tracked in GitHub issue #101.

## 2026-11-26 unified workspace & disk footprint (ADR-0006)

Unified detached manifests into the root Cargo workspace (`resolver = "3"`, `docs/adr/0006-unified-cargo-workspace-and-artifact-lifecycle.md`), standardized `split-debuginfo = "off"` / `package."*".debug = 0` / uniform `opt-level`, added retention-guarded `--pin-baseline` and `--prune` to `scripts/storage_report.py`, and declared Python reference dependencies in root `pyproject.toml`.

## 2026-11-25 TTS long-form & HTTP speech contract

Long-form Breeze-TTS-2 splits scripts into <=128-token speech texts with a 3-second opening Voice anchor and two-step playback in Makepad (validation in `VALIDATION.md`, GitHub issue #91). HTTP speech publishes every sample handed off before cancellation and returns `cancelled` with null result when stopped before the first sample.
