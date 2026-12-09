# Local CubeCL 0.11.4 patch — cubecl-environment

Source: crates.io `cubecl-environment` 0.11.4 / https://github.com/tracel-ai/cubecl/tree/v0.11.4/crates/cubecl-environment.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed file: `src/persistence/root.rs` only.

Purpose: honor `CARGO_TARGET_DIR` first in `CacheConfig::Target::root()` before
walking to the outermost `Cargo.toml`, so isolated tests and explicit target
directories keep their persistent CubeCL environment/autotune caches isolated
instead of writing into the primary workspace `target/environment`.
See [ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
