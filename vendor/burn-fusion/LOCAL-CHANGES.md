# Local Burn 0.22.1 patch — burn-fusion

Source: crates.io `burn-fusion` 0.22.1 / https://github.com/tracel-ai/burn/tree/v0.22.1/crates/burn-fusion.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed file: `src/client.rs` only.

Purpose: add `GlobalFusionClient::register_external_tensor` so `crates/burn-ane`
(`metal-shared` feature) can wrap an imported zero-copy IOSurface-backed Metal
buffer as a `FusionTensor` without copying through CPU memory.
See [ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
