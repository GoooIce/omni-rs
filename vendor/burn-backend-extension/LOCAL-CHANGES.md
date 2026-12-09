# Local Burn 0.22.1 patch — burn-backend-extension

Source: crates.io `burn-backend-extension` 0.22.1 / https://github.com/tracel-ai/burn/tree/v0.22.1/crates/burn-backend-extension.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed file: `src/catalog.rs` only.

Purpose: register the feature-gated `Ane` backend variant (`cfg: "feature = \"ane\""`)
in `BACKENDS` so `burn-dispatch` macros and `#[backend_extension]` include `Ane`
in Burn 0.22.1 runtime dispatch prior to upstream `Device::external` (0.23).
See [ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
