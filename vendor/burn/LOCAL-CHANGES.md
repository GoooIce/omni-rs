# Local Burn 0.22.1 patch — burn

Source: crates.io `burn` 0.22.1 / https://github.com/tracel-ai/burn/tree/v0.22.1/crates/burn.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed file: `Cargo.toml` only.

Purpose: expose the `ane` feature on the top-level `burn` facade by forwarding
`extension` (`burn-core/extension`) and `burn-dispatch/ane` (via an optional
`burn-dispatch` dependency with `default-features = false`). `burn-core::backend`
re-exports `burn_dispatch`'s `backends`, `devices`, and `DispatchDevice`, so all
ANE runtime types become reachable through `burn::backend` without vendoring
`burn-core` or `burn-tensor`.
See [ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
