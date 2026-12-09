# Local Burn 0.22.1 patch — burn-router

Source: crates.io `burn-router` 0.22.1 / https://github.com/tracel-ai/burn/tree/v0.22.1/crates/burn-router.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed file: `src/interpreter.rs` only.

Purpose: add `TensorInterpreter::register_tensor_handle_id` so `crates/burn-ane`
(`metal-shared` feature) can bind an imported Metal fusion tensor handle directly
onto an existing router `TensorId` without CPU readback.
See [ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
