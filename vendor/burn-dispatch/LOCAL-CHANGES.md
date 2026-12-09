# Local Burn 0.22.1 patch — burn-dispatch

Source: crates.io `burn-dispatch` 0.22.1 / https://github.com/tracel-ai/burn/tree/v0.22.1/crates/burn-dispatch.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed files:
- `Cargo.toml`: add optional `burn-ane` path dependency (`../../crates/burn-ane`, `=0.22.1`),
  `ane` feature, and weak feature forwards (`metal` -> `burn-ane?/metal-shared`, `flex` -> `burn-ane?/cpu`).
- `build.rs`: include `ane` in `local` / `backend_enabled` / `executing_backend` cfg flags.
- `src/lib.rs`: export `backends::{ane, Ane}` and `devices::{AneDevice, AneOptions, AneRuntime,
  AneStats, FallbackPolicy, ProgramCachePolicy}` selecting `Ane<Cube>` on Apple Silicon Metal
  builds and `Ane<Flex>` on CPU-only `ane`+`flex` builds.
- `src/device.rs`: add `DispatchDevice::Ane(AneDevice)`, `DispatchDeviceId::Ane = 12`, and `DispatchDevice::backend_name(&self)` exposing `<Dispatch as Backend>::name(self)`.
- `src/backend.rs`: add `DispatchGraph::Ane`, `device_count`, `enumerate`, and `Autodiff` match arms.
- `src/tensor.rs`: add `DispatchTensorKind::Ane` and `impl_dispatch_conversion!(Ane, feature = "ane")`.
- `src/ops/module.rs`: forward `ModuleOps::linear` through `#[backend_dispatch]` to `B::linear` (replacing upstream's commented-out `TODO: linear ops` stub) so `Ane`, `Cube`, `Flex`, and `Autodiff` receive native `linear` ops instead of pre-decomposed `reshape + matmul + reshape`.

Purpose: wire `crates/burn-ane` into Burn 0.22.1 runtime dispatch prior to upstream
`Device::external` (0.23). See [ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
