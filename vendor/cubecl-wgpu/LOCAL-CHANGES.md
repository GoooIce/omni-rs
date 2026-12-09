# Local CubeCL 0.11.4 patch — cubecl-wgpu

Source: crates.io `cubecl-wgpu` 0.11.4 / https://github.com/tracel-ai/cubecl/tree/v0.11.4/crates/cubecl-wgpu.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed files:
- `Cargo.toml` & `Cargo.toml.orig` (kept in sync): on macOS, disable default WGPU
  features and request only `std`, `metal`, `wgsl`, and `fragile-send-sync-non-atomic-wasm`,
  eliminating Vulkan/DX12/GLES crates from native macOS builds. Preserve MoltenVK
  behind the explicit `vulkan-portability` feature (also enabled by `spirv`).
- `src/backend/base.rs` & `src/backend/metal.rs`: build an explicit compute pipeline
  bind-group layout for precompiled MSL passthrough shaders (`repr: None`) on macOS
  Metal, since `wgpu 30.0.0` rejects `layout: None` for passthrough shader stages.
- `src/compute/server.rs`: expose `WgpuServer::wgpu_device()` (used by Apple10
  capability probes in `omni-kernel` and `qwen-image`, and by `burn-ane` `metal-shared`)
  and `unsafe fn WgpuServer::import_buffer(...)` (zero-copy buffer import for `burn-ane`).
- `src/compute/stream.rs`: track externally imported read-only `wgpu::Buffer` handles
  in `WgpuStream::external`, resolve them in `resource()`, bypass pool taint lookups
  in `StreamMemory`, include their bytes in `bytes_allocated()`, and reclaim freed
  entries in `cleanup_memory()` / `import_buffer()`.

See [ADR-0005](../../docs/adr/0005-burn-dependency-boundaries.md) and
[ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
