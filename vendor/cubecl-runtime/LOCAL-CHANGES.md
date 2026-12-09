# Local CubeCL 0.11.4 patch — cubecl-runtime

Source: crates.io `cubecl-runtime` 0.11.4 / https://github.com/tracel-ai/cubecl/tree/v0.11.4/crates/cubecl-runtime.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed files:
- `src/memory_management/handle.rs`: add `ManagedMemoryHandle::read_only` flag and
  `.read_only()` constructor modifier so externally imported zero-copy WGPU buffers
  (`vendor/cubecl-wgpu`, used by `crates/burn-ane` `metal-shared`) never permit
  in-place mutation (`can_mut() == false`). (`ManagedMemoryBinding::id()` is already
  upstream in 0.11.4.)
- `src/tune/local.rs` (`LocalTuner::execute`): for `burn_cubecl::kernel::attention::tune`,
  fall back across remaining autotune candidates when a cached or bucketed
  `fastest_index` rejects an unaligned runtime shape instead of panicking the
  fusion/dispatch thread. All other tuners (notably `burn_cubecl_fusion`, where
  `TuneInput::clone` forks the entire fusion `Context` and breaks buffer refcount
  uniqueness) execute `inputs` directly by value without cloning.

Note: the 0.10.0 `ComputeClient::profile` unwrap patch is no longer needed in 0.11.4,
and `CacheConfig::root` moved to `vendor/cubecl-environment`.
See [ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
