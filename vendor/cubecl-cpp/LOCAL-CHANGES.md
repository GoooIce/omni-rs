# Local CubeCL 0.11.4 patch — cubecl-cpp

Source: crates.io `cubecl-cpp` 0.11.4 / https://github.com/tracel-ai/cubecl/tree/v0.11.4/crates/cubecl-cpp.
Original MIT and Apache-2.0 licenses are retained alongside this file.

Changed file: `src/metal/mma.rs` only.

Purpose: add M5 (`MTLGPUFamilyApple10`) Metal TensorOps (`mpp::tensor_ops::matmul2d`)
lowering on top of CubeCL 0.11.4's Pliron Metal compiler without expanding
`supported_cmma_combinations_metal` (so stock Burn and non-M5 devices never select
these instructions):
- `metal_op!(MmaManualOp, ...)`: lowers 16×32×16 `half × half + float` and
  `int8_t × int8_t → int32_t` (stored in `int32_t` registers) cooperative-tensor
  `matmul2d`, reading the optional `omni_metal_transpose_b` `BoolAttr` for transposed RHS.
- `metal_op!(InlineAsmOp, ...)`: emits raw MSL statements with positional operand
  substitution (`{0}`, `{1}`, ...) for the 64×64 device-tensor `int8 × int8 → int32`
  ConvRot `matmul2d` kernel (`crates/omni-kernel/src/int8_matmul.rs` and
  `prototypes/int8-gemm/src/lib.rs`).
- `RequiresIncludesOp<Metal>` for `MmaManualOp` and `InlineAsmOp` (when referencing
  `mpp::`): inserts `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>`.

Note: upstream `cubecl-cpp 0.11.4` already emits `[[max_total_threads_per_threadgroup(...)]]`
in `src/metal/signature.rs`, so only `src/metal/mma.rs` is patched.
See [ADR-0002](../../docs/adr/0002-int8-matmul-kernels.md),
[ADR-0003](../../docs/adr/0003-faster-implementation-wins.md), and
[ADR-0012](../../docs/adr/0012-burn-022-runtime-dispatch-and-backend-boundaries.md).
This patch is local; it has not been submitted upstream.
