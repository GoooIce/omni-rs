// Row-scaled int8 GEMM: x_packed [ROWS, INNER] @ w_packed [COLS, INNER]^T -> out [ROWS, COLS] (f32).
// Uses Apple10 (M5+) Metal 4 MPP 64x64 int8 matmul2d with threadgroup epilogue (no global acc buffer).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef ROWS
#define ROWS 64
#define COLS 64
#define INNER 64
#endif

kernel void omni_int8_tile64(
    device const int* x_packed [[buffer(0)]],
    device const int* w_packed [[buffer(1)]],
    device const float* x_scale [[buffer(2)]],
    device const int* x_sum [[buffer(3)]],
    device const float* w_scale [[buffer(4)]],
    device const int* w_zero [[buffer(5)]],
    device float* out [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]]) {
    threadgroup int tile[64 * 64];

    auto a = tensor(
        reinterpret_cast<device int8_t*>(const_cast<device int*>(x_packed)),
        dextents<int, 2>{INNER, ROWS},
        array<int, 2>{1, INNER});
    auto b = tensor(
        reinterpret_cast<device int8_t*>(const_cast<device int*>(w_packed)),
        dextents<int, 2>{INNER, COLS},
        array<int, 2>{1, INNER});
    auto td = tensor(tile, dextents<int, 2>{64, 64}, array<int, 2>{1, 64});

    auto ta = a.slice(0, int(group.y) * 64);
    auto tb = b.slice(0, int(group.x) * 64);
    constexpr auto desc = matmul2d_descriptor(64, 64, int(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto accum = op.get_destination_cooperative_tensor<decltype(ta), decltype(tb), int>();
    op.run(ta, tb, accum);
    accum.store(td);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tile_row = group.y * 64;
    uint tile_col = group.x * 64;
    #pragma clang loop unroll(full)
    for (uint step = 0; step < 32; ++step) {
        uint offset = local + step * 128;
        uint row = tile_row + (offset >> 6);
        uint col = tile_col + (offset & 63);
        if (row < ROWS && col < COLS) {
            int centered = tile[offset] - x_sum[row] * w_zero[col];
            out[row * COLS + col] = float(centered) * x_scale[row] * w_scale[col];
        }
    }
}
