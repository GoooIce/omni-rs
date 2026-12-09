// FlashAttention-2 (D=128, FP16 I/O, FP32 online softmax & accumulation) on Apple10 (M5+) MPP.
// M5 cooperative-tensor lane coordinates follow Apple's published NAX layout (see ../THIRD_PARTY.md).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef CAUSAL
#define CAUSAL 0
#endif
#ifndef ALIGN_Q
#define ALIGN_Q 0
#endif
#ifndef ALIGN_K
#define ALIGN_K 0
#endif

template <typename PvOp, typename AccTile>
inline void pv_accumulate(
    thread PvOp& pv_op,
    thread const half (&probabilities)[16],
    device const half4* v,
    ulong vb4,
    ulong v_s2_4,
    ulong start,
    ulong kl,
    uint row,
    uint col4,
    uint n,
    thread AccTile& acc) {
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 2; ++t) {
        auto a = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
        auto b = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            ulong kr = start + t * 16 + row + r * 8;
            uint vc4 = n * 8 + col4;
            half4 v0 = half4(0.0h);
            half4 v1 = half4(0.0h);
            if (ALIGN_K || kr < kl) {
                ulong base = vb4 + kr * v_s2_4 + vc4;
                v0 = v[base];
                v1 = v[base + 4];
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                a[r * 4 + j] = probabilities[t * 8 + r * 4 + j];
                b[r * 4 + j] = v0[j];
                b[8 + r * 4 + j] = v1[j];
            }
        }
        pv_op.run(a, b, acc);
    }
}

template <typename AccTile>
inline void rescale_acc(thread AccTile& acc, float c0, float c1) {
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 2; ++t) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            acc[t * 8 + j] *= c0;
            acc[t * 8 + 4 + j] *= c1;
        }
    }
}

template <typename AccTile>
inline void store_acc(
    thread const AccTile& acc,
    device half* out,
    ulong ob,
    ulong query_start,
    ulong ql,
    uint row,
    uint col,
    uint n,
    float inv_denom0,
    float inv_denom1) {
    ulong qr0 = query_start + row;
    ulong qr1 = query_start + row + 8;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 2; ++t) {
        uint d = (n * 2 + t) * 16 + col;
        if (qr0 < ql) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                out[ob + qr0 * 128 + d + j] = half(acc[t * 8 + j] * inv_denom0);
            }
        }
        if (qr1 < ql) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                out[ob + qr1 * 128 + d + j] = half(acc[t * 8 + 4 + j] * inv_denom1);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen_flash_attention(
    device const half4* q [[buffer(0)]],
    device const half4* k [[buffer(1)]],
    device const half4* v [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant ulong* info [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint plane [[simdgroup_index_in_threadgroup]]) {
    const ulong ql = info[0];
    const ulong kl = info[1];
    const ulong gqa_ratio = info[2];
    const ulong offset = info[3];
    const ulong q_s0_4 = info[4];
    const ulong q_s1_4 = info[5];
    const ulong q_s2_4 = info[6];
    const ulong k_s0_4 = info[7];
    const ulong k_s1_4 = info[8];
    const ulong k_s2_4 = info[9];
    const ulong v_s0_4 = info[10];
    const ulong v_s1_4 = info[11];
    const ulong v_s2_4 = info[12];
    const ulong o_s0 = info[13];
    const ulong o_s1 = info[14];

    // A 16x16 cooperative tensor: two rows, four adjacent columns per lane.
    const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint col4 = ((lane >> 2) & 2) | (lane & 1);
    const uint col = col4 * 4;
    const ulong query_start = ulong(group.x) * 64 + ulong(plane) * 16;
    const ulong head = ulong(group.y);
    const ulong batch = ulong(group.z);
    const ulong kv_head = head / gqa_ratio;

    const ulong qb4 = batch * q_s0_4 + head * q_s1_4;
    const ulong kb4 = batch * k_s0_4 + kv_head * k_s1_4;
    const ulong vb4 = batch * v_s0_4 + kv_head * v_s1_4;
    const ulong ob = batch * o_s0 + head * o_s1;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using qk_a_t = decltype(qk_op.get_left_input_cooperative_tensor<half, half, float>());
    using qk_b_t = decltype(qk_op.get_right_input_cooperative_tensor<half, half, float>());
    using pv_a_t = decltype(pv_op.get_left_input_cooperative_tensor<half, half, float>());
    using pv_b_t = decltype(pv_op.get_right_input_cooperative_tensor<half, half, float>());

    auto acc0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<pv_a_t>, metal::remove_addrspace_t<pv_b_t>, float>();
    auto acc1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<pv_a_t>, metal::remove_addrspace_t<pv_b_t>, float>();
    auto acc2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<pv_a_t>, metal::remove_addrspace_t<pv_b_t>, float>();
    auto acc3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<pv_a_t>, metal::remove_addrspace_t<pv_b_t>, float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
        acc2[i] = 0.0f;
        acc3[i] = 0.0f;
    }

    float maximum[2] = {-3.402823466e38f, -3.402823466e38f};
    float denominator[2] = {0.0f, 0.0f};

    ulong end = kl;
    if (CAUSAL) {
        ulong causal_end = ulong(group.x) * 64 + 64 + offset;
        end = kl < causal_end ? kl : causal_end;
    }
    const ulong num_blocks = (end + 31) / 32;

    for (ulong block = 0; block < num_blocks; ++block) {
        const ulong start = block * 32;
        auto scores = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<qk_a_t>, metal::remove_addrspace_t<qk_b_t>, float>();
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            scores[i] = 0.0f;
        }

        // Q (16x128) times K^T (128x32), accumulating in FP32 cooperative registers.
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 8; ++t) {
            auto a = qk_op.get_left_input_cooperative_tensor<half, half, float>();
            auto b = qk_op.get_right_input_cooperative_tensor<half, half, float>();
            uint d4 = t * 4 + col4;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
                ulong qr = query_start + row + r * 8;
                ulong kr = start + row + r * 8;
                half4 q4 = half4(0.0h);
                half4 k0 = half4(0.0h);
                half4 k1 = half4(0.0h);
                if (ALIGN_Q || qr < ql) {
                    q4 = q[qb4 + qr * q_s2_4 + d4];
                }
                if (ALIGN_K || kr < kl) {
                    k0 = k[kb4 + kr * k_s2_4 + d4];
                }
                if (ALIGN_K || kr + 16 < kl) {
                    k1 = k[kb4 + (kr + 16) * k_s2_4 + d4];
                }
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    a[r * 4 + j] = q4[j];
                    b[r * 4 + j] = k0[j];
                    b[8 + r * 4 + j] = k1[j];
                }
            }
            qk_op.run(a, b, scores);
        }

        half probabilities[16];
        float correction[2];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            ulong qr = query_start + row + r * 8;
            float peak = -3.402823466e38f;
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 2; ++t) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    uint idx = t * 8 + r * 4 + j;
                    ulong kr = start + t * 16 + col + j;
                    float s = scores[idx] * 0.08838834764831845f;
                    if (kr >= kl || (CAUSAL && kr > qr + offset)) {
                        s = -3.402823466e38f;
                    }
                    scores[idx] = s;
                    peak = max(peak, s);
                }
            }
            peak = max(peak, simd_shuffle_xor(peak, 1));
            peak = max(peak, simd_shuffle_xor(peak, 8));
            float next_max = max(maximum[r], peak);
            float corr = exp(maximum[r] - next_max);
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 2; ++t) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    uint idx = t * 8 + r * 4 + j;
                    ulong kr = start + t * 16 + col + j;
                    float p = exp(scores[idx] - next_max);
                    if (kr >= kl || (CAUSAL && kr > qr + offset)) {
                        p = 0.0f;
                    }
                    probabilities[idx] = half(p);
                    sum += p;
                }
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            denominator[r] = denominator[r] * corr + sum;
            maximum[r] = next_max;
            correction[r] = corr;
        }

        rescale_acc(acc0, correction[0], correction[1]);
        rescale_acc(acc1, correction[0], correction[1]);
        rescale_acc(acc2, correction[0], correction[1]);
        rescale_acc(acc3, correction[0], correction[1]);

        // P (16x32) times V (32x128), keeping the online accumulator in registers.
        pv_accumulate(pv_op, probabilities, v, vb4, v_s2_4, start, kl, row, col4, 0, acc0);
        pv_accumulate(pv_op, probabilities, v, vb4, v_s2_4, start, kl, row, col4, 1, acc1);
        pv_accumulate(pv_op, probabilities, v, vb4, v_s2_4, start, kl, row, col4, 2, acc2);
        pv_accumulate(pv_op, probabilities, v, vb4, v_s2_4, start, kl, row, col4, 3, acc3);
    }

    float inv_denom0 = 1.0f / denominator[0];
    float inv_denom1 = 1.0f / denominator[1];
    store_acc(acc0, out, ob, query_start, ql, row, col, 0, inv_denom0, inv_denom1);
    store_acc(acc1, out, ob, query_start, ql, row, col, 1, inv_denom0, inv_denom1);
    store_acc(acc2, out, ob, query_start, ql, row, col, 2, inv_denom0, inv_denom1);
    store_acc(acc3, out, ob, query_start, ql, row, col, 3, inv_denom0, inv_denom1);
}
