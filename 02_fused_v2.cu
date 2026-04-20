// Layer 4 — Fused v2: v1 + occupancy fix (1024→256 threads), float4 loads,
// __expf fast-math, half2 stores. Branchless online merge per audit §L4.1.2.
// v1 was pinned to 1 block/SM by the 1024-thread count; v2's 256 threads
// unblock 6 blocks/SM on sm_86 (1,536 / 256 = 6).
// ptxas sm_86: regs=40 smem=64(dynamic, 2*8*4) spill=0, 1 barrier — 6 blocks/SM

#include "attention_common.h"

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr int NUM_WARPS  = BLOCK_SIZE / ATTN_WARP_SIZE;

__global__ __launch_bounds__(BLOCK_SIZE)
void fused_scale_softmax_f16_v2_kernel(const float* __restrict__ S_float,
                                       half*        __restrict__ S_half,
                                       float scale, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid     = threadIdx.x;
    int warp_id = tid / ATTN_WARP_SIZE;
    int lane    = tid % ATTN_WARP_SIZE;

    extern __shared__ float smem[];

    const float* row_data = S_float + (std::size_t)row * cols;
    int cols4 = cols / 4;  // cols is WMMA-aligned, so multiple of 16 → div 4

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    const float4* row_data4 = reinterpret_cast<const float4*>(row_data);

    for (int c4 = tid; c4 < cols4; c4 += BLOCK_SIZE) {
        float4 v = row_data4[c4];
        float vals[4] = {v.x * scale, v.y * scale, v.z * scale, v.w * scale};
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float val = vals[i];
            if (val == -INFINITY) continue;
            float nm = fmaxf(local_max, val);
            local_sum = local_sum * __expf(local_max - nm) + __expf(val - nm);
            local_max = nm;
        }
    }

    #pragma unroll
    for (int off = ATTN_WARP_SIZE / 2; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        float os = __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
        attn_merge(local_max, local_sum, om, os);
    }

    if (lane == 0) {
        smem[warp_id] = local_max;
        smem[NUM_WARPS + warp_id] = local_sum;
    }
    __syncthreads();

    if (tid < ATTN_WARP_SIZE) {
        local_max = (tid < NUM_WARPS) ? smem[tid] : -INFINITY;
        local_sum = (tid < NUM_WARPS) ? smem[NUM_WARPS + tid] : 0.0f;
        #pragma unroll
        for (int off = ATTN_WARP_SIZE / 2; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
            attn_merge(local_max, local_sum, om, os);
        }
        if (tid == 0) {
            smem[0] = local_max;
            smem[1] = local_sum;
        }
    }
    __syncthreads();

    float max_val = smem[0];
    float inv_sum = 1.0f / smem[1];

    half* row_out = S_half + (std::size_t)row * cols;
    for (int c4 = tid; c4 < cols4; c4 += BLOCK_SIZE) {
        float4 v = row_data4[c4];
        int base = c4 * 4;
        half h0 = __float2half(__expf(v.x * scale - max_val) * inv_sum);
        half h1 = __float2half(__expf(v.y * scale - max_val) * inv_sum);
        half h2 = __float2half(__expf(v.z * scale - max_val) * inv_sum);
        half h3 = __float2half(__expf(v.w * scale - max_val) * inv_sum);
        reinterpret_cast<__half2*>(&row_out[base])[0] = __halves2half2(h0, h1);
        reinterpret_cast<__half2*>(&row_out[base])[1] = __halves2half2(h2, h3);
    }
}

} // namespace

void fused_v2_attention_launch(const AttentionParams& p) {
    const float scale = 1.0f / std::sqrt((float)p.d);
    const int n_elem_QKV = p.N * p.d;

    float* S_float = (float*)p.dWorkspace;
    half*  KT      = (half*)((char*)p.dWorkspace + (std::size_t)p.N * p.N * sizeof(float));
    half*  S_half  = (half*)((char*)KT + (std::size_t)p.d * p.N * sizeof(half));

    dim3 t_threads(16, 16);
    dim3 t_blocks((p.d + 15) / 16, (p.N + 15) / 16);
    attn_transpose_kernel<<<t_blocks, t_threads>>>(p.dK, KT, p.N, p.d);
    CUDA_CHECK_LAST();

    attn_wmma_gemm(p.dQ, KT, S_float, p.N, p.N, p.d);

    int smem_bytes = 2 * NUM_WARPS * sizeof(float);
    fused_scale_softmax_f16_v2_kernel<<<p.N, BLOCK_SIZE, smem_bytes>>>(
        S_float, S_half, scale, p.N, p.N);
    CUDA_CHECK_LAST();

    float* O_float = S_float;
    attn_wmma_gemm(S_half, p.dV, O_float, p.N, p.d, p.N);

    attn_f32_to_f16_kernel<<<(n_elem_QKV + 255) / 256, 256>>>(O_float, p.dO, n_elem_QKV);
    CUDA_CHECK_LAST();
}
