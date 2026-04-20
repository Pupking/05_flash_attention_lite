// Layer 4 — Fused scale + softmax + f32->f16 into one kernel.
// Removes 2 kernel launches and 2 extra GMEM passes over the N×N scores.
// Uses the branchless online-softmax merge (audit §L4.1.2 / §L3.1.2).
// ptxas sm_86: regs=23 smem=256(dynamic, 2*num_warps*4, 32 warps) spill=0, 1 barrier

#include "attention_common.h"

namespace {

__global__ __launch_bounds__(1024)
void fused_scale_softmax_f16_kernel(const float* __restrict__ S_float,
                                    half*        __restrict__ S_half,
                                    float scale, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid       = threadIdx.x;
    int blockSize = blockDim.x;
    int warp_id   = tid / ATTN_WARP_SIZE;
    int lane      = tid % ATTN_WARP_SIZE;
    int num_warps = blockSize / ATTN_WARP_SIZE;

    extern __shared__ float smem[];

    const float* row_data = S_float + (std::size_t)row * cols;

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    for (int c = tid; c < cols; c += blockSize) {
        float val = row_data[c] * scale;
        if (val == -INFINITY) continue;
        float nm = fmaxf(local_max, val);
        local_sum = local_sum * __expf(local_max - nm) + __expf(val - nm);
        local_max = nm;
    }

    #pragma unroll
    for (int off = ATTN_WARP_SIZE / 2; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        float os = __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
        attn_merge(local_max, local_sum, om, os);
    }

    if (lane == 0) {
        smem[warp_id] = local_max;
        smem[num_warps + warp_id] = local_sum;
    }
    __syncthreads();

    if (tid < ATTN_WARP_SIZE) {
        local_max = (tid < num_warps) ? smem[tid] : -INFINITY;
        local_sum = (tid < num_warps) ? smem[num_warps + tid] : 0.0f;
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

    for (int c = tid; c < cols; c += blockSize) {
        float val = row_data[c] * scale;
        float sm_val = (val == -INFINITY) ? 0.0f : __expf(val - max_val) * inv_sum;
        S_half[(std::size_t)row * cols + c] = __float2half(sm_val);
    }
}

} // namespace

void fused_sdp_attention_launch(const AttentionParams& p) {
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

    int threads = (p.N + ATTN_WARP_SIZE - 1) / ATTN_WARP_SIZE * ATTN_WARP_SIZE;
    if (threads > 1024) threads = 1024;
    if (threads < 32)   threads = 32;
    int num_warps = threads / ATTN_WARP_SIZE;
    int smem_bytes = 2 * num_warps * sizeof(float);
    fused_scale_softmax_f16_kernel<<<p.N, threads, smem_bytes>>>(
        S_float, S_half, scale, p.N, p.N);
    CUDA_CHECK_LAST();

    float* O_float = S_float;
    attn_wmma_gemm(S_half, p.dV, O_float, p.N, p.d, p.N);

    attn_f32_to_f16_kernel<<<(n_elem_QKV + 255) / 256, 256>>>(O_float, p.dO, n_elem_QKV);
    CUDA_CHECK_LAST();
}
