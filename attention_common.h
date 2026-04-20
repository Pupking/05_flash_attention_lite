#pragma once

// Layer 4 — Flash Attention Lite: composes Layer 1 WMMA, Layer 2 warp reduce,
// Layer 3 online softmax. Contains:
//   - AttentionParams + workspace layout
//   - transpose / scale / f32->f16 helpers
//   - WMMA GEMM kernel (FP16 in, FP32 accum) — copy of Layer 1's cp.async
//     double-buffered kernel; see //NOTE on dedup
//   - online_softmax_rows_kernel (branchless merge per audit §L3.1.2/§L4.1.2)
//   - launch_online_softmax helper

#include "common/bench_harness.h"
#include "common/cuda_primitives.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdio>
#include <cstdint>
#include <cmath>
#include <random>

// ---------------------------------------------------------------------------
// Problem + launcher contract
// ---------------------------------------------------------------------------
// Attention: O = softmax(Q @ K^T / sqrt(d)) @ V
// Q, K, V, O: [N, d] row-major FP16.

struct AttentionParams {
    const half* dQ;
    const half* dK;
    const half* dV;
    half*       dO;
    void*       dWorkspace;
    int N;      // sequence length
    int d;      // head dim
};

using AttentionLaunch = void (*)(const AttentionParams&);

// Workspace layout:
//   [0                          .. N*N*4)                 S_float  [N,N] float  (QK^T, softmax, reused as O_float)
//   [N*N*4                      .. N*N*4 + d*N*2)         KT_half  [d,N] half   (transposed K)
//   [N*N*4 + d*N*2              .. N*N*4 + d*N*2 + N*N*2) S_half   [N,N] half   (softmax output for SV GEMM)
inline std::size_t attn_workspace_bytes(int N, int d) {
    return (std::size_t)N * N * sizeof(float)
         + (std::size_t)d * N * sizeof(half)
         + (std::size_t)N * N * sizeof(half);
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

inline void fill_uniform_half(half* buf, std::size_t n,
                              float lo, float hi, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (std::size_t i = 0; i < n; ++i) buf[i] = __float2half(dist(rng));
}

// Kahan-summed FP64 CPU reference. Reads half, computes double, writes half.
inline void cpu_attention_kahan(const half* Q, const half* K, const half* V,
                                half* O, int N, int d) {
    const double scale = 1.0 / std::sqrt((double)d);
    std::vector<double> scores(N);
    for (int i = 0; i < N; ++i) {
        double max_val = -INFINITY;
        for (int j = 0; j < N; ++j) {
            double dot = 0.0, comp = 0.0;
            for (int k = 0; k < d; ++k) {
                double prod = (double)__half2float(Q[i * d + k])
                            * (double)__half2float(K[j * d + k]);
                double y = prod - comp;
                double t = dot + y;
                comp = (t - dot) - y;
                dot = t;
            }
            scores[j] = dot * scale;
            if (scores[j] > max_val) max_val = scores[j];
        }
        double sum = 0.0, comp = 0.0;
        for (int j = 0; j < N; ++j) {
            scores[j] = std::exp(scores[j] - max_val);
            double y = scores[j] - comp;
            double t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
        double inv_sum = 1.0 / sum;
        for (int k = 0; k < d; ++k) {
            double val = 0.0, comp2 = 0.0;
            for (int j = 0; j < N; ++j) {
                double prod = scores[j] * inv_sum * (double)__half2float(V[j * d + k]);
                double y = prod - comp2;
                double t = val + y;
                comp2 = (t - val) - y;
                val = t;
            }
            O[i * d + k] = __float2half((float)val);
        }
    }
}

// ---------------------------------------------------------------------------
// Online softmax row kernel — branchless merge per audit §L3.1.2 / §L4.1.2
// ---------------------------------------------------------------------------

__device__ __forceinline__
void attn_merge(float& m, float& s, float om, float os) {
    float nm = fmaxf(m, om);
    // Audit §L4.1.2 corner: both operands -INF → exp(-INF - -INF) = exp(NaN).
    // Happens when the finalise lane-pad > num_warps. Short-circuit to a
    // clean zero contribution.
    if (nm == -INFINITY) { m = nm; s = 0.0f; return; }
    s = s * __expf(m - nm) + os * __expf(om - nm);
    m = nm;
}

constexpr int ATTN_WARP_SIZE = 32;

__global__ __launch_bounds__(1024)
inline void online_softmax_rows_kernel(float* __restrict__ data, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid       = threadIdx.x;
    int blockSize = blockDim.x;
    int warp_id   = tid / ATTN_WARP_SIZE;
    int lane      = tid % ATTN_WARP_SIZE;
    int num_warps = blockSize / ATTN_WARP_SIZE;

    extern __shared__ float smem[];

    float* row_data = data + (std::size_t)row * cols;

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    for (int c = tid; c < cols; c += blockSize) {
        float val = row_data[c];
        if (val == -INFINITY) continue;        // audit §L3.1.2: masked entry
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
        float val = row_data[c];
        row_data[c] = (val == -INFINITY) ? 0.0f : __expf(val - max_val) * inv_sum;
    }
}

inline void launch_online_softmax(float* workspace, int N) {
    int threads = (N + ATTN_WARP_SIZE - 1) / ATTN_WARP_SIZE * ATTN_WARP_SIZE;
    if (threads > 1024) threads = 1024;
    if (threads < 32)   threads = 32;
    int num_warps = threads / ATTN_WARP_SIZE;
    int smem_bytes = 2 * num_warps * sizeof(float);
    online_softmax_rows_kernel<<<N, threads, smem_bytes>>>(workspace, N, N);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Helper kernels
// ---------------------------------------------------------------------------

__global__ inline void attn_transpose_kernel(const half* __restrict__ in,
                                             half*       __restrict__ out,
                                             int rows, int cols) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}

__global__ inline void attn_scale_kernel(float* __restrict__ data,
                                         float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] *= scale;
}

__global__ inline void attn_f32_to_f16_kernel(const float* __restrict__ in,
                                              half*        __restrict__ out,
                                              int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

// ---------------------------------------------------------------------------
// WMMA GEMM (FP16 inputs, FP32 accum). Copy of the cp.async double-buffered
// kernel from Layer 1 (02_wmma_cp_async.cu). Kept local to avoid pulling an
// anonymous-namespace symbol across TUs; see DEDUP note in README. Any fix
// applied to the Layer-1 kernel should be mirrored here.
// ---------------------------------------------------------------------------

using namespace nvcuda;

constexpr int ATTN_WMMA_M = 16;
constexpr int ATTN_WMMA_N = 16;
constexpr int ATTN_WMMA_K = 16;

template <int WARPS_M, int WARPS_N, int WTILE_M, int WTILE_N, int BK_>
__global__ __launch_bounds__(WARPS_M * WARPS_N * ATTN_WARP_SIZE)
inline void attn_wmma_kernel(const half* __restrict__ A,
                             const half* __restrict__ B,
                             float*      __restrict__ C,
                             int M, int N, int K) {
    constexpr int NUM_WARPS = WARPS_M * WARPS_N;
    constexpr int NTHREADS  = NUM_WARPS * ATTN_WARP_SIZE;
    constexpr int BM = WARPS_M * WTILE_M * ATTN_WMMA_M;
    constexpr int BN = WARPS_N * WTILE_N * ATTN_WMMA_N;
    constexpr int BK = BK_;
    constexpr int K_STEPS = BK / ATTN_WMMA_K;

    static_assert(BK % ATTN_WMMA_K == 0, "BK must be a multiple of WMMA_K");
    constexpr int SA_STRIDE = BK + 8;
    constexpr int SB_STRIDE = BN + 8;
    static_assert((SA_STRIDE & 7) == 0, "WMMA half LD must be multiple of 8");
    static_assert((SB_STRIDE & 7) == 0, "WMMA half LD must be multiple of 8");
    static_assert((SA_STRIDE * sizeof(half)) % 16 == 0, "SA row stride 16B-aligned");
    static_assert((SB_STRIDE * sizeof(half)) % 16 == 0, "SB row stride 16B-aligned");

    __shared__ half sA[2][BM * SA_STRIDE];
    __shared__ half sB[2][BK * SB_STRIDE];

    const int tid     = threadIdx.x;
    const int warpId  = tid / ATTN_WARP_SIZE;
    const int warpRow = warpId / WARPS_N;
    const int warpCol = warpId % WARPS_N;

    const int brow = blockIdx.y * BM;
    const int bcol = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, ATTN_WMMA_M, ATTN_WMMA_N, ATTN_WMMA_K, float> c_frag[WTILE_M][WTILE_N];
    #pragma unroll
    for (int i = 0; i < WTILE_M; i++)
        #pragma unroll
        for (int j = 0; j < WTILE_N; j++)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    constexpr int A_CHUNKS = (BM * BK) / 8;
    constexpr int B_CHUNKS = (BK * BN) / 8;

    auto load_tile_async = [&](int buf, int k) {
        #pragma unroll
        for (int idx = tid; idx < A_CHUNKS; idx += NTHREADS) {
            int r = idx / (BK / 8);
            int c = (idx % (BK / 8)) * 8;
            int gr = brow + r;
            int gc = k + c;
            half* dst = &sA[buf][r * SA_STRIDE + c];
            if (gr < M && gc + 7 < K) cp_async_16B(dst, &A[gr * K + gc]);
            else reinterpret_cast<int4*>(dst)[0] = make_int4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int idx = tid; idx < B_CHUNKS; idx += NTHREADS) {
            int r = idx / (BN / 8);
            int c = (idx % (BN / 8)) * 8;
            int gr = k + r;
            int gc = bcol + c;
            half* dst = &sB[buf][r * SB_STRIDE + c];
            if (gr < K && gc + 7 < N) cp_async_16B(dst, &B[gr * N + gc]);
            else reinterpret_cast<int4*>(dst)[0] = make_int4(0, 0, 0, 0);
        }
        cp_async_commit();
    };

    auto compute_tile = [&](int buf) {
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ks++) {
            wmma::fragment<wmma::matrix_a, ATTN_WMMA_M, ATTN_WMMA_N, ATTN_WMMA_K, half, wmma::row_major> a_frag[WTILE_M];
            wmma::fragment<wmma::matrix_b, ATTN_WMMA_M, ATTN_WMMA_N, ATTN_WMMA_K, half, wmma::row_major> b_frag[WTILE_N];
            #pragma unroll
            for (int i = 0; i < WTILE_M; i++) {
                int aRow = (warpRow * WTILE_M + i) * ATTN_WMMA_M;
                wmma::load_matrix_sync(a_frag[i], &sA[buf][aRow * SA_STRIDE + ks * ATTN_WMMA_K], SA_STRIDE);
            }
            #pragma unroll
            for (int j = 0; j < WTILE_N; j++) {
                int bCol = (warpCol * WTILE_N + j) * ATTN_WMMA_N;
                wmma::load_matrix_sync(b_frag[j], &sB[buf][ks * ATTN_WMMA_K * SB_STRIDE + bCol], SB_STRIDE);
            }
            #pragma unroll
            for (int i = 0; i < WTILE_M; i++)
                #pragma unroll
                for (int j = 0; j < WTILE_N; j++)
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
    };

    const int num_k_tiles = (K + BK - 1) / BK;
    load_tile_async(0, 0);
    for (int t = 0; t < num_k_tiles - 1; t++) {
        int cur  = t & 1;
        int next = 1 - cur;
        load_tile_async(next, (t + 1) * BK);
        cp_async_wait_group<1>();
        __syncthreads();
        compute_tile(cur);
        __syncthreads();
    }
    {
        int cur = (num_k_tiles - 1) & 1;
        cp_async_wait_group<0>();
        __syncthreads();
        compute_tile(cur);
    }

    #pragma unroll
    for (int i = 0; i < WTILE_M; i++) {
        #pragma unroll
        for (int j = 0; j < WTILE_N; j++) {
            int outRow = brow + (warpRow * WTILE_M + i) * ATTN_WMMA_M;
            int outCol = bcol + (warpCol * WTILE_N + j) * ATTN_WMMA_N;
            if (outRow < M && outCol < N)
                wmma::store_matrix_sync(C + outRow * N + outCol, c_frag[i][j], N, wmma::mem_row_major);
        }
    }
}

inline void attn_wmma_gemm(const half* A, const half* B, float* C,
                           int M, int N_out, int K) {
    constexpr int WARPS_M = 4, WARPS_N = 2, WTILE_M = 2, WTILE_N = 2, BK = 32;
    constexpr int BM = WARPS_M * WTILE_M * ATTN_WMMA_M;
    constexpr int BN = WARPS_N * WTILE_N * ATTN_WMMA_N;
    constexpr int NTHREADS = WARPS_M * WARPS_N * ATTN_WARP_SIZE;

    auto kernel = attn_wmma_kernel<WARPS_M, WARPS_N, WTILE_M, WTILE_N, BK>;
    static bool opt_in_done = false;
    if (!opt_in_done) {
        CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        opt_in_done = true;
    }

    dim3 block(NTHREADS);
    dim3 grid((N_out + BN - 1) / BN, (M + BM - 1) / BM);
    kernel<<<grid, block>>>(A, B, C, M, N_out, K);
    CUDA_CHECK_LAST();
}
