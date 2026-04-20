// Layer 4 — Naive attention: 7 kernel launches, materialise N×N scores in GMEM.
// Pipeline: transpose K -> WMMA QK^T -> scale -> softmax -> f32->f16 -> WMMA SV -> f32->f16.

#include "attention_common.h"

void naive_attention_launch(const AttentionParams& p) {
    const float scale = 1.0f / std::sqrt((float)p.d);
    const int n_elem_S   = p.N * p.N;
    const int n_elem_QKV = p.N * p.d;

    float* S_float = (float*)p.dWorkspace;
    half*  KT      = (half*)((char*)p.dWorkspace + (std::size_t)p.N * p.N * sizeof(float));
    half*  S_half  = (half*)((char*)KT + (std::size_t)p.d * p.N * sizeof(half));

    dim3 t_threads(16, 16);
    dim3 t_blocks((p.d + 15) / 16, (p.N + 15) / 16);
    attn_transpose_kernel<<<t_blocks, t_threads>>>(p.dK, KT, p.N, p.d);
    CUDA_CHECK_LAST();

    attn_wmma_gemm(p.dQ, KT, S_float, p.N, p.N, p.d);

    int blocks256 = (n_elem_S + 255) / 256;
    attn_scale_kernel<<<blocks256, 256>>>(S_float, scale, n_elem_S);
    CUDA_CHECK_LAST();

    launch_online_softmax(S_float, p.N);

    attn_f32_to_f16_kernel<<<(n_elem_S + 255) / 256, 256>>>(S_float, S_half, n_elem_S);
    CUDA_CHECK_LAST();

    float* O_float = S_float;
    attn_wmma_gemm(S_half, p.dV, O_float, p.N, p.d, p.N);

    attn_f32_to_f16_kernel<<<(n_elem_QKV + 255) / 256, 256>>>(O_float, p.dO, n_elem_QKV);
    CUDA_CHECK_LAST();
}
