// Layer 4 driver. 3 custom attention variants + cuDNN SDPA baseline at
// N = 1024, d = 64 (single-head, unmasked). Kahan-FP64 CPU reference for
// verify; audit §L4.1.2 branchless online softmax applied throughout.

#include "common/bench_harness.h"
#include "attention_common.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void naive_attention_launch(const AttentionParams& p);
void fused_sdp_attention_launch(const AttentionParams& p);
void fused_v2_attention_launch(const AttentionParams& p);
void cudnn_sdpa_launch(const AttentionParams& p);

namespace {

struct Args {
    int N      = 1024;
    int d      = 64;
    int warmup = 3;
    int iters  = 20;
    int runs   = 5;
    unsigned seed = 0xC0FFEEu;
    std::string kernel = "all";
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if      (k == "--N")      a.N      = std::atoi(next("--N"));
        else if (k == "--d")      a.d      = std::atoi(next("--d"));
        else if (k == "--warmup") a.warmup = std::atoi(next("--warmup"));
        else if (k == "--iters")  a.iters  = std::atoi(next("--iters"));
        else if (k == "--runs")   a.runs   = std::atoi(next("--runs"));
        else if (k == "--seed")   a.seed   = (unsigned)std::strtoul(next("--seed"), nullptr, 0);
        else if (k == "--kernel") a.kernel = next("--kernel");
        else { std::fprintf(stderr, "unknown arg: %s\n", k.c_str()); std::exit(2); }
    }
    return a;
}

double gflops_of(int N, int d, double median_ms) {
    // QK^T: 2 N^2 d flops; SV: 2 N^2 d flops; total 4 N^2 d.
    const double flops = 4.0 * (double)N * (double)N * (double)d;
    return (flops / 1.0e9) / (median_ms / 1.0e3);
}

} // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    const int N = args.N, d = args.d;
    if (N % ATTN_WMMA_M || d % ATTN_WMMA_K) {
        std::fprintf(stderr, "N, d must be multiples of %d (WMMA shape)\n", ATTN_WMMA_M);
        return 2;
    }

    const std::size_t qkv = (std::size_t)N * d;
    const std::size_t qkv_bytes = qkv * sizeof(half);
    const std::size_t ws_bytes  = attn_workspace_bytes(N, d);

    std::vector<half> hQ(qkv), hK(qkv), hV(qkv), hRef(qkv), hGot(qkv);
    fill_uniform_half(hQ.data(), qkv, 0.0f, 0.5f, args.seed ^ 0xA1u);
    fill_uniform_half(hK.data(), qkv, 0.0f, 0.5f, args.seed ^ 0xB2u);
    fill_uniform_half(hV.data(), qkv, 0.0f, 0.5f, args.seed ^ 0xC3u);

    cpu_attention_kahan(hQ.data(), hK.data(), hV.data(), hRef.data(), N, d);

    half *dQ, *dK, *dV, *dO;
    void *dWorkspace;
    CUDA_CHECK(cudaMalloc(&dQ,         qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dK,         qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dV,         qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dO,         qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dWorkspace, ws_bytes));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), qkv_bytes, cudaMemcpyHostToDevice));

    AttentionParams p{dQ, dK, dV, dO, dWorkspace, N, d};

    KernelRegistry<AttentionLaunch> registry;
    registry.emplace_back("naive",     naive_attention_launch);
    registry.emplace_back("fused_sdp", fused_sdp_attention_launch);
    registry.emplace_back("fused_v2",  fused_v2_attention_launch);
    registry.emplace_back("cudnn",     cudnn_sdpa_launch);

    // FP16 attention outputs: tolerance atol 2e-2 abs (FP16 rounding bound per
    // half) + rtol 1e-2 for matmul accumulation noise. Looser than Layer 1's
    // WMMA-only tolerance because attention compounds softmax + 2 matmuls.
    const float atol = 2e-2f;
    const float rtol = 1e-2f;

    std::printf("%-16s  %10s  %10s  %7s  %8s  %s\n",
                "kernel", "median(ms)", "stddev(ms)", "min(ms)", "GFLOPS", "verify");
    std::printf("%-16s  %10s  %10s  %7s  %8s  %s\n",
                "----------------", "----------", "----------", "-------", "------", "------");

    for (auto& entry : registry) {
        const std::string& name = entry.first;
        AttentionLaunch launch = entry.second;
        if (args.kernel != "all" && args.kernel != name) continue;

        poison_output(dO, qkv);
        launch(p);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hGot.data(), dO, qkv_bytes, cudaMemcpyDeviceToHost));
        const bool pass = verify_close<half>(hRef.data(), hGot.data(), qkv, atol, rtol);

        BenchStats stats = benchmark_kernel(
            [&]() {
                poison_output(dO, qkv);
                launch(p);
            },
            args.warmup, args.iters, args.runs);

        std::printf("%-16s  %10.4f  %10.4f  %7.4f  %8.2f  %s\n",
                    name.c_str(),
                    stats.median_ms, stats.stddev_ms, stats.min_ms,
                    gflops_of(N, d, stats.median_ms),
                    pass ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dO));
    CUDA_CHECK(cudaFree(dWorkspace));
    return 0;
}
