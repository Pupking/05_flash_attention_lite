#include "attention_common.h"
#include <cudnn.h>

// cuDNN SDPA baseline — uses cuDNN 9 backend graph API for flash attention
// All inputs/outputs are FP16 natively — no conversion needed.

#define CUDNN_CHECK(expr)                                                 \
    do {                                                                  \
        cudnnStatus_t st = (expr);                                        \
        if (st != CUDNN_STATUS_SUCCESS) {                                 \
            fprintf(stderr, "cuDNN error at %s:%d: %s\n",                \
                    __FILE__, __LINE__, cudnnGetErrorString(st));          \
            return;                                                       \
        }                                                                 \
    } while (0)

// RAII wrapper for cuDNN backend descriptors
struct Desc {
    cudnnBackendDescriptor_t d = nullptr;
    Desc() = default;
    explicit Desc(cudnnBackendDescriptorType_t type) {
        cudnnBackendCreateDescriptor(type, &d);
    }
    ~Desc() { if (d) cudnnBackendDestroyDescriptor(d); }
    Desc(const Desc&) = delete;
    Desc& operator=(const Desc&) = delete;
    Desc(Desc&& o) noexcept : d(o.d) { o.d = nullptr; }
    Desc& operator=(Desc&& o) noexcept { if (d) cudnnBackendDestroyDescriptor(d); d = o.d; o.d = nullptr; return *this; }
    operator cudnnBackendDescriptor_t() const { return d; }
};

static Desc make_tensor(int64_t uid, cudnnDataType_t dtype,
                        int64_t dims[4], int64_t strides[4],
                        bool is_virtual = false, bool by_value = false) {
    Desc t(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    int64_t align = 16;
    cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                             CUDNN_TYPE_INT64, 1, &uid);
    cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_DATA_TYPE,
                             CUDNN_TYPE_DATA_TYPE, 1, &dtype);
    cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_DIMENSIONS,
                             CUDNN_TYPE_INT64, 4, dims);
    cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_STRIDES,
                             CUDNN_TYPE_INT64, 4, strides);
    cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                             CUDNN_TYPE_INT64, 1, &align);
    if (is_virtual) {
        bool v = true;
        cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_IS_VIRTUAL,
                                 CUDNN_TYPE_BOOLEAN, 1, &v);
    }
    if (by_value) {
        bool bv = true;
        cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_IS_BY_VALUE,
                                 CUDNN_TYPE_BOOLEAN, 1, &bv);
    }
    cudnnBackendFinalize(t);
    return t;
}

// Persistent state — built once per (N, d) shape, reused across calls.
// This avoids the ~millisecond graph-build overhead on every benchmark iteration.
struct SdpaState {
    cudnnHandle_t handle = nullptr;
    cudnnBackendDescriptor_t plan = nullptr;
    float* dStats = nullptr;
    void* workspace = nullptr;
    int N = 0, d = 0;
    size_t ws_bytes = 0;

    void destroy() {
        if (plan)   { cudnnBackendDestroyDescriptor(plan); plan = nullptr; }
        if (handle) { cudnnDestroy(handle); handle = nullptr; }
        if (dStats) { cudaFree(dStats); dStats = nullptr; }
        if (workspace) { cudaFree(workspace); workspace = nullptr; }
        N = d = 0;
    }
};

static SdpaState g_state;

static bool build_sdpa_plan(int N, int d) {
    if (g_state.N == N && g_state.d == d && g_state.plan)
        return true;

    g_state.destroy();
    g_state.N = N;
    g_state.d = d;

    cudnnCreate(&g_state.handle);

    cudaMalloc(&g_state.dStats, (size_t)N * sizeof(float));

    // Tensor layout: [B=1, H=1, S=N, D=d], row-major BHSD
    int64_t qkv_dims[4]    = {1, 1, (int64_t)N, (int64_t)d};
    int64_t qkv_strides[4] = {(int64_t)N * d, (int64_t)N * d, (int64_t)d, 1};
    int64_t stat_dims[4]    = {1, 1, (int64_t)N, 1};
    int64_t stat_strides[4] = {(int64_t)N, (int64_t)N, 1, 1};
    int64_t scale_dims[4]    = {1, 1, 1, 1};
    int64_t scale_strides[4] = {1, 1, 1, 1};

    enum { UID_Q = 1, UID_K, UID_V, UID_O, UID_STATS, UID_SCALE };

    auto tQ     = make_tensor(UID_Q,     CUDNN_DATA_HALF,  qkv_dims,   qkv_strides);
    auto tK     = make_tensor(UID_K,     CUDNN_DATA_HALF,  qkv_dims,   qkv_strides);
    auto tV     = make_tensor(UID_V,     CUDNN_DATA_HALF,  qkv_dims,   qkv_strides);
    auto tO     = make_tensor(UID_O,     CUDNN_DATA_HALF,  qkv_dims,   qkv_strides);
    auto tStats = make_tensor(UID_STATS, CUDNN_DATA_FLOAT, stat_dims,  stat_strides);
    auto tScale = make_tensor(UID_SCALE, CUDNN_DATA_FLOAT, scale_dims, scale_strides,
                              false, true);

    // SDPA forward operation
    Desc sdpa_op(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
    cudnnBackendSetAttribute(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tQ.d);
    cudnnBackendSetAttribute(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tK.d);
    cudnnBackendSetAttribute(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tV.d);
    cudnnBackendSetAttribute(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tO.d);
    cudnnBackendSetAttribute(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_STATSDESC,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tStats.d);
    cudnnBackendSetAttribute(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tScale.d);
    cudnnStatus_t st = cudnnBackendFinalize(sdpa_op);
    if (st != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "cuDNN SDPA op finalize: %s\n", cudnnGetErrorString(st));
        return false;
    }

    // Operation graph
    Desc opGraph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    cudnnBackendSetAttribute(opGraph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &sdpa_op.d);
    cudnnBackendSetAttribute(opGraph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                             CUDNN_TYPE_HANDLE, 1, &g_state.handle);
    st = cudnnBackendFinalize(opGraph);
    if (st != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "cuDNN opGraph finalize: %s\n", cudnnGetErrorString(st));
        return false;
    }

    // Heuristic → engine config
    Desc heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
    cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &opGraph.d);
    cudnnBackendHeurMode_t mode = CUDNN_HEUR_MODE_A;
    cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_MODE,
                             CUDNN_TYPE_HEUR_MODE, 1, &mode);
    st = cudnnBackendFinalize(heur);
    if (st != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "cuDNN heur finalize: %s\n", cudnnGetErrorString(st));
        return false;
    }

    int64_t count = 0;
    cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr);
    if (count == 0) {
        fprintf(stderr, "cuDNN: no engine configs found for SDPA\n");
        return false;
    }

    Desc engCfg(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &count, &engCfg.d);

    // Workspace size
    int64_t ws = 0;
    cudnnBackendGetAttribute(engCfg, CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE,
                             CUDNN_TYPE_INT64, 1, nullptr, &ws);
    g_state.ws_bytes = (size_t)ws;
    if (ws > 0) cudaMalloc(&g_state.workspace, ws);

    // Execution plan
    cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR,
                                 &g_state.plan);
    cudnnBackendSetAttribute(g_state.plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engCfg.d);
    cudnnBackendSetAttribute(g_state.plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                             CUDNN_TYPE_HANDLE, 1, &g_state.handle);
    st = cudnnBackendFinalize(g_state.plan);
    if (st != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "cuDNN plan finalize: %s\n", cudnnGetErrorString(st));
        g_state.plan = nullptr;
        return false;
    }

    return true;
}

void cudnn_sdpa_launch(const AttentionParams& p) {
    if (!build_sdpa_plan(p.N, p.d)) return;

    float scale = 1.0f / sqrtf((float)p.d);

    enum { UID_Q = 1, UID_K, UID_V, UID_O, UID_STATS, UID_SCALE };
    int64_t uids[] = {UID_Q, UID_K, UID_V, UID_O, UID_STATS, UID_SCALE};
    void*   ptrs[] = {(void*)p.dQ, (void*)p.dK, (void*)p.dV,
                      (void*)p.dO, g_state.dStats, &scale};

    Desc vpack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    cudnnBackendSetAttribute(vpack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                             CUDNN_TYPE_INT64, 6, uids);
    cudnnBackendSetAttribute(vpack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                             CUDNN_TYPE_VOID_PTR, 6, ptrs);
    if (g_state.workspace) {
        cudnnBackendSetAttribute(vpack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                                 CUDNN_TYPE_VOID_PTR, 1, &g_state.workspace);
    }
    cudnnBackendFinalize(vpack);

    cudnnBackendExecute(g_state.handle, g_state.plan, vpack);
}
