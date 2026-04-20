set(CUDNN_ROOT "/home/dsh/iamgod/fast-track-mode/cuda-kernel-portfolio/cudnn" CACHE PATH "cuDNN install root")

add_executable(attention_bench
    main.cu
    00_naive.cu
    01_fused_sdp.cu
    02_fused_v2.cu
    cudnn_sdpa.cu
)

target_include_directories(attention_bench PRIVATE ${CUDNN_ROOT}/include)
target_link_directories(attention_bench PRIVATE ${CUDNN_ROOT}/lib)
target_link_libraries(attention_bench PRIVATE portfolio_common cudnn)
