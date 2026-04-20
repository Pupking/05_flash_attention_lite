cmake_minimum_required(VERSION 3.20)

# RTX 3050 Laptop (GA107) = sm_86. Override via -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

project(flash_attention_lite
    LANGUAGES CXX CUDA
    DESCRIPTION "Single-head attention: naive 3-kernel -> fused SDPA -> fused v2 (online softmax, f16) vs. cuDNN SDPA"
)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(CUDAToolkit REQUIRED)

add_library(portfolio_common INTERFACE)
target_include_directories(portfolio_common INTERFACE ${CMAKE_SOURCE_DIR})
target_link_libraries(portfolio_common INTERFACE
    CUDA::cudart
    CUDA::cublas
)

# Override via -DCUDNN_ROOT=/path/to/cudnn when configuring.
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
