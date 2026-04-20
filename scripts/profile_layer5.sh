#!/usr/bin/env bash
# Layer-4 (flash attention lite) profile capture.
set -euo pipefail
cd "$(dirname "$0")/.."

export LD_LIBRARY_PATH="/home/dsh/iamgod/fast-track-mode/cuda-kernel-portfolio/cudnn/lib:${LD_LIBRARY_PATH:-}"

LAYER=05_flash_attention_lite \
BENCH=./build/bin/attention_bench \
SHAPE="--N 1024 --d 64" \
KERNELS="naive fused_sdp fused_v2 cudnn" \
    ./scripts/profile_layer.sh
