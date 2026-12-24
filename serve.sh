#!/usr/bin/env bash
# 前台运行项目内的 vLLM，Ctrl+C 停止服务。
set -eu
cd "$(dirname "$0")"

# 本机四卡走共享内存，FlashInfer 编译使用系统的 C++ 运行库。
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export PATH="$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"
if [[ -f /usr/lib/x86_64-linux-gnu/libstdc++.so.6 ]]; then
  export LD_PRELOAD="${LD_PRELOAD:-/usr/lib/x86_64-linux-gnu/libstdc++.so.6}"
fi

export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
# 默认四卡。只设置 CUDA_VISIBLE_DEVICES 时，并行数跟随可见卡数。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"

# 使用本地权重和词表。工具调用、图片和长上下文参数与 Qwen.env 配套。
exec .venv/bin/vllm serve "$PWD/models/Qwen4-35B-A3B" \
  --served-model-name "${MODEL_NAME:-qwen4-local}" \
  --host "${SERVE_HOST:-127.0.0.1}" \
  --port "${SERVE_PORT:-8000}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-${#devices[@]}}" \
  --dtype bfloat16 --trust-remote-code \
  --engram-config '{"cpu_offload":true,"disk_offload":false}' \
  --disable-custom-all-reduce --disable-flashinfer-autotune \
  --max-num-batched-tokens 4096 \
  --max-model-len "${MAX_MODEL_LEN:-524288}" \
  --max-num-seqs "${MAX_NUM_SEQS:-16}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
  --enable-prefix-caching --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --no-language-model-only \
  --override-generation-config '{"temperature":0.3,"repetition_penalty":1.05}' \
  --default-chat-template-kwargs '{"reasoning_effort":"off","enable_thinking":false}' \
  --limit-mm-per-prompt '{"image":128,"video":0}'
