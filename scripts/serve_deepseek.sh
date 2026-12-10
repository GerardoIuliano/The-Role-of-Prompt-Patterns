#!/usr/bin/env bash
set -e

vllm_venv="${VLLM_VENV:-$HOME/vllm-server/.venv}"
if [[ ! -f "$vllm_venv/bin/activate" ]]; then
  printf 'vLLM virtual environment not found at %s. Set VLLM_VENV to its path.\n' "$vllm_venv" >&2
  exit 1
fi
source "$vllm_venv/bin/activate"

NCCL_CUMEM_ENABLE=0 NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 \
  exec "$vllm_venv/bin/vllm" serve deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 16384
