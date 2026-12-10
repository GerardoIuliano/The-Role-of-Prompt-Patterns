#!/usr/bin/env bash
set -e

vllm_venv="${VLLM_VENV:-$HOME/vllm-server/.venv}"
if [[ ! -f "$vllm_venv/bin/activate" ]]; then
  printf 'vLLM virtual environment not found at %s. Set VLLM_VENV to its path.\n' "$vllm_venv" >&2
  exit 1
fi
source "$vllm_venv/bin/activate"

CUDA_VISIBLE_DEVICES=0,1 \
  exec "$vllm_venv/bin/vllm" serve nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
    --host 127.0.0.1 --port 8000 --dtype bfloat16 \
    --tensor-parallel-size 1 --data-parallel-size 2 \
    --max-model-len 32768 --max-num-seqs 64 \
    --hf-overrides '{"n_recurrent_loops":2,"recurrent_kv_cache_mode":"per_loop"}'
