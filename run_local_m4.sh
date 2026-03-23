#!/usr/bin/env bash
set -euo pipefail

mode="${1:-full}"

export AUTORESEARCH_MLX_MEMORY_LIMIT_GB="${AUTORESEARCH_MLX_MEMORY_LIMIT_GB:-12}"
export AUTORESEARCH_MLX_CACHE_LIMIT_GB="${AUTORESEARCH_MLX_CACHE_LIMIT_GB:-1}"
export AUTORESEARCH_MLX_EVAL_BATCH_SIZE="${AUTORESEARCH_MLX_EVAL_BATCH_SIZE:-64}"
export AUTORESEARCH_EVAL_TOKENS="${AUTORESEARCH_EVAL_TOKENS:-1572864}"
export AUTORESEARCH_PREPARE_WORKERS="${AUTORESEARCH_PREPARE_WORKERS:-2}"
export AUTORESEARCH_LOCAL_OOM_MAX_RETRIES="${AUTORESEARCH_LOCAL_OOM_MAX_RETRIES:-3}"
export AUTORESEARCH_LOCAL_OOM_RETRY="${AUTORESEARCH_LOCAL_OOM_RETRY:-1}"

if [[ -n "${AUTORESEARCH_CONFIG_PATH:-}" ]]; then
  config_path="$AUTORESEARCH_CONFIG_PATH"
  export AUTORESEARCH_PREPARE_SHARDS="${AUTORESEARCH_PREPARE_SHARDS:-10}"
elif [[ "$mode" == "smoke" ]]; then
  config_path="configs/ttt_discover_autoresearch_mlx_m4_24gb_smoke.yaml"
  export AUTORESEARCH_PREPARE_SHARDS="${AUTORESEARCH_PREPARE_SHARDS:-2}"
else
  config_path="${mode}"
  if [[ "$mode" == "full" ]]; then
    config_path="configs/ttt_discover_autoresearch_mlx_m4_24gb.yaml"
  fi
  export AUTORESEARCH_PREPARE_SHARDS="${AUTORESEARCH_PREPARE_SHARDS:-10}"
fi

uv sync
uv run prepare.py --num-shards "$AUTORESEARCH_PREPARE_SHARDS" --download-workers "$AUTORESEARCH_PREPARE_WORKERS"
uv run run_ttt_discover.py --config "$config_path"
