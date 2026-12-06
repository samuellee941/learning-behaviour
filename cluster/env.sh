#!/usr/bin/env bash
# Sourced by every learning-behaviour job on Midway3.
#   source ~/learning-behaviour/cluster/env.sh
# Activates the Python env and points all caches at scratch (never home).

LB_SCRATCH=/scratch/midway3/samuellee/lb
LB_ENV=$HOME/envs/lb

# --- Python environment -----------------------------------------------------
# shellcheck disable=SC1091
source "$LB_ENV/bin/activate"

# --- Caches: scratch only, home quota is 30 GB ------------------------------
export UV_CACHE_DIR="$LB_SCRATCH/.cache/uv"
export PIP_CACHE_DIR="$LB_SCRATCH/.cache/pip"
export TORCH_HOME="$LB_SCRATCH/.cache/torch"
export TRITON_CACHE_DIR="$LB_SCRATCH/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$LB_SCRATCH/.cache/inductor"
export HF_HOME="$LB_SCRATCH/.cache/hf"
export XDG_CACHE_HOME="$LB_SCRATCH/.cache/xdg"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" \
         "$TORCHINDUCTOR_CACHE_DIR" "$HF_HOME" "$XDG_CACHE_HOME"

# --- Determinism ------------------------------------------------------------
# Required for torch.use_deterministic_algorithms() with cuBLAS on CUDA >= 10.2.
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# --- Project paths ----------------------------------------------------------
export LB_SCRATCH
export LB_DATA="$LB_SCRATCH/data"
export LB_RUNS="$LB_SCRATCH/runs"
export LB_LOGS="$LB_SCRATCH/logs"
export LB_CODE="$HOME/learning-behaviour"
export PYTHONPATH="$LB_CODE${PYTHONPATH:+:$PYTHONPATH}"
