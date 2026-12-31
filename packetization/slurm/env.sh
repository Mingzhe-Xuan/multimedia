#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?submit through Slurm}"
: "${PACKET_ROOT:?set PACKET_ROOT to the task directory}"
: "${PACKET_REV:?submit an immutable commit}"
umask 077
unset ALL_PROXY HTTP_PROXY HTTPS_PROXY all_proxy http_proxy https_proxy PYTHONPATH
export PATH="$PACKET_ROOT/venv/bin:$PATH" PYTHONNOUSERSITE=1
export TMPDIR="$PACKET_ROOT/tmp" XDG_CACHE_HOME="$PACKET_ROOT/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/extensions" MAX_JOBS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib-$SLURM_JOB_ID"
export LD_LIBRARY_PATH="$PACKET_ROOT/third_party/Grace/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
headers="$XDG_CACHE_HOME/python-dev/usr/include"
export CPATH="$headers:$headers/python3.10${CPATH:+:$CPATH}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR" "$TMPDIR"
echo "JOB $SLURM_JOB_ID $PACKET_REV $(date -Is) $(hostname)"
trap 'rc=$?; echo "FINISH $SLURM_JOB_ID status=$rc elapsed=$SECONDS $(date -Is)"' EXIT
