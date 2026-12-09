#!/bin/bash
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=04:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0 USE_FLAX=0
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=$1
shift
exec "$python_bin" -B -u -m docs.research.experiments.muse_reproduction.capacity_gate.run \
    --shards "$SLURM_ARRAY_TASK_COUNT" --shard-index "$SLURM_ARRAY_TASK_ID" \
    --output "$MUSE_OUTPUT_DIR/shard-$SLURM_ARRAY_TASK_ID" "$@"
