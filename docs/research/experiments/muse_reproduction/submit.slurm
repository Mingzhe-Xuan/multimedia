#!/usr/bin/env bash
#SBATCH --job-name=muse
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=24:00:00

set -euo pipefail
if [[ $# -eq 0 ]]; then
    printf 'Usage: sbatch submit.slurm /path/to/venv/bin/python [run options...]\n' >&2
    exit 2
fi
python_bin=$1
shift
cd "$SLURM_SUBMIT_DIR"
git rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export USE_TF=0
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    exec "$python_bin" -B -m docs.research.experiments.muse_reproduction.run \
        --shards "$SLURM_ARRAY_TASK_COUNT" --shard-index "$SLURM_ARRAY_TASK_ID" \
        --output "$MUSE_OUTPUT_DIR/shard-$SLURM_ARRAY_TASK_ID" "$@"
fi
exec "$python_bin" -B -m docs.research.experiments.muse_reproduction.run "$@"
