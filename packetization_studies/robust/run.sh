#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
set -euo pipefail
if [[ -n "${VIMEO_AVOID_GPU:-}" ]]; then
    echo "GPU allocated=${SLURM_JOB_GPUS:-unset} visible=${CUDA_VISIBLE_DEVICES:-unset} avoid=$VIMEO_AVOID_GPU"
    if [[ ! "${SLURM_JOB_GPUS:-}" =~ ^[0-9]$ || "${SLURM_JOB_GPUS:-}" != "${CUDA_VISIBLE_DEVICES:-}" ||
          ! "$VIMEO_AVOID_GPU" =~ ^[0-9]$ || "${SLURM_JOB_GPUS:-}" == "$VIMEO_AVOID_GPU" ]]; then
        exit 86
    fi
fi
: "${SLURM_JOB_ID:?}" "${PACKET_ROOT:?}" "${STUDY_REV:?}"
[[ "$STUDY_REV" =~ ^[0-9a-f]{40}$ ]]
export PACKET_REV=$STUDY_REV
umask 077
work=$(mktemp -d "$PACKET_ROOT/tmp/robust-$SLURM_JOB_ID-XXXXXX")
git archive "$STUDY_REV" packetization packetization_studies | tar -xf - -C "$work"
cd "$work"
source packetization/slurm/env.sh
python -m pip freeze --all | LC_ALL=C sort | cmp - "$PACKET_ROOT/env.freeze"
python -m pytest -q packetization_studies/robust --tb=short
python -u -m packetization_studies.robust "$@"
if [[ "${2:-}" == probe ]]; then exit 0; fi
cd "$PACKET_ROOT/reports"
tar czf "robust-$SLURM_JOB_ID.tar.gz" "robust-$SLURM_JOB_ID"
sha256sum "robust-$SLURM_JOB_ID.tar.gz"
