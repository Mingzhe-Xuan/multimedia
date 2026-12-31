#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:03:00
set -euo pipefail
: "${SLURM_JOB_ID:?submit through Slurm}"
: "${PACKET_ROOT:?missing root}"
: "${STUDY_REV:?missing source revision}"
[[ "$STUDY_REV" =~ ^[0-9a-f]{40}$ ]]
export PACKET_REV=$STUDY_REV
umask 077
work=$(mktemp -d "$PACKET_ROOT/tmp/preflight-$SLURM_JOB_ID-XXXXXX")
git archive "$STUDY_REV" packetization packetization_studies | tar -xf - -C "$work"
cd "$work"
source packetization/slurm/env.sh
python -m pytest -q packetization_studies/test_preflight.py --tb=short
python -u -m packetization_studies.preflight
