#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:15:00
set -euo pipefail
: "${SLURM_JOB_ID:?submit through Slurm}"
: "${PACKET_ROOT:?missing root}"
: "${STUDY_REV:?missing revision}"
[[ "$STUDY_REV" =~ ^[0-9a-f]{40}$ ]]
export PACKET_REV=$STUDY_REV
umask 077
work=$(mktemp -d "$PACKET_ROOT/tmp/offline-$SLURM_JOB_ID-XXXXXX")
git archive "$STUDY_REV" packetization packetization_studies | tar -xf - -C "$work"
cd "$work"
source packetization/slurm/env.sh
python -m pytest -q packetization_studies/offline --tb=short
python -m packetization_studies.offline "$@"
