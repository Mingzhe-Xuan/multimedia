#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=02:45:00
set -euo pipefail
: "${SLURM_JOB_ID:?}" "${PACKET_ROOT:?}" "${STUDY_REV:?}"
[[ "$STUDY_REV" =~ ^[0-9a-f]{40}$ ]]
export PACKET_REV=$STUDY_REV
umask 077
work=$(mktemp -d "$PACKET_ROOT/tmp/external-$SLURM_JOB_ID-XXXXXX")
git archive "$STUDY_REV" packetization packetization_studies | tar -xf - -C "$work"
cd "$work"
source packetization/slurm/env.sh
python -m pip freeze --all | LC_ALL=C sort | cmp - "$PACKET_ROOT/env.freeze"
python -m pytest -q packetization_studies/external --tb=short
cc -std=c11 -fPIC -O2 -Wall -Wextra -Werror -shared -DX265_CPUS=4 \
    packetization/slurm/x265_cpus.c -o "$work/x265_cpus.so" -ldl
LD_PRELOAD="$work/x265_cpus.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python -u -m packetization_studies.external
cd "$PACKET_ROOT/reports"
tar czf "external-$SLURM_JOB_ID.tar.gz" "external-$SLURM_JOB_ID"
sha256sum "external-$SLURM_JOB_ID.tar.gz"
