#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=04:30:00
set -euo pipefail
: "${SLURM_JOB_ID:?}" "${PACKET_ROOT:?}" "${STUDY_REV:?}"
[[ "$STUDY_REV" =~ ^[0-9a-f]{40}$ ]]
export PACKET_REV=$STUDY_REV
umask 077
work=$(mktemp -d "$PACKET_ROOT/tmp/cross-$SLURM_JOB_ID-XXXXXX")
git archive "$STUDY_REV" packetization packetization_studies | tar -xf - -C "$work"
cd "$work"
source packetization/slurm/env.sh
if [[ "$1" == dcvc ]]; then
    package="$PACKET_ROOT/inputs/cross-v1/dcvc.tar.gz"
    echo "93fe5018c3a35ecd6c7a24e4d97d200c90d4e6d2df6bc2bd9a420619a88b29fc  $package" | sha256sum -c -
    tar xzf "$package" -C "$work" src
fi
python -m pip freeze --all | LC_ALL=C sort | cmp - "$PACKET_ROOT/env.freeze"
python -m pytest -q packetization_studies/crosscodec --tb=short
if [[ "$1" == pixels ]]; then
    python -u -m packetization_studies.crosscodec.pixels
    cd "$PACKET_ROOT/reports"
    sha256sum "pixels-$SLURM_JOB_ID.json"
    exit 0
fi
cc -std=c11 -fPIC -O2 -Wall -Wextra -Werror -shared -DX265_CPUS=4 \
    packetization/slurm/x265_cpus.c -o "$work/x265_cpus.so" -ldl
LD_PRELOAD="$work/x265_cpus.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python -u -m packetization_studies.crosscodec "$1"
cd "$PACKET_ROOT/reports"
tar czf "cross-$SLURM_JOB_ID.tar.gz" "cross-$SLURM_JOB_ID"
sha256sum "cross-$SLURM_JOB_ID.tar.gz"
