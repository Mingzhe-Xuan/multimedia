#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?submit through Slurm}"
: "${PACKET_ROOT:?missing task root}"
: "${PACKET_REV:?missing revision}"
[[ "$PACKET_REV" =~ ^[0-9a-f]{40}$ ]]
work=$(mktemp -d "$PACKET_ROOT/tmp/source-$SLURM_JOB_ID-XXXXXX")
git archive "$PACKET_REV" packetization | tar -xf - -C "$work"
cd "$work"
source packetization/slurm/env.sh
run_with_bpg() {
    local count=${SLURM_CPUS_PER_TASK:?missing Slurm CPU count}
    [[ $count =~ ^[1-4]$ ]] || return 2
    cc -std=c11 -fPIC -O2 -Wall -Wextra -Werror -shared -DX265_CPUS="$count" \
        packetization/slurm/x265_cpus.c -o "$work/x265_cpus.so" -ldl
    LD_PRELOAD="$work/x265_cpus.so${LD_PRELOAD:+:$LD_PRELOAD}" python -u -m "$@"
}
case "$1" in
    bootstrap)
        python -m pip install --no-index --no-compile --only-binary=:all: \
            --find-links="$PACKET_ROOT/assets/wheels" \
            --find-links=/data/xmz/muse_reproduction/wheelhouse \
            --find-links=/data/xmz/muse_reproduction/wheelhouse-linux-extra \
            timm==0.9.16 constriction==0.4.1 compressai==1.2.8 \
            pytorch-msssim==1.0.0 torchac==0.9.3 lpips==0.1.4 ninja==1.11.1.4 \
            six==1.17.0 matplotlib==3.9.4 pandas==2.3.3 torch-geometric==2.5.3 \
            scikit-image==0.25.2 pypng==0.20220715.0 pytest==8.4.2 imageio-ffmpeg==0.6.0
        python -m pip check
        python -c 'import torch, torchvision, torchac, compressai, timm, constriction, imageio_ffmpeg, lpips, skimage, cv2, pandas, png; print(torch.__version__, imageio_ffmpeg.get_ffmpeg_version())'
        python -m pip freeze --all | LC_ALL=C sort > "$work/environment.txt"
        if [[ -f "$PACKET_ROOT/env.freeze" ]]; then
            cmp "$work/environment.txt" "$PACKET_ROOT/env.freeze"
        else
            cp -n "$work/environment.txt" "$PACKET_ROOT/env.freeze"
        fi
        sha256sum "$PACKET_ROOT/env.freeze"
        python -m pytest -q packetization/tests --tb=short
        ;;
    test)
        python -m pytest -q packetization/tests --tb=short
        ;;
    analyze)
        shift
        python -u -m packetization.analysis "$@"
        ;;
    freeze)
        shift
        python -m pip freeze --all | LC_ALL=C sort | cmp - "$PACKET_ROOT/env.freeze"
        python -u -m packetization.benchmark.freeze "$@"
        ;;
    sources)
        python -u -m packetization.datasets.video_identity
        ;;
    bpg|bpg2)
        run_with_bpg packetization.codecs.probe --bpg-cpu
        ;;
    probe)
        run_with_bpg packetization.codecs.probe
        ;;
    benchmark)
        shift
        python -m pip freeze --all | LC_ALL=C sort | cmp - "$PACKET_ROOT/env.freeze"
        nvidia-smi --query-gpu=name,driver_version --format=csv
        run_with_bpg packetization.benchmark "$@"
        ;;
    *) echo "Unrecognized task" >&2; exit 2 ;;
esac
