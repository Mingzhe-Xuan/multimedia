#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?submit through Slurm}"
: "${PACKET_ROOT:?missing task root}"
: "${PACKET_REV:?submit an immutable commit}"
[[ "$PACKET_REV" =~ ^[0-9a-f]{40}$ ]]
work=$(mktemp -d "$PACKET_ROOT/tmp/source-$SLURM_JOB_ID-XXXXXX")
git archive "$PACKET_REV" packetization | tar -xf - -C "$work"
cd "$work"
source packetization/slurm/env.sh
python -m pip freeze --all | LC_ALL=C sort | cmp - "$PACKET_ROOT/env.freeze"
if ! nvidia-smi --query-gpu=name,driver_version --format=csv; then
    echo "NVML unavailable, recording the kernel and library versions" >&2
    cat /proc/driver/nvidia/version
    readlink -e /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1
    readlink -e /usr/lib/x86_64-linux-gnu/libcuda.so.1
fi
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise RuntimeError("single GPU allocation required")
gpu = torch.cuda.get_device_name(0)
x = torch.arange(4, device="cuda")
if x.square().sum().item() != 14:
    raise RuntimeError("CUDA arithmetic mismatch")
print("CUDA", torch.__version__, torch.version.cuda, gpu, flush=True)
PY
count=${SLURM_CPUS_PER_TASK:?missing Slurm CPU count}
[[ $count =~ ^[1-4]$ ]] || exit 2
cc -std=c11 -fPIC -O2 -Wall -Wextra -Werror -shared -DX265_CPUS="$count" \
    packetization/slurm/x265_cpus.c -o "$work/x265_cpus.so" -ldl
LD_PRELOAD="$work/x265_cpus.so${LD_PRELOAD:+:$LD_PRELOAD}" python -u -m packetization.benchmark "$@"
