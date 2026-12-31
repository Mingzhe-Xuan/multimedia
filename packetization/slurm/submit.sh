#!/usr/bin/env bash
set -euo pipefail
: "${PACKET_ROOT:?set PACKET_ROOT to the task directory}"
export PACKET_REV
PACKET_REV=$(git rev-parse HEAD)
git diff --quiet HEAD -- packetization
test -d "$PACKET_ROOT/jobs"
kind=benchmark
flags=(--gres=gpu:1)
case "${1:-}" in
  bootstrap|test|analyze|sources|freeze) kind=$1; shift; flags=(--time=00:25:00) ;;
  bpg) kind=$1; shift; flags=(--time=00:03:00) ;;
  bpg2) kind=$1; shift; flags=(--time=00:03:00 --cpus-per-task=2) ;;
  probe) kind=$1; shift; flags=(--time=00:10:00 --gres=gpu:1) ;;
  --*) ;;
  *) echo 'Pass --strategy NAME or bootstrap/test' >&2; exit 2 ;;
esac
sbatch --parsable -J "pkt-$kind" "${flags[@]}" -o "$PACKET_ROOT/jobs/$kind-%j.log" \
    --export=ALL packetization/slurm/job.sh "$kind" "$@"
