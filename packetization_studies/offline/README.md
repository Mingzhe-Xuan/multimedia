# Offline development checks

These CPU jobs run on Slurm. They read only approved development snapshots and compare exact source, model, environment, protocol, assignment, selector, trace and reconstruction identities. A run fails on a missing cell. All paired inputs are checked against fixed archive SHA-256 values before parsing. The files in the result directories are never modified.

For the fixed independent quota control, run the regular benchmark on `--strategy idea_901 --run-id quota`. Wait for the GPU job to finish and replace the example output ID in the last argument.

```bash
export PACKET_ROOT=/data/xmz/packetization
export STUDY_REV=$(git rev-parse HEAD)
sbatch --parsable --export=ALL -J pkt-quota-verify -o "$PACKET_ROOT/jobs/offline-quota-%j.log" \
  packetization_studies/offline/run.sh quota quota-123
```

The JSON report under `$PACKET_ROOT/jobs/offline-quota-JOB.json` counts the 375 distinct sample-frame assignments and 2,250 paired observations common to the quota control of [study 002](../../docs/research/packetization/experiments/idea_002.md). The full nine-channel run also goes through the usual [independent receiver audit](../../packetization/analysis/README.md).
