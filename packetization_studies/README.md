# Development diagnostics

## Synthetic LPIPS check

Run `export STUDY_REV=$(git rev-parse HEAD)` in the synchronized repository with `PACKET_ROOT` set. Submit `sbatch --parsable -J pkt-preflight -o "$PACKET_ROOT/jobs/preflight-%j.log" --export=ALL packetization_studies/preflight.sh`. This job reads no dataset. It checks both weight digests, identical input, repeated comparisons and invariance of other scores with the additional metric. The PROFILE columns report height, width, self-distance, noisy distance, mean base and full metric time in ms over 32 calls, then peak allocated GPU bytes. This diagnostic excludes codec work.

## Public matrix audit

This read-only analysis reproduces the GRACE public baseline results from the compressed matrices in [the matched reports](../packetization/analysis/README.md). It is outside the benchmark scope so adding diagnostics cannot change the frozen codec, timing or layout evaluation. It accepts the public development matrices and the precomputed source audit only.

Run the tests via `python -m pytest -q packetization_studies`. Submit the study after the primary, paired-rate and initialization reports are complete. Substitute actual directory names when repeating the study.

```bash
export PACKET_ROOT=/data/xmz/packetization
export STUDY_REV=$(git rev-parse HEAD)
R=$PACKET_ROOT/reports
sbatch --parsable -J pkt-strata -o "$PACKET_ROOT/jobs/strata-%j.log" --export=ALL \
  packetization_studies/run.sh --sources "$PACKET_ROOT/jobs/sources-616.json" \
  --main "$R/vid-main-636" --diagnostics \
  "$R/diag-2048-k10-audit-637" "$R/diag-512-k10-audit-638" \
  "$R/diag-2048-k4-audit-639" "$R/diag-512-k4-audit-640" \
  "$R/diag-2048-k20-audit-641" "$R/diag-512-k20-audit-642" "$R/init-2048-audit-643"
```

The job checks hashes, axes, source identity, denominators, failed frames, per-method scores and the four benchmark oracles. It checks common event masks across model rates at the same packet count, clean references and source rates across packet counts at the same model rate, and identical repeated primary outcomes in shared cells. A common target mean for two burst models does not imply equal realized loss counts. Packet counts use separate streams.

The output is `jobs/strata-JOBID.json` with its SHA-256 printed to the Slurm log. Scores are percentages. Paired counts are wins and losses against the exact group winner. Content strata use the original precomputed lists. Window-level hindsight selects a single fixed rule per five-frame window because that is where the reference resets. Selecting individual frames from different reference histories could produce an impossible sequence. The leave-one-source-out control selects one method per channel on all other sources in the same group. Public registry order breaks training ties. These are development diagnostics only.
