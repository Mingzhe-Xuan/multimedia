# Development counterfactuals

These are diagnostic interventions under the [registered protocol](../../docs/research/packetization/benchmark.md). They cannot be used for candidate selection on held-out inputs. The only input list is the ordered GRACE development split. Model weights, setup, encoder seeds, clean references and the native decoder come from the frozen v1 benchmark. No candidate runs here.

Submit from the repository after synchronizing the commit, with at most two GPUs active. Each call uses one GPU. Use `interaction` or `order` as the argument.

```bash
export PACKET_ROOT=/data/xmz/packetization
export STUDY_REV=$(git rev-parse HEAD)
sbatch --parsable --export=ALL -J pkt-interaction -o "$PACKET_ROOT/jobs/interaction-%j.log" \
  packetization_studies/probes/run.sh interaction
```

The working directory is a Git snapshot. `reports/EXPERIMENT-JOB/controls.tar.gz` contains `summary.json` and a checksummed `controls.npz` to open with `allow_pickle=False`. A run aborts on a decoder failure, zero clean error incompatible with normalization, missing input, or nonfinite value. Report any such failure and withhold mechanism approval. Never drop a cell. Recompute the decision with the corresponding module's `summarize` function on the arrays. Archive hashes are printed in the job log. Data fields are for offline diagnosis only.

## Interaction

[001](../../docs/research/packetization/proposals/idea_001.md) uses all 25 sources, P1/6/11, and two independent backgrounds, in that order. The first 10 sources determine the 12 most active MV channels. Within each of the 150 backgrounds the MSE axis is background, 12 × 2 singles, then 66 × 2 × 2 pairs, in row-major order. Channel pairs in the output use actual zero-based MV IDs. `identifier` hashes the shared reception mask and ordered little-endian int64 intervention positions. Seeds use the numeric source ID and integer percent. `gram` contains mean RGB products of signed single-loss perturbations. The ratios used by the contrast are normalized by the original clean MSE. Constant latent vectors have correlation zero. The two signed groups are selected on calibration only. Positive and negative effects are tested on the other 15 sources.

## Order

[004](../../docs/research/packetization/proposals/idea_004.md) uses the first 8 sources and the same three window starts. The 56 entries are intact, the ten singles and the 45 lexicographic pairs. `erasures` uses true for a dropped packet. The last dimension of `controls` is U,V,a,b,c,d, zero-based, with -1 for infeasible swaps. All pairs count for the frequency test. Infeasible treatments earn zero change and remain in the denominator. The raw crossing is the difference of two sums of failure indicators. The coefficient for a given burst length turns that difference into the conditional probability contrast, with IID exactly zero. The additive proxy uses the observed normalized single losses before thresholding, so is an explanatory control, never a sender input. A positive decision only advances to the remaining mask enumeration gate.
