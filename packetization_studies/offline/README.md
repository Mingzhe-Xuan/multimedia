# Offline development checks

These CPU jobs run on Slurm. They read only approved development snapshots and compare exact source, model, environment, protocol, assignment, selector, trace and reconstruction identities. A run fails on a missing cell. All paired inputs are checked against fixed archive SHA-256 values before parsing. The files in the result directories are never modified.

`direction` fits 029 on source-held-out labels from both orientation trees, checking 734 and 740 against the 712 paths. It calibrates one of 65 mixture levels inside each training fold, then locks paths before checking paired suffix opportunities. Both interpolation methods must lead to identical selected levels and paths. Only the primary orientation can be the candidate. Gradients are supplementary controls.

`zero_prefix` bounds 031 without encoding. It replays all locked 024 choices, then counts losses on the previously selected path that could change from the first dispersal with partial data reception through the end of each window. The refresh bit never qualifies a window. This estimate is optimistic and not a candidate score.

`frontier` checks 028 on 733, 653 and 652. `frontier_grid.py` enumerates all 6,561 actions and 252 monotone boundaries. `frontier_fit.py` seals predictions, training manifests, headers and regression coefficients before `frontier.py` scores responses. The direct coefficient blocks are represented by the coefficients of the 256 raw masks and the probability-weighted linear map. Every action score and coefficient is verified against its direct fit. Read both `offline-frontier-<job>.npz` and `.json` in `jobs`. Run stage A2 even after a negative A1 and retain its diagnostic status.

Run `switch` for the two prespecified 024 trees. The CPU job saves the source-held-out cuts, inputs, model coefficients, step scores and intact paths as an NPZ alongside the JSON summary. It checks direct and factored predictions, fits the backward control solely on training rows, then compares both physical directions with all pinned complete IID30 development baselines. Controlled interactions and the candidate mirror are diagnostics.

Run `twfit` for 025 A2.1 on the two verified A1 anchor phases. It excludes all three windows of the held-out source from each fit, freezes directions and verifies both orders before any new receiver intervention.

`regret` is 016 B0. It requires gate A on variance-680 and locks the six-feature leave-one-source-out forecasts. Compare the first divergent frame of each common window against seven controls and two supplementary ablations. Count all three repetitions of the remaining suffix, even when the effective nonzero payloads coincide. No candidate outcomes are opened.

Pass `sequencer` for 009 C's initial offline screen. Check the 636 paired reference, 652 features, 668 first-frame responses and 670 complete EP6 plays. The selector uses only window-start summaries at inference. Decisions are common to all three repetitions. `mirror` is descriptive and excluded from deployment comparisons at this gate.

Pass `cutpoint` to `offline/run.sh` to lock the 012 window predictions. Only public run 636 and support 652 enter the fit. The output `jobs/offline-cutpoint-<job>.json` records both channels, inputs, all fold coefficients, predictions, decisions and the competing state-independent cut. Saving this output with a checksum precedes access to any concentrated or mixed paths in 012.

For the fixed independent quota control, run the regular benchmark on `--strategy idea_901 --run-id quota`. Wait for the GPU job to finish and replace the example output ID in the last argument.

```bash
export PACKET_ROOT=/data/xmz/packetization
export STUDY_REV=$(git rev-parse HEAD)
sbatch --parsable --export=ALL -J pkt-quota-verify -o "$PACKET_ROOT/jobs/offline-quota-%j.log" \
  packetization_studies/offline/run.sh quota quota-123
```

The JSON report under `$PACKET_ROOT/jobs/offline-quota-JOB.json` counts the 375 distinct sample-frame assignments and 2,250 paired observations common to the quota control of [study 002](../../docs/research/packetization/experiments/idea_002.md). The full nine-channel run also goes through the usual [independent receiver audit](../../packetization/analysis/README.md).

## Core delivery and window quality

For [006](../../docs/research/packetization/proposals/idea_006.md) use the same two exports as above and submit a CPU job.

```bash
sbatch --parsable --export=ALL -J pkt-prefix -o "$PACKET_ROOT/jobs/offline-prefix-%j.log" \
  packetization_studies/offline/run.sh prefix
```

The job first reads the 636 public matrix and the 652 latent statistics. It persists `jobs/prefix-lock-JOB.json` containing the fit and three window predictions for each held-out source before opening 650. The hash of this record is also in `jobs/offline-prefix-JOB.json`. Public scores, packet events, alignment, and focused slots must agree exactly.

`prefix_fit.py` implements weighted leave-one-source-out training, threshold selection, blocked label permutations and resampled fits. `prefix.py` applies frozen choices to complete five-frame paths, checks the predeclared conditions and exports counts. The three endpoints are the equal mirror average, C0 and C1. Only C1 is the intended deployment arm. The primary comparisons include all 26 fixed controls and four declared adaptive controls. A separate diagnostic adds a constant estimated from concentration outcomes, the training-optimal cut of the dispersion fit, and a three-frame analytic reference. The last three one-variable predictors use privileged data and are always excluded from the ranking.

In each channel `counts` uses axes rule, endpoint and source, with 45 observations per source. `masks` has axes rule, source and window. `splits.events` is keyed by lost data count, received refresh bit and first-frame flag. Clean MSE uses a strict median cutoff. Temporal activity uses the P3 source ordering with ties by numeric source ID, assigning 12 videos to the lower half and 13 to the upper half. `quality` includes average PSNR, P05, variance in squared dB, maximum miss streaks across and within windows, meaningful and charged header bytes per frame. Header length estimates refer to the registered encoding. No adaptive implementation is run here.
