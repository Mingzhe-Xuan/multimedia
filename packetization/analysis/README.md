# Matched analysis and receiver replay

Submit through the CPU mode of the same Slurm wrapper. Example using two already-complete jobs, with actual job directory names substituted:

```bash
bash packetization/slurm/submit.sh analyze --runs dev-public-123 dev-idea-124 --candidate idea_001 --run-id paired
```

Omit the candidate for baseline-only or repeatability diagnostics. Pass additional applicable opponents as `--extra idea_005,idea_006`. Pass only a preregistered set to `--channels iid10,EP4`. The comparison retains all other channels and reports scope and complement separately.

The analysis process verifies original files and the complete input matrix. It reconstructs each assignment from public geometry, frame, known profile and selector, without loading any image, model or sender state. It checks identical clean reconstructions and packet events across all jobs. Duplicated strategies from distinct jobs must agree on every field except CPU time. Only the first exact repeat is counted.

The output under `reports/RUNID-JOBID` includes `results.json` and `matrix.npz` in a checksummed archive. Load with `np.load(path, allow_pickle=False)`. Metric arrays have axes method, source, channel, repetition, frame. Clean MSE and events omit the method axis. Events store reception bits as unsigned integers, in sender order with the first event most significant and an additional final refresh flag on GRACE. Method, source and channel names are explicit. Null auxiliary values become NaN. Failure flags always contribute false to `passed`. Numerical success on a development split is never final acceptance.
