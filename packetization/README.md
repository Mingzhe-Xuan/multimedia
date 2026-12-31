# Packetization research

One entry point accepts `--strategy NAME`. For an installed environment, from the synchronized repository root on Guqq3 run the following with `PACKET_ROOT` exported.

```bash
bash packetization/slurm/submit.sh --strategy element_random
```

This evaluates the full GRACE development split. Use `--strategy public` for the entire applicable baseline set, or pass a comma-separated list. Add an independent `strategies/idea_NNN/` module following the [interface](strategies/README.md) and pass its name. The common driver needs no registry change.

- [Frozen protocol](../docs/research/packetization/benchmark.md), [configuration](configs/README.md), [dataset and weight intake](datasets/README.md)
- [Upstream adapters](codecs/README.md), [network](network/README.md), [public layouts](strategies/baselines/README.md)
- [Slurm setup and commands](slurm/README.md), [evaluation](benchmark/README.md), [statistics](metrics/README.md), [cross-job analysis](analysis/README.md)

Development and validation use different source IDs and traces. A smoke run audits the upstream implementation with real weights. Diagnostic runs can select source ranges, rates, channels, repetitions and packet counts. Primary runs require the whole split. The reserved test split requires an exact locked configuration.

Recompute a completed run inside a CPU Slurm job via `packetization.benchmark.report.read_run(path)`. It checks file digests, regenerates the expected packet events, confirms paired sources and masks, and recomputes the full summary. Any missing row or unequal clean reconstruction invalidates a comparison. Logical packet capacity and estimated entropy are the only rate controls.
