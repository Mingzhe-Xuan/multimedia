# Frozen codec adapters

`build(root, design)` checks the pinned upstream working tree and model file digests. The result exposes `encode(path)` returning a list of Frame objects and `decode(frame, mask, patch, reference)` consuming one packet reception mask expanded to latent positions. The reference is the previous actual reconstruction within a window. `bpp(frame, assignment, packets, seed)` returns the upstream entropy estimate. `audit()` executes native controls after encoding a sample.

Run one codec per worker, from the project root using the Slurm environment. Upstream files and model assets live outside the Git working tree. See [ResiComp](resicomp/README.md) and [GRACE](grace/README.md).

The optional `bash packetization/slurm/submit.sh probe` command checks both video rates on a separately staged copy of official development source video-0.mp4 while the full archive transfers. The driver verifies its SHA-256. It produces a compatibility log only. Full smoke tests still require the official dataset manifest.
