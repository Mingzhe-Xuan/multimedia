# Slurm jobs

Use the synchronized, clean benchmark tree on Guqq3. Set `PACKET_ROOT=/data/xmz/packetization` in the job submission environment. The wrapper passes the current revision and requests one GPU per experiment. Keep at most two active GPU jobs in this research project. Bootstrap and unit tests use CPU. The submission directory must be the repository root. All compute, compilation and batch validation run in Slurm.

```bash
export PACKET_ROOT=/data/xmz/packetization
bash packetization/slurm/submit.sh bootstrap
bash packetization/slurm/submit.sh test
bash packetization/slurm/submit.sh --strategy qlds --codec resicomp --mode smoke --run-id first-image
bash packetization/slurm/submit.sh --strategy element_random --mode smoke --run-id first-video
bash packetization/slurm/submit.sh --strategy public --run-id dev-public
bash packetization/slurm/submit.sh --strategy public --mode diagnostic --channels iid10,EP4,burst2,burst8 --limit 4 --packets 4 --model 512 --run-id diag-512-k4
```

Prerequisites include the dedicated Python 3.10 virtual environment with PyTorch/cu128 and the installed basic scientific dependencies, both pinned upstream clones, verified assets, the offline wheel bundles and Python headers under `cache/python-dev/usr/include`. The two existing wheelhouses are read-only sources. The first bootstrap writes `env.freeze` for this task. Each job uses an isolated Git archive of the submitted revision. The environment is checked before inference. Only local assets are read. No SSH proxy is needed inside compute jobs.

The [Linux versions](requirements-linux.txt) list records the resolved environment. It normalizes the machine-local wheel URLs for pip and PySocks. The server checks the complete original freeze on each benchmark launch. Install the pinned Python packages from the prepared offline wheels, including CUDA 12.8 builds of torch and torchvision. The native BPG libraries come from the separately installed GRACE repository.

Slurm stdout and stderr are combined in `jobs/KIND-JOBID.log`. Job metadata includes the revision, ID, time, host, elapsed runtime and exit code. Results go to `runs/RUNID-JOBID/`. The driver will not replace an existing directory. Keep `complete.json`, `meta.json`, `report.json` and `records.jsonl.gz` together. Only a complete, verified run may be used for comparisons.

Use [CPU analysis](../analysis/README.md) to re-create the receiver maps independently, compare paired jobs and produce a compact result archive.

The legacy x265 in GRACE can see 192 CPUs on the compute host, even for a four-CPU allocation. The unmodified BPG encoder stalled on a 1280×768 frame. For the lifetime of the benchmark Python process, a small job-local library caps CPU count queries from `libx265.so.75` to `SLURM_CPUS_PER_TASK` (one to four). Other callers receive the normal OS value. Compilation takes place in the Slurm job directory. No shared library or upstream file is replaced. Submit `bpg` and `bpg2` for 4- and 2-CPU controls. Check the logged cap, the reference hash of the 128×128 refresh block and both large-frame hashes before accepting a new host.
