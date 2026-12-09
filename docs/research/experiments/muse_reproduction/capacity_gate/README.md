# Finite-cache evidence availability gate

This diagnostic tests whether expiring device evidence causes QA loss under the
existing independent Muse reconstruction. It introduces no proactive policy or
new memory method. The first cohort uses Qwen2-VL, all 300 Video-MME Short videos
and 900 questions, seed 0, with predefined 128/512 MiB device limits.

The completed [diagnostic results](results.md) show FIFO accuracy of 56.11% / 61.22%
against the 66.00% ample reference. Historical rescue reaches 65.78% / 66.89%
and exceeds input-matched resident-frame filling. End-of-video questions over the
whole video inherently disadvantage a recent-only FIFO. Same-capacity historical
retention baselines have not been evaluated. This diagnoses FIFO evidence loss;
it does not establish a general necessity of proactive communication under bounded
storage or a deployable policy's gains. Matching reader inputs does not match the
cost of retaining the oracle's historical evidence.

## Interfaces

- `cache.py`: sends each chronological capture and representative token attachment
  to the ample diagnostic store and actual byte-bounded FIFOs. FIFO retrieval has
  no access to the diagnostic history. Raw RGB and original token payloads share
  each capacity. Compressed cloud tokens remain unchanged.
- `intervention.py`: replays the original retriever with saved initial route/cues.
  The original warm-up payload total freezes the cutoff while preserving the
  retriever's original RNG draws. Ample replay must reproduce every selected tick.
- `run.py`: ingests once, then evaluates paired evidence contexts with the same
  model, questions, background visual tokens and <=16 additional frames. Every
  reference prediction must reproduce exactly. It writes atomic per-video rows,
  immutable input hashes, manifests and completion markers.
- `report.py`: checks original annotation coverage, reference hashes, byte limits,
  source availability, case construction and scoring; reports paired changes and
  descriptive 95% video-cluster bootstrap intervals (1,000 draws, seed 0).

## Conditions per capacity

1. `fifo`: original warm-up/DPP over currently eligible device frames/tokens.
2. `trace_drop`: original selected frames with expired raw frames removed. This
   separates raw-evidence absence from changes in reselection or token indexing.
3. `rescue`: prioritize expired frames from the original reference selection,
   then retain FIFO-selected frames in their original order up to 16 total.
4. `resident_fill`: keep FIFO frames and fill to the rescue count by seeded
   sampling of other resident raw frames. Report exact count/byte/token matching;
   do not silently include unmatched cases in the matched comparison.

Reference-selected expired frames are a diagnostic oracle, not available to a
deployable bounded device. Rescue may exactly reconstruct the ample input; these
cases are positive controls, not independent proof of a proposed algorithm's
recovery ability. No reference targets are selected using ground-truth answers.
The matched resident-fill comparison checks whether historical evidence adds
value beyond merely reading more frames. Sampling remains 8 FPS in every case.

Encoding tensors may be memoized across experimental cases on the server; each
case is charged its complete frame payload and decoded with only its specified
context. Temporary encoding workspaces are separate from device-cache payloads.
This is a frozen-cloud availability intervention, not a new native timing result.
No collection/query latency improvement is claimed. Reference cues, route and
warm-up cutoff are intentionally held fixed to isolate storage effects.

## Execution

Run from the project root under Slurm using the existing model environment:

```bash
MUSE_OUTPUT_DIR="$out" sbatch --array=0-3%4 \
  docs/research/experiments/muse_reproduction/capacity_gate/submit.slurm \
  "$venv/bin/python" --phase preflight --model qwen2-vl \
  --annotations "$data/Video-MME/test.parquet" --videos "$data/Video-MME/videos" \
  --weights "$models/Qwen2-VL-7B-Instruct" --reference "$formal/qwen2-vl/video-mme-seed0" \
  --scratch "$scratch" --capacities-mib 128 512
```

Preflight uses the first 12 videos ranked by SHA-256 of video filename, chosen
without inspecting answers or effects. Audit all 36 original questions before
submitting `--phase full` to a fresh output directory. Reuse the four-array layout.
Run `python -m docs.research.experiments.muse_reproduction.capacity_gate.report`
with `--root`, `--annotations`, `--output` in a CPU Slurm job. `--reference-dir`
overrides only the local reference location when auditing downloaded artifacts.
All actual reference content hashes must still match. Raw result files are ignored.
