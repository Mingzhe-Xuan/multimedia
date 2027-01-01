# External video transfer

Run this separate exploratory comparison with the existing frozen packetization environment.
From the server repository, with PACKET_ROOT set, submit

```sh
export STUDY_REV=$(git rev-parse HEAD)
sbatch --export=ALL -J pkt-external -o "$PACKET_ROOT/jobs/external-%j.log" packetization_studies/external/run.sh
```

The policy module refits 006 prefix/direct and 024 nohistory/noJ/joint/G01 using
only the 25 development sources in pinned jobs 706 and 708. Test all 25
leave-one-video-out decisions against jobs 667 and 712 before full fitting.
Use C0 throughout, with D and C0 as fixed controls. Keep trained parameters and
the IID30 threshold fixed on every channel. Compare nohistory against direct
as the primary fixed pair, also against the stronger of both 006 rules
(reselect in every video bootstrap). Report joint vs prefix separately.

The Slurm entry point uses the read-only MP4 collections under
`/data/xmz/muse_reproduction/datasets`. Take 32 files per dataset in increasing
SHA-256 order of UTF-8 `external-v1/{dataset}/{filename}`, excluding names already
selected in earlier collections. Use Video-MME/videos, LongVideoBench/videos
and StreamingBench/sample_*_real.mp4, in that order. Retain the first 16 frames
even if nearly static. These are samples from the available collections.
No question labels, validation scores or GRACE held-out videos enter the experiment.

Use GRACE 2048, 10 data packets, one refresh and 5 repeats of 15 P frames.
Reuse an actual receiver reference only for identical prefixes within a
five-frame window. The three IID channels share uniform draws. EP6 uses
the native simulator. For each IID30 trace with m missing data events,
hold all refresh events and m fixed. Split the 150 data events into
round(m/L) circular runs of losses and equally many runs of arrivals,
with each run positive, clamped to feasible counts. Draw run lengths by
uniform random compositions and rotate randomly. L is 2 or 8. Report actual
linear runs, which can split at the clip boundary. These controls are
synthetic, with no claim of a measured network distribution.

The output `reports/external-JOB` contains lock.json and one NPZ per video.
MSE and SSIM axes are channel, method, repeat and frame. Events are shared
across methods. Features and decisions are invariant across network traces.
This offline path replay does not measure live latency or traffic. The
original [benchmark](../../docs/research/packetization/benchmark.md)
and its acceptance gate remain separate.

After checking the SFTP copy against the job's SHA-256 output, audit it locally
with `python -m packetization_studies.external.report ARCHIVE SHA256`.
The default lock hash is for [job 756](../../docs/research/packetization/experiments/external_006_024.md).
For a new run set `--lock` to the SHA-256 printed before decoding. The CSV
has one row per video, channel, repeat and method. The adjacent JSON includes all source counts,
mean quality, paired score differences and comparisons with the same video's
IID30 results. Intervals use 10,000 video draws and seed 314159. A flip requires
both a strict win and a strict loss across five repeats for the same source.
The two matched comparisons keep every source, repetition and refresh bit
paired. EP6 and IID use different loss laws, so their differences include
changes in loss rate. All channel comparisons are exploratory.
