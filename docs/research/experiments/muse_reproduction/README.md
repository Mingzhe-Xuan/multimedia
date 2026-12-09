# Muse benchmark reconstruction

This independent reconstruction uses the paper's ample device cache, query-time retrieval and two backbones. The completed evaluation scope, confirmed by the user on December 8, 2026, is **Video-MME Short only: 300 videos and 900 original questions per backbone, seed 0**. Qwen2-VL-7B-Instruct scores **66.00% (594/900)** and VideoLLaMA3-7B scores **67.22% (605/900)**. Both formal runs passed server audits and independent local rescoring against the original annotations. See [Short results and artifacts](short-results.md). This reproduction round ends here at the user's request. The paper reports three repetitions; this run uses one. [Muse main results](https://arxiv.org/html/2612.01295v1#S3.SS2).

The implementation also supports StreamingBench, the remaining Video-MME length groups and LongVideoBench. Their input preparation and later bounded-cache protocols are documented below; they are outside the completed formal evaluation. LongVideoBench validation was used to calibrate each model's Video-MME router. Calibration forces retrieval and must not be reported as a formal Muse score.

## Reference settings

The published pipeline samples at 8 FPS. It segments the stream online and encodes the frame nearest to each scene's pixel centroid. The minimum scene duration is two seconds. Two-dimensional average pooling reduces the projected visual tokens to nine tokens per scene, which are synchronized to the cloud and concatenated in time order. The device keeps the sampled raw frames and the uncompressed representative tokens for retrieval. [Muse, Section 2 and Appendices B–C](https://arxiv.org/html/2612.01295v1#S2).

The cloud router uses entropy over the first generated token's entire vocabulary and GMMs with two components for answer-consistent examples and one for answer-inconsistent examples. At a posterior of at least 0.15 the cloud asks for evidence. While the cloud generates posterior cues, the device can warm up by sending one random frame per query-ranked scene. The cloud uses cue–scene similarity to select candidates. The device seeds the DPP with the uploaded warm-up frames and selects further frames from available scenes. Both stages share the 16-frame cap. The DPP uses a variation-vector similarity of 0.99. The cloud integrates the delivered frames into the response context and decodes the answer greedily. [Muse, Sections 2.2–2.4 and 3.1](https://arxiv.org/html/2612.01295v1#S2.SS2).

In this reconstruction, retrieved full-frame tokens belong to the current query's decoding context and are released afterwards. The chronological compressed scene memory and device frame cache persist across questions within the same video. Muse describes the added frames as evidence for responding and its long-term memory as concatenated compressed scene tokens, but does not specify cross-query retention or eviction of retrieved full-frame tokens. Query-local evidence is therefore an explicit reconstruction choice, not a verified property of the authors' implementation. [Muse, Section 2.4](https://arxiv.org/html/2612.01295v1#S2.SS4) · [Appendix B](https://arxiv.org/html/2612.01295v1#A2).

Use [Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) first. Use Video-MME Short to calibrate the router for StreamingBench and LongVideoBench. For Video-MME evaluation, fit the separate router on LongVideoBench validation. Share the calibrated router across all capacities. For latency, record both the hardware and transfer conditions. Muse used a Jetson TX2 NX and A40 with an 8 Mbps uplink, and averaged over three repetitions. [Muse, Section 3.1](https://arxiv.org/html/2612.01295v1#S3.SS1).

An author-maintained Muse implementation has yet to be located. The public description leaves practical choices to log and fix, including the maximum scene duration and segmentation threshold, cue prompt, per-cue TopK, DPP expansion count, and the layout and position indices of visual tokens in the model prompt. Log the calibration evidence selection and encoding resolution as well. The cited EventMemAgent segmentation uses correlation between the current grayscale histogram and the running event histogram. Its published configuration provides a starting point for reconstructing segmentation. [Muse, Section 2.1](https://arxiv.org/html/2612.01295v1#S2.SS1) · [EventMemAgent](https://arxiv.org/html/2602.15329v1#S3.SS2.SSS1).

## Preparing the inputs

The Linux x86_64 Python 3.10 environment uses [requirements-cu128.txt](requirements-cu128.txt) with the official PyTorch CUDA 12.8 wheel index. The file explicitly lists CUDA dependencies so it can also resolve a Linux wheelhouse on Windows. On Guqq3, install from the verified wheelhouse using `pip install --no-index --find-links "$wheelhouse" -r "$requirements"`. The official [PyTorch 2.7 release](https://pytorch.org/blog/pytorch-2-7/) describes Blackwell support.

Use the CUDA environment as specified for Qwen2-VL. Create a second virtual environment with the same CUDA requirements for VideoLLaMA3. In that environment, install [requirements-videollama3.txt](requirements-videollama3.txt) using the two additional wheels, then run `pip check`. Use the corresponding environment's Python in each Slurm submission. The pinned VideoLLaMA3 snapshot uses the author's Transformers 4.46.3 processor interface. [VideoLLaMA3 installation](https://github.com/DAMO-NLP-SG/VideoLLaMA3/blob/main/README.md).

For direct transfer from the official wheel hosts, run `python -m docs.research.experiments.muse_reproduction.fetch_wheelhouse index "$wheelhouse"` with the original wheels and their `SHA256SUMS`. Transfer `SHA256SUMS` and `official-wheel-urls.json` to the target wheelhouse, then run the same command with `fetch` under Slurm. The downloader checks the pinned length and SHA-256 before publishing each wheel.

Use `python -m docs.research.experiments.muse_reproduction.fetch_model qwen2-vl "$qwen_weights"` to download the fixed Qwen checkpoint and `videollama3` for the second checkpoint. The downloader starts with a 1 MiB request window and adjusts it as transfers succeed or fail. It resumes from the last byte written, verifies the response range on each request, and checks the complete LFS SHA-256 before publication. Retry diagnostics omit URLs and credentials.

The labeled [Video-MME Short calibration split](https://huggingface.co/datasets/lmms-eval/Video-MME/tree/ead1408f75b618502df9a1d8e0950166bf0a2a0b) contains 900 questions on 300 videos. Its exact archive members occupy 3,093,759,065 bytes when extracted. Save the revision-matched `videomme/test-00000-of-00001.parquet` as the annotation file. This command indexes the original ZIPs and extracts only the requested members. Append `--index-only` to inspect the required disk space.

```bash
python -m docs.research.experiments.muse_reproduction.fetch_video_mme \
  "$videomme_annotations" "$videomme_videos" --split short
```

## Benchmark inputs

| Benchmark | Evaluation |
| --- | --- |
| [StreamingBench](https://github.com/THUNLP-MT/StreamingBench) | Real-Time Visual Understanding. Use the published question timestamps and corresponding video prefixes to drive query arrival. |
| [Video-MME](https://huggingface.co/datasets/lmms-eval/Video-MME) | Short, Medium and Long, with original options and no subtitles. Use the same query convention as the Muse reference, which follows Venus. Report results by length group. |
| [LongVideoBench](https://huggingface.co/datasets/longvideobench/LongVideoBench) | Validation with visual inputs only. Access to the official files requires dataset terms acceptance. |

At StreamingBench revision `89299232c4cc1cc3721951173c5f107b48cf6877`, the current `questions_real.json` contains 2,500 questions across 499 distinct `video_path` values, and `questions_real_stream.json` contains 2,495 questions across 498 paths. Both files supply a timestamp for every question. Start the reproduction from the 2,500-question manifest and verify the video mapping and time units before running the scorer. Muse's Appendix A describes 500 videos and 2,500 questions. Record the public manifest revision and actual number of evaluated questions alongside any comparison with Muse's published numbers. [Real-time manifest](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_real.json) · [Grouped manifest](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_real_stream.json) · [Muse Appendix A](https://arxiv.org/html/2612.01295v1#A1).

Both StreamingBench manifests give `00:12450` for a summarization question in `sample_132_real.mp4`, with an annotated interval of `00:12:00` to `00:13:00`. The adapter interprets this one value as `00:12:45`. [Real-time manifest](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_real.json) · [Grouped manifest](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_real_stream.json).

Use a video directory with `sample_*_real.mp4` files for StreamingBench. Video-MME accepts the official annotation Parquet file and a directory of `<videoID>.mp4` files. LongVideoBench expects `lvb_val.json` and the matching `videos/` directory. The runner finishes the video and synchronizes its final scene before answering whole-video questions. StreamingBench uses the official query timestamp as the cutoff for both compressed memory and retained frames.

The same preparer accepts `--benchmark streamingbench` with the pinned `questions_real.json`. It reads the members of the ten real-time ZIPs at media revision `48872fa707124474ce4c5172ddc58efb8bc88058` and applies the official `sample_N_real.mp4` filename convention. Use `--index-only` to verify coverage before downloading the videos to the data disk. The verified index covers 499 distinct videos totaling 131,688,097,832 extracted bytes. Compressed member ranges are staged on disk and resume across interrupted runs. Once the entire member is available, the preparer verifies its ZIP CRC and records the video SHA-256 before publication. [Official StreamingBench media](https://huggingface.co/datasets/mjuicem/StreamingBench/tree/48872fa707124474ce4c5172ddc58efb8bc88058) · [Official preprocessing](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/move_video.py).

Accept the dataset terms with the Hugging Face account supplying the Guqq3 task credential. Set `HF_HOME` to its private directory. The `annotations` phase checks access to the pinned official validation annotation. The `validation` phase runs under Slurm and follows headers across the official split TAR to fetch just the annotated validation media. It checks each authenticated HTTP byte range, resumes cached headers and staged videos, and records a SHA-256 for each finished video. [Official dataset card](https://huggingface.co/datasets/longvideobench/LongVideoBench) · [Official preparation instructions](https://github.com/longvideobench/LongVideoBench#custom-use-load-the-longvideobench-dataset).

```bash
python -m docs.research.experiments.muse_reproduction.fetch_longvideobench annotations "$longvideo"
python -m docs.research.experiments.muse_reproduction.fetch_longvideobench validation "$longvideo"
```

For whole-part LFS verification, run `download` followed by `extract` under Slurm. Extraction streams the verified TAR parts and writes the validation videos and their checksums.

```bash
python -m docs.research.experiments.muse_reproduction.fetch_longvideobench download "$longvideo"
python -m docs.research.experiments.muse_reproduction.fetch_longvideobench extract "$longvideo"
```

## Running the main evaluation

Submit from the repository root on Guqq3. Provide the environment Python, an offline model snapshot path, the data paths, and a scratch directory with space for one video's sampled RGB frames. The built runner writes a manifest and one atomic record per completed video. Pass the same arguments to resume a partial shard. Each calibration group can be run once per model and reused across repetitions.

```bash
job=docs/research/experiments/muse_reproduction/submit.slurm
MUSE_OUTPUT_DIR="$results/qwen-calibration-lvb" sbatch --array=0-3 "$job" "$muse_env/bin/python" \
  --mode calibrate --model qwen2-vl --weights "$qwen_weights" \
  --benchmark longvideobench --annotations "$longvideo/lvb_val.json" \
  --videos "$longvideo/videos" --scratch "$muse_scratch" --seed 0

# Submit only after all four calibration shards and their router checks pass.
MUSE_OUTPUT_DIR="$results/qwen-video-mme-short-seed0" sbatch --array=0-3 "$job" "$muse_env/bin/python" \
  --mode eval --model qwen2-vl --weights "$qwen_weights" --benchmark video-mme --split short \
  --annotations "$videomme_annotations" --videos "$videomme_videos" \
  --calibration "$results/qwen-calibration-lvb"/shard-{0,1,2,3} \
  --scratch "$muse_scratch" --seed 0 --max-pixels 200704
```

Set `--model videollama3` with the official VideoLLaMA3-7B snapshot and its corresponding environment for the second backbone. Each backbone requires its own full LongVideoBench validation calibration, covering 753 videos and 1,337 original questions. For sharded calibration, pass all four individual `shard-*` directories to `--calibration`. The runner checks complete question coverage against the calibration annotation and fits the GMM with the calibration run's seed. The aggregation command checks annotation coverage; pass `--annotations` with a local copy of the original file when rescoring downloaded results. The current run has one repetition, seed 0. [VideoLLaMA3-7B checkpoint](https://huggingface.co/DAMO-NLP-SG/VideoLLaMA3-7B).

The selected checkpoint revisions are `eed13092ef92e448dd6875b2a00151bd3f7db0ac` for Qwen2-VL-7B-Instruct and `d5b763e368861e7f5096e7ff1b49f92fbccf8ae6` for VideoLLaMA3-7B. Supply local snapshots of these revisions, including model configuration, tokenizer, and vision files. [Qwen snapshot](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/tree/eed13092ef92e448dd6875b2a00151bd3f7db0ac) · [VideoLLaMA3 snapshot](https://huggingface.co/DAMO-NLP-SG/VideoLLaMA3-7B/tree/d5b763e368861e7f5096e7ff1b49f92fbccf8ae6).

```bash
"$muse_env/bin/python" -B -m docs.research.experiments.muse_reproduction.aggregate \
  "$results/qwen-video-mme-short-seed0" --annotations "$videomme_annotations"
```

The current reconstruction uses a 10-second maximum scene, a 0.2 histogram correlation threshold, up to four cues, five candidates per cue and four DPP items per scene. Both backbones use a default encoder pixel budget of 448 × 448. VideoLLaMA3 uses its published video spatial merge setting for sampled frames, and its runner checks that the prompt and requested generation fit the checkpoint context. The cue and choice prompts live in the runner modules. Calibration compares the first multiple-choice answer with the answer after forced retrieval. The runner uses greedy decoding for both passes.

Evidence generation uses a dedicated task over the question and choices, returning JSON descriptions of missing visual details. The parser rejects bare answer labels. Retrieval records include the raw cue output and an explicit query-fallback flag. Manifests and question records carry cue prompt protocol version 2; resume, calibration and aggregation require this version. Results from the retired version belong to the invalid cohort and require fresh calibration and evaluation.

The current latency output includes measured model and local execution time and an emulated link at 8 Mbps uplink and downlink. The warm-up and cue stage overlap in the emulator. The ample device store spools full RGB payloads to local scratch, and all model forward passes run on the selected server GPU. Differences in device compute and on-wire frame encoding affect comparisons with the published Jetson/A40 latency. The payload counters include raw RGB, a dimension header, compressed visual tokens, cues, and scene IDs where applicable. Synchronization limits the cloud to scenes scheduled to have arrived by the query timestamp.

## Paired capacity comparison

The [finite-cache availability gate](capacity_gate/README.md) implements a paired
diagnostic with frozen formal cloud outputs, actual byte-bounded device caches,
reference-evidence restoration and a matched resident-frame control. It first
checks reference replay on 12 hash-selected videos before a full Short run.

Use the same base synchronization, scene IDs, sampling timestamps, query schedule, backbone, and decoding for both conditions. The ample-cache replay retains the observed prefix. The FIFO replay evicts by capture order and charges the raw frames and original projected tokens to a single byte ceiling. Check storage on each insertion and validate residence again when dispatching a request. The cloud keeps compressed tokens already received. Use a fixed and accounted work buffer for online scene construction and an encoder scratch budget that fits in both device configurations. Query retrieval can only read the explicitly bounded frame cache. Report actual occupied bytes and their peaks alongside equivalent cache duration.

Run a small paired preflight before a capacity sweep. Inspect the fraction of queries routed to retrieval and whether posterior cues identify the relevant scenes while the reference cache is ample. For the same requested scenes track which references are resident, selected by the DPP, delivered, and used to answer correctly. If a relevant source is available but the cue misses it, record a localization failure. If the correct scene is requested and has already expired, record a storage miss. For labeled or manually reviewed failures, restore the reference's missing evidence in a diagnostic reader pass to check whether access to it can recover the answer. Record decoder failures separately. Queries with only a known arrival time can be sliced by age of the reference's retrieved frames, with evidence-age claims restricted to independently verified intervals.

## Later comparisons

| Comparison | Question |
| --- | --- |
| Ample-cache Muse reproduction vs. Muse-FIFO | Does the device constraint remove useful answer evidence? |
| Muse-FIFO vs. Muse-Proactive | Can pre-query upload preserve that evidence within the communication budget? |
| Muse-Proactive vs. Muse-LocalMemory | Do reusable device memory records improve the upload decision? |
| Muse-LocalMemory vs. joint memory | Does the cloud's knowledge improve the records and later decisions? |
| Cloud-initiated capture-time requests vs. joint memory | Can the cloud request useful evidence on its own before the device evicts it? |

The proposed edge bank stores compact visual keys, semantic facts or unresolved evidence needs, and validity scopes. Entries can survive the eviction of their source frames. The bank and high-fidelity cache share the device storage budget. Evaluate answer accuracy at matched storage and total communication. Charge base synchronization, proactive evidence, cloud knowledge feedback, and query-time requests and uploads, and report query latency for each condition.

## Implemented components

- [Device cache](frame_cache.py) accepts chronologically sampled byte payloads and attaches uncompressed tokens by representative frame ID. Resident and peak measurements cover payload bytes. The cache evicts an entire record and drops its scene token index when the representative expires. Surviving non-representative frames in that scene lack a device-side DPP feature under this policy. Re-encoding a surviving frame can be tested separately as a sensitivity check.
- [Query selection](query_selection.py) implements first-token entropy, GMM routing, posterior-cue scene localization, warm-up ranking, and seeded DPP selection. TopK, DPP expansion, the random seed, and realized warm-up slots are explicit reconstruction inputs. The DPP caps expansion by the number of available frames and stops when all remaining determinant gains fall below its numerical tolerance.
- [Query retrieval](query_retrieval.py) accepts the token-pooling, cue-arrival, and upload callbacks. It resolves all raw frame IDs through the cache and returns query diagnostics without retaining a copy of the raw frames. Its upload counter measures frame payload bytes; transport and control traffic require accounting at the integration layer.
- [Qwen visual token interface](qwen_tokens.py) uses the upstream Qwen2-VL visual encoder, projector, and greedy decoding. It uses a 3-by-3 adaptive average pool and Qwen's native grid positions for each supplied image block. The benchmark adapter supplies the prompt with one visual placeholder block per scene or uploaded frame. A tiny randomly initialized Qwen tests that the pre-projected token path matches native pixel generation for the same full features, including logits after the first generation step.
- [Scene stream](scene_stream.py) samples timestamps using PyAV, tracks scenes online, and finds each pixel centroid representative. [Benchmark adapters](benchmarks.py) read the original choices and labels. [Muse orchestration](system.py) synchronizes the pooled memory, routes the question, and decodes with uploaded frames. [Backbones](backbones.py) load the official model snapshots. The [runner](run.py) emits resumable per-video benchmark results and the [aggregator](aggregate.py) checks shard and question coverage before scoring.

From the repository root, run the local checks with Python, NumPy, scikit-learn, PyAV, PyTorch, and Transformers 4.57.3.

```powershell
python -B -m unittest docs.research.experiments.muse_reproduction.test_assets docs.research.experiments.muse_reproduction.test_pipeline docs.research.experiments.muse_reproduction.test_retrieval docs.research.experiments.muse_reproduction.test_qwen_tokens -v
```

Local tests cover asset validation, the end-to-end runner, evidence/answer prompt isolation, answer-label rejection, explicit fallback and protocol guards, and the Qwen token interface on a tiny randomly initialized model. Official-weight validation and full benchmark results for cue protocol version 2 are pending.
