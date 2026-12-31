# Data and weight intake

Under `PACKET_ROOT/inputs`, stage a binary file using the basename from `ASSETS` followed by `.upload`. In a Slurm job run `python -m packetization.datasets ASSET SHA256` with the SHA-256 of the local source. Files are published only after validation. Extracted files and the split manifest live under `PACKET_ROOT/assets/ASSET`. Each record includes the byte count and SHA-256. The receiver must have read access to the task directory.

Public sources:

- [GRACE](https://github.com/UChi-JCL/Grace) links the GraceVideos.zip (testvideos only) and grace_models.tar archives. The selected transfer bundle contains only the original grace/2048_freeze.model, grace/512_freeze.model and other/*.npy. Record the full source hash and selected bundle hash.
- [ResiComp checkpoints](https://drive.google.com/drive/folders/1vUpebtcCJpb8DgCiKS0UrP3JPVDFdatU) supply ResiComp_alpha=0.1_lambda_0.0017.pth.tar, here named resicomp.pth.tar.
- [Kodak](https://r0k.us/graphics/kodak/) provides 24 original PNGs. Transfer in a flat uncompressed tar.
- [CLIC professional validation](https://data.vision.ee.ethz.ch/cvl/clic/professional_valid_2020.zip) uses the official zip with SHA-256 `00be38092ade2ab5163b65f7f6523d46c7bca147007f559adbb02c0afc236b7d`.
- Offline wheels use a flat tar of PyPI-verified binary distributions.

Scripts do not trust an archive path, unpack a link, or overwrite a completed asset. Compare source identity before using numbered videos in confirmatory experiments. Equal bytes are rejected during data intake and name-independent video grouping still needs manual or metadata validation.

Use `bash packetization/slurm/submit.sh sources` on the complete video manifest. A CPU job checks byte identity, decodability, exact decoded prefix hashes, and near-duplicate frame signatures. It compares 24×16 thumbnails at the start and at intervals across each clip. Review pairs with at least two matching views on both sides. A match requires luma deviation ≥5 and RGB RMS ≤4, or the same texture condition with RMS ≤14 and centered correlation ≥0.94. No quality results or model inference enter this split check. Absence of flags cannot prove unrelated origins.

For the exact public video and image-model archives, `--segments` accepts parallel SFTP inputs described by [segments.json](segments.json). Use `BASENAME.upload` for the first segment and `BASENAME.partN.upload` for each further segment, numbered from 1. The original partial transfer can be longer than its first segment. Only its specified prefix is read. Each segment and the whole reassembled file must match the source SHA-256 before publication. This option changes transport only.

The same CPU job produces two development-only descriptive groups. It resizes the first 16 frames to 256×144 with OpenCV area interpolation and converts BGR to 8-bit grayscale. Spatial variation averages mean absolute differences along the horizontal and vertical axes. Temporal variation averages absolute differences between consecutive frames. Each ordering uses numeric source ID to break ties. The lower half has floor(n/2) sources. These are post hoc descriptors for stratifying the public baselines. No strategy sees them.

For videos with an MP4 edit list, the reported number of coded samples can differ from the number of displayed frames. Any mismatch triggers two strict FFmpeg decodes. Normal playback must match OpenCV's actual count. Ignoring the edit list must match the container's sample count. A decoding error, a missing end marker, an unexplained mismatch or fewer than 16 displayed frames stops the job. The benchmark always uses normal playback.
