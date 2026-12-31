# Independent branch quotas

This is the fixed `quota` control from [study 002](../../../docs/research/packetization/experiments/idea_002.md). It belongs to the targeted baseline set and has no claim to novelty. IDs starting with 9 are reserved here for named experimental controls. It is separate from the frozen list of fourteen public policies.

Use `--strategy idea_901` with the default GRACE 2048 codec, scale 1 and ten packets. The motion cut at boundary j is floor(j × motion_count / 10). The residual cut fills the remainder of that boundary's public scalar count. Each branch has its own permutation from the public frame seed. The header is empty within the common reserved budget. Both endpoints can reproduce every assignment using only the public specification. No observed erasure, frame content, history or source identifier enters the assignment.

The regression in [test_quota.py](../../../packetization_studies/probes/test_quota.py) compares the layouts to the controls that produced job 650. The separate benchmark receiver must also reproduce the layout in a fresh process.
