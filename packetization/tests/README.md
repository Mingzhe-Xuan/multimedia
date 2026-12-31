# Tests

From the repository root run `python -m pytest packetization/tests`. The native trace check reads an upstream checkout at `$PACKET_ROOT/third_party/ResiComp` (locally `.packetlab/ResiComp`). A skipped integration test does not count as an environment pass. Model tests require the frozen assets and Slurm. Never run GPU evaluations here on a login node.
