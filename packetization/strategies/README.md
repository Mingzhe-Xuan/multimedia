# Strategy contract

Use `Strategy("qlds")` or create `packetization/strategies/idea_NNN/__init__.py` and a README. The only required functions are:

- `select(spec, planes, history) -> bytes`. The sender sees private copies of the current latent arrays in CHW order and any explicitly supplied causal history. The return value is a selector of at most 16 bytes repeated in the reserved header of each packet, counted even if the packet is lost. A fixed rule returns empty bytes.
- `layout(spec, header) -> integer vector`. Reconstruct an assignment in the public order of the coding units, using only the supplied public spec and selector. The receiver runs this function independently. No mutable state, source names, global RNG, file reads, or future losses may be used. All-loss recovery yields an empty observation.

`Spec.planes` contains one shape per plane of coding units. The image model uses (1,H,W) for spatial sites with whole channel vectors. In GRACE the motion and residual planes each contain scalar coding units. Concatenate their flattened arrays in that order. `Spec.sizes` fixes the exact capacity for each packet. No packet carries the raw assignment. The protocol exposes the channel profile, the frame offset and a public pseudorandom seed independent of the private trace.

A simple check on a fixed strategy is `python -m pytest packetization/tests/test_layout.py` from the repository root. Dynamic strategies must also pass a receiver reconstruction check in a fresh process before validation.
