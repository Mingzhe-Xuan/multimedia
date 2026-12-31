# Packet reception

`trace(name, seed, frames, events)` returns a read-only Boolean matrix. True means received. The runner keeps realized masks private and uses a local RNG for the whole stream, including GRACE's separate refresh event. `rates(name)` returns the stationary loss and burst length. Uniform initial states match ResiComp and can bias short runs, so report realized statistics too. EP2, EP3 and EP5 take their actual transition rules from upstream commit 4db1d6e. Check event equivalence with the upstream integration test.

`burst2` and `burst8` are matched stationary 10% two-state controls. Example from the project root: `python -c "from packetization.network import rates; print(rates('EP3'))"`.

Run `python -m packetization.network.diagnostics` for analytic short-horizon probabilities. The optional `steady_EP1` through `steady_EP6` controls share transition draws with their native counterpart and use a separately sampled equilibrium start. These channels are only available to diagnostic runs. The summary includes expected and observed event losses, positions and burst statistics.
