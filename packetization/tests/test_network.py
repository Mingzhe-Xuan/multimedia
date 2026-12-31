from importlib import util
import os
from pathlib import Path
import random

import numpy as np
import pytest

from packetization.network import EP, PAIRED, PRIMARY, derive_seed, rates, trace, trace_id


def test_isolated_stream():
    seed = derive_seed("dev", 1, "EP1", 0)
    a = trace("EP1", seed, 2, 11)
    random.seed(29)
    np.random.seed(30)
    assert np.array_equal(a.ravel(), trace("EP1", seed, 1, 22).ravel())
    assert trace_id(a) == trace_id(a.copy())
    assert not a.flags.writeable
    assert seed != derive_seed("test", 1, "EP1", 0)
    assert trace("clean", 1, 3, 4).all() and not trace("erase", 1, 3, 4).any()
    assert trace("single", 1, 2, 4).sum() == 6
    assert trace("consecutive", 1, 2, 4).sum() == 2
    with pytest.raises(ValueError):
        trace("unknown", 0, 1, 1)


@pytest.mark.parametrize("name", [*PRIMARY, *PAIRED])
def test_rates(name):
    p, length = rates(name)
    if name in EP:
        par = EP[name]
        assert np.allclose(par.equilibrium() @ par.transition(), par.equilibrium())
        assert np.allclose(par.transition().sum(1), 1)
        assert (par.transition() >= 0).all()
    lost = ~trace(name, 43, 500, 400).ravel()
    assert abs(lost.mean() - p) < .012
    bursts = int(lost[0]) + int((lost[1:] & ~lost[:-1]).sum())
    assert abs(lost.sum()/bursts - length) < (.45 if name != "EP1" else 2.8)


def test_problematic_parameters():
    assert rates("EP3") == pytest.approx((1/17, 1.25))
    assert rates("EP5") == pytest.approx((.2, 2.5))


def test_native_event_equivalence():
    root = Path(os.environ.get("PACKET_ROOT", ".packetlab"))
    upstream = root / "third_party" if (root / "third_party").is_dir() else root
    src = upstream / "ResiComp/network/packet_tracer.py"
    if not src.is_file():
        pytest.skip("check out ResiComp for the integration test")
    spec = util.spec_from_file_location("native_traces", src)
    impl = util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    for name in EP:
        for seed in range(5):
            random.seed(seed)
            origin = impl.Three_state_Markov_wlan_packet_tracer(name)
            expected = ''.join(origin.generate(11) for _ in range(100))
            ours = trace(name, seed, 100, 11)
            assert np.array_equal(ours.ravel(), np.array(list(expected)) == "1")
