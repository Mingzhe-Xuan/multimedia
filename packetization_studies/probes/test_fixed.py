"""Controls run on tiny deterministic arrays, without video data or weights."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.benchmark.plan import episodes
from packetization.strategies import Spec, validate
from packetization.strategies.baselines import NAMES
from . import DESIGN, spec
from . import coupling as d, drift as c, fixed as f
from .devmap import check_traces
from .test_probes import scene


@pytest.mark.parametrize("n,k", [(128, 12), (96, 9), (224, 22)])
def test_code_rank(n, k):
    rng = np.random.default_rng(1821)
    for i in [0, 1, math.comb(n, k)-1, *[f.rank(rng.choice(n, k, replace=False)) for _ in range(10)]]:
        subset = f.unrank(i, n, k)
        assert i == f.rank(subset)
        assert len(set(subset)) == k and np.all(np.diff(subset) > 0)
    with pytest.raises(ValueError):
        f.unrank(math.comb(n, k), n, k)


@pytest.mark.parametrize("w", [5, 8, 11, 24, 33])
def test_combinations_and_slots(w):
    s = Spec(((128, 2, w), (96, 2, w)), 10, 755, 1, "iid30")
    nz = np.random.default_rng(w).integers(0, 4, 224)
    energy = np.arange(224)[::-1]
    a, b = f.positions(s)
    assert a != b and all(cap[a] == cap[b] for cap in f.capacities(s))
    for mode in ("nz", "energy", "global_nz", "global_energy", "random", "quota", "contiguous"):
        signal = f.header(nz, energy, mode)
        assert len(signal) <= 14
        ids = f.layout(s, mode, signal)
        validate(s, ids)
        assert np.array_equal(ids, f.layout(s, mode, signal))
        if mode == "nz":
            mv, res = f.recover(s, mode, signal)
            np.testing.assert_array_equal(mv, np.sort(np.argsort(-nz[:128], kind="stable")[:12]))
            assert (ids.reshape(224, -1)[np.r_[mv,res+128]] == a).all()
            other = f.mirror(s, ids, False, True)
            assert np.array_equal(f.mirror(s, other, False, True), ids)
            assert (other.reshape(224, -1)[mv] == a).all()
            assert (other.reshape(224, -1)[res+128] == b).all()
        if mode == "global_energy":
            assert (ids.reshape(224, -1)[:22] == a).all()


def test_packet_stats_and_exchanges():
    frame = scene()
    layouts, row = d.describe(frame, 1)
    assert len(layouts) == len(d.ARMS)
    s = spec(frame, 1)
    stat = row["packet"]
    assert stat.shape == (len(d.ARMS), 2, 10, 4)
    for metrics in stat:
        np.testing.assert_array_equal(metrics[:, :, 0].sum(0), s.sizes)
        assert (metrics[:, :, 3] >= 0).all()
        for v, plane in zip(metrics, frame.planes):
            assert v[:, 1].sum() == np.count_nonzero(plane)
            assert v[:, 2].sum() == (plane**2).sum()
    a, b = row["focused"]
    for arm in range(4):
        for i in (0, 1):
            ref = stat[0, i].copy()
            if arm & (2-i):
                ref[[a,b]] = ref[[b,a]]
            np.testing.assert_allclose(stat[arm, i], ref)
    _, h = c.activity(frame)
    _, mass = c.labels(frame, 1, h, layouts[0].numpy())
    assert (mass[0, :, a] == 1).all()
    assert np.ptp(mass[1], axis=1).max() <= 1/(9*64) + 1e-10
    for bits in (np.ones(10, bool), np.arange(10) % 3 == 0):
        events = c.rotations(bits)
        np.testing.assert_allclose((mass @ events.T).mean(-1), bits.mean())


def test_trace_check():
    sha = "development"
    events = episodes(DESIGN, sha)
    data = np.asarray([[s for _, s in events[ch]] for ch in DESIGN.channels])
    run = SimpleNamespace(events=(data.astype(int) << np.arange(10,-1,-1)).sum(-1)[None],
                          clean=np.ones((1,9,3,15)))
    fresh = check_traces(run, 0, sha, d.CHANNELS, np.ones(15))
    np.testing.assert_array_equal(fresh, data[[0,2]])
    run.events[0,2,0,0] ^= 1
    with pytest.raises(ValueError, match="event"):
        check_traces(run, 0, sha, d.CHANNELS, np.ones(15))


def test_mirrored_decision():
    methods = d.ARMS + tuple(NAMES)
    assert len(set(methods)) == len(methods) == 26
    y = np.zeros((len(methods), 25, 2, 3, 15), dtype=bool)
    y[[0, 3], :10, 1] = True
    y[methods.index("element_random"), 10:, 1] = True
    audit = d.decision(y, methods)
    assert audit["checks"] == dict(overlap=True, increase=True, both_positions=True, opportunity=True)
    assert audit["oracle_gain"] == pytest.approx(40)
    assert audit["delta_pp"] == pytest.approx([0, 40])
    y[4, :, 1] = True
    assert not d.decision(y, methods)["decision"]
    with pytest.raises(ValueError):
        d.decision(y, methods[:-1]+(methods[0],))


def test_coupling_replay():
    m = d.ARMS + tuple(NAMES)
    shape = (25, 2, 3, 15)
    events = np.ones((*shape, 11), dtype=bool)
    events[0, 0, 0, 1, 0] = False
    focus = np.broadcast_to(np.arange(2), (25, 15, 2))
    different, other, prior = d.opportunities(events, focus)
    assert different.sum() == 1 and prior.sum() == 3 and not other.any()
    z = np.ones((len(m), *shape))
    z[1, 0, 0, 0, 1] = 3
    x = dict(mse=z, methods=m, clean=np.ones((25, 15)), events=events, focused=focus,
             failed=z < 0, passed=z <= 2, profiles=np.zeros((25, 2)), bpp=np.ones((25, 15)),
             packet=np.ones((25, 15, 12, 2, 10, 4)))
    summary = d.summarize(x)
    assert len(summary["metrics"]) == len(summary["scores"]) == 26
    assert summary["net_frames"] == pytest.approx([.5, 0])
    assert summary["conditions"][0]["first_distinct"]["n"] == 1
    z[1,0,0,0,5] = 3
    x.update(passed=z <= 2)
    with pytest.raises(ValueError, match="first exchange"):
        d.summarize(x)


def test_causal_history_and_leave_one_out():
    gen = np.random.default_rng(77)
    a = gen.random((6, 15, 3))
    x, h = c.features(a, .5, False, 0)
    b = a.copy()
    b[:, 2:5] += 4
    xx, hh = c.features(b, .5, False, 0)
    np.testing.assert_array_equal(x[:,0], xx[:,0])
    np.testing.assert_array_equal(h[:,0], hh[:,0])
    np.testing.assert_array_equal(h[:,2:], hh[:,2:])
    y = gen.random((6,6,2,2))
    f1 = c.folds(y, a, rotations=3)
    y[0] = 550
    f2 = c.folds(y, a, rotations=3)
    np.testing.assert_array_equal(np.array(f1["choices"])[:,0], np.array(f2["choices"])[:,0])
    np.testing.assert_allclose(f1["median"][0], np.median(a[1:], axis=(0,1)))


def test_drift_summary(monkeypatch):
    compare = c.folds
    monkeypatch.setattr(c, "folds", lambda v, a: compare(v, a, rotations=2))
    raw = np.ones((25,6,3,10,2,5,2))
    a = dict(mse=raw, clean=np.ones((25, 15)), previous=np.zeros((25, 6, 3)),
             activity=np.zeros((25,15,3)), trace=np.ones((25,3,15,11), dtype=bool),
             passed=raw <= 2, failed=raw < 0, events=np.ones((25,6,3,11), dtype=bool),
             q=np.zeros((25,6,3)), mass=np.ones((25,6,3,10,5,2)), profiles=np.zeros((25,2)))
    s = c.summarize(a)
    assert not s["decision"] and s["groups"]["medium"]["n"] == 0
    assert s["groups"]["all"]["n"] == 450
    a["q"][:15,0,:] = .5
    a["q"][15:,0,:] = 1
    b = c.summarize(a)
    assert b["checks"]["coverage"] and not b["checks"]["reversal"]
    assert not b["checks"]["distinct_from_placebo"]
    assert b["groups"]["medium"]["sources"] == 15
    a["mse"][0,0,0,0,0,1,0] = 1.5
    with pytest.raises(ValueError, match="empty"):
        c.summarize(a)


def test_mocked_full_prefix_cross(monkeypatch):
    """One synthetic source exercises both five-frame histories without a codec."""
    a = scene()
    a.encoded = SimpleNamespace(code=torch.ones(sum(x.size for x in a.planes)))
    class Fake:
        initial = a.clean
        def decode(self, frame, keep, patch, ref):
            assert keep.dtype == torch.bool and keep.shape == a.encoded.code.shape
            return frame.clean
    src = SimpleNamespace(get=lambda i: ([a]*15, "dev-sha"), codec=Fake())
    run = SimpleNamespace(info={"methods": NAMES}, mse=np.ones((14,1,9,3,15)))
    rng = np.random.default_rng(71)
    events = rng.random((2,3,15,11)) > .25
    events[:, :, 0] = False
    events[:, :, 1] = True
    monkeypatch.setattr(c, "check_traces", lambda *args: events[1:])
    tiny = c.measure_one(0, src, run)
    assert tiny["mse"].shape == (6,3,10,2,5,2)
    assert (tiny["mse"] == 1).all() and not tiny["previous"].any()
    np.testing.assert_allclose(tiny["mass"].mean(axis=2),
                               np.broadcast_to(tiny["events"][..., :-1].mean(-1)[..., None, None],
                                               (6, 3, 5, 2)))
    monkeypatch.setattr(d, "check_traces", lambda *args: events)
    raw = d.run_one(src, run, 0)
    assert raw["packet"].shape == (15, 12, 2, 10, 4)
    assert raw["mse"].shape == (12,2,3,15)
    assert (raw["mse"] == 1).all()
