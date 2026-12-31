from pathlib import Path
from types import SimpleNamespace
from itertools import combinations
import hashlib
import json
import tarfile

import numpy as np
import pytest
import torch

from . import interaction as signed, order, Source, source_list, clean_error
from .__main__ import write


def scene():
    z = np.arange(224*64).astype(np.float32).reshape(224, 8, 8) % 7 - 3
    return SimpleNamespace(planes=(z[:128], z[128:]), geometry=((128, 8, 8), (96, 8, 8)),
                           original=torch.zeros(3, 2, 2), clean=torch.ones(3, 2, 2))


class Linear:
    def decode(self, frame, keep, patch, ref):
        assert ref == 1 and patch
        increment = (torch.arange(len(keep))[~keep] % 3 - 1).sum() / 64
        return frame.clean + increment


def test_sources_reject_changed_manifest(tmp_path, monkeypatch):
    from . import CORE, ENVIRONMENT, __name__ as pkg
    monkeypatch.setattr(pkg + ".module_hash", lambda: CORE)
    monkeypatch.setattr(pkg + ".digest", lambda _: ENVIRONMENT)
    monkeypatch.setattr(pkg + ".samples", lambda *a: [(Path("video-4.mp4"), "x")])
    with pytest.raises(ValueError, match="development"):
        source_list(tmp_path)
    with pytest.raises(ValueError, match="index"):
        Source.__new__(Source).get(-1)
    bad = scene()
    bad.clean.zero_()
    with pytest.raises(ValueError):
        clean_error(bad)


def test_seed_and_disjoint_blocks():
    a = scene()
    first = signed.intervention(a, range(12), 0, 1, 20)
    second = signed.intervention(a, range(12), 0, 1, 20)
    assert all(np.array_equal(x, y) for x, y in zip(first, second))
    keep, blocks, values, r, _ = first
    assert blocks.shape[:2] == (12, 2) and len(np.unique(blocks)) == blocks.size
    assert keep[blocks].all() and not keep.all()
    assert np.array_equal(values, a.planes[0].ravel()[blocks])
    for k in (0, 1):
        y, x = np.divmod(blocks[:, k] % 64, 8)
        assert np.all((x+3*y) % 10 == (r + 5*k) % 10)
    assert signed.intervention(a, range(12), 0, 1, 30)[-1] != first[-1]


def test_linear_perturbations_recover_cross_term():
    row = signed.observe(Linear(), scene(), 1, np.arange(12), 0, 1, 20)
    assert row["mse"].shape == (289,)
    a = {k: np.asarray(v).reshape(1, 1, 1, *np.shape(v)) for k, v in row.items()}
    out = signed.contrasts(a)
    assert np.any(out["J"] != 0)
    np.testing.assert_allclose(out["J"], out["J_linear"], atol=1e-7)
    for k, (i, j) in enumerate(signed.PAIRS):
        one = row["mse"][1:25].reshape(12, 2)
        u = abs(one[[i, j]]-row["mse"][0]).sum()/2
        assert out["U"][0, 0, 0, k] == pytest.approx(u)


def signed_table():
    shape = (25, 3, 2)
    raw = np.full((*shape, 289), 1.2)
    raw[..., 0] = 1
    d = raw[..., 25:].reshape(*shape, 66, 2, 2)
    d[:] = 1.4
    d[..., :6, 0, 0] = 1.2
    d[..., -6:, 0, 0] = 1.6
    a = dict(clean=np.ones(shape), mse=raw, gram=np.zeros((*shape, 24, 24)),
             failed=np.zeros_like(raw, dtype=bool), activation=np.zeros((*shape, 66)),
             correlation=np.zeros((*shape, 66)), activity=np.zeros((10, 3, 128)),
             channels_selected=np.arange(12), pairs=signed.PAIRS)
    a.update(signed.contrasts(a))
    return a


def test_signed_gate_and_negative_controls():
    a = signed_table()
    assert signed.summarize(a)["decision"]
    a["mse"][10:, :, 1, 25:] = 1.4
    a.update(signed.contrasts(a))
    assert not signed.summarize(a)["decision"]
    a["mse"][..., 1:25] = 1
    a.update(signed.contrasts(a))
    assert not signed.summarize(a)["checks"]["positive_magnitude"]
    a["failed"][0, 0, 0, 0] = True
    with pytest.raises(ValueError):
        signed.summarize(a)


def test_order_coefficients():
    assert order.coefficient(None) == 0
    assert order.coefficient(2) == pytest.approx(16/140)
    assert order.coefficient(8) == pytest.approx(496/3500)
    for ratio in (1, 17, 497):
        values = np.arange(8)
        counts = [(ratio if j == i+1 else 1) for i, j in combinations(values, 2)]
        assert sum(counts) == 7*ratio+21


def test_four_slot_choice_and_control():
    s = np.full(10, 8)
    assert order.slots(0, 1, s, np.arange(10)) == (2, 3, 2, 3, 6, 7)
    s[1] = 9
    assert order.slots(0, 1, s, np.arange(10)) == (-1,)*6
    row = order.observe(Linear(), scene(), 1, 1)
    assert row["mse"].shape == (56,) and row["mse"][0] == 1
    assert np.all(row["capacity"] == np.diff(np.arange(11)*224*64//10))


def test_joint_categories_and_nonmonotone():
    shape = (8, 3)
    error = np.zeros((*shape, 56), dtype=bool)
    # Only pair (0,1) requires separating. Both (2,3) fail alone and together.
    error[..., 3:5] = True
    error[..., 11] = True
    k = list(map(tuple, order.PAIRS)).index((2, 3))
    error[..., 11+k] = True
    a = dict(passed=~error, mse=np.where(error, 3., 1.), clean=np.ones(shape),
             failed=np.zeros_like(error), capacity=np.ones((*shape, 10), dtype=int),
             activity=np.broadcast_to(np.arange(10)[::-1], (*shape, 10)))
    a.update(order.paired(a))
    assert a["nonmonotone"].any()
    assert np.all(a["category"][..., 0] == 1)
    assert np.all(a["category"][..., k] == -1)
    assert np.all(a["category"][a["nonmonotone"]] == 0)
    out = order.summarize(a)
    assert not out["frequency"] and not out["decision"]
    assert out["cooccurrence"] == 24 and out["pairs"] == 1080
    assert out["groups"]["separate"]["n"] == 24
    assert out["groups"]["separate"]["clustered_minus_separated_pp"]["2"] == pytest.approx(100*16/140)


def test_archive(tmp_path):
    for bad in (np.zeros(0), np.array([None]), np.array([np.nan])):
        with pytest.raises(ValueError):
            write(tmp_path, {}, {}, {"bad": bad})
    write(tmp_path, {"job": "7"}, {"decision": False}, {"a": np.arange(5)})
    with tarfile.open(tmp_path / "controls.tar.gz") as tar:
        assert set(tar.getnames()) == {"controls.npz", "summary.json"}
        info = json.load(tar.extractfile("summary.json"))
        assert info["metadata"]["sha256"] == hashlib.sha256(tar.extractfile("controls.npz").read()).hexdigest()
