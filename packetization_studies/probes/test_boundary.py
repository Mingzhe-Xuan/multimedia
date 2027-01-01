from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.network import EP
from packetization.strategies import Spec
from .boundary import (shares, MASK, PRESENT, TOTAL, CORE, aggregate, weights, BITS, intervene,
                       summarize)


def make(w=8):
    return Spec(((128, 2, w), (96, 2, w)), 10, 1, 6, "EP6")


def test_partition():
    a = shares(make()).reshape(224, 2, 8)
    for i, k in enumerate(CORE):
        assert np.array_equal(a[k], (np.arange(8)+3*np.arange(2)[:, None]+i) % 4+4*(i >= 4))
    assert (np.delete(a, CORE, axis=0) == 8).all()
    assert PRESENT[:, 8].all() and np.unique(PRESENT[:, a.ravel()], axis=0).shape[0] == 256
    with pytest.raises(ValueError):
        shares(make(7))


def test_native():
    w = weights()
    p = EP["EP6"]
    assert np.allclose(w[:3] @ BITS, 1-p.equilibrium()[1])
    assert np.allclose(w[2], np.prod(np.where(BITS, 1-p.equilibrium()[1], p.equilibrium()[1]), 1))
    for i in range(3):
        observed = w[3+i] @ BITS
        for j, t in enumerate([1, 5, 10]):
            assert observed[j] == pytest.approx(1-(np.linalg.matrix_power(p.transition(), i*55+t)[:, 1]).mean())
    assert not np.allclose(w[0], w[3])


def test_cell_ranges_flips():
    k = np.array([1, 4, 6, 4, 1])
    assert np.array_equal(TOTAL, np.outer(k, k))
    flags = (MASK[:, 0] & ~MASK[:, 7])[None, None]
    err = np.where(flags, 1., 5.)
    x = dict(mse=err, passed=flags, failed=np.zeros_like(flags), clean=np.ones((1, 1)),
             weights=weights(), intact=np.zeros(1))
    aggregate(x)
    assert x["flips"].sum() == 64 and x["flips"][..., 7, :].sum() == 64
    assert (MASK[x["to_id"]].sum(-1) == MASK[x["from_id"]].sum(-1)+1).all()
    for m in range(5):
        for r in range(5):
            p = m*(4-r)/16
            assert x["rates"][0, 0, m, r] == p
            assert x["mse_stats"][0, 0, m, r, -1] == pytest.approx(16*p*(1-p))
    assert summarize(x)["successes"] == 64


def test_actual_mask_order_and_failed():
    s = make()
    z = np.ones((224, 2, 8))
    ref = torch.zeros((3, 32, 128))
    f = SimpleNamespace(planes=(z[:128], z[128:]), clean=ref+1, original=ref,
                        encoded=SimpleNamespace(code=torch.ones(s.units)))
    stats = np.full((1, 1, 224), 16)
    support = dict(nonzero=stats, energy=stats)

    def fake(f, key, patch, prev):
        assert patch and prev is ref
        if key.all():
            return f.clean
        return ref+2 if key[CORE[0]*16] else None
    x = intervene(SimpleNamespace(decode=fake), f, ref, s, 1., support, 0, 0)
    assert np.array_equal(x["failed"], ~MASK[:, 0])
    assert x["passed"].sum() == 1 and x["passed"][-1]
    assert x["mse"][128] == 4
