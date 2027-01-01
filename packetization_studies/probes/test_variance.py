from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .variance import KM, KR, O, V, evidence, grids, panel, inputs_for_frame, summarize
from .recover import manual


@pytest.mark.parametrize("h,w", [(8, 8), (9, 11), (24, 40), (36, 47)])
def test_coupled_layouts(h, w):
    n = h*w
    s = Spec(((128, h, w), (96, h, w)), 10, 736, 1, "iid20")
    b, a = grids(s)
    d, m, r, c, u = a.reshape(5, 224, -1)
    np.testing.assert_array_equal(u.ravel(), manual(s, b, "U"))
    np.testing.assert_array_equal(c.ravel(), manual(s, b, "C"))
    assert np.array_equal(r[KM+KR], u[KM+KR])
    assert (m[KM] == b).all() and (r[KR] == b).all()
    assert (d[KM] == u[KM]).all() and (d[KR] == m[KR]).all()
    assert all(np.array_equal(v[O], c[O]) for v in [d, m, r])
    assert all(np.array_equal(np.bincount(v), s.sizes) for v in a)
    assert np.count_nonzero((m != c) & (r != c)) == 0
    assert all(np.array_equal(np.bincount(row), np.diff(np.arange(11)*n//10))
               for row in d[KM+KR])


def test_source_and_net_gates():
    x = np.zeros((25, 3, 3, 2, 5, 2), bool)
    for v in (2, 4):
        x[:5, 0, :, 0, v, 1] = True
        x[:2, 1, :, 0, v, 1] = True
        x[2, 1, :2, 0, v, 1] = True
        x[:5, 0, :, 1, v, 0] = True
        x[4, 0, 1, 1, v, 0] = False
    q = evidence(x)
    assert q["decision"] and q["g"]["net"] == 14 and q["h"]["net"] == 23
    assert q["both"] == 23
    x[2, 1, 0, 0, 2, 1] = False
    assert not evidence(x)["checks"]["lost"]
    x[0, 0, 0, 1, 2, 0] = False
    assert not evidence(x)["checks"]["received"]
    x[..., 4, :] = False
    assert not evidence(x)["checks"]["prior"]
    x[..., 1, :] = True
    assert not evidence(x)["checks"]["opposite"]


def test_actual_background_and_spare():
    root = np.zeros((224, 8, 8))
    root[KM+KR] = 2
    root[O] = 1
    f = Obj(original=torch.zeros(3, 2, 2), clean=torch.ones(3, 2, 2),
            geometry=((128, 8, 8), (96, 8, 8)),
            planes=[root[:128], root[128:]], encoded=Obj(code=torch.tensor(root.ravel())))
    calls = []

    def play(frame, keep, refresh, ref):
        calls.append(1)
        return .5*ref + .5*(frame.encoded.code*keep).sum()/frame.encoded.code.sum()

    codec = Obj(initial=f.clean, decode=play)
    events = np.array([[True]*11, [True, False]*5+[True], [False]*11])
    data = panel(codec, [f, f], 0, events)
    assert len(calls) == 62
    assert data["change"][1] > 0 and data["changed_received"].sum() > 0
    assert not inputs_for_frame(f)[4:].any()
    x = {k: np.tile(v, (25, 3)+(1,)*np.ndim(v)) for k, v in data.items()}
    x.update(passed=x["raw"][..., :2] <= 2, clean=np.ones((25, 3, 2)))
    assert not summarize(x)["decision"]
    x["observed"][0, 0, 0, 0, -1] ^= True
    with pytest.raises(ValueError):
        summarize(x)
    root[V[0], 0, 0] = 1
    with pytest.raises(ValueError):
        inputs_for_frame(f)
