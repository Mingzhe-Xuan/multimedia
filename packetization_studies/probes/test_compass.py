from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.strategies import Spec
from .compass import (templates, masks, scores, responses, anchor, summarize,
                      permuted, CHANNELS)


@pytest.mark.parametrize("h,w", [(1, 5), (2, 5), (7, 27), (8, 41)])
def test_exposure(h, w):
    s = Spec(((128, h, w), (96, h, w)), 10, 17, 1, "EP6")
    table, tail = templates(s)
    seen = masks()[..., table]
    assert seen.shape == (3, 10, 3, 4, h, w)
    assert (seen.sum(1) == 3).all()
    assert np.array_equal(np.flatnonzero(masks()[1, 5]), [1, 5, 8])
    count = seen.sum(3)
    assert (count == count[:, :, :1]).all()
    assert (table[1:, :, tail] == table[0][:, tail]).all()
    for i in range(3):
        for n in range(3):
            assert ((count[i] == n).sum(0)[:, ~tail] == ((0, 8, 2) if i == 1 else (2, 4, 4))[n]).all()
    for q in range(3):
        for k in range(4):
            core = table[q, k, :2*(h//2), :5*(w//5)]
            pieces = core.reshape(h//2, 2, w//5, 5).transpose(0, 2, 1, 3).reshape(-1, 10)
            assert (np.sort(pieces, axis=1) == np.arange(10)).all()


def test_pair_choice():
    x = np.ones((4, 4, 7))
    interior = np.ones((4, 7), bool)
    plus = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    vec = np.stack([plus, -plus], axis=1)
    values, k = scores(x, vec, interior)
    assert np.allclose(values[0], [0, 1, 1])
    assert k.tolist() == [1, 0, 0, 0, 0, 0, 0, 1, 2]
    assert np.array_equal(scores(x*0, vec, interior)[1][:6], np.zeros(6))
    vec[1:, 1] = 0
    assert np.array_equal(permuted(vec)[:, 1], vec[:, 1])


def test_recording_is_read_only(tmp_path):
    class TwoAxes(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            u = x[:, CHANNELS[:2]] * self.gain
            return u.repeat_interleave(16, 2).repeat_interleave(16, 3)

    net = TwoAxes().eval()
    vector = responses(net)["vector"]
    assert np.array_equal(vector[:, 0], np.eye(4, 2))
    assert np.array_equal(vector[:, 1], -np.eye(4, 2))
    h, w = 3, 7
    source = torch.ones(3, 16*h, 16*w)
    f = SimpleNamespace(original=source*0, clean=source, geometry=((128, h, w), (96, h, w)),
                        planes=(np.ones((128, h, w)), np.ones((96, h, w))),
                        encoded=SimpleNamespace(code=torch.ones(224*h*w)))

    def decode(frame, keep, received, ref):
        mv = keep[:128*h*w].reshape(1, 128, h, w)
        out = net(mv.float())
        return out[0].mean(0)*ref

    gp = SimpleNamespace(model=SimpleNamespace(mvDecoder=net))
    codec = SimpleNamespace(decode=decode,
                            model=SimpleNamespace(grace_coder=SimpleNamespace(gracemodel=gp)))
    lock = tmp_path/"scores.npz"
    with torch.no_grad():
        row = anchor(codec, f, 1, source, vector, lock)
    assert np.array_equal(row["choices"], np.load(lock)["choices"])
    assert not net._forward_hooks and row["error"] == 0
    data = {k: np.tile(v, (25, 3)+((1,)*np.ndim(v))) for k, v in row.items()}
    data["passed"] = data["mse"] <= 2
    data["masks"] = masks()
    stat = summarize(data)
    assert stat["measured"] == 6750 and not stat["decision"]
