import numpy as np
import pytest
import torch
from .gain import background_terms
from packetization.strategies import Spec
from .gain import recover_layout, stitch, templates, wire
from .gainlock import seal, readback
from .phase import checksum


def test_frozen_wire_choices(tmp_path):
    s = Spec(((128, 8, 8), (96, 8, 8)), 10, 19, 1, "iid30")
    choices = [stitch(templates(8, 8), np.full(64, j)) for j in range(3)]
    ids = np.stack([wire(s, table) for table, _ in choices])
    record = dict(heads=np.stack([h for _, h in choices]), layout_sha=[checksum(v) for v in ids])
    out = tmp_path / "frozen.npz"
    digest = seal(out, [record])
    found, = readback(out, digest)
    assert np.array_equal(recover_layout(s, found), ids)
    with pytest.raises(FileExistsError):
        seal(out, [record])
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        readback(out, "bogus")
    found["heads"][0, 0] ^= 1
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        recover_layout(s, found)
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        recover_layout(s, dict(found, heads=found["heads"][:, :9]))


def test_additive_background():
    d = torch.tensor([1., -2., 4.], dtype=torch.double).reshape(3, 1, 1, 1, 1)
    terms = background_terms(d, 3*d, d, 2*d)
    assert terms.tolist() == [1., 4., 16., 1., 0.]
