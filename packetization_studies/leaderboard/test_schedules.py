import numpy as np
import pytest
from .schedules import verify


@pytest.mark.parametrize("key", ["indices", "side", "samples", "events", "clean", "failed",
                                 "structural", "mse", "paths", "time", "passed"])
def test_tree_reconstruction(key):
    p = np.array(list(np.ndindex((2,)*5)))
    ids = (2**np.arange(1, 6)-2)[None]+(np.arange(32)[:, None] >> np.arange(4, -1, -1))
    raw = np.random.default_rng(5).uniform(.1, .3, (25, 3, 3, 62))
    mse = raw[..., ids].transpose(3, 0, 2, 1, 4).reshape(32, 25, 3, 15)
    x = dict(samples=np.arange(25), indices=ids, paths=p, raw=raw, structural=1-raw,
             events=np.zeros((25, 3, 15, 11), bool), clean=np.full((25, 15), .1),
             failed=np.zeros_like(raw, bool), passed=raw <= .2, side=np.array(0),
             mse=mse, ssim=1-mse, time=np.repeat(np.arange(5), 2**np.arange(1, 6)))
    rest = (0, dict(samples=np.arange(25), events=np.zeros((25, 9, 3, 15), int)),
            np.full((25, 3, 15), .1), dict(element_random=mse[0], global_energy=mse[-1]),
            dict(element_random=1-mse[0]))
    assert np.array_equal(verify(x, *rest), p)
    x[key] = x[key].copy()
    x[key].flat[0] = 1-x[key].flat[0]
    with pytest.raises(ValueError):
        verify(x, *rest)
