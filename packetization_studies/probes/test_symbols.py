import numpy as np
import pytest

from .symbols import integers, concatenate


def test_symbols():
    v = np.arange(-16, 16, dtype=float).reshape(4, 2, 4)
    nz = np.count_nonzero(v, (1, 2))
    power = (v*v).sum((1, 2))
    a = integers(v, nz, power)
    assert a.dtype == np.int16 and np.array_equal(a, v)
    for invalid in (v+.5, v*5000, -v+2):
        with pytest.raises(ValueError):
            integers(invalid, nz, power)
    with pytest.raises(ValueError):
        integers(v, nz+1, power)
    with pytest.raises(ValueError):
        integers(v, nz, power+1)
    y = concatenate([dict(symbols=a), dict(symbols=a[:, :1, :2])])
    assert y["symbols"].shape == (4, 10) and y["offsets"].tolist() == [0, 8, 10]
    assert y["dimensions"].tolist() == [[2, 4], [1, 2]]
