import numpy as np

from .cutpoint import lock, pick, prediction


def test_scores():
    pred = prediction(np.array([.95, .8, .35, .2, .1]), .7)
    assert pred["choose"] == 2
    assert np.allclose(pred["forward"][[0, 2, 5]], [1.94117, 2.9764, 2.4])
    assert np.isclose(pred["reverse"][2], 2.13325)
    assert pick(np.array([1, 0, 1-5e-13, 0, 0, 1-2e-12])) == 2
    pred = prediction(np.array([1.1, 1.1, -.2, -.2, -.2]), .7)
    assert np.array_equal(pred["g"], [1, 1, 0, 0, 0])
    assert np.allclose(pred["forward"][[0, 5]], pred["pure"][[0, 5]])


def test_no_leakage():
    x = np.ones((25, 3, 4))
    y = np.zeros((25, 3, 15), bool)
    y[0, :, :] = True
    result = lock(x, y, .7)
    assert np.array_equal(np.array(result["raw"])[0], np.zeros((3, 5)))
    assert np.allclose(np.array(result["raw"])[1], 1/24)
    assert not result["decision"]
    y[:] = False
    y.reshape(25, 3, 3, 5)[..., :2] = True
    good = lock(x, y, .7)
    assert good["counts"][2] == 75 and good["decision"] and good["n"] == 75
