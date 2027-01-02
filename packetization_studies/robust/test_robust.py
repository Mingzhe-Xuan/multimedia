import numpy as np
import pytest
import torch

from . import BATCH, assignments, ste
from .data import delivery, TRAIN, TEST, batch, traces
from .report import early, metrics, own, paired


@pytest.mark.parametrize("channels", (224, 384))
def test_layouts(channels):
    q = torch.arange(channels, 0, -1).float()[None, :, None, None].expand(2, -1, 8, 12)
    maps = assignments(q, 27)
    assert torch.equal(maps, assignments(q, 27))
    assert not torch.equal(maps, assignments(q, 28))
    n = channels*96
    sizes = torch.diff(torch.arange(11)*n//10)
    top = (channels//10)*96
    for random, c0, ranked, multi in maps:
        for v in (random, c0, ranked, multi):
            assert torch.equal(v.bincount().sort().values, sizes.sort().values)
        assert random[:top].unique().numel() == 10
        assert c0[:top].unique().numel() == 1
        assert c0[0] == ranked[0]
        assert torch.equal(ranked.unique_consecutive(return_counts=True)[1], sizes)
        assert torch.equal(multi[:top].bincount().sort().values[-3:], torch.full((3,), top//3))


def test_paired():
    assert all(d % 128 == 0 for d in TRAIN+TEST)
    train = [torch.zeros(7, 3, 256, 448, dtype=torch.uint8)]*(BATCH+4)
    a, b = [batch(train, 9, 22, device="cpu") for _ in range(2)]
    assert a[0].shape == (BATCH, 3, 3, *TRAIN)
    choices = a[-1][:5*BATCH].reshape(-1, 5)
    assert len(set(choices[:, 0])) == BATCH and set(choices[:, 1]) == set(range(5))
    assert np.array_equal(a[-1][5*BATCH:-1].reshape(2, BATCH, 10), a[1].numpy())
    assert np.array_equal(a[-1], b[-1])
    assert not np.array_equal(a[-1], batch(train, 10, 22, device="cpu")[-1])
    x, y, z = traces("b"*64)
    assert (x <= y).all() and np.array_equal(x.sum((1, 2)), z.sum((1, 2)))


def test_nested_scale():
    from .vimeo import subset
    from .data import draws
    pool = list(range(64612))
    expanded = subset(pool, 2048)
    assert len(set(expanded)) == 2048 and expanded[:512] == subset(pool, 512)
    with pytest.raises(ValueError):
        subset(pool, 513)
    for step in (1, 32, 128, 256, 512):
        a, b = [draws(size, 2027, step) for size in (512, 2048)]
        ids = np.array(b[0])[:, 0]
        assert len(set(ids)) == BATCH and 512 <= max(ids) < 2048
        np.testing.assert_array_equal(np.array(a[0])[:, 1:], np.array(b[0])[:, 1:])
        np.testing.assert_array_equal(a[1], b[1])
        assert a[2] == b[2]


def test_scale_contrasts():
    from .scale import measures, contrasts
    x = np.zeros((5, 5, 3, 7, 4, 3, 8))
    x[:, 4, :, :, 1, 0, 0] = 3
    x[1:, 1, :, :, 1, 0, 0] = 5
    values = measures(x)
    assert values["control_end"].shape == (4, 3, 7)
    np.testing.assert_array_equal(values["control_end"][1], 2)
    np.testing.assert_array_equal(values["uniform"][1], 1.25)
    np.testing.assert_array_equal(dict(contrasts(values["end"]))["random-concentration"], -5)


def test_loss_distribution():
    mask = delivery(np.random.default_rng(8761), 100000)
    freq = np.bincount((~mask).sum(-1).ravel())/200000
    np.testing.assert_allclose(freq, [.8]+[1/30]*6, atol=.003)
    np.testing.assert_allclose(mask.mean((0, 1)), 0.93, atol=.003)


def test_gradient():
    x = torch.linspace(-3, 3, 21, requires_grad=True)
    assert torch.equal(ste(x), x.round())
    ste(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_recovery(tmp_path):
    import json
    from packetization.datasets import digest
    from .__main__ import restore
    from . import STEPS
    src, weights, dest, ck = [tmp_path/d for d in ("reports/robust-1", "checkpoints/robust-1", "out", "ck")]
    for p in (src, weights, dest, ck):
        p.mkdir(parents=True)
    cfg = {"codec": "gracep", "train": ["a"], "job": "1"}
    (src/"lock.json").write_text(json.dumps(cfg))
    def attempt():
        return restore(tmp_path, cfg, "1", 0, 2027, dest, ck)
    for step in STEPS[1:]:
        assert not attempt() and not list(dest.iterdir())
        name = f"2027-0-{step}"
        file = weights/(name+".pt")
        file.write_bytes(name.encode())
        np.savez(src/(name+".npz"), checkpoint=digest(file))
    cfg["job"] = "2"
    assert attempt() and len(list(dest.iterdir())) == len(list(ck.iterdir())) == 4
    file.write_bytes(b"bad")
    with pytest.raises(Exception, match="checkpoint digest"):
        attempt()
    cfg["train"] = ["different"]
    with pytest.raises(Exception, match="recovery configuration"):
        attempt()


def test_metrics():
    error = np.full((96, 4, 3, 3, 5), .001)
    error[:, 2, :, 0, 0] = .01
    ref = np.full((96, 5, 2), .0005)
    panel = metrics(dict(mse=error, clean=ref, ssim=1-error), True)
    np.testing.assert_allclose(panel[:, 2, :, 0], (14*30+20)/15)
    np.testing.assert_allclose(panel[:, 2, :, 3], 20.)
    np.testing.assert_allclose(panel[:, 2, :, 4], 100*14/15)
    x = np.broadcast_to(panel, (5, 4, 3, *panel.shape))
    np.testing.assert_allclose(own(x)[:, 2, :, :, :, 3], 20.)
    assert early(np.array([0, 32, 128])) == 64
    a = np.ones((3, 4))
    np.testing.assert_allclose(paired(np.ones((10, 4))/4, np.ones((10, 3))/3, a), 1)
