from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import region_stats as s, regions as r


def test_chw_groups_preserve_every_scalar():
    shape = (3, 16, 24)
    a = s.labels(shape, 700701, 5, 6)
    blocks = s.grid(a)
    assert np.all(blocks//10 == s.COLOR[:, None, None, None])
    assert not np.array_equal(a, s.labels(shape, 700702, 5, 6))
    for i, block in enumerate(blocks):
        g = np.random.default_rng(np.random.SeedSequence([700701, 5, 6, i]))
        np.testing.assert_array_equal(block.ravel()[g.permutation(block.size)] % 10,
                                      np.arange(block.size) % 10)
        assert np.ptp(np.bincount(block.ravel() % 10)) <= 1
    for color in range(4):
        lost = np.array([(a//10 == color) & ((a-j) % 10 < 3) for j in range(10)])
        assert np.all(lost.sum(0) == 3*(a//10 == color))
    with pytest.raises(ValueError):
        s.grid(np.zeros((1, 8, 10)))


def test_local_features_exclude_other_tiles():
    x = np.zeros((1, 16, 16))
    x[0, :2, :2] = [[1, -1], [-1, 1]]
    z = s.features(x, np.ones_like(x))
    assert np.all(z[0] == [1, 4, 1])
    assert not z[1:, :2].any()


@pytest.mark.parametrize("a,b", [(16, 16), (27, 17), (32, 40), (46, 48)])
def test_pixel_ownership_conservation_and_ties(a, b):
    h, w = a*8, b*8
    owners = r.geometry(h, w)
    assert owners.shape == (4, h, w)
    rng = np.random.default_rng(678)
    for color in range(4):
        for i, j in rng.integers([0, 0], [h, w], (30, 2)):
            def dist(t):
                y, x = t//8*a, t%8*b
                return max(y-i, i-y-a+1, x-j, j-x-b+1, 0)
            d, nearest = min((dist(int(t)), int(t)) for t in np.flatnonzero(s.COLOR == color))
            actual = int(owners[color, i, j])
            if d > 16:
                assert actual == 192
            elif d:
                assert actual == 128+nearest
            else:
                assert actual % 64 == nearest and actual < 128
    z = rng.normal(size=(2, h, w))
    sums = np.zeros((2, 4, 2))
    bands = np.zeros((2, 3, 64))
    for c in range(4):
        r.split_pixels(z, r.means(z), c, bands, sums)
    np.testing.assert_allclose(bands[:, :2].sum(1)*64, r.means(z), atol=1e-12)
    expected = np.maximum(np.array([a, b])-2*np.minimum(16, (np.array([a, b])-1)//2), 1)
    assert np.all((owners < 64).sum((1, 2)) == 16*expected.prod())
    if a == 27:
        assert owners[0, a+13, 1] == 128


def test_source_held_out_unique_tied_tiles():
    rng = np.random.default_rng(918)
    ids = np.arange(6)
    x = rng.integers(4, size=(6, 3, 64, 3)).astype(float)
    y = rng.normal(size=x.shape)
    frozen = s.selection(x, y, ids)
    y[1] = -800
    rerun = s.selection(x, y, ids)
    np.testing.assert_array_equal(frozen["predicted"][1], rerun["predicted"][1])
    x.fill(0)
    q = s.selection(x, y, ids)
    assert np.allclose(q["predicted"][1], np.delete(y, 1, axis=0).mean((0, 1, 2)))
    assert np.array_equal(q["assignment"][0], q["assignment"][2])
    for h, l in zip(*q["assignment"][:2].reshape(2, -1, 10)):
        assert len(set(h) | set(l)) == 20
    assert s.normalized(np.array([1, 3.]), np.array([0., 2.])).tolist() == [0, 1.5]


def test_decoder_mask_zero_effect_and_residual(monkeypatch, tmp_path):
    codes = torch.tensor(s.labels((3, 8, 8), 700701, 5, 6))
    t = torch.zeros((3, 32, 32))
    ip = SimpleNamespace(offset_height=16, offset_width=2, shapex=16, shapey=5)
    f = SimpleNamespace(original=t, clean=t, encoded=SimpleNamespace(
        ipart=ip, code=torch.ones(303)))
    kept = []

    def observe(codec, frame, mask, received, ref):
        assert received and mask[codes.numel():].all()
        kept.append(mask.clone())
        return frame.clean

    monkeypatch.setattr(r, "decode", observe)
    for v in r.loss_images(None, f, t, 700701, 5, 6, 3, codes):
        assert not v.any()
    lost = (~torch.stack(kept)[:, :codes.numel()]).sum(0)
    assert torch.equal(lost, (codes.flatten()//10 == 3)*3)
    p = tmp_path/"frame.npy"
    assert len(r.disk_write(p, t.numpy())) == 64
    np.testing.assert_array_equal(np.load(p), t.numpy())


def test_gates_and_zero_upper_bound():
    g = np.zeros((25, 3, 64))
    ids = np.full((len(s.ORDER), 25, 3, 10), 12)
    ids[:] += np.arange(10)
    ids[0], ids[1] = np.arange(10), np.arange(54, 64)
    g[..., :10] = .4
    g[..., -10:] = -.4
    assert s.summarize_arm(g, ids, g, g*0, g, False)["decision"]
    assert not s.summarize_arm(g, ids, -g, g*0, g, False)["decision"]
    ids[3] = ids[0]
    assert not s.summarize_arm(g, ids, g, g*0, g, True)["decision"]
    assert s.opportunity(-g**2, g*0)["stop"]


def test_complete_synthetic_panel(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "SOURCES", 1)
    monkeypatch.setattr(r, "IDS", np.array([0]))
    m = np.ones((3, 8, 8))
    t = torch.zeros((3, 128, 128))
    f = SimpleNamespace(original=t+.4, clean=t, geometry=(m.shape, m.shape), planes=(m, m),
                        encoded=SimpleNamespace(ipart=SimpleNamespace(offset_height=0, offset_width=0,
                            shapex=16, shapey=16), code=torch.ones(384)))
    source = SimpleNamespace(codec=None)
    monkeypatch.setattr(r, "panel", lambda *args: [(0, 0, j, f, None) for j in s.TIMES])

    def mock(codec, frame, mask, received, ref):
        assert mask[-192:].all() and received
        v = 1-mask[:192].view(3, 8, 8).float()
        image = v.repeat_interleave(16, 1).repeat_interleave(16, 2)
        image[:, :16, :16] = 0
        return image

    monkeypatch.setattr(r, "decode", mock)
    out = r.baseline(source, None, tmp_path)
    obs = r.disperse(source, None, out, 700701, tmp_path, tmp_path)
    assert np.abs(obs["raw"]).max() < 1e-13
    assert len(list(tmp_path.glob("700701-*.npy"))) == 12
    assert np.all(out["covered"][..., 0] == 1)
    assert np.allclose(obs["scatter"].mean(2), .7*out["d0"]+.3*out["d1"])
    assert s.normalized(obs["raw"], out["clean"][..., None, None]).max() < 1e-10
