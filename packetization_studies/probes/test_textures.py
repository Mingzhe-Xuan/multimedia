import numpy as np
import pytest
import torch

from .textures import roughness, validate


def test_roughness():
    r = torch.arange(40, dtype=torch.float64).repeat(3, 42, 1)
    v = roughness(r)
    assert v.shape == (2, 2) and torch.allclose(v[0], v[1], rtol=0., atol=1e-12)
    assert v[0, 1].item() == pytest.approx(.5/r[..., 16:-16, 16:-16].square().mean().item())
    assert not roughness(r*0).any()


def test_identity():
    rng = np.random.default_rng(7)
    x = {k: rng.integers(1, 400, (2, 15)) for k in ("clean", "seed", "events", "profiles",
         "d", "explicit", "energy", "code_sha", "full_sha", "residual_sha", "feature", "choice", "sizes")}
    x["gap"] = np.zeros((2, 15))
    x["layout_sha"] = rng.integers(1, 400, (2, 15, 2, 2))
    a = {k: v[:, ::5] for k, v in x.items()}
    for k in ("clean", "profiles", "events"):
        a[k] = x[k]
    a["intact_sha"] = np.stack([a["full_sha"], a["d"], a["residual_sha"]], -1)
    ref = [dict(x, layout_sha=x["layout_sha"][:, :, i]) for i in range(2)]
    validate(x, a, ref)
    for key in ("seed", "d", "choice", "full_sha", "layout_sha"):
        with pytest.raises(ValueError):
            validate(dict(x, **{key: x[key]+1}), a, ref)
