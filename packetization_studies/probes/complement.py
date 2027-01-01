"""017, first gate: attainable gain with one phase per five-frame window."""
import hashlib
import json

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import digest, require
from packetization_studies.offline.sequencer import align, assess
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import shape
from .sequence import D
from .spatial import ACTIVE

SOURCES = 25
NAMES = ("X", "Y", "Z")
LOCK = "8c123356320860936300af5e970ea32c8114ce95556e4c9eb30e4ca6ef2c0e89"


def allocations(s):
    n = shape(s)
    h, w = s.planes[0][1:]
    require(h % 2 == 0 and w % 2 == 0, "unpaired grid")
    z = np.full((224, n), -1, np.int32)
    mv = ACTIVE[:4]
    z[mv] = np.tile([0, 9], n//2)

    def shuffle(channels, salt):
        indices = np.sort(channels)[:, None]*n+np.arange(n)
        return np.random.default_rng(derive_seed("idea017", s.seed, salt)).permutation(
            indices.ravel())

    middle = shuffle(ACTIVE[4:], "middle")
    z.flat[middle] = np.repeat(np.arange(1, 9), np.diff(np.arange(9)*30*n//8))
    space = s.sizes-np.bincount(z[z >= 0], minlength=10)
    empty = shuffle(np.setdiff1d(np.arange(224), ACTIVE), "fill")
    z.flat[empty] = np.repeat(np.arange(10), space)
    y, x = np.indices((h, w))
    out = []
    for k in (x, y, x+y):
        stripe = (k+np.arange(4)[:, None, None]) % 2
        require((stripe.sum(0) == 2).all() and
                np.all(stripe[:, 1:, 1:]+stripe[:, :-1, 1:]+stripe[:, 1:, :-1]+
                       stripe[:, :-1, :-1] == 2), "local budget mismatch")
        z[mv] = 9*stripe.reshape(4, n)
        out.append(validate(s, z.ravel().copy()))
    return np.stack(out)


def prefix_lock(prior, exact):
    require(prior["job"] == "674" and prior["study"] == "sequencer" and
            prior["native"]["scores"] == exact["native"]["scores"] and
            prior["mirror"] == exact["mirror"] and prior["order"] == exact["order"] and
            all(prior["fits"][k]["choices"] == a["choices"] for k, a in exact["fits"].items()),
            "old deployment decisions changed")
    z = np.array(prior["fits"]["prefix"]["choices"])
    require(D == 17 and z.shape == (25, 3) and
            hashlib.sha256(z.astype("u1").tobytes()).hexdigest() ==
            "13f2f5683946251d7bffb97ec1618944d75f1cecfb02097aaa8e8b8fcfdd54c9"
            and max(prior["native"]["scores"].values()) == 515, "unpaired comparison")
    return z


def measure(source):
    public, profiles = inputs(source)
    old, support, original = align(root())
    path = root() / "jobs" / "offline-sequencer-674.json"
    require(digest(path) == LOCK and np.array_equal(ACTIVE, old["table"][:34]), "wrong pins")
    decision = prefix_lock(json.loads(path.read_bytes()), assess(old, support, original))
    scores = np.empty((3, 25, 3, 15))
    rows = []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(public, i, sha, ("EP6",), clean)[0]
        require(np.array_equal(events, old["events"][i]), "different event")
        ref = source.codec.initial
        for j, f in enumerate(frames):
            s = spec(f, j+1, "EP6")
            n = shape(s)
            require(s.seed == int(old["seed"][i, j]) and support["sites"][i, j] == n,
                    "different geometry or seed")
            if j % 5 == 0:
                refs = {}
                diverged = np.zeros(3, bool)
                ref = source.codec.initial if not j else frames[j-1].clean
            full = torch.ones_like(f.encoded.code, dtype=torch.bool)
            ref = decode(source.codec, f, full, True, ref)
            err = float((ref-f.clean).abs().max())
            require(err <= 1e-5, "clean mismatch")
            a = allocations(s)
            z = np.concatenate(f.planes).ravel().astype(float)
            check = [hashlib.sha256(v.astype("<i4").tobytes()).hexdigest() for v in a]
            mass = [[np.bincount(v, weights=g, minlength=10) for g in (z != 0, z*z)] for v in a]
            rows.append(dict(error=err, layout_sha=check, mass=mass, shape=f.geometry[0][1:],
                             off_table=np.count_nonzero(np.delete(z.reshape(224, n), ACTIVE, 0))))
            ids = torch.as_tensor(a, device=ref.device)
            initial = source.codec.initial if not j else frames[j-1].clean
            for r, bits in enumerate(events[:, j]):
                keep = torch.as_tensor(bits[:10], device=ref.device)[ids]
                diverged[r] |= bits[0] != bits[9]
                if bits[0] == bits[9]:
                    require(torch.equal(keep, keep[:1].expand_as(keep)), "different common mask")
                for k in range(3):
                    out = decode(source.codec, f, keep[k], bits[-1], refs.get((k, r), initial))
                    refs[k, r] = out
                    scores[k, i, r, j] = float(mse(f.original, out))
                    if not diverged[r]:
                        require(torch.equal(out, refs[0, r]), "premature phase change")
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(25, 15, *np.shape(v))
         for k, v in rows[0].items()}
    raw = np.concatenate((scores, old["mse"]))
    return dict(**x, mse=raw, passed=raw <= 2*old["clean"][None, :, None, :],
                methods=np.concatenate((np.asarray(NAMES), old["methods"])), profiles=profiles, prefix=decision,
                **{k: old[k] for k in ("clean", "events", "seed", "table")})


def ceiling(xyz, base, floor):
    require(xyz.shape == (3, 25, 3) and base.shape == (25, 3) and
            all(np.all((a >= 0) & (a <= 15)) for a in (xyz, base)), "bad axes")
    best = xyz.max(0)
    change = np.maximum(best-base, 0)
    total = xyz.sum((1, 2))
    top = int(base.sum()+change.sum())
    lower = max(floor, int(total.max()))
    mean_cap = int(3*best.sum()-total.sum())
    fixed_cap = int(best.sum()-total.max())
    require(0 <= 3*fixed_cap <= mean_cap, "broken phase bound")
    checks = dict(joint=top-lower >= 57, mean=mean_cap >= 171, fixed=fixed_cap >= 57)
    sole = [top-int(np.maximum(base, np.delete(xyz, i, 0).max(0)).sum()) for i in range(3)]
    return dict(decision=all(checks.values()), checks=checks, baseline=lower, upper=top,
                endpoints=int(base.sum()), plus=int(change.sum()), net=top-lower,
                windows=int((change > 0).sum()), sources=int((change.sum(1) > 0).sum()),
                single=[int(np.maximum(t-base, 0).sum()) for t in xyz], exclusive=sole,
                counts=total.tolist(), upper_delta=change.sum(1).tolist(),
                mean_numerator=mean_cap, fixed_cap=fixed_cap)


def summarize(x):
    y = x["passed"]
    require(y.shape == (25, 25, 3, 15) and np.array_equal(y, x["mse"] <=
            2*x["clean"][None, :, None, :]) and tuple(x["methods"][:3]) == NAMES,
            "wrong control order")
    n = y.reshape(len(y), 25, 3, 3, 5).sum((2, 4))
    d, c = n[D+3], n[3]
    prefix = np.where(x["prefix"] == D, d, c)
    require((int(d.sum()), int(c.sum()), int(prefix.sum())) == (391, 428, 515),
            "public endpoints changed")
    report = ceiling(n[:3], np.maximum(d, c), int(prefix.sum()))
    return dict(**report, measured=int(y[:3].size), clean_error=float(x["error"].max()),
                repeat=y[:3].sum((1, 3)).tolist(), prefix_source=prefix.sum(1).tolist(),
                off_table=int(x["off_table"].sum()))
