"""028. Clean-anchor intervention on all simultaneous losses of eight core shares."""
from itertools import product

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import EP
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error, spec
from .devmap import check_traces, inputs
from .fixed import shape
from .focal import ANCHORS, CORE
from .phase import checksum
from .width import BITS, probabilities

SOURCES = 25
MASK = np.array(list(product((False, True), repeat=8)))
DOSE = MASK[:, :4].sum(1)*5 + MASK[:, 4:].sum(1)
TOTAL = np.bincount(DOSE).reshape(5, 5)
PRESENT = np.column_stack((MASK, np.ones(len(MASK), bool)))


def shares(s):
    n = shape(s)
    h, w = s.planes[0][1:]
    require(w % 4 == 0, "incomplete share")
    groups = np.full((224, h, w), 8, np.uint8)
    y, x = np.indices((h, w))
    for i, c in enumerate(CORE):
        groups[c] = (x+3*y+i) % 4 + (4 if c >= 128 else 0)
    count = np.bincount(groups.ravel(), minlength=9)
    require(np.array_equal(count, np.array([n]*4+[18*n//4]*4+[202*n])) and
            int(count[:8].sum()) <= min(s.sizes), "core size or saturation")
    return groups.ravel()


def weights():
    law = EP["EP6"]
    p, pi = law.transition(), law.equilibrium()
    power = lambda n: np.linalg.matrix_power(p, n)
    indicators = (np.diag([0., 1., 0.]), np.diag([1., 0., 1.]))

    def mass(state, gaps, bits):
        return np.array([state @ indicators[int(i)] @ power(gaps[0]) @ indicators[int(j)]
                         @ power(gaps[1]) @ indicators[int(k)] @ np.ones(3) for i, j, k in bits])

    w = mass(pi, (4, 5), BITS)
    mirror = mass(pi, (5, 4), BITS[:, ::-1])
    independent = np.where(BITS, 1-pi[1], pi[1]).prod(1)
    native = [mass(np.ones(3)/3 @ power(11*int(t)+1), (4, 5), BITS) for t in ANCHORS]
    all_w = np.stack([w, mirror, independent, *native])
    require(np.max(abs(w-probabilities([1, 5, 10]))) < 1e-13 and
            np.max(abs(mirror-probabilities([1, 6, 10])[BITS[:, ::-1] @ [4, 2, 1]])) < 1e-13 and
            (all_w > 0).all() and np.max(abs(all_w.sum(1)-1)) < 1e-13, "wrong three-slot probabilities")
    return all_w


def intervene(codec, f, ref, s, clean, support, i, t):
    part = shares(s)
    z = np.concatenate(f.planes).reshape(224, -1).astype(float)
    require(np.array_equal(np.count_nonzero(z, 1), support["nonzero"][i, t]) and
            np.array_equal((z*z).sum(1), support["energy"][i, t]), "code statistics mismatch")
    nz = np.bincount(part[z.ravel() != 0], minlength=9)
    energy = np.bincount(part, weights=z.ravel()**2, minlength=9)
    group = torch.as_tensor(part, device=ref.device, dtype=torch.long)
    masks = torch.as_tensor(PRESENT, device=ref.device)
    values, failed, delta = [], [], None
    for k in [255, *range(255)]:
        im = codec.decode(f, masks[k][group], True, ref)
        failed.append(im is None)
        values.append(0. if im is None else float(mse(f.original, im)))
        if k == 255:
            require(im is not None, "intact decoding failed")
            delta = float((im-f.clean).abs().max())
            require(delta <= 1e-5 and values[-1] == clean, "intact mismatch")
    error, bad = np.roll(values, -1), np.roll(failed, -1)
    return dict(mse=error, failed=bad, passed=(error <= 2*clean) & ~bad, clean=clean, intact=delta,
                seed=np.uint64(s.seed), nonzero=nz, energy=energy, sites=shape(s), share_sha=checksum(part),
                code_sha=checksum(f.encoded.code))


def aggregate(x):
    passed, mse_values, bad = (x[k] for k in ("passed", "mse", "failed"))
    require(np.array_equal(passed, (mse_values <= 2*x["clean"][..., None]) & ~bad) and
            np.isfinite(mse_values).all() and (mse_values >= 0).all(), "wrong response")
    num, ranges = [], []
    for d in range(25):
        y, v = passed[..., DOSE == d], mse_values[..., DOSE == d]
        num.append(y.sum(-1))
        ranges.append(np.stack([v.min(-1), v.max(-1), v.var(-1)], -1))
    success = np.stack(num, -1).reshape(*passed.shape[:-1], 5, 5)
    summary = np.stack(ranges, -2).reshape(*passed.shape[:-1], 5, 5, 3)
    start = np.stack([np.flatnonzero(~m) for m in MASK.T])
    end = start + (1 << np.arange(7, -1, -1))[:, None]
    flips = passed[..., start] & ~passed[..., end]
    x.update(success=success, total=TOTAL, rates=success/TOTAL, mse_stats=summary, mixed=(success > 0)
             & (success < TOTAL), flips=flips, from_id=start, to_id=end)


def measure(source):
    base, profiles = inputs(source)
    meta, anchor = load_controls(root(), "width-653")
    other, support = load_controls(root(), "support-652")
    aligned(meta, other)
    require(meta["model_sha"] == source.codec.model_sha and meta["inputs"] == base.info["sources"]
            and np.array_equal(anchor["table"][:22], CORE) and np.array_equal(profiles, support["profiles"]),
            "calibration mismatch")
    rows, events = [], []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        require(np.array_equal(clean, support["clean"][i]), "changed clean data")
        events.append(check_traces(base, i, sha, ("EP6",), clean)[0])
        for t in ANCHORS:
            ref = frames[t-1].clean if t else source.codec.initial
            rows.append(intervene(source.codec, frames[t], ref, spec(frames[t], int(t)+1, "EP6"),
                                  clean[t], support, i, t))
        print("OBSERVED", i, flush=True)
    x = {k: np.array([r[k] for r in rows]).reshape(SOURCES, 3, *np.shape(v)) for k, v in rows[0].items()}
    x.update(weights=weights(), masks=MASK, profiles=profiles, events=np.stack(events), table=anchor["table"])
    aggregate(x)
    return x


def summarize(x):
    cnt = x["mixed"].sum((-1, -2))
    flips = x["flips"].sum(-1)
    return dict(decision=False, stage="A measurements only", successes=int(x["passed"].sum()),
                full_max=float(x["intact"].max()), failures=int(x["failed"].sum()),
                mixed=int(cnt.sum()), mixed_hist=np.bincount(cnt.ravel(), minlength=26).tolist(),
                mixed_cells=x["mixed"].sum((0, 1)).tolist(), mixed_windows=int((cnt > 0).sum()),
                successes_by_cell=x["success"].sum((0, 1)).tolist(),
                flips_per_share=flips.sum((0, 1)).tolist(), flip_windows=int((flips.sum(-1) > 0).sum()),
                first_flips=np.argwhere(x["flips"])[:5].tolist(), weights=x["weights"].tolist())
