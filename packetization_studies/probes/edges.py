"""021 A2/A3. Complete the controlled sixteen-cell EP6 panel after A1."""
import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import EP, derive_seed
from packetization_studies.audit import require
from packetization_studies.offline import load_controls, aligned
from . import clean_error, decode, spec
from .devmap import check_traces, inputs
from .neighbor import (weights, layouts, gate, ACTIVE, OUT, ANCHORS, POLES, POINTS,
                       CELLS, NAMES)
from .phase import checksum


SOURCES = 25
PSEUDO = np.zeros(34, bool)
PSEUDO[np.random.default_rng(derive_seed("idea021", "pseudo", 0)).permutation(34)[:11]] = True
SAME = (POLES[:, 0] == POLES[:, 1]) & (POLES[:, 2] == POLES[:, 3])
FLIP = POLES[:, [0, 2, 1, 3]].astype(int) @ np.array([8, 4, 2, 1])


def laws():
    w, cut = weights()
    trans = EP["EP6"].transition()
    iid = np.prod(np.where(POLES, .7, .3), axis=1)
    native = []
    for t in ANCHORS:
        initial = np.full(3, 1/3) @ np.linalg.matrix_power(trans, int(11*t+1))
        z = np.tile(initial, (16, 1))
        targets = []
        for k, inc in enumerate((0, 1, 7, 1)):
            p = np.linalg.matrix_power(trans, inc)
            z = (z @ p)*(POLES[:, k, None] == [True, False, True])
            initial = initial @ p
            targets.append(1-initial[1])
        native.append(z.sum(1))
        require(np.allclose(native[-1] @ POLES, targets), "bad onset marginal")
    rules = np.stack((np.tile(w, (3, 1)), np.tile(cut, (3, 1)), native,
                      np.tile(iid, (3, 1))))
    require((rules >= 0).all() and np.allclose(rules.sum(2), 1) and
            np.allclose(iid @ POLES, .7) and np.allclose(cut @ POLES, w @ POLES)
            and np.allclose(w @ POLES, 1-EP["EP6"].equilibrium()[1]), "bad weights")
    return rules


def tensor_counts(z, ids):
    return np.array([[[np.bincount(c.ravel(), weights=v.ravel(), minlength=10)
                       for v in (u != 0, u*u)]
                      for u, c in zip(np.split(z, [128]), np.split(a.reshape(224, -1), [128]))]
                     for a in ids])


def observe(codec, frames, j, swapped):
    f = frames[j]
    ref = codec.initial if j == 0 else frames[j-1].clean
    s = spec(f, j+1, "EP6")
    real = layouts(s, swapped)
    if swapped:
        origin = layouts(s)
        changed = real != origin
        require(np.all(changed.sum(1) == 68*(s.units//224//8)) and
                np.all(np.isin(real[changed], [0, 9])), "position exchange")
        for a, b in zip(real, origin):
            for k in (0, 9):
                require(np.array_equal((a.reshape(224, -1) == k).sum(1),
                                       (b.reshape(224, -1) == k).sum(1)), "channel count")
        ids = real
    else:
        fake = layouts(s, labels=PSEUDO)[:2]
        ids = np.concatenate((real, fake))
        for a, b in zip(real[:2], fake):
            for branch, cols in ((slice(0, 128), ACTIVE[ACTIVE < 128]),
                                 (slice(128, 224), ACTIVE[ACTIVE >= 128])):
                left, right = (layout.reshape(224, -1)[branch] for layout in (a, b))
                require(len(cols) and np.array_equal(np.bincount(left.ravel(), minlength=10),
                        np.bincount(right.ravel(), minlength=10)), "pseudo changes branch total")
            require(np.array_equal(*(np.bincount(layout.reshape(224, -1)[ACTIVE].ravel(),
                                   minlength=10) for layout in (a, b))), "pseudo changes total")
    z = np.concatenate(f.planes).reshape(224, -1).astype(float)
    nz = np.flatnonzero(z)
    require(not z[OUT].any(), "unexpected support")
    cells = np.ones((16, 10), bool)
    cells[:, POINTS] = POLES
    raw = np.zeros((len(ids), 16))
    errors = []
    digest = []
    for arm, assignment in enumerate(ids):
        digest.append(checksum(assignment.astype("<i4")))
        if arm in (1, 5):
            require(np.array_equal(cells[:, assignment[nz]], cells[FLIP][:, ids[arm-1, nz]]),
                    "mirror differs on transmitted values")
        if arm == 2:
            require(np.array_equal(cells[SAME][:, assignment], cells[SAME][:, ids[0]]),
                    "unequal side unions")
        on_gpu = torch.as_tensor(assignment.copy(), device=ref.device)
        for i, bits in enumerate(cells):
            keep = torch.as_tensor(bits, device=ref.device)[on_gpu]
            y = decode(codec, f, keep, True, ref)
            raw[arm, i] = float(mse(f.original, y))
            if i == 15:
                errors.append(float((f.clean-y).abs().max()))
    require(max(errors) <= 1e-5, "clean output mismatch")
    return dict(mse=raw, mass=tensor_counts(z, ids), error=errors, layout_sha=digest)


def integrity(raw):
    require(np.array_equal(raw[..., 0, FLIP], raw[..., 1, :]) and
            np.array_equal(raw[..., 0, SAME], raw[..., 2, SAME]), "changed common masks")
    if raw.shape[-2] == 6:
        require(np.array_equal(raw[..., 4, FLIP], raw[..., 5, :]), "pseudo mirror")


def panel(source, run, first, swapped):
    output = []
    for k, i in enumerate(first["source_ids"]):
        frames, sha = source.get(int(i))
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(run, int(i), sha, ("EP6",), clean)[0]
        require(np.array_equal(first["clean"][k], clean[ANCHORS]) and
                np.array_equal(first["events"][k], events), "A1 mismatch")
        for j in ANCHORS:
            output.append(observe(source.codec, frames, int(j), swapped))
        print("OBSERVED", int(i), "swap", swapped, flush=True)
    values = {k: np.stack([v[k] for v in output]).reshape(12, 3, *np.shape(cell))
              for k, cell in output[0].items()}
    m = values["mse"]
    integrity(m)
    if not swapped:
        require(np.array_equal(m[:, :, 0, CELLS], first["mse"]) and
                np.array_equal(values["layout_sha"][:, :, :4], first["layout_sha"]), "A1 replay")
    return dict(**values, passed=m <= 2*first["clean"][:, :, None, None])


def effects(y, w):
    diff = y[:, :, :1].astype(float)-y[:, :, 1:]
    return np.einsum("itjk,rtk->rij", diff, w)*100/3


def measure(source):
    run, profiles = inputs(source)
    pin, first = load_controls(root(), "neighbor-700")
    meta, table = load_controls(root(), "width-653")
    aligned(pin, meta)
    require(np.array_equal(ACTIVE, table["table"][:34]) and
            meta["inputs"] == run.info["sources"] and meta["model_sha"] == source.codec.model_sha
            and np.array_equal(profiles, first["profiles"]) and
            np.array_equal(np.sort(np.argsort(profiles[:, 1], kind="stable")[:12]), first["source_ids"])
            and gate(first["passed"])["decision"], "A1 status or version")
    w = laws()
    x = panel(source, run, first, False)
    delta = effects(x["passed"], w).mean(1)
    require(abs(delta[1, 0]) < 1e-8 and abs(delta[0, 0]-gate(first["passed"])["pp"]) < 1e-10,
            "A1 identity")
    if (delta[0, 1:3] > 0).all():
        x.update({"swap_"+k: v for k, v in panel(source, run, first, True).items()})
    return dict(**x, profiles=profiles, source_ids=first["source_ids"], clean=first["clean"],
                events=first["events"], labels=PSEUDO, methods=np.array([*NAMES, "P", "PX"]),
                cells=POLES, rules=w)

def report(x, prefix="", w=None):
    y, m = x[prefix+"passed"], x[prefix+"mse"]
    integrity(m)
    require(np.array_equal(y, m <= 2*x["clean"][:, :, None, None]), "bad score")
    pp = effects(y, w)
    d = pp.mean(1)
    a1 = gate(y[:, :, 0, CELLS])
    require(abs(d[1, 0]) <= 1e-8 and abs(d[0, 0]-a1["pp"]) <= 1e-10, "conditional delta")
    groups = []
    l, r = POLES[:, 0] != POLES[:, 1], POLES[:, 2] != POLES[:, 3]
    net = y[:, :, 0].astype(int)-y[:, :, 2]
    for mask in (SAME, l & ~r, r & ~l, l & r):
        a = net[:, :, mask]
        groups.append([int((a > 0).sum()), int((a < 0).sum()),
                       float((a*w[0, 0, mask]).sum()*100/36)])
    require(abs(sum(g[-1] for g in groups)-d[0, 1]) < 1e-10, "unpaired strata")
    return dict(pp=d.tolist(), a1=a1, by_source=pp[0].tolist(), groups=groups,
                mse=effects(m, w).mean(1).tolist(), frequencies=y.sum((0, 1)).tolist(),
                pseudo=float(d[0, 4]-d[0, 3]) if not prefix else None,
                omit=((pp[0].sum(0)-pp[0])/11).tolist(),
                no_calibration=pp[0, x["source_ids"] >= 5].mean(0).tolist())


def summarize(x):
    w = x["rules"]
    require(np.array_equal(w, laws()) and np.array_equal(x["cells"], POLES)
            and np.array_equal(x["labels"], PSEUDO), "changed design")
    main = report(x, "", w)
    dx, du, dh = main["pp"][0][:3]
    checks = dict(reverse=dx >= 2., uniform=du > 0., half=dh > 0.)
    swap = None
    measured = x["mse"].size
    if all(checks.values()):
        swap = report(x, "swap_", w)
        sx, su = swap["pp"][0][:2]
        checks.update(swap_reverse=sx > 0, swap_uniform=su > 0)
        measured += x["swap_mse"].size
    return dict(main=main, swap=swap, checks=checks, decision=all(checks.values()),
                measured=measured, error=float(x["error"].max()))
