"""Pre-registered threshold experiment with fixed shares, no packet policy."""
import hashlib
from itertools import product

import numpy as np
import torch

from packetization.metrics.quality import mse
from packetization.network import EP, derive_seed
from packetization_studies.audit import require
from . import clean_error, decode, spec
from .devmap import check_traces, inputs

SOURCES, CALIBRATION = 25, 5
TIMES = (1, 6, 11)
BITS = np.array(list(product((False, True), repeat=3)))
COUNT = BITS.sum(-1)


def probabilities(slots):
    """All eight projected mass values, with the EP6 hidden state retained."""
    require(len(slots) == 3 and all(a < b for a, b in zip(slots, slots[1:])),
            "expected strictly increasing positions")
    law = EP["EP6"]
    state = np.tile(law.equilibrium(), (8, 1))
    observed = np.array([True, False, True])
    for j, x in enumerate(slots):
        if j:
            state = state @ np.linalg.matrix_power(law.transition(), x-slots[j-1])
        state *= BITS[:, j, None] == observed
    out = state.sum(-1)
    require(np.isclose(out.sum(), 1), "incomplete marginal law")
    return out


def balanced(spread):
    """Combine translations, cyclic share rotations and full-frame reflections."""
    templates = ((1, 4, 7), (2, 5, 8), (3, 6, 9)) if spread else (
        (1, 2, 3), (4, 5, 6), (7, 8, 9))
    hist = np.zeros((3, 10), dtype=int)
    mass = []
    for positions in templates:
        for mirror in (False, True):
            x = np.array(positions)
            if mirror:
                x = 11-x
            for rotate in range(3):
                mapped = np.roll(x, rotate)
                hist[np.arange(3), mapped-1] += 1
                perm = np.argsort(mapped)
                p = probabilities(mapped[perm])
                mass.append(p[BITS[:, perm] @ np.array([4, 2, 1])])
    return np.mean(mass, axis=0), hist


def dictionary(activity):
    require(activity.shape == (CALIBRATION, 15, 224) and
            np.all((activity >= 0) & (activity <= 1)), "invalid calibration")
    return np.argsort(-activity.mean(1).mean(0), kind="stable")[:112]


def counts(frame):
    return np.concatenate([np.count_nonzero(x, axis=(1, 2)) for x in frame.planes])


def membership(public, nz, sites, seed):
    order = np.lexsort((public, -nz[public]))
    selected = np.sort(public[order[:66]])
    core = np.zeros(224, dtype=bool)
    core[selected] = True
    require(core.sum() == 66, "bad dictionary")
    raw = np.random.default_rng(derive_seed("idea005-core", seed)).permutation(sites*224)
    members = raw[core[raw//sites]].reshape(3, 22*sites)
    return selected, members


def masks(members, sites, seed, domain):
    require(domain in ("A", "B"), "bad background")
    labels = np.full(224*sites, 3, np.int8)
    labels[members] = np.arange(3)[:, None]
    require(np.array_equal(np.bincount(labels), np.array([22, 22, 22, 158])*sites),
            "overlapping anchor parts")
    gen = np.random.default_rng(derive_seed("idea005-anchor-"+domain, seed))
    erased = gen.permutation(np.flatnonzero(labels == 3))[:158*sites//3]
    labels[erased] = 4
    lookup = np.column_stack([BITS, np.ones(8, dtype=bool), np.zeros(8, dtype=bool)])
    return lookup[:, labels], erased


def digest(x):
    return hashlib.sha256(x.astype("<i8").tobytes()).hexdigest()


def observe(source, index, frame, ref, t, public, domain):
    s = spec(frame, t, "EP6")
    sites = np.prod(s.planes[0][1:])
    nz = counts(frame)
    chosen, members = membership(public, nz, sites, s.seed)
    keep, erased = masks(members, sites, s.seed, domain)
    codec = source.codec
    clean = clean_error(frame)
    intact = torch.ones_like(frame.encoded.code, dtype=torch.bool)
    full = decode(codec, frame, intact, True, ref)
    require(torch.allclose(full, frame.clean, atol=1e-5, rtol=0), "intact mismatch")
    errors = []
    for x in torch.as_tensor(keep, device=full.device):
        errors.append(mse(frame.original, decode(codec, frame, x, True, ref)))
    raw = torch.stack(errors).cpu().numpy().astype(float)
    return dict(source_index=index, times=t, sites=sites, seed=np.uint64(s.seed),
                nonzero=nz, selected=chosen, parts=np.array([digest(v) for v in members]),
                perimeter=digest(erased), mask_sha=np.array([digest(np.packbits(x)) for x in keep]),
                lost_outside=erased.size, clean=clean, full=float(mse(frame.original, full)),
                mse=raw, failed=~np.isfinite(raw), passed=raw <= 2*clean)


def classify(y):
    require(y.shape[-1] == 8 and y.dtype == np.bool_, "incomplete responses")
    tags = np.full(y.shape[:-1], "mixed", dtype="U16")
    for label, minimum in (("never", 4), ("G3", 3), ("G2", 2), ("G1", 1), ("always", 0)):
        tags[(y == (COUNT >= minimum)).all(-1)] = label
    adverse = np.zeros(y.shape[:-1], dtype=bool)
    for j, b in enumerate(BITS):
        for k, c in enumerate(BITS):
            if (b <= c).all():
                adverse |= y[..., j] & ~y[..., k]
    tags[adverse] = "nonmonotone"
    return tags


def enough(tags):
    require(tags.shape == (20, 3), "missing test anchors")
    return all((tags == group).sum() >= 6 for group in ("G3", "G2"))


def panel(source, baseline, public, domain):
    rows = []
    for i in range(CALIBRATION, SOURCES):
        frames, sha = source.get(i)
        check_traces(baseline, i, sha, ("EP6",), np.array([clean_error(f) for f in frames]))
        for t in TIMES:
            ref = source.codec.initial if t == 1 else frames[t-2].clean
            rows.append(observe(source, i, frames[t-1], ref, t, public, domain))
        print("OBSERVED", domain, source.items[i][0].name, flush=True)
    return {key: np.array([r[key] for r in rows]).reshape(20, 3, *np.shape(v))
            for key, v in rows[0].items()}


def measure(source):
    baseline, _ = inputs(source)
    activities = []
    for i in range(CALIBRATION):
        frames, sha = source.get(i)
        check_traces(baseline, i, sha, ("EP6",), np.array([clean_error(f) for f in frames]))
        activities.append([counts(f)/np.prod(f.geometry[0][1:]) for f in frames])
    activity = np.array(activities)
    public = dictionary(activity)
    x = panel(source, baseline, public, "A")
    x.update(activity=activity, table=public, bits=BITS, category=classify(x["passed"]))
    if enough(x["category"]):
        b = panel(source, baseline, public, "B")
        for key in b:
            if key in ("perimeter", "mask_sha", "mse", "passed", "failed"):
                x["B_"+key] = b[key]
            else:
                require(np.array_equal(x[key], b[key]), "unaligned backgrounds")
    return x


def summarize(x):
    require(np.array_equal(x["table"], dictionary(x["activity"])) and
            np.array_equal(x["times"], np.tile(TIMES, (20, 1))) and
            np.array_equal(x["source_index"], np.repeat(np.arange(5, 25)[:, None], 3, 1)) and
            np.array_equal(x["bits"], BITS) and np.array_equal(x["full"], x["clean"]) and
            np.array_equal(x["lost_outside"], 158*x["sites"]//3), "invalid anchor panel")
    tags = classify(x["passed"])
    ok = enough(tags)
    require(np.array_equal(tags, x["category"]) and ok == ("B_mse" in x), "wrong stop")
    for domain in (("", "B_") if ok else ("",)):
        require(not x[domain+"failed"].any() and
                np.array_equal(x[domain+"mse"] <= 2*x["clean"][..., None], x[domain+"passed"]),
                "unverified response")
    counts_by_source = {tag: (tags == tag).sum(1).tolist() for tag in
                        ("G3", "G2", "G1", "never", "always", "mixed", "nonmonotone")}
    p, q = probabilities((4, 5, 6)), probabilities((1, 5, 9))
    result = dict(decision=False, counts={k: sum(v) for k, v in counts_by_source.items()},
                  by_source=counts_by_source, checks={"frequency": ok},
                  continuous=p.tolist(), distributed=q.tolist(), interventions=480*(1+int(ok)))
    if not ok:
        return result
    require((x["perimeter"] != x["B_perimeter"]).all() and
            (x["mask_sha"] != x["B_mask_sha"]).all(), "background not changed")
    pc, hc = balanced(False)
    pd, hd = balanced(True)
    require(np.array_equal(hc, hd), "mismatched marginal positions")
    result.update(matched_slot_counts=hc.tolist(), matched_continuous=pc.tolist(),
                  matched_distributed=pd.tolist())
    for key, label, weights in (("direction", "difference_pp", p-q),
                                ("matched", "matched_pp", pc-pd)):
        delta = source_effects(tags, x["B_passed"] @ weights*100)
        result[label] = delta
        result["checks"][key] = delta["G3"]["mean"] > max(0, delta["G2"]["mean"])
    result["decision"] = all(result["checks"].values())
    return result


def source_effects(tags, difference):
    delta = {}
    for tag in ("G3", "G2"):
        d = [float(r[t == tag].mean()) if (t == tag).any() else None
             for r, t in zip(difference, tags)]
        present = np.array([v for v in d if v is not None])
        leave_out = ((present.sum()-present)/(len(present)-1)).tolist()
        delta[tag] = dict(by_source=d, mean=float(present.mean()), leave_out=leave_out)
    return delta
