"""025 A1. Fix 4/2/1/1 membership and move both supplements together."""
from hashlib import sha256

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import EP, derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import shape
from .focal import ANCHORS
from .neighbor import OUT, POLES
from .spatial import ACTIVE

SOURCES = 25
MAIN = np.array([8, 9, 10, 11, 4, 5, 6, 7])
REST = np.setdiff1d(np.arange(16), MAIN)
XZ = ((2, 9, 1, 3), (2, 9, 10, 8))
SPLIT = tuple((2, 9, i, j) for i in (1, 3) for j in (8, 10))
PAIRS = XZ + SPLIT
ORDERS = PAIRS + tuple((b, a, 11-c, 11-d) for a, b, c, d in XZ)
ALL = ORDERS + tuple((a, b, d, c) for a, b, c, d in ORDERS)


def weights(slots, frame=None):
    """Joint receive mass, in ABCD order even if the wire order differs."""
    protocol = EP["EP6"]
    p = protocol.transition()
    if frame is None:
        pi = protocol.equilibrium()
    else:
        require(1 <= frame <= 15, "invalid frame number")
        pi = np.full(3, 1/3) @ np.linalg.matrix_power(p, 11*(frame-1))
    z = np.tile(pi, (16, 1))
    last = 0
    for k in np.argsort(slots):
        t = slots[k]
        require(last < t <= 10, "duplicate or invalid position")
        z = z @ np.linalg.matrix_power(p, t-last)
        z *= POLES[:, k, None] == [True, False, True]
        last = t
    mass = z.sum(-1)
    require(abs(mass.sum()-1) < 1e-12 and np.min(mass) >= 0, "invalid joint mass")
    return mass


def contrast():
    x, z = map(weights, XZ)
    d = (x-z)[MAIN[:4]]
    require(np.max(abs((x-z)[MAIN[4:]]+d)) < 1e-12 and np.max(abs((x-z)[REST])) < 1e-12,
            "loss of stationarity symmetry")
    return d


def groups(s, phase):
    n = shape(s)
    _, h, w = s.planes[0]
    require(phase in (0, 1) and h % 8 == w % 8 == 0, "invalid geometry or phase")
    y, x = np.indices((h, w))
    k = (x+3*y+5*np.arange(34)[:, None, None]+phase) % 8
    code = np.array([0, 1, 0, 2, 0, 1, 0, 3], np.int8)[k].reshape(34, n)
    require(all(np.all((code == v).sum(1) == m*n//8) for v, m in enumerate((4, 2, 1, 1))),
            "changed per-channel quota")
    return code


def layout(s, code, slots):
    """Wire IDs used only to verify the controlled interventions."""
    require(slots in ALL, "unregistered arm")
    n = shape(s)
    q = 34*n//8
    a, b, c, d = slots
    ids = np.full((224, n), -1, np.int32)
    ids[ACTIVE] = np.array(slots)[code]-1
    ids = ids.ravel()
    rng = np.random.Generator(np.random.PCG64(derive_seed("idea025", s.seed, "fill")))
    other = rng.permutation(np.flatnonzero(ids < 0))
    ids[other[:2*q]] = b-1
    vac = sorted({1, 3, 8, 10}-{c, d})
    if vac == [8, 10]:
        vac.reverse()
    for i, v in enumerate(vac):
        ids[other[(2+i)*q:(3+i)*q]] = v-1
    filled = np.bincount(ids[ids >= 0], minlength=10)
    require(np.array_equal(filled, q*np.array([1, 4, 1, 0, 0, 0, 0, 1, 4, 1])),
            "reserved capacity changed")
    ids[other[4*q:]] = np.repeat(np.arange(10), s.sizes-filled)
    return validate(s, ids)


def opportunity(x):
    return float(100*min(np.maximum(x, 0).mean(), np.maximum(-x, 0).mean()))


def margins(y):
    require(y.shape == (25, 3, 8), "wrong size for A1")
    d = contrast()
    a, b = -d[0], d[3]
    r = y.astype(int).reshape(25, 3, 2, 4)
    diff = r[:, :, 0]-r[:, :, 1]
    g, rev = diff @ d, diff @ d[[0, 2, 1, 3]]
    single = diff[..., 1:3].mean(-1)
    first, second = single-diff[..., 0], diff[..., 3]-single
    interaction = second-first
    avg = (g+rev)/2
    require(np.allclose(avg, a*first+b*second, atol=1e-12, rtol=0), "decomposition")
    # Perturb the joint distribution while preserving every pair of marginals.
    signed = np.zeros(16)
    signed[MAIN] = .01*np.array([1, -1, -1, 1, -1, 1, 1, -1])
    keep = POLES.astype(float)
    require(np.min(weights(XZ[0])+signed) >= 0 and abs(signed.sum()) < 1e-12
            and np.max(abs((keep.T*signed) @ keep)) < 1e-12
            and np.allclose(y @ signed[MAIN], .01*interaction, atol=1e-12, rtol=0),
            "invalid two-way marginal control")
    return dict(g=g, rev=rev, avg=avg, first=a*first, second=b*second,
                additive=(a+b)*first, interaction=interaction)


def screen(g):
    counts = [int((v >= .05).sum()) for v in (g, -g)]
    sources = [int((v >= .05).any(1).sum()) for v in (g, -g)]
    net = opportunity(g)
    return dict(passed=bool(min(counts) >= 6 and min(sources) >= 4 and net >= 1.),
                counts=counts, sources=sources, net_pp=net,
                signs=[int((v > 1e-12).sum()) for v in (g, -g)],
                by_source=g.mean(1).tolist(),
                loo=[opportunity(np.delete(g, i, 0)) for i in range(len(g))])


def stages(y):
    m = [margins(z) for z in y]
    first = screen(m[0]["g"])
    checks = dict(primary=first["passed"])
    if len(y) == 2:
        avg, second = (opportunity((m[0][k]+m[1][k])/2) for k in ("avg", "second"))
        checks.update(phase=avg >= 1., supplement=second >= .5)
    return checks

def integrate(full):
    require(full.shape == (2, 25, 3, 16), "wrong complete panel")
    mass = np.stack([weights(s) for s in ALL])
    native = np.stack([[weights(s, j+1) for s in ALL] for j in ANCHORS])
    stationary = full @ mass.T
    nonstationary = np.einsum("psfc,flc->psfl", full, native)
    a, b = mass[:2].reshape(2, 4, 4)
    cut = np.array([w.sum(1)[:, None]*w.sum(0)[None, :] for w in (a, b)])
    iid = np.prod(np.where(POLES, .7, .3), 1)
    require(np.max(abs(cut[0]-cut[1])) < 1e-12 and abs(iid.sum()-1) < 1e-12,
            "invalid null controls")
    for panel, direct in zip(full, stationary):
        m = margins(panel[..., MAIN])
        for offset, name in ((0, "g"), (len(ORDERS), "rev")):
            for start in (offset, offset+6):
                require(np.max(abs(direct[..., start]-direct[..., start+1]-m[name])) < 1e-10,
                        "eight cells do not reconstruct full contrast")
        for alt in (cut.reshape(2, 16), np.tile(iid, (2, 1))):
            require(np.max(abs(panel @ (alt[0]-alt[1]))) < 1e-10, "nonzero null")
    return dict(stationary=stationary, native=nonstationary, mass=mass, native_mass=native,
                null=np.stack((cut.ravel()[:16], cut.ravel()[16:], iid)))


def response(codec, frames, t, clean, phase, cells):
    f = frames[t]
    s = spec(f, t+1, "EP6")
    ref = codec.initial if not t else frames[t-1].clean
    fresh = decode(codec, f, torch.ones_like(f.encoded.code, dtype=torch.bool), True, ref)
    error = float((fresh-f.clean).abs().max())
    require(error <= 1e-5 and abs(float(mse(f.original, fresh))-clean) <= 1e-5, "clean mismatch")
    code = groups(s, phase)
    x, z = [layout(s, code, a) for a in XZ]
    require(np.count_nonzero(x != z) == 4*34*shape(s)//8 and
            np.array_equal(x == 1, z == 1) and np.array_equal(x == 8, z == 8),
            "supplement swap changed a main packet")
    v = np.concatenate(f.planes).reshape(224, -1).astype(float)
    require(not np.any(v[OUT]), "nonzero outside registered table")
    if phase == 1:
        require(np.array_equal(groups(s, 0) == 0, code != 0), "unpaired phases")
    received = np.ones((224, shape(s)), dtype=bool)
    raw, mass = [], []
    for bits in POLES[cells]:
        received[ACTIVE] = bits[code]
        keep = torch.as_tensor(received.ravel(), device=ref.device)
        im = decode(codec, f, keep, True, ref)
        raw.append(float(mse(f.original, im)))
        values = v*received
        mass.append([[np.count_nonzero(u), np.sum(u*u)] for u in (values[:128], values[128:])])
    return dict(mse=raw, clean=clean, energy=mass, error=error, sizes=s.sizes, seed=np.uint64(s.seed),
                layout_sha=[sha256(v.astype("<i4").tobytes()).hexdigest() for v in (x, z)])


def collect(source, public, phases, cells):
    rows, events = [], []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        events.append(check_traces(public, i, sha, ("EP6",), clean)[0])
        for phase in phases:
            for j in ANCHORS:
                rows.append(response(source.codec, frames, j, clean[j], phase, cells))
        print("OBSERVED", i, phases, len(cells), flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(25, len(phases), 3, *np.shape(v)).swapaxes(0, 1)
         for k, v in rows[0].items()}
    return dict(**x, events=np.array(events), passed=x["mse"] <= 2*x["clean"][..., None])


def measure(source):
    public, profiles = inputs(source)
    meta, table = load_controls(root(), "width-653")
    other, support = load_controls(root(), "support-652")
    aligned(meta, other)
    require(np.array_equal(ACTIVE, table["table"][:34]) and not support["nonzero"][..., OUT].any()
            and meta["inputs"] == public.info["sources"] and meta["model_sha"] == source.codec.model_sha
            and np.array_equal(profiles, support["profiles"]), "wrong sources or table")
    x = collect(source, public, (0,), MAIN)
    if all(stages(x["passed"]).values()):
        y = collect(source, public, (1,), MAIN)
        require(np.array_equal(x["events"], y["events"]) and np.array_equal(x["clean"], y["clean"]),
                "phase changed events or clean path")
        for k in ("passed", "mse"):
            require(np.array_equal(x[k][..., [0, 7]], y[k][..., [7, 0]]), "complement mismatch")
        for k in x:
            if k != "events":
                x[k] = np.concatenate((x[k], y[k]))
        if all(stages(x["passed"]).values()):
            extra = collect(source, public, (0, 1), REST)
            require(np.array_equal(x["events"], extra["events"]) and
                    np.array_equal(x["clean"], extra["clean"]), "changed replay")
            full = np.concatenate((x["passed"], extra["passed"]), axis=-1)
            x.update(full=full[..., np.argsort(np.r_[MAIN, REST])], rest_mse=extra["mse"],
                     rest_energy=extra["energy"], rest_error=extra["error"])
            x.update(integrate(x["full"]))
    measures = [margins(y) for y in x["passed"]]
    return dict(**x, **{k: np.stack([v[k] for v in measures]) for k in measures[0]},
                profiles=profiles, cells=POLES[MAIN], active=ACTIVE, slots=np.array(ALL),
                xz=np.stack(list(map(weights, XZ))))


def summarize(x):
    y = x["passed"]
    checks = stages(y)
    require(all(checks.values()) == ("full" in x), "incomplete A1")
    detail = []
    for panel in y:
        m = margins(panel)
        a, c, d, pair = np.moveaxis(panel.reshape(25, 3, 2, 4), -1, 0)
        counts = dict(one=(~a & (c | d)), both=(~a & ~c & ~d & pair),
                      never=(~a & ~c & ~d & ~pair), nonmonotone=((a & ~(c & d)) | ((c | d) & ~pair)))
        detail.append(dict(primary=screen(m["g"]), reversed=screen(m["rev"]),
                           zero=int((abs(m["g"]) <= 1e-12).sum()),
                           marginal_pp=[float(100*m[k].mean()) for k in ("first", "second")],
                           additive_disagreement=int(((m["additive"] > 1e-12) !=
                                                      (m["avg"] > 1e-12)).sum()),
                           counts={k: v.sum((0, 1)).tolist() for k, v in counts.items()}))
    return dict(decision=all(checks.values()), checks=checks, marginal=detail,
                averaged_pp=opportunity(x["avg"].mean(0)), second_pp=opportunity(x["second"].mean(0)),
                totals=y.sum((1, 2)).tolist(), measured=2400 if "full" in x else int(y.size))
