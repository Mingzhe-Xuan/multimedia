"""018 A. Refresh/data co-loss, with complete two-frame response tables."""
import hashlib

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import EP, derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import load_controls
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import shape
from .focal import ANCHORS
from .regions import patch
from .spatial import ACTIVE

SOURCES = 25
METHODS = ("F", "R", "G", "S")
CODE = np.array(list(np.ndindex((2,)*6)), dtype=bool)
TIMES = (1, 10, 11, 12, 21, 22)
ORDER = ("steady", "cut", "native", "iid30", "cut_first", "cut_second", "conditional_cut")
OFF = np.setdiff1d(np.arange(224), ACTIVE)
SINGLE = CODE[:, 3] != CODE[:, 4]


def cells(s, t):
    h, w = s.planes[0][1:]
    require(h % 8 == 0 and w % 8 == 0 and min(h, w) >= 8, "bad refresh alignment")
    cols = w//8
    k = (h//8)*cols

    def xy(index):
        r, c = divmod(index % k, cols)
        return (slice(8*r, 8*r+8), slice(8*c, 8*c+8))

    return tuple(xy(z) for z in (t-1, t-2, t-1+k//2, t-2+k//2))


def region(area):
    return (slice(None), *(slice(16*z.start, 16*z.stop) for z in area))


def verify_patch(f, t):
    s = spec(f, t, "EP6")
    expected = region(cells(s, t)[0])
    h, w = s.planes[0][1:]
    require(patch(f) == expected and tuple(f.clean.shape) == (3, 16*h, 16*w),
            "predicted refresh area not aligned")
    return np.array([expected[1].start, expected[2].start])


def maps(s, t):
    n = shape(s)
    h, w = s.planes[0][1:]
    boxes = cells(s, t)
    y, x = np.indices((h, w))
    g = 9*((y+x+np.arange(34)[:, None, None]) % 2)
    room = s.sizes-np.bincount(g.ravel(), minlength=10)
    spare = (OFF[:, None]*n+np.arange(n)).ravel()
    outside = np.random.default_rng(derive_seed("idea018", s.seed, "fill")).permutation(spare)
    z = np.full((224, h, w), -1, np.int32)
    z.flat[outside] = np.repeat(np.arange(10), room)
    layouts = []
    for a, b in ((0, 1), (1, 0), (-1, -1), (2, 3)):
        mask = g.copy()
        if a >= 0 and n >= 256 and (t-1) % 5:
            mask[(slice(None),)+boxes[a]] = 0
            mask[(slice(None),)+boxes[b]] = 9
        require(np.all((mask == 0).sum((1, 2)) == n//2), "unequal channel margin")
        z[ACTIVE] = mask
        layouts.append(validate(s, z.ravel()))
    return np.stack(layouts)


def probability(law, known, native, fixed=None):
    matrix = law.transition()
    init = law.equilibrium() if native is None else np.full(3, 1/3) @ np.linalg.matrix_power(
        matrix, 11*(native-1)+1)
    z = np.tile(init, (64, 1))
    now = 1
    targets = {} if fixed is None else dict(fixed)
    require(not set(targets).intersection(TIMES), "overlapping side event")
    targets.update({TIMES[j]: CODE[:, j] for j in known})
    for t, mask in sorted(targets.items()):
        z = z @ np.linalg.matrix_power(matrix, t-now)
        z *= np.asarray(mask)[..., None] == np.array([True, False, True])
        now = t
    return z.sum(1)


def weights(t, fixed=None):
    law = EP["EP6"]
    prob = probability(law, range(6), None, fixed)
    native = probability(law, range(6), t, fixed)
    p, initial = prob/prob.sum(), native/native.sum()

    def marginal(a, cols):
        axes = np.flatnonzero(~np.isin(np.arange(6), cols))
        y = a.reshape((2,)*6).sum(tuple(axes), keepdims=True)
        return np.broadcast_to(y, (2,)*6).ravel()

    data, refresh = [0, 1, 3, 4], [2, 5]
    d, pair = marginal(p, data), marginal(p, refresh)
    cut = d*probability(law, refresh, None)
    cond = d*pair
    first = marginal(p, data+[5])*pair/marginal(p, [5])
    second = marginal(p, data+[2])*pair/marginal(p, [2])
    iid = np.where(CODE, .7, .3).prod(1)
    require(np.max(abs(iid-marginal(iid, data)*marginal(iid, refresh))) < 1e-12,
            "iid dependence")
    w = np.stack([p, cut, initial, iid, first, second, cond])
    require(np.all(w >= 0) and np.max(abs(w.sum(1)-1)) < 1e-12 and
            all(np.max(abs(marginal(a, data)-d)) < 1e-12 for a in (cut, first, second, cond)) and
            all(np.max(abs(marginal(a, refresh)-pair)) < 1e-12 for a in (first, second, cond))
            and (bool(fixed) or np.max(abs(cut-cond)) < 1e-12), "invalid refresh probabilities")
    return w


def record(f, image):
    return torch.stack([mse(f.original, image).double(),
                        (image.double()-f.clean.double()).square().mean()])


def responses(codec, f, g, ref, ids, middle, areas):
    first, second = ids
    saved = []
    counts, clean = 0, []
    result = torch.empty((4, 64, 6), dtype=torch.float64, device=ref.device)
    frames = [f, g]
    z = ref
    for frame in frames:
        z = decode(codec, frame, torch.ones_like(frame.encoded.code, dtype=torch.bool), True, z)
        clean.append(float((z-frame.clean).abs().max()))
    require(max(clean) <= 1e-5, "clean path mismatch")
    for k, (a, b, refresh) in enumerate(CODE[::8, :3]):
        state = torch.tensor([bool(a), *middle[0].tolist(), bool(b)], device=ref.device, dtype=torch.bool)
        y = decode(codec, f, state[first[0]], refresh, ref)
        saved.append(record(f, y))
        counts += 1
        for l, (u, v, fresh) in enumerate(CODE[:8, 3:]):
            code = 8*k+l
            state = torch.tensor([bool(u), *middle[1].tolist(), bool(v)], device=ref.device, dtype=torch.bool)
            masks = state[second]
            if u == v:
                require(torch.equal(masks, masks[:1].expand_as(masks)), "different identical case")
            for q in range(4 if u != v else 1):
                out = decode(codec, g, masks[q], fresh, y)
                counts += 1
                delta = (out.double()-g.original.double()).square()
                local = [delta[z].sum() for z in areas]
                rest = delta.sum()-sum(local)
                result[q, code] = torch.cat([record(g, out), torch.stack(
                    [*local, rest, delta.sum()])/delta.numel()])
            if u == v:
                result[1:, code] = result[0, code].clone()
    require(counts == 168, "wrong sharing")
    return torch.stack(saved).cpu().numpy(), result.cpu().numpy(), clean

def anchor(codec, frames, j, clean, events):
    f, g = frames[j:j+2]
    ref = codec.initial if j == 0 else frames[j-1].clean
    s, t = (spec(u, i, "EP6") for i, u in enumerate((f, g), j+1))
    require(s.planes == t.planes, "different geometry")
    layouts = [maps(s, j+1), maps(t, j+2)]
    require(np.all(layouts[0] == layouts[0][0]), "different window reference")
    ids = [torch.as_tensor(a, device=ref.device) for a in layouts]
    active, packet, zones = [], [], []
    boxes = cells(t, j+2)
    for frame, a in zip((f, g), layouts):
        z = np.concatenate(frame.planes).astype(float)
        symbols = z.ravel()
        off = np.zeros_like(z)
        off[OFF] = z[OFF]
        stats = [[np.bincount(row, weights=w.ravel(), minlength=10)
                  for w in (off != 0, off*off, symbols != 0, symbols*symbols)] for row in a]
        packet.append(stats)
        active.append(np.flatnonzero(np.array(stats)[0, 2, 1:9]))
        local = []
        for box in boxes:
            values = z[(ACTIVE,)+box].reshape(34, -1)
            local.append([[u.size, np.count_nonzero(u), (u*u).sum()] for u in
                          (values[ACTIVE < 128], values[ACTIVE >= 128])])
        zones.append(local)
    middle = np.ones((3, 2, 8), bool)
    for i, slots in enumerate(active):
        middle[:, i, slots] = events[:, i, 1:9][:, slots]
    read = {}
    outputs, priors = [], []
    for bits in middle:
        key = bits.tobytes()
        if key not in read:
            read[key] = responses(codec, f, g, ref, ids, bits, [region(z) for z in boxes[:2]])
        outputs.append(read[key])
        fixed = {int(2+11*i+a): bool(bits[i, a]) for i, values in enumerate(active) for a in values}
        priors.append(weights(j+1, fixed))
    before, raw, errors = map(np.asarray, zip(*outputs))
    return dict(raw=raw, first=before, error=errors, unique=len(read), events=events,
                middle=middle, time=j+1, clean=clean[j:j+2], probabilities=priors, mass=packet,
                regions=zones, seed=np.array([s.seed, t.seed], np.uint64),
                active=[len(a) for a in active], size=t.planes[0][1:],
                layout_sha=[[hashlib.sha256(v.astype("<i4").tobytes()).hexdigest()
                             for v in a] for a in layouts])


def measure(source):
    public, profiles = inputs(source)
    meta, table = load_controls(root(), "width-653")
    support_meta, support = load_controls(root(), "support-652")
    require(np.array_equal(ACTIVE, table["table"][:34]) and
            np.array_equal(profiles, support["profiles"]) and
            all(m["model_sha"] == source.codec.model_sha and m["inputs"] == public.info["sources"]
                for m in (meta, support_meta)), "unpaired controls")
    low = np.argsort(profiles[:, 1], kind="stable")[:12]
    rows, grid = [], []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(public, i, sha, ("EP6",), clean)[0]
        grid.append([verify_patch(f, k+1) for k, f in enumerate(frames)])
        nz = np.array([np.count_nonzero(np.concatenate(f.planes).reshape(224, -1), 1)
                       for f in frames])
        require(np.array_equal(support["nonzero"][i], nz), "unexpected active support")
        if i in low:
            for j in ANCHORS:
                rows.append(anchor(source.codec, frames, j, clean, events[:, j:j+2]))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(12, 3, *np.shape(v))
         for k, v in rows[0].items()}
    return dict(**x, patch_xy=np.array(grid), source_ids=np.sort(low), profiles=profiles,
                order=np.array(ORDER), bits=CODE, methods=np.array(METHODS),
                passed=x["raw"][..., 0] <= 2*x["clean"][:, :, None, None, 1, None])


def evidence(flags, probabilities):
    gap = flags[..., :1, :].astype(int)-flags[..., 1:, :].astype(int)
    require(not gap[..., ~SINGLE].any(), "different results without single reception")
    weighted = 100*gap[..., None, :, :]*probabilities[..., :, None, :]
    source = weighted.sum(-1).mean((1, 2))
    mean = source.mean(0)
    subset = SINGLE & (CODE[:, 2] == CODE[:, 3]) & (CODE[:, 5] == CODE[:, 4])
    contribution = weighted[:, :, :, 0, 0].mean((0, 1, 2))
    gain = mean[0]
    positive = int((source[:, 0, 0] > 1e-12).sum())
    value = float(contribution[subset].sum())
    checks = dict(reverse=bool(gain[0] >= 1), sources=positive >= 4,
                  alternatives=bool(gain[1:].min() >= .5),
                  cut=bool(abs(mean[1, 0]) <= gain[0]/2), local=value > 1e-12)
    return dict(decision=all(checks.values()), checks=checks, positive=positive, subset_pp=value,
                gains=mean.tolist(), source=source[:, 0].tolist(),
                by_mask=contribution.tolist(), delete_one=((source[:, 0].sum(0)-source[:, 0])/11).tolist())


def summarize(x):
    y = x["passed"]
    require(y.shape == (12, 3, 3, 4, 64) and np.array_equal(x["bits"], CODE) and
            np.array_equal(y, x["raw"][..., 0] <= 2*x["clean"][:, :, None, None, 1, None])
            and np.array_equal(x["source_ids"], np.sort(np.argsort(
                x["profiles"][:, 1], kind="stable")[:12])), "inconsistent responses")
    return dict(**evidence(y, x["probabilities"]), measured=int(x["unique"].sum()*168),
                middle=int(x["active"].sum()), error=float(x["error"].max()),
                observed=METHODS, order=ORDER, sample=x["source_ids"].tolist())
