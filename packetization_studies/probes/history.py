"""019 A1/A2. Previous transmitted signs and present residual exposure."""
import hashlib

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import paired
from . import spec, clean_error, decode
from .coupling import CHANNELS
from .devmap import inputs, check_traces
from .fixed import positions, shape
from .focal import ANCHORS
from .phase import observe
from .regions import patch
from .variance import KM, KR, O, V

SOURCES = 25
EMPTY = np.zeros(16, bool)
BYTES = np.array([int(i).bit_count() for i in range(128)])


def tile_ids(s):
    h, w = s.planes[0][1:]
    require(h % 4 == 0 and w % 4 == 0, "unsupported tile grid")
    return (np.arange(s.units).reshape(224, h, w)[KR].reshape(18, 4, h//4, 4, w//4)
            .transpose(1, 3, 0, 2, 4).reshape(16, -1))


def project(values, s):
    h, w = s.planes[0][1:]
    seed = derive_seed("idea019-proj", h, w)
    z = np.random.default_rng(seed).standard_normal((7, values.shape[1]), dtype=np.float64)
    signs = (values[:, None, :]*z).sum(2, dtype=np.float64) > 0
    return np.packbits(signs, axis=1, bitorder="little").ravel()


def similarity(old, new):
    return np.where((old == 0) | (new == 0), 0., 1-2*BYTES[old ^ new]/7)


def winners(pairs, score):
    a, b = pairs.T
    tie = np.minimum(a, b)
    high = np.where(score[a] > score[b], a, np.where(score[a] < score[b], b, tie))
    low = np.where(score[a] < score[b], a, np.where(score[a] > score[b], b, tie))
    return np.stack([np.isin(np.arange(16), pick) for pick in (high, low)])


def choices(s, old, now):
    code = np.stack([[project(z, s) for z in (old, now)],
                     [project(abs(z), s) for z in (old, now)]])
    prior, current = code[0]
    energy = np.stack([(z*z).sum(1) for z in (old, now)])
    scale = np.sqrt(energy.prod(0))
    cosine = (old*now).sum(1)/np.where(scale > 0, scale, 1)
    pairs = np.argsort(-energy[1], kind="stable").reshape(8, 2)
    scores = np.stack([similarity(prior, current), similarity(np.roll(prior, 8), current),
                       similarity(*code[1]), cosine])
    picked = np.stack([winners(pairs, score) for score in scores])
    headers = current | (picked[0].astype(np.uint8) << 7)
    require((picked.sum(2) == 8).all() and np.all((headers & 127) == current),
            "wrong tile header")
    return dict(signed=code, energy=energy, pairs=pairs, scores=scores,
                picked=picked, headers=headers)


def plans(s, flags):
    n = shape(s)
    b = positions(s)[1]
    all_ids = tile_ids(s)
    d = all_ids.shape[1]
    base = np.full((224, n), -1, np.int32)
    base[KR] = b

    def portion(size):
        return np.diff(np.arange(11)*size//10)

    for c in KM:
        perm = np.random.default_rng(derive_seed("idea010-U", s.seed, c)).permutation(n)
        base[c, perm] = np.repeat(np.arange(10), portion(n))
    other = (O[:, None]*n+np.arange(n)).ravel()
    random = np.random.default_rng(derive_seed("idea019-O", s.seed))
    base.flat[random.permutation(other)] = np.repeat(np.arange(10), portion(12*n))
    extra = (V[V >= 128, None]*n+np.arange(n)).ravel()
    quota = portion(d)
    active = np.delete(np.arange(10), b)
    pool = np.empty((16, d-quota[b]), dtype=int)
    start = col = 0
    for k in active:
        q = quota[k]
        block = extra[start:start+16*q]
        base.flat[block] = k
        pool[:, col:col+q] = block.reshape(16, q)
        start += 16*q
        col += q
    need = s.sizes-np.bincount(base[base >= 0], minlength=10)
    fill = np.random.default_rng(derive_seed("idea019-fill", s.seed))
    base.flat[fill.permutation(np.flatnonzero(base < 0))] = np.repeat(np.arange(10), need)
    selector = np.repeat(np.arange(10), quota) != b
    swap = np.stack([np.random.default_rng(derive_seed(
        "idea019-tile", s.seed, j)).permutation(row)[selector] for j, row in enumerate(all_ids)])
    eligible = np.zeros(s.units, bool)
    eligible[pool] = eligible[all_ids] = True
    out = []
    for keep in flags:
        a = base.ravel().copy()
        r, p = swap[~keep], pool[~keep]
        a[r], a[p] = a[p].copy(), a[r].copy()
        out.append(validate(s, a))
    result = np.stack(out)
    require(np.all(result[:, ~eligible] == result[:1, ~eligible]) and
            not eligible[:128*n].any(), "motion or exterior changed")
    return result, eligible, b


def preclip(f, y, p, r, fresh):
    high = p.double()+r.double()
    rounded = (p+r).double()
    if fresh:
        high[patch(f)] = y[patch(f)].double()
        rounded[patch(f)] = y[patch(f)].double()
    return torch.stack([mse(f.original, y).double(), (high-f.original.double()).square().mean(),
                        (rounded-f.original.double()).square().mean()])


def interaction(f, a, r, d, delivered):
    raw = 2*a*r
    same = raw.clone()
    term = 2*a*d
    if delivered:
        same[patch(f)] = 0
        term[(slice(None),)+patch(f)] = 0
    c, h, w = a.shape
    obs = torch.stack([same, raw]).reshape(2, c, 4, h//4, 4, w//4)
    return obs.mean((1, 3, 5)).reshape(2, 16), term.flatten(1).mean(1)

def branching(codec, f, g, ref, events, first, second, eligible, main, repeat):
    z = torch.as_tensor(events[:, :10], device=ref.device)
    erase = z[0, first]
    arr = torch.stack([erase.clone(), erase])
    arr[0, f.planes[0].size:] = True
    refs = [decode(codec, f, a, events[0, 10], ref) for a in arr]
    before = torch.stack([mse(f.original, y) for y in refs])
    main_bits = torch.stack([z[1].clone(), z[1].clone()])
    main_bits[:, main] = torch.tensor([False, True], device=ref.device)
    masks = z[1, second]
    trials = main_bits[:, second[:2]].permute(1, 0, 2)
    trials = torch.where(eligible, trials, masks[:2, None, :])
    require(torch.equal(trials[:, int(events[1, main])], masks[:2]) and
            torch.equal(trials[..., :g.planes[0].size],
                        masks[2, :g.planes[0].size].expand(2, 2, -1)), "bad intervention")
    fresh = events[1, 10]
    ps, rs = [], {}
    rows, errors, erased = [], [], []
    for i, q, h in np.ndindex(2, 2, 2):
        keep = trials[q, h]
        y, p, r, err, delta = observe(codec, g, keep, fresh, refs[i], repeat and i == h == 1)
        if q == h == 0:
            ps.append(p)
        require(torch.equal(ps[i], p), "unexpected motion dependence")
        if i == 0:
            rs[q, h] = r
            lost = g.encoded.code[eligible & ~keep].double()
            erased.append(torch.stack([(lost != 0).sum().double(), lost.square().sum()]))
        require(torch.equal(r, rs[q, h]), "unexpected reference dependence")
        rows.append(preclip(g, y, p, r, fresh))
        errors.append((err, delta))
    full = masks[2].clone()
    full[g.planes[0].size:] = True
    extra = []
    for v in (full, masks[2]):
        y, p, r, err, delta = observe(codec, g, v, fresh, refs[1])
        require(torch.equal(ps[1], p), "different auxiliary motion")
        extra.append((r, mse(g.original, y)))
        errors.append((err, delta))
    a = ps[1].double()-ps[0].double()
    r = extra[1][0].double()-extra[0][0].double()
    d = torch.stack([rs[1, h].double()-rs[0, h].double() for h in (0, 1)])
    tile, term = interaction(g, a, r, d, fresh)
    raw = torch.stack(rows).reshape(2, 2, 2, 3)
    diff = raw[:, 1, :, 1]-raw[:, 0, :, 1]
    require(torch.allclose(diff[1]-diff[0], term, atol=1e-12, rtol=1e-9),
            "mismatched cross terms")
    return dict(raw=raw.cpu().numpy(), tile=tile.cpu().numpy(), term=term.cpu().numpy(),
                before=before.cpu().numpy(), error=errors, extra=[float(v) for _, v in extra],
                exposure=torch.stack(erased).cpu().numpy().reshape(2, 2, 2))


def panel(codec, frames, j, events, clean):
    f, g = frames[j:j+2]
    ref = codec.initial if not j else frames[j-1].clean
    s, t = spec(f, j+1), spec(g, j+2)
    require(s.planes == t.planes, "unsupported shape change")
    z = [np.concatenate(u.planes).astype(float) for u in (f, g)]
    require(all(not np.any(v[V]) for v in z), "outside-table data")
    tiles = tile_ids(t)
    observed = choices(t, *(v.ravel()[tiles] for v in z))
    first = plans(s, [EMPTY])[0][0]
    flags = np.vstack(((observed["headers"] >> 7).astype(bool), EMPTY))
    second, eligible, main = plans(t, flags)
    require(np.array_equal(np.bincount(second[0, tiles].ravel(), minlength=10),
                           np.bincount(second[1, tiles].ravel(), minlength=10)), "different quotas")
    intact = ref
    err = []
    for u in (f, g):
        intact = decode(codec, u, torch.ones_like(u.encoded.code, dtype=torch.bool), True, intact)
        err.append(float((u.clean-intact).abs().max()))
    require(max(err) <= 1e-5, "intact mismatch")
    data = [torch.as_tensor(a, device=ref.device) for a in (first, second, eligible)]
    r = [branching(codec, f, g, ref, bits, *data, main, j == 0 and i == 0)
         for i, bits in enumerate(events)]
    rows = {k: np.stack([row[k] for row in r]) for k in r[0]}
    hashes = [hashlib.sha256(a.astype("<i4").tobytes()).hexdigest() for a in [first, *second]]
    return dict(**rows, **observed, events=events, main=main, layout_sha=hashes, intact=err,
                clean=clean[j:j+2], time=j+2, seed=np.array([s.seed, t.seed], np.uint64))


def measure(source):
    base, profiles = inputs(source)
    old, support = paired(root())
    require(np.array_equal(profiles, support["profiles"]), "different population")
    low = np.sort(np.argsort(profiles[:, 1], kind="stable")[:12])
    rows = []
    for i in low:
        frames, sha = source.get(i)
        clean = np.array([clean_error(f) for f in frames])
        flags = check_traces(base, i, sha, ("iid30",), clean)[0]
        require(np.array_equal(old["events"][i, CHANNELS.index("iid30")], flags) and
                np.array_equal(support["clean"][i], clean) and
                np.array_equal(old["focused"][i], [positions(spec(f, k+1))
                                                   for k, f in enumerate(frames)]) and
                np.array_equal(support["sites"][i], [shape(spec(f, k+1))
                                                     for k, f in enumerate(frames)]), "wrong inputs")
        for j in ANCHORS:
            rows.append(panel(source.codec, frames, j, flags[:, j:j+2], clean))
        print("OBSERVED", i, flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(12, 3, *np.shape(v)) for k, v in rows[0].items()}
    return dict(**x, profiles=profiles, source_ids=low,
                passed=x["raw"][..., 0] <= 2*x["clean"][:, :, None, None, None, None, 1])


def sign_totals(scores, tile, pairs):
    def gap(v):
        a, b = [np.take_along_axis(v, pairs[..., k][:, :, None], axis=-1) for k in (0, 1)]
        return a-b

    z = np.sign(gap(scores)[:, :, None]*gap(tile)[:, :, :, None])
    return z.sum((1, 2, 4)).astype(int)


def effects(counts, term, y, clean):
    rank = counts.sum(0)
    behind = counts[:, 0]-counts[:, 1]
    den = 3*clean.sum(1)
    intensity = term.sum((1, 2))/np.where(den > 0, den, np.inf)[:, None]
    margin = (3*intensity[:, 0]+7*intensity[:, 1])/10
    improvement = y[..., 0, :].astype(int)-y[..., 1, :].astype(int)
    actual = improvement[..., 1, :]
    gain = actual-improvement[..., 0, :]
    diff = (3*gain[..., 0]+7*gain[..., 1]).sum((1, 2))
    joint = int(((diff > 0) & (margin > 0)).sum())
    hit = int((3*actual[..., 0]+7*actual[..., 1]).sum())
    checks = dict(signs=bool(rank[0] >= 44), history=bool(behind.sum() >= 44),
                  coverage=bool((behind > 0).sum() >= 5), doubles=bool(margin.mean() >= .05),
                  received=bool(intensity[:, 1].mean() > 0), gain=bool(diff.sum() >= 33),
                  joint=joint >= 5, actual=hit > 0)
    return dict(decision=all(checks.values()), checks=checks, rank=rank.tolist(),
                w=(rank/864).tolist(), signs=counts.tolist(), i=float(margin.mean()),
                marginal_i=intensity.mean(0).tolist(), by_source=margin.tolist(),
                joint=joint, numerator=int(diff.sum()), j_pp=float(diff.sum()/10/108*100),
                by_source_net=diff.tolist(), actual=hit)


def summarize(x):
    y = x["passed"]
    require(y.shape == (12, 3, 3, 2, 2, 2) and np.array_equal(y, x["raw"][..., 0] <=
            2*x["clean"][:, :, None, None, None, None, 1]), "wrong outcome")
    counts = sign_totals(x["scores"], x["tile"][..., 0, :], x["pairs"])
    return dict(**effects(counts, x["term"], y, x["clean"][..., 1]), measured=int(y.size/8*12),
                error=float(x["error"].max()), intact=float(x["intact"].max()),
                totals=y.sum((0, 1, 2)).tolist())
