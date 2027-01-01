"""027 first screen. Move equal regional motion sets between three physical packets."""
import os
from math import fsum
from time import perf_counter

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import Quality, mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import shape
from .gainlock import seal, readback
from .phase import checksum
from .spatial import ACTIVE
from .transport import grid_at, coordinates, observe

SOURCES = 25
SLOTS = np.array([0, 4, 9])
M, T = ACTIVE[:4], np.sort(ACTIVE[4:])
NAMES = ("area", "endpoint", "energy", "zero", "gradient", "plus1", "plus2", "const1", "const2")
FIELDS = ("area", "endpoint", "grid", "fold", "grid_fold")
HIGH = [6, 11, 15, 16, 20, 21, 25, 26, 31, 40, 41, 55, 56]


def basis(s):
    n = shape(s)
    _, h, w = s.planes[0]
    require(h % 8 == w % 8 == 0 and h >= 8 and w >= 8, "not a padded development frame")
    y, x = np.indices((h, w))
    region = (8*(y//(h//8))+x//(w//8)).ravel()
    j = ((x+2*y).ravel()+np.arange(4)[:, None]) % 3
    move = np.zeros_like(j, dtype=bool)
    ids = np.full((224, n), -1, np.int32)
    ids[M] = SLOTS[j]
    for u in range(64):
        sites = np.flatnonzero(region == u)
        q = len(sites)//3
        for i in range(4):
            for k in range(3):
                idx = sites[j[i, sites] == k]
                require(len(idx) >= q, "unbalanced residue classes")
                move[i, idx[:q]] = True
        rng = np.random.default_rng(derive_seed("idea027-T", s.seed, u))
        other = (T[:, None]*n+sites).ravel()
        ids.ravel()[rng.permutation(other)] = np.repeat(SLOTS, 10*len(sites))
    rem = np.flatnonzero(ids.ravel() < 0)
    rng = np.random.default_rng(derive_seed("idea027-V", s.seed))
    require(len(rem) == 190*n, "unexpected number of filler symbols")
    ids.ravel()[rng.permutation(rem)] = np.repeat(np.arange(10),
                                                  s.sizes-np.bincount(ids[ids >= 0], minlength=10))
    return region, j, move, ids


def pack(a):
    require(a.shape == (64,) and a.dtype.kind in "iu" and a.min() >= 0 and a.max() < 3,
            "invalid ternary rotation")
    return np.packbits(((a[:, None] >> [0, 1]) & 1).ravel(), bitorder="little").tobytes()


def rotate(s, base, header):
    require(isinstance(header, bytes) and len(header) == 16, "invalid wire length")
    bits = np.unpackbits(np.frombuffer(header, np.uint8), bitorder="little")
    a = bits.reshape(-1, 2) @ np.array([1, 2])
    require(a.max() < 3, "reserved rotation")
    region, j, move, ids = base
    result = ids.copy()
    result[M] = SLOTS[(j+move*a[region]) % 3]
    return validate(s, result.ravel())


def greedy(cost):
    require(cost.shape == (64, 3) and np.min(cost) >= 0 and np.isfinite(cost).all(), "cost table")
    loads = np.zeros(3)
    a = np.zeros(64, dtype=int)
    for u in np.argsort(-np.ptp(cost, axis=1), kind="stable"):
        trials = [loads+np.roll(cost[u], k) for k in range(3)]
        a[u] = min(range(3), key=lambda k: (trials[k].max(), fsum(trials[k]**2), k))
        loads = trials[a[u]]
    return a, loads


def triangles(f, *, displacement=True):
    """Differences are local, including a cross-cell edge at its actual vertex."""
    _, h, w = f.shape
    for a in (-1, 1):
        u = slice(1, w) if a < 0 else slice(None, -1)
        east = slice(None, -1) if a < 0 else slice(1, w)
        for b in (-1, 1):
            v = slice(1, h) if b < 0 else slice(None, -1)
            south = slice(None, -1) if b < 0 else slice(1, h)
            dx = f[:, v, east]-f[:, v, u]
            dy = f[:, south, u]-f[:, v, u]
            j = a*b*((dx[0]+a*displacement)*(dy[1]+b*displacement)-dx[1]*dy[0])
            yield v, u, j


def geometry(f, full, displacement=True):
    diff = f-full
    energy = diff.square().sum(0)
    area = torch.zeros_like(energy)
    flip = torch.zeros_like(energy)
    for (v, u, x), (_, _, y) in zip(triangles(f, displacement=displacement),
                                    triangles(full, displacement=displacement)):
        area[v, u] += (x-y).square()
        flip[v, u] += (x <= 0) != (y <= 0)
    return area, energy, flip


def gradient(diff):
    out = torch.zeros_like(diff[0])
    out[:, :-1] += diff.diff(dim=2).square().sum(0)
    out[:-1] += diff.diff(dim=1).square().sum(0)
    return out


def regions(field):
    h, w = field.shape
    return field.reshape(8, h//8, 8, w//8).sum((1, 3)).reshape(64)


def selection(mv, net, s):
    base = basis(s)
    _, j, move, _ = base
    h, w = mv.shape[-2:]
    full = net(mv)
    require(full.shape == (1, 2, 16*h, 16*w), "unexpected grid dimensions")
    direct = full[0].double()
    masks = mv[0, M].double()
    columns = []
    for k in range(3):
        cut = torch.as_tensor(((j == k) & move).reshape(4, h, w), device=mv.device)
        broken = mv.clone()
        broken[0, M] = torch.where(cut, 0., mv[0, M])
        f = net(broken)[0].double()
        a, e, _ = geometry(f, direct)
        q = (masks.square()*cut).sum(0)
        g = gradient(f-direct)
        columns.append(torch.stack([regions(v) for v in (a, e, q, g)]))
    costs = torch.stack(columns, dim=-1).cpu().numpy()
    actions, loads = map(np.stack, zip(*(greedy(c) for c in costs)))
    choices = np.stack([*actions[:3], np.zeros(64, int), actions[3],
                        (actions[0]+1) % 3, (actions[0]+2) % 3, np.ones(64, int), np.full(64, 2)])
    headers = [pack(a) for a in choices]
    ids = np.stack([rotate(s, base, word) for word in headers])
    hashes = [checksum(u) for u in ids]
    return ids, full, dict(costs=costs, loads=loads, choices=choices, layout_sha=hashes,
                           heads=np.array([word.hex() for word in headers]), seed=np.uint64(s.seed),
                           sizes=s.sizes, move_count=int(move.sum()), full_sha=checksum(full))


def bins(full):
    h, w = full.shape[-2:]
    def dist(n):
        v = torch.arange(n, device=full.device)
        return torch.stack([abs(v+.5-i*(n//8)) for i in range(1, 8)]).min(0).values
    distance = torch.minimum(dist(h)[:, None], dist(w)[None])
    masks = torch.stack((distance >= 0, distance < 16, distance >= 16, distance < 32,
                         distance >= 32)).double()
    num = torch.zeros_like(masks[0])
    for v, u, _ in triangles(full):
        num[v, u] += 1
    count = (masks*num).sum((1, 2))
    require(int(count[0]) == 4*(h-1)*(w-1), "invalid triangle denominator")
    pixels = masks.sum((1, 2))
    return masks, torch.stack((count, pixels, count, count, count), -1)


def stats(flow, full, base, true_full, masks, den):
    a, e, fold = geometry(flow[0].double(), full)
    real = torch.stack(coordinates(grid_at(base, flow))).double()
    grid, _, flip = geometry(real, true_full, False)
    maps = (a, e, grid, fold, flip)
    return torch.stack([(masks*z).sum((1, 2)) for z in maps], -1)/den.clamp_min(1)

def packet_stats(f, ids):
    flat = np.concatenate(f.planes).ravel().astype(float)
    rows = []
    for layout in ids:
        parts = []
        for k in range(10):
            v = flat[layout == k]
            _, freq = np.unique(v, return_counts=True)
            p = freq/len(v)
            parts.append([np.count_nonzero(v), v @ v, -p @ np.log2(p)])
        rows.append(parts)
    return np.array(rows)


def planned(net, f, t):
    tick = perf_counter()
    mv = torch.as_tensor(f.planes[0], device=f.original.device).to(next(net.parameters()))[None]
    _, _, record = selection(mv, net, spec(f, t+1))
    record.update(select_seconds=perf_counter()-tick, code_sha=checksum(f.planes[0]))
    return record


def play(codec, frames, trace, quality, records):
    model = codec.model.grace_coder.gracemodel.model
    net = model.mvDecoder
    require(not net.training and model.scale_factor == 1, "unexpected MV scale or network state")
    n = len(NAMES)
    raw, sim = np.zeros((2, n, 3, 15))
    rgb_hash = np.empty(raw.shape, dtype="U64")
    reference_hash = np.empty_like(rgb_hash)
    attrs = []
    received = np.zeros_like(raw, dtype=int)
    for t, f in enumerate(frames):
        s = spec(f, t+1)
        record = records[t]
        require(record["code_sha"] == checksum(f.planes[0]), "motion changed after sealing")
        parts = basis(s)
        ids = np.stack([rotate(s, parts, bytes.fromhex(h)) for h in record["heads"]])
        require(np.array_equal([checksum(a) for a in ids], record["layout_sha"]), "locked layout mismatch")
        mv = torch.as_tensor(f.planes[0], device=f.original.device).to(next(net.parameters()))[None]
        full = net(mv)
        require(checksum(full) == record["full_sha"], "changed synthesis after sealing")
        clean_ref = codec.initial if not t else frames[t-1].clean
        fresh, _, _, authentic, grid, cache = observe(codec, f, torch.ones_like(
            f.encoded.code, dtype=torch.bool), True, clean_ref)
        err = float((fresh-f.clean).abs().max())
        require(err <= 1e-5 and torch.equal(full, authentic), "changed motion or receiver")
        nominal = full[0].double()
        true_full = torch.stack(coordinates(grid)).double()
        masks, den = bins(nominal)
        actual = []
        for layout in ids:
            group = torch.as_tensor(layout[:mv.numel()].reshape(mv.shape), device=mv.device)
            values = [stats(net(torch.where(group == k, 0., mv)), nominal, cache, true_full,
                            masks, den) for k in SLOTS]
            actual.append(torch.stack(values))
        attrs.append(dict(**record, actual=torch.stack(actual).cpu().numpy(),
                          den=den.cpu().numpy(), clean_delta=err, packets=packet_stats(f, ids),
                          geometry=s.planes[0][1:]))
        if t % 5 == 0:
            refs = [[clean_ref]*3 for _ in range(n)]
            identical = np.ones((n, 3), bool)
        active = np.concatenate(f.planes).ravel() != 0
        for r in range(3):
            event = trace[r, t]
            keep = event[ids]
            received[:, r, t] = np.count_nonzero(keep[:, active] != keep[0, active], axis=1)
            if np.all(event[SLOTS] == event[SLOTS[0]]):
                require(np.all(keep == keep[:1]), "uniform reception changed current mask")
            identical[:, r] &= (keep == keep[:1]).all(1)
            for arm in range(n):
                old = refs[arm][r]
                # Retain a hash of the actual received prefix, including after paths diverge.
                reference_hash[arm, r, t] = checksum(old)
                selected = torch.as_tensor(keep[arm], device=mv.device)
                if arm == r == t == 0:
                    result, _, _, seen, _, _ = observe(codec, f, selected, event[-1], old)
                    masked = torch.where(selected[:mv.numel()].reshape(mv.shape), mv, 0.)
                    require(torch.equal(net(masked), seen), "inconsistent received motion")
                else:
                    result = decode(codec, f, selected, event[-1], old)
                refs[arm][r] = result
                raw[arm, r, t] = float(mse(f.original, result))
                sim[arm, r, t] = float(quality.ssim(f.original.float()[None], result.float()[None],
                                                   data_range=1.))
                rgb_hash[arm, r, t] = checksum(result)
            require(np.all(rgb_hash[identical[:, r], r, t] == rgb_hash[0, r, t]),
                    "different reconstructions for the same prefix")
    return dict(**{k: np.stack([a[k] for a in attrs]) for k in attrs[0]}, mse=raw,
                ssim=sim, rgb_sha=rgb_hash, ref_sha=reference_hash, changed=received)


def matching(high):
    from packetization_studies.offline.switch import inputs as historical
    from packetization_studies.leaderboard.policies import decisions
    folder = root()
    clean, arms, trees = historical(folder)
    decisions(folder/"reports", trees, clean, arms, {}, job_root=folder/"jobs")
    names = sorted(arms)
    require(len(names) == 161, "changed registered historical controls")
    scores = np.stack([arms[k][high] <= 2*clean[high] for k in names])
    return dict(prior_names=np.array(names), prior_passed=scores, historical=clean[high],
                history_events=trees[0]["events"][high], history_seed=trees[0]["seed"][high])


def measure(source):
    net = source.codec.model.grace_coder.gracemodel.model.mvDecoder
    requested = [i for i, (p, _) in enumerate(source.items) if int(p.name[6:-4]) in HIGH]
    require(len(requested) == 13, "registration mismatch")
    records = []
    for i in requested:
        frames, _ = source.get(i)
        records.extend(planned(net, f, t) for t, f in enumerate(frames))
        print("PLANNED", int(i), flush=True)
    path = root() / "jobs" / f"choices-area-{os.environ['SLURM_JOB_ID']}.npz"
    stamp = seal(path, records)
    frozen = readback(path, stamp)
    del records
    public, profiles = inputs(source)
    meta, table = load_controls(root(), "width-653")
    other, support = load_controls(root(), "support-652")
    aligned(meta, other)
    require(np.array_equal(ACTIVE, table["table"][:34]) and meta["inputs"] == public.info["sources"]
            and meta["model_sha"] == source.codec.model_sha and np.array_equal(support["profiles"], profiles),
            "source or support changed")
    high = np.sort(np.argsort(profiles[:, 1], kind="stable")[12:])
    require([int(public.info["sources"][i]["sample"][6:-4]) for i in high] == HIGH, "wrong high group")
    prior = matching(high)
    quality = Quality()
    rows = []
    for i in high:
        frames, sha = source.get(int(i))
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(public, int(i), sha, ("iid30",), clean)[0]
        start = 15*len(rows)
        record = play(source.codec, frames, events, quality, frozen[start:start+15])
        rows.append(dict(**record, events=events, clean=clean))
        print("OBSERVED", int(i), flush=True)
    x = {k: np.stack([a[k] for a in rows]) for k in rows[0]}
    require(np.array_equal(x["events"], prior["history_events"]) and
            np.array_equal(x["seed"], prior["history_seed"]) and
            np.array_equal(np.repeat(x["clean"][:, None], 3, 1), prior["historical"]),
            "prior input mismatch")
    for key in ("mse", "ssim", "rgb_sha", "ref_sha", "changed"):
        x[key] = x[key].swapaxes(0, 1)
    return dict(**x, **prior, lock_sha=np.array(stamp), source_ids=high, methods=np.array(NAMES), fields=np.array(FIELDS),
                profiles=profiles, passed=x["mse"] <= 2*x["clean"][None, :, None],
                failed=np.zeros_like(x["mse"], dtype=bool))


def compare(y, baseline):
    diff = y.astype(int)-baseline
    return dict(net=int(diff.sum()), source=diff.sum((1, 2)).tolist(),
                wins=[int((diff > 0).sum()), int((diff < 0).sum())],
                repeat=diff.sum((0, 2)).tolist(),
                location=diff.reshape(len(y), 3, 3, 5).sum((0, 1, 2)).tolist(),
                dropped=(diff.sum()-diff.sum((1, 2))).tolist())


def reception(y, trace):
    got = trace[..., SLOTS].sum(-1)
    shape = (*got.shape[:-1], 3, 5)
    present = ((got > 0) & (got < 3)).reshape(shape)
    past = np.zeros_like(present)
    past[..., 1:] = np.maximum.accumulate(present[..., :-1], -1)
    diff = y[0].astype(int)-y[1]
    return [[[int(z.sum()), int((diff[z] == 1).sum()), int((diff[z] == -1).sum())]
             for occurred in (False, True) for z in [(got == count) & (past.reshape(got.shape) == occurred)]]
            for count in range(4)]


def summarize(x):
    from packetization.metrics import bootstrap
    y = x["passed"]
    require(y.shape == (len(NAMES), 13, 3, 15) and not x["failed"].any()
            and np.array_equal(y, x["mse"] <= 2*x["clean"][None, :, None]), "wrong trajectory")
    groups = x["actual"][:, :, :, :, 0, :]
    g = groups.max(3).mean((0, 1))
    scores = np.concatenate([y, x["prior_passed"]])
    names = [*NAMES, *x["prior_names"].tolist()]
    totals = scores.sum((1, 2, 3))
    best = 1+int(totals[1:].argmax())
    checks = dict(geometry=bool(g[3, 0] > 0 and g[0, 0] <= .9*g[3, 0]),
                  endpoint=bool(totals[0] >= totals[1]+6),
                  opportunity=bool(totals[0] >= max(291, totals[best]+30)))
    interval = bootstrap(scores.mean((2, 3))*100, names[0], names[1:])
    exclude = x["source_ids"] >= 5
    subset = scores[:, exclude].sum((1, 2, 3))
    choice = x["choices"]
    return dict(decision=all(checks.values()), checks=checks, totals=totals[:len(NAMES)].tolist(),
                best=names[best], needed=int(totals[best]+30), best_count=int(totals[best]), ci=interval,
                conditional=compare(y[0], scores[best]), endpoint=compare(y[0], y[1]),
                reception=reception(y, x["events"]), excluded=subset[:len(NAMES)].tolist(),
                excluded_best=int(subset[1:].max()), worst=g.tolist(), means=groups.mean((0, 1, 3)).tolist(),
                by_band=x["actual"].mean((0, 1, 3)).tolist(), measured=int(y.size),
                disagreements=(choice[:, :, 0] != choice[:, :, 1]).sum((1, 2)).tolist(),
                received_difference=(x["changed"] > 0).sum((1, 2, 3)).tolist(),
                selection_ms=float(1000*x["select_seconds"].mean()))
