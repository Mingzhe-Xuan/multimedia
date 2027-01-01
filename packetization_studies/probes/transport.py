"""022 A. Measure propagation with a shared decoded prefix and two current MV layouts."""
from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import grid_sample

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import baselines, validate
from packetization_studies.audit import require
from packetization_studies.offline import load_controls
from . import clean_error, decode, public, spec
from .devmap import check_traces, inputs
from .phase import checksum

SOURCES = 25
M = [23, 27, 125, 95]
LOW = [0, 1, 5, 10, 30, 35, 36, 45, 46, 50, 51, 60]


@lru_cache(maxsize=32)
def nominal(h, w):
    def axis(length):
        den = 2*(length-1)
        sums = [0]*8
        for i in range(length):
            d = 0 if i in (0, length-1) else abs(2*i-(length-1))
            sums[8*i//length] += d*d+(den-d)**2
        return sums, den**2*(length//8)

    row, a = axis(int(h)*16)
    col, b = axis(int(w)*16)
    return tuple(y*x for y in row for x in col), a*b


def choose(mv):
    h, w = mv.shape[1:]
    require(h % 8 == w % 8 == 0 and min(h, w) >= 8, "unsupported cells")
    energy = (mv[M].astype(np.float64)**2).reshape(4, 8, h//8, 8, w//8).sum((0, 2, 4)).ravel()
    keys, _ = nominal(h, w)
    order = np.argsort(energy, kind="stable").reshape(32, 2)
    pairs = np.array([sorted(pair, key=lambda j: (keys[j], j)) for pair in order])
    choice = np.zeros(64, bool)
    choice[pairs[:, 0]] = True
    return pairs, choice, energy


def pack(bits):
    require(bits.shape == (64,) and bits.dtype == bool and bits.sum() == 32, "invalid partition")
    return np.packbits(bits, bitorder="little").tobytes()


def mapping(s, header):
    (_, h, w), *rest = s.planes
    if (s.packets != 10 or s.planes != ((128, h, w), (96, h, w)) or
            h % 8 or w % 8 or (s.frame-1) % 5 == 0):
        require(not header, "unexpected choice")
        return validate(s, baselines.layout("element_random", s))
    require(isinstance(header, bytes) and len(header) == 8, "choice length")
    bit = np.unpackbits(np.frombuffer(header, np.uint8), bitorder="little")
    require(bit.sum() == 32, "choice population")
    concentrated = np.repeat(bit.reshape(8, 8), h//8, 0).repeat(w//8, 1).ravel()
    core = np.zeros((224, h*w), bool)
    core[M] = True
    result = np.full(s.units, -1, np.int32)
    result.reshape(224, -1)[M] = np.where(concentrated, 0, -2)
    split = np.diff(2*h*w*np.arange(10)//9)
    slots = np.repeat(np.arange(1, 10), split)
    for name, idx, fill in (("spread", np.flatnonzero(result == -2), slots),
                            ("other", np.flatnonzero(~core),
                             np.repeat(np.arange(10), s.sizes-np.r_[2*h*w, split]))):
        rnd = np.random.default_rng(derive_seed("idea022", s.seed, name))
        result[rnd.permutation(idx)] = fill
    return validate(s, result)


def grid_at(base, flow):
    h, w = flow.shape[-2:]
    offset = torch.cat([flow[:, :1]/((w-1.)/2.), flow[:, 1:]/((h-1.)/2.)], dim=1)
    return (base+offset).permute(0, 2, 3, 1)


def coordinates(grid):
    _, h, w, _ = grid.shape
    return tuple((((g.float()+1)*length-1)/2).clamp(0, length-1)
                 for g, length in zip(grid[0].unbind(-1), (w, h)))


def strength(grid):
    x, y = coordinates(grid)
    a, b = x.double().frac(), y.double().frac()
    return ((1-a)**2+a*a)*((1-b)**2+b*b)


def cells(beta):
    h, w = beta.shape
    return beta.reshape(8, h//8, 8, w//8).mean((1, 3)).ravel()


def sample(image, grid):
    return grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)


def observe(codec, frame, keep, patch, ref):
    model = codec.model.grace_coder.gracemodel.model
    require(model.scale_factor == 1, "unexpected flow upsampling")
    flows, features, handles = [], [], []
    try:
        handles.append(model.mvDecoder.register_forward_hook(
            lambda mod, args, out: flows.append(out.detach().clone())))
        handles.append(model.warpnet.register_forward_pre_hook(
            lambda mod, args: features.append(args[0].detach().clone())))
        rgb = decode(codec, frame, keep, patch, ref)
    finally:
        for handle in handles:
            handle.remove()
    require(len(flows) == len(features) == 1, "ambiguous flow or warp")
    flow = flows[0]
    warp, reference = features[0].split(3, dim=1)
    require(torch.equal(ref.to(reference)[None], reference), "inconsistent reference")
    fn = model.motioncompensation.__func__.__globals__["flow_warp"]
    cache = fn.__globals__["torch_warp"].__globals__["Backward_tensorGrid"]
    base = cache[flow.device.index][str(flow.size())]
    grid = grid_at(base, flow)
    require(torch.equal(sample(reference, grid), warp), "unmatched original warp")
    return rgb, warp, reference, flow, grid, base


def offsets(codec, base, h, w):
    model = codec.model.grace_coder.gracemodel.model
    f0 = model.mvDecoder(base.new_zeros(1, 128, h, w))
    require(f0.shape == (1, 2, 16*h, 16*w), "inconsistent image geometry")
    grid = grid_at(base, torch.zeros_like(f0))
    raw = f0[0].double().flatten(1)
    stats = torch.stack([raw.mean(1), raw.square().mean(1).sqrt(), raw.abs().amax(1)])
    keys, den = nominal(h, w)
    beta = np.stack([[v/den for v in keys], cells(strength(grid)).cpu().numpy(),
                     cells(strength(grid_at(base, f0))).cpu().numpy()])
    return dict(offset=stats.cpu().numpy(), offset_sha=checksum(f0), grid_sha=checksum(base),
                bias=beta, bias_diff=np.diff(beta, axis=0))

def weighted(error, grid):
    obs = sample(torch.cat((error, error.square()), 1).float(), grid.float()).double()
    w_star = obs[:, :3].square().mean()
    u = obs[:, 3:].mean()
    return torch.stack((u, w_star, u-w_star))


def mix(error, neighborhood, fraction):
    """Recombine clipped floor locations and fractional parts without re-quantizing."""
    x, y = coordinates(neighborhood)
    fx, fy = (v.frac().double() for v in coordinates(fraction))
    x, y = x.long(), y.long()
    _, _, h, w = error.shape
    data = error[0].reshape(3, -1)
    u = w_star = 0.
    for j in range(2):
        for i in range(2):
            idx = (y+j).clamp_max(h-1)*w+(x+i).clamp_max(w-1)
            value = data[:, idx]
            p = (fx if i else 1-fx)*(fy if j else 1-fy)
            u = u+p*value.square()
            w_star = w_star+p*value
    u, w_star = u.mean(), w_star.square().mean()
    return torch.stack((u, w_star, u-w_star))


def measure_pair(codec, f, event, refs, ids, full, choices):
    delivered = torch.as_tensor(event[:10], device=refs[0].device)[ids]
    scores, stats, pos, grids, hashes = [], [], [], [], []
    ring = []
    for mask, chosen in zip(delivered, choices):
        a, b = [observe(codec, f, mask, event[-1], ref) for ref in refs]
        require(torch.equal(a[3], b[3]) and torch.equal(a[4], b[4]),
                "previous image changes current flow")
        if ring:
            require(torch.equal(a[2], ring[0]) and torch.equal(b[2], ring[1]), "reference mismatch")
        else:
            ring = [a[2], b[2]]
        e = b[2].double()-a[2].double()
        g = a[4]
        grids.append(g)
        beta = cells(strength(g))
        q = torch.as_tensor(chosen, device=g.device)
        pos.append(torch.stack([beta, beta-full]))
        delta = b[0].double()-a[0].double()
        cross = 2*((a[0].double()-f.original.double())*delta).mean()
        p = delta.square().mean()
        w = (b[1].double()-a[1].double()).square().mean()
        exact = [(y[0].double()-f.original.double()).square().mean() for y in (a, b)]
        require(abs(float(exact[1]-exact[0]-cross-p)) < 1e-12, "mse decomposition failed")
        u, ideal, j = weighted(e, g)
        stats.append(torch.stack([beta.mean(), j, w, p, u, ideal, cross, e.square().mean(),
                                  beta[q].mean(), beta[~q].mean()]))
        scores.append(torch.stack([mse(f.original, y[0]) for y in (a, b)]))
        hashes.append([checksum(mask), checksum(g), checksum(a[0]), checksum(b[0])])
    mixed = torch.stack([torch.stack([mix(e, n, g) for g in grids]) for n in grids])
    array = torch.stack(stats)
    check = torch.stack((mixed[0, 0], mixed[1, 1]))-array[:, [4, 5, 1]]
    require(float(check.abs().max()) < 1e-7 and float(array[:, 1].min()) >= -1e-7,
            "invalid sampling decomposition")
    mv = f.encoded.code.reshape(224, -1)[M].double()
    lost = mv[None]*~delivered.reshape(2, 224, -1)[:, M]
    mass = torch.stack([(lost != 0).double().sum((1, 2)), lost.square().sum((1, 2))], 1)
    return dict(raw=torch.stack(scores).cpu().numpy(), effects=array.cpu().numpy(),
                crossed=mixed.cpu().numpy(), diagonal=check.cpu().numpy(), digest=hashes,
                actual=torch.stack(pos).cpu().numpy(), lost=mass.cpu().numpy())


def stack(records):
    return {k: np.stack([row[k] for row in records]) for k in records[0]}


def probe_source(codec, frames, trace, reference_mse, biases):
    previous = [None]*3
    rows, replay = [], np.empty((3, 15))
    for t, f in enumerate(frames):
        h, w = f.geometry[0][1:]
        require(h % 8 == w % 8 == 0 and f.original.shape == (3, h*16, w*16), "odd geometry")
        clean = frames[t-1].clean if t else codec.initial
        data = public(f, t+1, "element_random")
        if t % 5 == 0:
            previous = [clean]*3
            require(np.array_equal(mapping(spec(f, t+1), b""), data), "window boundary")
        else:
            s = spec(f, t+1)
            pairs, choice, energy = choose(f.planes[0])
            choices = (choice, ~choice)
            assignments = np.stack([mapping(s, pack(c)) for c in choices])
            omit = np.ones(224, bool)
            omit[M] = False
            outside = assignments.reshape(2, 224, -1)[:, omit]
            require(np.array_equal(*outside), "non-core moved")
            ids = torch.as_tensor(assignments, device=clean.device)
            full = torch.ones_like(f.encoded.code, dtype=torch.bool)
            fresh, _, _, _, grid, base = observe(codec, f, full, True, clean)
            diff = float((fresh-f.clean).abs().max())
            require(diff <= 1e-5, "full receipt mismatch")
            key = (h, w)
            if key not in biases:
                biases[key] = offsets(codec, base, h, w)
            require(checksum(base) == biases[key]["grid_sha"], "grid changed")
            b = cells(strength(grid))
            values = [measure_pair(codec, f, ev, (clean, ref), ids, b, choices)
                      for ev, ref in zip(trace[:, t], previous)]
            rows.append(dict(**stack(values), size=key, energy=energy, pairs=pairs, choice=choice,
                             seed=np.uint64(s.seed), frame=t+1, error=diff, **biases[key],
                             full=b.cpu().numpy(), layout_sha=[checksum(a) for a in assignments]))
        for i, ev in enumerate(trace[:, t]):
            mask = torch.as_tensor(ev[data], device=clean.device)
            y = decode(codec, f, mask, ev[-1], previous[i])
            replay[i, t] = float(mse(f.original, y))
            previous[i] = y
    require(np.array_equal(replay, reference_mse), "D baseline drift")
    return dict(**stack(rows), replay=replay)


def measure(source):
    base, profiles = inputs(source)
    meta, table = load_controls(root(), "width-653")
    require(np.array_equal(table["table"][:4], M) and meta["inputs"] == base.info["sources"]
            and meta["model_sha"] == source.codec.model_sha, "unpaired table")
    low = np.sort(np.argsort(profiles[:, 1], kind="stable")[:12])
    numbers = [int(source.items[i][0].stem.split("-")[-1]) for i in low]
    require(numbers == LOW, "target stratum changed")
    rows, biases = [], {}
    channel = base.design["channels"].index("iid30")
    d = base.info["methods"].index("element_random")
    for i in low:
        frames, sha = source.get(int(i))
        clean = np.array([clean_error(f) for f in frames])
        trace = check_traces(base, int(i), sha, ("iid30",), clean)[0]
        y = probe_source(source.codec, frames, trace, base.mse[d, i, channel], biases)
        rows.append(dict(**y, events=trace, clean=clean))
        print("OBSERVED", i, flush=True)
    x = stack(rows)
    clean = x["clean"][:, np.arange(15) % 5 != 0]
    return dict(**x, profiles=profiles, source_ids=low, numbers=np.array(numbers),
                fields=np.array(["beta", "J", "W", "P", "U", "Wstar", "cross", "I", "in", "out"]),
                passed=x["raw"] <= 2*clean[:, :, None, None, None])

def statistics(effects, flags, mixed, focus):
    def avg(a):
        return a.mean(axis=0).tolist() if len(a) else None

    v = effects.reshape(-1, 2, 10)
    y = flags.astype(int).reshape(-1, 2, 2)
    x = mixed.reshape(-1, 2, 2, 3)
    mask = focus.ravel()
    require(len(v) == len(y) == len(x) == len(mask) and mask.dtype == bool, "unpaired estimates")
    a, b = v[mask, 0], v[mask, 1]
    p = None if not len(a) or not b[:, 3].sum() else float(1-a[:, 3].mean()/b[:, 3].mean())
    wins = y[:, 0]-y[:, 1]
    use = wins[mask]
    diff = v[mask, 1]-v[mask, 0]
    dx = x[mask, :, 1]-x[mask, :, 0]
    return dict(n=len(a), low=avg(a), high=avg(b), gap=avg(diff), reduction=p,
                crossed_gap=avg(dx), zero=int((a[:, 7] == 0).sum()),
                wins=(use > 0).sum(0).tolist(), losses=(use < 0).sum(0).tolist(),
                passed=y[mask].sum(0).tolist(), net=use.sum(0).tolist(),
                interaction=int((use[:, 1]-use[:, 0]).sum()))


def gate(focus, full):
    diff, reduction = focus["gap"], focus["reduction"]
    checks = dict(beta=diff is not None and diff[0] >= .020,
                  mixing=diff is not None and diff[1] < 0 and diff[2] > 0,
                  transmitted=reduction is not None and reduction >= .030,
                  reversal=full["interaction"] >= 9)
    return dict(checks=checks, decision=all(checks.values()))


def summarize(x):
    times = np.arange(15) % 5 != 0
    flags = x["passed"]
    revoked = ~x["events"][:, :, times, 0].transpose(0, 2, 1)
    require(flags.shape == (12, 12, 3, 2, 2) and
            np.array_equal(flags, x["raw"] <= 2*x["clean"][:, times, None, None, None])
            and np.array_equal(x["frame"], np.tile(np.arange(1, 16)[times], (12, 1)))
            and np.array_equal(x["numbers"], LOW), "damaged panel")
    v = x["effects"]
    require(np.array_equal(v[..., 0, 7], v[..., 1, 7]) and np.all(v[..., 1] >= -1e-7) and
            np.allclose(v[..., 4]-v[..., 5], v[..., 1], atol=1e-13, rtol=0), "unpaired moments")

    def report(sel, focus):
        return statistics(v[sel], flags[sel], x["crossed"][sel], focus[sel])

    def view(sel):
        focus = report(sel, revoked)
        full = report(sel, np.ones_like(revoked))
        return dict(focus=focus, full=full, **gate(focus, full))

    idx = np.arange(12)
    group = view(idx)
    each = [view([i]) for i in idx]
    valid = [s["focus"] for s in each if s["focus"]["n"]]
    pairs = x["pairs"]
    real = np.take_along_axis(x["bias"][..., None, :], pairs[:, :, None], -1)
    gap = real[..., 1]-real[..., 0]
    require((gap[:, :, 0] >= 0).all(), "incorrect nominal order")
    return dict(**group, released=report(idx, ~revoked), source=each,
                omit=[view(idx[idx != i]) for i in idx], no_calibration=view(idx[x["source_ids"] >= 5]),
                equal_source_gap=np.mean([s["gap"] for s in valid], 0).tolist() if valid else None,
                ranking=[(np.sign(gap) == t).sum((0, 1, 3)).tolist() for t in (1, -1, 0)],
                measured=flags.size, zero_grid=float(np.abs(x["bias_diff"]).max()),
                diagonal_error=float(np.abs(x["diagonal"]).max()), error=float(x["error"].max()))
