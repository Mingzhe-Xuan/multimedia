"""026 A. Separate the contributions of content-dependent gains and direct omissions."""
import copy
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as nnf

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization.network import derive_seed
from packetization.strategies import validate
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error, decode, spec
from .devmap import inputs, check_traces
from .fixed import shape
from .focal import ANCHORS
from .phase import checksum
from .spatial import ACTIVE

SOURCES = 25
R = ACTIVE[ACTIVE >= 128]-128
SLOTS = np.array([0, 4, 9])
WEIGHT = 1.176
NAMES = ("J", "L", "T")
FIELDS = ("M", "B", "ML", "BL", "dr", "rr", "means_dr", "means_rr")


def grid(h, w):
    a, b = [(np.arange(9)*n)//8 for n in (h, w)]
    u = 8*np.repeat(np.arange(8), np.diff(a))[:, None]+np.repeat(np.arange(8), np.diff(b))
    return u, a, b


def templates(h, w):
    y, x = np.indices((h, w))
    i = np.arange(len(R))
    perm = np.random.default_rng(derive_seed("idea026-r")).permutation(23)
    order = np.stack([i, 22-i, i//8, perm])
    code = np.full((4, 96, h, w), -1, np.int8)
    code[:, R] = (order[:, :, None, None]+x+2*y) % 3
    for j in range(3):
        counts = (code == j).sum(1)
        require(np.all(counts == counts[0]), "changed site quota")
    return code


def wire(s, code):
    n = shape(s)
    ids = np.full(s.units, -1, np.int32)
    perm = np.random.default_rng(derive_seed("idea026-mv", s.seed)).permutation(128*n)
    ids[perm] = np.repeat(np.arange(10), np.diff(np.arange(11)*128*n//10))
    blocks = ids[128*n:].reshape(code.shape)
    blocks[R] = SLOTS[code[R]]
    unused = np.flatnonzero(ids < 0)
    rng = np.random.default_rng(derive_seed("idea026-fill", s.seed))
    rem = s.sizes-np.bincount(ids[ids >= 0], minlength=10)
    require(len(unused) == 73*n and np.min(rem) >= 0, "illegal template capacity")
    ids[rng.permutation(unused)] = np.repeat(np.arange(10), rem)
    return validate(s, ids)


def choose(values):
    m, b, ml = values[:, :, :3].transpose(2, 0, 1)
    scores = np.stack((m+WEIGHT*b, ml, m))
    return (scores <= scores.min(axis=1, keepdims=True)+1e-12).argmax(1)


def stitch(codes, choice):
    h, w = codes.shape[-2:]
    u, _, _ = grid(h, w)
    head = np.packbits(((choice[:, None] >> [0, 1]) & 1).ravel(), bitorder="little")
    slots = (np.unpackbits(head, bitorder="little").reshape(-1, 2) @ np.array([1, 2]))
    require(len(head) == 16 and np.array_equal(slots, choice), "header mismatch")
    y, x = np.indices((h, w))
    return codes[slots[u], :, y, x].transpose(2, 0, 1), head


def synthesis(net, x, fixed=None):
    data = []
    for i in (1, 2, 3):
        y = getattr(net, f"deconv{i}")(x)
        if fixed is None:
            op = getattr(net, f"igdn{i}")
            require(op.inverse, "unexpected GDN mode")
            beta = op.beta.clamp_min(op.beta_bound)**2-op.pedestal
            gamma = op.gamma.clamp_min(op.gamma_bound)**2-op.pedestal
            gain = nnf.conv2d(y**2, gamma[:, :, None, None], beta).sqrt()
        else:
            gain = fixed[i-1]
        data.append(gain)
        x = y*gain
    return net.deconv4(x), data


def score_maps(d, r):
    """The eight pointwise terms in the two quadratic identities."""
    mean_d, mean_r = d.mean(0), r.mean(0)
    avg = lambda z: z.mean((0, 1, 2))
    rgb = lambda z: z.mean((0, 1))
    return torch.stack([avg((d+r)**2), rgb((mean_d+mean_r)**2), avg(d**2), rgb(mean_d**2),
                        avg(d*r), avg(r**2), rgb(mean_d*mean_r), rgb(mean_r**2)])


def bands(h, w):
    _, a, b = grid(h, w)
    y, x = np.indices((16*h, 16*w))
    edge = np.zeros_like(x, bool)
    for k, axis in ((a, y), (b, x)):
        for cut in k[1:-1]:
            if 0 < cut < k[-1]:
                edge |= (axis >= 16*cut-32) & (axis < 16*cut+32)
    return edge


def pool(scores, border):
    """Average each region in full, on seams and off seams without padding."""
    h, w = scores.shape[-2:]
    _, a, b = grid(h//16, w//16)
    edge = torch.as_tensor(border, dtype=scores.dtype, device=scores.device)
    data = torch.cat((scores, edge[None]), 0)
    z = torch.stack((data, data*edge))
    if h % 128 == w % 128 == 0:
        sums = z.reshape(2, len(FIELDS)+1, 8, h//8, 8, w//8).sum((3, 5)).flatten(2).cpu().numpy()
    else:
        sat = nnf.pad(z.cpu().cumsum(-1).cumsum(-2), (1, 0, 1, 0))
        samples = sat[:, :, 16*a[:, None], 16*b[None, :]].numpy()
        sums = np.diff(np.diff(samples, axis=2), axis=3).reshape(2, len(FIELDS)+1, 64)
    area = np.outer(np.diff(a), np.diff(b)).ravel()*256
    count = np.stack([area, sums[0, -1], area-sums[0, -1]])
    totals = np.stack((sums[0, :-1], sums[1, :-1], sums[0, :-1]-sums[1, :-1]), 0)
    return totals.transpose(0, 2, 1)/np.maximum(1, count[..., None]), count


def weighted(table, count):
    return (table*count[..., None]).sum(-2)/np.maximum(1, count.sum(-1, keepdims=True))


def project_received(net, background, z, gains, observed, bg_out, code, lost):
    bg_w = synthesis(net, background, observed)[0].double()
    result, effects = [], []
    for k in range(3):
        if lost == k:
            continue
        keep = torch.where(code == k, z, background)
        left = synthesis(net, keep, gains)[0].double()-bg_out
        right = synthesis(net, keep, observed)[0].double()-bg_w
        effects.append(left-right)
        result.append(torch.stack([((left-right)*left).mean(), (left**2).mean(), (right**2).mean()]))
    return torch.stack(result), bg_out-bg_w, effects[0]+effects[1]


def background_terms(d, r, base, received):
    return torch.cat(((d*base).mean((1, 2, 3, 4)),
                      (d.mean(0)*base.mean(0)).mean()[None],
                      (base+received-r).abs().amax()[None]))


def analyze(net, ref, original, z, full, gain, background, bg_out, code, border, project):
    d, r, projections, bg, components = [], [], [], [], []
    identity, half = [], []
    for j in range(3):
        w = torch.where(code == j, 0., z)
        g, observed = synthesis(net, w)
        identity.append((g-ref(w)).abs().max())
        half.append((g-original(w.to(next(original.parameters()))).float()).abs().max())
        locked = synthesis(net, w, gain)[0].double()
        d.append(full-locked)
        r.append(locked-g.double())
        if project:
            parts, base, contribution = project_received(net, background, z, gain, observed, bg_out, code, j)
            projections.append(parts)
            bg.append(base)
            components.append(contribution)
    d, r = torch.stack(d), torch.stack(r)
    maps = score_maps(d, r)
    m, b, ml, bl, dr, rr, dm, rm = maps
    errors = torch.stack((torch.stack(identity).max(), torch.stack(half).max(),
                          (d.mean(0)-(full-bg_out)/3).abs().max(),
                          (m-ml-2*dr-rr).abs().max(), (b-bl-2*dm-rm).abs().max()))
    avg, count = pool(maps, border)
    extra = {}
    if project:
        extra.update(projections=torch.stack(projections).cpu().numpy(),
                     background=torch.stack([v.square().mean() for v in bg]).cpu().numpy(),
                     background_terms=background_terms(d, r, torch.stack(bg),
                                                       torch.stack(components)).cpu().numpy())
    return avg, count, errors.cpu().numpy(), extra

def plan(codec, net, reference, f, t):
    model = codec.model.grace_coder.gracemodel.model
    original = model.resDecoder
    s = spec(f, t+1)
    _, h, w = s.planes[1]
    start = perf_counter()
    v = torch.as_tensor(f.planes[1], device=f.original.device).to(next(original.parameters()))[None]
    require(torch.equal(model.unround_values(v), v), "unexpected inverse quantization")
    z = v.float()
    code = templates(h, w)
    border = bands(h, w)
    background = z.clone()
    background[:, R] = 0
    full, gain = synthesis(net, z)
    full = full.double()
    bg_out = synthesis(net, background, gain)[0].double()
    identity = [float((full-result).abs().max()) for result in (reference(z), synthesis(net, z, gain)[0])]
    reduced = float((full-original(v)).abs().max())
    cells, errors = [], []
    for table in code:
        avg, count, error, _ = analyze(net, reference, original, z, full, gain, background, bg_out,
                                      torch.as_tensor(table, device=z.device), border, False)
        cells.append(avg)
        errors.append(error)
    cells = np.stack(cells)
    chosen = choose(cells[:, 0])
    heads, ids, actual, predicted, extra, bases, terms = [], [], [], [], [], [], []
    for selected in chosen:
        stitched, head = stitch(code, selected)
        heads.append(head)
        ids.append(wire(s, stitched))
        predicted.append(weighted(cells.transpose(1, 2, 0, 3)[:, np.arange(64), selected], count))
        avg, count, error, stats = analyze(net, reference, original, z, full, gain, background, bg_out,
                                          torch.as_tensor(stitched, device=z.device), border, True)
        errors.append(error)
        actual.append(weighted(avg, count))
        extra.append(stats["projections"])
        bases.append(stats["background"])
        terms.append(stats["background_terms"])
    errors = np.stack(errors)
    require(max(identity) <= 1e-5 and errors[:, [0, 2]].max() <= 1e-5 and
            errors[:, 3:].max() <= 1e-10, "fixed-gain or synthesis discrepancy")
    ids = np.stack(ids)
    hashes = [checksum(m) for m in ids]
    exterior = np.ones(224, bool)
    exterior[R+128] = False
    fixed = ids.reshape(3, 224, -1)[:, exterior]
    require(np.all(fixed == fixed[:1]), "exterior changed with template")
    seconds = perf_counter()-start

    return dict(cells=cells, area=count, actual=actual, predicted=predicted, heads=heads, choice=chosen,
                layout_sha=hashes, errors=errors, identity=identity, reduced=reduced, background=bases,
                projections=extra, background_terms=terms, code_sha=checksum(f.planes[1]),
                seed=np.uint64(s.seed), sizes=s.sizes, seconds=seconds, geometry=np.array([h, w]))


def recover_layout(s, record):
    _, h, w = s.planes[1]
    code = templates(h, w)
    ids = []
    for word, expected in zip(record["heads"], record["layout_sha"]):
        require(np.asarray(word).shape == (16,), "invalid region header size")
        q = np.unpackbits(np.asarray(word, np.uint8), bitorder="little").reshape(-1, 2) @ np.array([1, 2])
        table, encoded = stitch(code, q)
        mapped = wire(s, table)
        require(np.array_equal(encoded, word) and checksum(mapped) == expected, "modified header or map")
        ids.append(mapped)
    require(len(ids) == len(NAMES), "missing arm")
    return np.stack(ids)


def replay(codec, record, frames, t, events):
    f = frames[t]
    require(checksum(f.planes[1]) == record["code_sha"], "re-encoding changed")
    ids = recover_layout(spec(f, t+1), record)
    prev = codec.initial if t == 0 else frames[t-1].clean
    fresh = decode(codec, f, torch.ones_like(f.encoded.code, dtype=torch.bool), True, prev)
    clean_delta = float((fresh-f.clean).abs().max())
    require(clean_delta <= 1e-5, "changed receiver")
    forced = np.repeat(events[:, t, None, :], 3, axis=1)
    forced[:, :, SLOTS] = ~np.eye(3, dtype=bool)
    raw = np.empty((3, 3, 3))
    for k, layout in enumerate(ids):
        for r in range(3):
            for j in range(3):
                receipt = forced[r, j]
                keep = torch.as_tensor(receipt[layout], device=f.original.device)
                im = decode(codec, f, keep, receipt[-1], prev)
                raw[k, r, j] = float(mse(f.original, im))
    return dict(**record, clean_error=clean_delta, forced=forced, mse=raw, clean=clean_error(f))


def anchor(codec, net, reference, frames, t, events):
    record = plan(codec, net, reference, frames[t], t)
    return replay(codec, record, frames, t, events)


def measure(source):
    public, profiles = inputs(source)
    meta, table = load_controls(root(), "width-653")
    other, support = load_controls(root(), "support-652")
    aligned(meta, other)
    require(np.array_equal(ACTIVE, table["table"][:34]) and meta["inputs"] == public.info["sources"]
            and meta["model_sha"] == source.codec.model_sha and np.array_equal(support["profiles"], profiles),
            "gain support mismatch")
    model = source.codec.model.grace_coder.gracemodel.model
    require(model.quantization_param == 1 and not model.resDecoder.training and
            not torch.backends.cudnn.allow_tf32, "diagnostic precision or quantization changed")
    reference = copy.deepcopy(model.resDecoder).float()
    net = copy.deepcopy(model.resDecoder).float()
    low = np.sort(np.argsort(profiles[:, 1], kind="stable")[:12])
    require([int(public.info["sources"][i]["sample"][6:-4]) for i in low] ==
            [0, 1, 5, 10, 30, 35, 36, 45, 46, 50, 51, 60], "low-activity stratum mismatch")
    rows, traces = [], []
    for i in low:
        frames, sha = source.get(int(i))
        clean = np.array([clean_error(f) for f in frames])
        events = check_traces(public, i, sha, ("iid30",), clean)[0]
        traces.append(events)
        for t in ANCHORS:
            rows.append(anchor(source.codec, net, reference, frames, t, events))
        print("OBSERVED", int(i), flush=True)
    x = {k: np.stack([r[k] for r in rows]).reshape(12, 3, *np.shape(v)) for k, v in rows[0].items()}
    outer = np.setdiff1d(np.arange(128, 224), R+128)
    return dict(**x, methods=np.array(NAMES), fields=np.array(FIELDS), events=np.array(traces),
                source_ids=low, profiles=profiles, units=R+128,
                outside_nonzero=support["nonzero"][low][:, ::5, outer],
                outside_energy=support["energy"][low][:, ::5, outer],
                passed=x["mse"] <= 2*x["clean"][..., None, None, None])


def evaluate(v, y):
    mean = v.mean((0, 1))
    m, b, ml, bl = mean[:, :4].T
    true, locked = m+WEIGHT*b, ml+WEIGHT*bl
    delta = float(true[1]-true[0])
    interaction = float(delta-(locked[1]-locked[0]))
    positive = int((v[:, :, 0, 1].mean(1) < v[:, :, 1, 1].mean(1)).sum())
    totals = y.sum((0, 1, 3, 4))
    relative = float(1-b[0]/b[1]) if b[1] > 0 else 0.
    checks = dict(nonzero=bool(b[1] > 0), magnitude=relative >= .03, sources=positive >= 7,
                  immediate=bool(b[0] < b[2]), objective=delta > 0,
                  interaction=interaction > 0 and 2*interaction >= delta,
                  net=bool(totals[0]-totals[1] >= 10))
    pair = []
    for u, k in ((0, 1), (0, 2), (2, 1)):
        a, c = y[:, :, u], y[:, :, k]
        pair.append([int((a & ~c).sum()), int((~a & c).sum())])
    return dict(decision=all(checks.values()), checks=checks, means=mean.tolist(), positive=positive,
                relative=relative, delta=delta, interaction=interaction, totals=totals.tolist(),
                wins=pair, source=y.sum((1, 3, 4)).tolist(), net=int(totals[0]-totals[1]))


def summarize(x):
    y = x["passed"]
    require(y.shape == (12, 3, 3, 3, 3) and np.isfinite(x["mse"]).all()
            and np.array_equal(y, x["mse"] <= 2*x["clean"][..., None, None, None]),
            "invalid forced outcomes")
    main = x["actual"][:, :, :, 0]
    reduced = x["source_ids"] >= 5
    return dict(**evaluate(main, y), excluded=evaluate(main[reduced], y[reduced]),
                prediction=x["predicted"].mean((0, 1)).tolist(), by_band=x["actual"].mean((0, 1)).tolist(),
                selected=(x["choice"][:, :, 0, :] != x["choice"][:, :, 2, :]).sum().item(),
                projections=x["projections"].mean((0, 1, 3, 4)).tolist(),
                errors=x["errors"].max((0, 1, 2)).tolist(), measured=int(y.size))
