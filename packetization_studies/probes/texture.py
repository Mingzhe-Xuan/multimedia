"""029. Compare residual-based motion sensitivity with the actual compensation path."""
from math import sqrt

import numpy as np
import torch
from torch.nn.functional import grid_sample

from packetization_studies.audit import require
from . import clean_error, public, spec
from .devmap import inputs, check_traces
from .focal import ANCHORS
from .phase import observe, checksum

SOURCES = 25
NAMES = ("aligned", "rotated", "shifted", "angular", "endpoint", "gradient")


def triples(data, mv_size):
    mv = np.asarray(data[:mv_size], dtype=int)
    require(mv.ndim == 1 and np.all((mv >= 0) & (mv < 10)), "wrong packet labels")
    keep = np.ones((10, len(data)), bool)
    keep[:, :mv_size] = (mv[None, :] - np.arange(10)[:, None]) % 10 >= 3
    require(np.all(keep[:, :mv_size].sum(0) == 7) and keep[:, mv_size:].all(), "bad masks")
    return keep


def coordinates(r):
    h, w = r.shape[-2:]
    require(min(h, w) >= 2 and r.dtype == torch.float64, "invalid sampling plane")
    return torch.meshgrid(torch.arange(w, dtype=r.dtype, device=r.device),
                          torch.arange(h, dtype=r.dtype, device=r.device), indexing="xy")


def bilinear(r, x, y):
    h, w = r.shape[-2:]
    grid = torch.stack((2*x/(w-1)-1, 2*y/(h-1)-1), -1)
    return grid_sample(r[None], grid[None], mode="bilinear", padding_mode="border", align_corners=True)[0]


def corners(r, x, y):
    h, w = r.shape[-2:]
    x, y = x.clamp(0, w-1), y.clamp(0, h-1)
    i, j = x.floor().long(), y.floor().long()
    k, l = (i+1).clamp_max(w-1), (j+1).clamp_max(h-1)
    u, v = x-i, y-j
    return ((1-u)*r[:, j, i] + u*r[:, j, k])*(1-v) + ((1-u)*r[:, l, i] + u*r[:, l, k])*v


def means(x, crop):
    require(0 < crop < min(x.shape[-2:])/2, "invalid crop")
    return torch.stack([x.mean(), x[..., crop:-crop, crop:-crop].mean()])


def normalize(v, energy):
    return torch.where(energy > 0, v/energy.clamp_min(torch.finfo(energy.dtype).tiny), 0.)


def differences(r, e, xy, crop, sample):
    x, y = xy
    plus = means((sample(r, x+e[0], y+e[1])-r).square(), crop)
    minus = means((sample(r, x-e[0], y-e[1])-r).square(), crop)
    return normalize((plus+minus)/2, means(r.square(), crop))


def linear(r, e, crop):
    dy, dx = torch.gradient(r, dim=(-2, -1))
    return normalize(means((dx*e[0]+dy*e[1]).square(), crop), means(r.square(), crop))


def scores(r, e, xy, crop=16):
    u, v = e
    q = torch.stack((-v, u))
    shifted = r.roll(r.size(-1)//2, dims=-1)
    def evaluate(sample):
        main = differences(r, e, xy, crop, sample)
        rot = differences(r, q, xy, crop, sample)
        moved = differences(shifted, e, xy, crop, sample)
        angle = (main+rot+differences(r, (e+q)/sqrt(2), xy, crop, sample)
                 + differences(r, (q-e)/sqrt(2), xy, crop, sample))/4
        return torch.stack((main, rot, moved, angle, means(e.square().sum(0), crop), linear(r, e, crop)))
    return evaluate(bilinear), evaluate(corners)


def synthesize(codec, f, ref, keep, mv, residual):
    model = codec.model.grace_coder.gracemodel.model
    flow = model.mvDecoder(mv * keep[:mv.numel()].view_as(mv))
    saved = []
    handle = model.mvDecoder.register_forward_hook(lambda _, __, out: saved.append(out.detach().clone()))
    try:
        im, pred, actual, err, _ = observe(codec, f, keep, True, ref)
    finally:
        handle.remove()
    require(len(saved) == 1 and torch.equal(saved[0], flow) and torch.equal(residual, actual),
            "synthesis disagrees with original decode")
    return im, flow[0], pred, err


def probe(codec, f, t, ref):
    s = spec(f, t)
    data = public(f, t, "element_random")
    net = codec.model.grace_coder.gracemodel.model
    require(not net.mvDecoder.training and not net.resDecoder.training and
            net.quantization_param == 1 and net.scale_factor == 1, "unexpected network")
    mv, code = [torch.as_tensor(z, device=f.original.device).to(next(layer.parameters()))[None]
                for z, layer in zip(f.planes, (net.mvDecoder, net.resDecoder))]
    require(mv.dtype == code.dtype == torch.float16 and torch.equal(net.unround_values(code), code),
            "precision or inverse quantization changed")
    residual = net.resDecoder(net.unround_values(code))[0]
    intact = torch.ones_like(f.encoded.code, dtype=torch.bool)
    image, full, target, first = synthesize(codec, f, ref, intact, mv, residual)
    err = float((image-f.clean).abs().max())
    require(err <= 1e-5, "full receiver mismatch")
    r = residual.double()
    xy = coordinates(r)
    masks = triples(data, mv.numel())
    actual, errors, traces, native, reference = [], [first], [], [], []
    for mask in masks:
        keep = torch.as_tensor(mask, device=ref.device)
        img, flow, pred, delta = synthesize(codec, f, ref, keep, mv, residual)
        a, b = scores(r, flow.double()-full.double(), xy)
        actual.append(means((pred.double()-target.double()).square(), 16))
        errors.append(delta)
        traces.append([checksum(mask), checksum(flow), checksum(pred), checksum(img)])
        native.append(a)
        reference.append(b)
    d, check = [torch.stack(x).cpu().numpy() for x in (native, reference)]
    require(np.isfinite(d).all() and np.isfinite(check).all() and np.max(abs(d-check)) <= 1e-8
            and np.max(abs(np.log1p(d.mean(0))-np.log1p(check.mean(0)))) <= 1e-8, "interpolation mismatch")
    return dict(d=d, explicit=check, actual=torch.stack(actual).cpu().numpy(), intact=err, errors=errors,
                hashes=traces, intact_sha=[checksum(x) for x in (full, target, residual, image)],
                seed=np.uint64(s.seed), layout_sha=checksum(data), sites=s.planes[0][1:],
                code_sha=checksum(f.encoded.code), energy=means(r.square(), 16).cpu().numpy())


def measure(source):
    base, profiles = inputs(source)
    rows, clean, events = [], [], []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        clean.append(np.array([clean_error(f) for f in frames]))
        for t in ANCHORS:
            ref = frames[t-1].clean if t else source.codec.initial
            rows.append(probe(source.codec, frames[t], int(t)+1, ref))
        events.append(check_traces(base, i, sha, ("iid30",), clean[-1])[0])
        print("OBSERVED", i, flush=True)
    x = {k: np.array([r[k] for r in rows]).reshape(SOURCES, 3, *np.shape(v)) for k, v in rows[0].items()}
    x.update(profiles=profiles, events=np.stack(events), clean=np.stack(clean), methods=np.array(NAMES))
    return x


def concordance(d, actual):
    require(d.ndim == 5 and d.shape[2:] == (10, len(NAMES), 2) and actual.shape == d.shape[:3]+(2,)
            and np.isfinite(d).all() and np.isfinite(actual).all(), "wrong observation grid")
    j, k = np.triu_indices(10, 1)
    def compare(z):
        diff = z[:, :, j]-z[:, :, k]
        return np.where(abs(diff) <= 1e-12, 0, np.sign(diff)).astype(np.int8)
    return compare(d)*compare(actual)[..., None, :]


def summarize(x):
    pairs = concordance(x["d"], x["actual"])
    require(np.array_equal(pairs, concordance(x["explicit"], x["actual"])), "reference rank drift")
    totals = pairs.sum((1, 2))
    by_source = totals/(3*45)
    mean = by_source.mean(0)
    win = (totals[:, 0:1] > totals).sum(0)
    check = dict(positive=bool(mean[0, 0] >= .10),
                 margin=bool(mean[0, 0]-max(mean[1:3, 0]) >= .02),
                 sources=bool(np.all(win[1:3, 0] >= 10)))
    x.update(pairs=pairs, per_source=by_source, signals=np.log1p(x["d"].mean(2)))
    return dict(decision=all(check.values()), checks=check, k=mean.tolist(), wins=win.tolist(),
                direction=pairs.sum((0, 1, 2)).tolist(), tied=(pairs == 0).sum((0, 1, 2)).tolist(),
                full_max=float(x["intact"].max()), interpolation=float(abs(x["d"]-x["explicit"]).max()),
                pred_max=float(x["errors"].max()), methods=list(NAMES))
