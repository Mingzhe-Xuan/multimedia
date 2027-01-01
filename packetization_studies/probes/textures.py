"""029 follow-up. Sender-side features only. No reconstruction labels enter the scores."""
import time

import numpy as np
import torch

from packetization.configs import root
from packetization_studies.audit import require
from packetization_studies.offline import aligned, load_controls
from . import clean_error
from .decision import tree_maps
from .devmap import check_traces, inputs
from .phase import checksum
from .texture import (SOURCES, NAMES, coordinates, means, triples, scores, differences,
                      bilinear, corners)


def roughness(r):
    xy = coordinates(r)
    basis = torch.eye(2, dtype=r.dtype, device=r.device)
    values = []
    for sample in (bilinear, corners):
        units = [differences(r, axis[:, None, None], xy, 16, sample) for axis in basis]
        values.append((units[0]+units[1])/2)
    return torch.stack(values)


def signals(net, planes, data, device):
    mv, q = [torch.as_tensor(z, device=device).to(next(layer.parameters()))[None]
             for z, layer in zip(planes, (net.mvDecoder, net.resDecoder))]
    require(mv.dtype == q.dtype == torch.float16 and net.scale_factor == net.quantization_param == 1
            and not net.mvDecoder.training and not net.resDecoder.training
            and torch.equal(net.unround_values(q), q), "synthesis configuration changed")
    residual = net.resDecoder(net.unround_values(q))[0]
    full = net.mvDecoder(mv)[0]
    r = residual.double()
    xy = coordinates(r)
    rows = []
    for k in triples(data, mv.numel()):
        keep = torch.as_tensor(k[:mv.numel()], device=device).view_as(mv)
        flow = net.mvDecoder(mv*keep)[0]
        rows.append(torch.stack(scores(r, flow.double()-full.double(), xy)))
    d, check = torch.stack(rows, 1).cpu().numpy()
    rough, explicit_rough = roughness(r).cpu().numpy()
    energy = means(r.square(), 16).cpu().numpy()
    gap = max(abs(check-d).max(), abs(rough-explicit_rough).max())
    require(gap <= 1e-8 and np.isfinite(d).all(), "interpolation mismatch")
    return dict(d=d, explicit=check, energy=energy, rough=rough, reference_rough=explicit_rough,
                full_sha=checksum(full), residual_sha=checksum(residual), gap=gap)


def validate(x, a, endpoints):
    for k in ("events", "clean", "profiles"):
        require(np.array_equal(x[k], a[k]), "clean identity "+k)
    for k in ("d", "explicit", "energy", "code_sha", "seed"):
        require(np.array_equal(x[k][:, ::5], a[k]), "changed anchor "+k)
    for k, j in (("full_sha", 0), ("residual_sha", 2)):
        require(np.array_equal(x[k][:, ::5], a["intact_sha"][..., j]), "different latent synthesis")
    for j, endpoint in enumerate(endpoints):
        for k in ("seed", "clean", "sizes", "feature", "choice", "profiles", "events"):
            require(np.array_equal(x[k], endpoint[k]), "changed public endpoint "+k)
        require(np.array_equal(x["layout_sha"][:, :, j], endpoint["layout_sha"]), "layout changed")
    require(np.all(x["gap"] <= 1e-8), "sampling gap")


def measure(source):
    base, profiles = inputs(source)
    anchors, a = load_controls(root(), "texture-734")
    require(anchors["inputs"] == base.info["sources"] and anchors["model_sha"] == source.codec.model_sha
            and a["methods"].tolist() == list(NAMES), "unpaired diagnostic")
    net = source.codec.model.grace_coder.gracemodel.model
    rows, clean, traces = [], [], []
    for i in range(SOURCES):
        frames, sha = source.get(i)
        for t, f in enumerate(frames):
            torch.cuda.synchronize()
            start = time.monotonic()
            ids, attrs = tree_maps(f, t, 0)
            other, mirror = tree_maps(f, t, 1)
            require(np.array_equal(ids[0], other[0]) and attrs["choice"] == mirror["choice"]
                    and len(bytes.fromhex(attrs["choice"])) == 14, "mirrored header")
            result = signals(net, f.planes, ids[0], f.original.device)
            torch.cuda.synchronize()
            attrs["layout_sha"] = [attrs["layout_sha"], mirror["layout_sha"]]
            rows.append(dict(**result, **attrs, code_sha=checksum(f.encoded.code),
                             seconds=time.monotonic()-start))
        clean.append(np.array([clean_error(f) for f in frames]))
        traces.append(check_traces(base, i, sha, ("iid30",), clean[-1])[0])
        print("OBSERVED", i, flush=True)
    x = {k: np.array([r[k] for r in rows]).reshape(SOURCES, 15, *np.shape(v)) for k, v in rows[0].items()}
    x.update(methods=np.array(NAMES), clean=np.stack(clean), events=np.stack(traces), profiles=profiles)
    refs = []
    for name in ("decision-706", "decision_rev-708"):
        meta, tree = load_controls(root(), name)
        aligned(anchors, meta)
        refs.append(tree)
    validate(x, a, refs)
    return x


def summarize(x):
    x["signals"] = np.log1p(x["d"].mean(2))
    require(np.max(abs(x["signals"]-np.log1p(x["explicit"].mean(2)))) <= 1e-8, "mismatched X")
    return dict(stage="blind proxy measurements", decision=False, gap=float(x["gap"].max()),
                means=x["signals"].mean((0, 1)).tolist(),
                diagnostic_ms=float(1000*x["seconds"].mean()), methods=list(NAMES))
