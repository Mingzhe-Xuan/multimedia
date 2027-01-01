"""007. Equal marginal interventions with independent original and clean targets."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from packetization.configs import root
from packetization.metrics.quality import mse
from packetization_studies.audit import DEV, require
from . import decode
from .devmap import inputs, check_traces
from .region_stats import (COLOR, TIMES, ORDER, features, labels, normalized,
                           opportunity, selection, summarize_arm)

SOURCES = 25
IDS = np.array([int(Path(v).stem.split("-")[-1]) for v in DEV])


@lru_cache(maxsize=1)
def geometry(h, w):
    require(h % 8 == w % 8 == 0 and min(h, w) >= 8, "bad pixel geometry")
    a, b = h//8, w//8
    u, v = min(16, (a-1)//2), min(16, (b-1)//2)
    # 0..63 center, 64..127 border, 128..191 outer ring, 192 far field.
    regions = np.full((4, h, w), 192, np.uint8)
    for color in range(4):
        distance = np.full((h, w), 17, dtype=np.uint8)
        for t in np.flatnonzero(COLOR == color):
            i, j = divmod(int(t), 8)
            y, x = i*a, j*b
            sy, sx = slice(max(y-16, 0), min(y+a+16, h)), slice(max(x-16, 0), min(x+b+16, w))
            yy, xx = np.arange(sy.start, sy.stop)[:, None], np.arange(sx.start, sx.stop)[None, :]
            d = np.maximum(np.maximum(y-yy, yy-y-a+1), np.maximum(x-xx, xx-x-b+1)).clip(0)
            update = (d > 0) & (d < distance[sy, sx])
            regions[color, sy, sx][update] = 128+int(t)
            distance[sy, sx][update] = d[update]
            distance[y:y+a, x:x+b] = 0
            regions[color, y:y+a, x:x+b] = 64+int(t)
            regions[color, y+u:y+a-u, x+v:x+b-v] = int(t)
    regions.setflags(write=False)
    return regions


def means(a):
    h, w = a.shape[-2:]
    return a.reshape(*a.shape[:-2], 8, h//8, 8, w//8).mean((-3, -1)).reshape(*a.shape[:-2], 64)


def disk_write(path, pixels):
    with path.open("xb") as f:
        np.save(f, pixels, allow_pickle=False)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else (
            hashlib.sha256(f.read()).hexdigest())


def pool(records):
    return {key: np.array([v[key] for v in records]).reshape(SOURCES, 3, *np.shape(item))
            for key, item in records[0].items()}


def patch(frame):
    obj = frame.encoded.ipart
    y, x = obj.offset_height, obj.offset_width
    h, w = obj.shapex, obj.shapey
    require(0 <= y < y+h <= frame.clean.shape[-2] and
            0 <= x < x+w <= frame.clean.shape[-1], "bad patch")
    return (slice(None), slice(y, y+h), slice(x, x+w))


def panel(source, base):
    for i, num in enumerate(IDS):
        frames, sha = source.get(i)
        check_traces(base, i, sha, ("iid30",),
                     np.array([float(mse(f.original, f.clean)) for f in frames]))
        for t in TIMES:
            f = frames[t-1]
            _, h, w = f.geometry[0]
            require(h % 8 == w % 8 == 0 and tuple(f.original.shape) == (3, h*16, w*16),
                    "pixel and latent geometry mismatch")
            ref = source.codec.initial if t == 1 else frames[t-2].clean
            yield i, int(num), t, f, ref
        print("OBSERVED", source.items[i][0].name, flush=True)


def loss_images(codec, f, ref, seed, num, t, color, codes):
    mask = torch.ones_like(f.encoded.code, dtype=torch.bool)
    target = mask[:codes.numel()].view(codes.shape)
    p = patch(f)
    colored = codes//10 == color
    for r in range(10 if seed else 1):
        target.copy_(~(colored & ((codes-r) % 10 < 3)) if seed else ~colored)
        out = decode(codec, f, mask, True, ref)
        require(torch.equal(out[p], f.clean[p]), "changed received refresh pixels")
        require(out.amin() >= 0 and out.amax() <= 1, "unbounded RGB")
        tmp = out.double()
        yield torch.stack([(tmp-z).square().mean(0) for z in (f.original, f.clean)])


def baseline(source, base, scratch):
    records = []
    for i, num, t, f, ref in panel(source, base):
        h, w = f.original.shape[-2:]
        m = float(mse(f.original, f.clean))
        energy = f.original.double()
        upper = torch.maximum(energy.square(), (1-energy).square()).mean(0)
        patch_mask = np.zeros((h, w), bool)
        patch_mask[patch(f)[1:]] = True
        codes = torch.tensor(labels(f.geometry[0], 700701, num, t), device=f.original.device)
        errors = np.zeros((2, 64))
        d0 = torch.stack(((energy-f.clean).square().mean(0), torch.zeros_like(upper)))
        for color in range(4):
            z, = loss_images(source.codec, f, ref, None, num, t, color, codes)
            a = z.cpu().numpy()
            chosen = COLOR == color
            errors[:, chosen] = means(a)[:, chosen]
            np.save(scratch/f"{i}-{t}-{color}.npy", a, allow_pickle=False)
        records.append(dict(clean=m, d0=means(d0.cpu().numpy()), d1=errors, shape=[h, w],
                            upper=means(upper.cpu().numpy()), features=features(*f.planes),
                            covered=means(patch_mask), source_id=num, frame=t))
    return pool(records)


def bounds(x):
    m = x["clean"][..., None]
    lo = normalized(-.7*x["d0"][:, :, 0]-.3*x["d1"][:, :, 0], m)
    hi = lo+normalized(x["upper"], m)
    return opportunity(lo, hi)


def split_pixels(pixels, g, color, output, sums):
    ids = geometry(*pixels.shape[1:])[color].ravel()
    sel = COLOR == color
    for j, field in enumerate(pixels):
        flat = field.ravel()
        parts = np.bincount(ids, weights=flat, minlength=193)/flat.size
        bands = parts[:-1].reshape(3, 64)
        output[j][:, sel] = bands[:, sel]
        sums[j, color] = [parts[-1], np.abs(flat[ids == 192]).sum()/flat.size]
        require(np.isclose(parts.sum(), field.mean(), atol=1e-10), "unassigned pixels")
        require(np.allclose(bands[:2, sel].sum(0)*64, g[j, sel], atol=1e-8),
                "area bookkeeping mismatch")


def disperse(source, base, x, seed, scratch, directory):
    records = []
    for i, num, t, f, ref in panel(source, base):
        j = TIMES.index(t)
        m = float(mse(f.original, f.clean))
        require(m == x["clean"][i, j] and
                np.array_equal(features(*f.planes), x["features"][i, j]), "re-encode changed")
        codes = torch.tensor(labels(f.geometry[0], seed, num, t), device=f.original.device)
        scattered = np.zeros((10, 2, 64))
        raw = np.zeros((2, 64))
        areas = np.zeros((2, 3, 64))
        far = np.zeros((2, 4, 2))
        hashes = []
        intact = (f.original.double()-f.clean).square().mean(0)
        intact = torch.stack((intact, torch.zeros_like(intact)))
        for color in range(4):
            all_lost = np.load(scratch/f"{i}-{t}-{color}.npy", allow_pickle=False)
            z = torch.as_tensor(all_lost, device=f.original.device)
            pix = torch.zeros_like(intact)
            sel = COLOR == color
            for r, err in enumerate(loss_images(source.codec, f, ref, seed, num, t, color, codes)):
                pix.add_(err-intact)
                scattered[r][:, sel] = means(err.cpu().numpy())[:, sel]
            g = ((pix/10)-.3*(z-intact)).cpu().numpy()
            raw[:, sel] = means(g)[:, sel]
            pixels = g/m if m else np.zeros_like(g)
            require(not pixels[(slice(None),)+patch(f)[1:]].any(), "refresh response")
            hashes.append(disk_write(directory/f"{seed}-{num}-{t}-{color}.npy", pixels))
            split_pixels(pixels, normalized(raw, m), color, areas, far)
        records.append(dict(bands=areas, far=far, pixel_sha=hashes, scatter=scattered, raw=raw))
    return pool(records)


def supervision(x):
    m = x["clean"][..., None]
    return np.stack([normalized(y, m) for y in (
        x["raw"][:, :, 0], x["d1"][:, :, 0]-x["d0"][:, :, 0],
        x["scatter"][:, :, :, 0].mean(2)-x["d0"][:, :, 0])], -1)


def report(x, prefix=""):
    raw = x[prefix+"raw"]
    scattered = x[prefix+"scatter"]
    bands = x[prefix+"bands"]
    require(scattered.shape == (25, 3, 10, 2, 64) and np.allclose(
        raw, scattered.mean(2)-.7*x["d0"]-.3*x["d1"], atol=1e-12, rtol=0),
        "changed local arithmetic")
    fields = normalized(raw, x["clean"][..., None, None])
    require(np.allclose(fields, bands[:, :, :, :2].sum(3)*64, atol=1e-8),
            "unmatched local sum")
    ids = x["assignment"]
    y = fields[:, :, 0]
    r = summarize_arm(y, ids, 64*bands[:, :, 0, 0], 64*bands[:, :, 0, 2],
                      fields[:, :, 1], bool(prefix))
    r["far_signed_absolute"] = x[prefix+"far"].mean((0, 1)).tolist()
    r["full_frame_contribution"] = float(y.mean())
    r["coverage"] = {}
    for key, subset in (("zero", x["features"][..., 0] == 0), ("uncovered", x["covered"] == 0),
                        ("partial", (x["covered"] > 0) & (x["covered"] < 1)),
                        ("complete", x["covered"] == 1)):
        r["coverage"][key] = [int(subset.sum()), float(np.abs(y[subset]).sum()),
                              float(y[subset].sum())]
    valid = x["covered"] < 1
    r["exposed_pixel_mean"] = float(y[valid].sum()/(1-x["covered"]).sum())
    r["without_patch_H"] = float((np.take_along_axis(y, ids[0], -1).sum(-1)
                                   /(1-x["covered"]).sum(-1)).mean())
    return r


def measure(source):
    base, _ = inputs(source)
    target = root()/"reports"/("regions-"+os.environ["SLURM_JOB_ID"])/"pixels"
    target.mkdir()
    with TemporaryDirectory() as work:
        scratch = Path(work)
        x = baseline(source, base, scratch)
        if bounds(x)["stop"]:
            return x
        x.update(disperse(source, base, x, 700701, scratch, target))
        x.update(selection(x["features"], supervision(x), IDS))
        if report(x)["decision"]:
            repeat = disperse(source, base, x, 700702, scratch, target)
            x.update({"repeat_"+k: v for k, v in repeat.items()})
    return x


def summarize(x):
    require(np.array_equal(x["source_id"], np.tile(IDS[:, None], (1, 3))) and
            np.array_equal(x["frame"], np.tile(TIMES, (SOURCES, 1))), "changed panel")
    bound = bounds(x)
    result = dict(decision=False, bounds=bound, decodes=300, checks={"possible": not bound["stop"]})
    require(bound["stop"] == ("scatter" not in x), "wrong early stop")
    if bound["stop"]:
        return result
    expected = selection(x["features"], supervision(x), IDS)
    for k, v in expected.items():
        require(np.array_equal(x[k], v), "different fold "+k)
    a = report(x)
    result.update(primary=a, decodes=3300, order=list(ORDER))
    result["checks"]["primary"] = a["decision"]
    require(a["decision"] == ("repeat_raw" in x), "wrong repeat")
    if a["decision"]:
        b = report(x, "repeat_")
        both = np.array(a["both"]) & np.array(b["both"])
        result.update(repeat=b, decodes=6300, decision=b["decision"],
                      shared_frames=int(both.sum()), shared_sources=int(both.any(1).sum()))
        result["checks"]["repeat"] = b["decision"]
    return result
