"""Paired Slurm experiment. All arms start from identical pretrained tensors."""
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

from packetization.configs import root
from packetization.datasets import digest
from packetization_studies.audit import require
from . import ARMS, PLAN, BATCH, CHANNELS, LAYOUTS, REPS, SEEDS, STEPS, assignments
from .data import TRAIN, TEST, batch, load
from .models import Flow, GraceP, parameters


def mse(x, y):
    return (x-y.clamp(0, 1)).square().mean((1, 2, 3))


def train_step(codec, arm, frames, keep, salt):
    clean = rx = frames[:, 0]
    total = []
    for t in range(2):
        x = frames[:, t+1]
        q, mu, clean, rate = codec.encode(x, clean)
        ids = assignments(q, salt+t)[:, arm % len(LAYOUTS)]
        mask = keep[t].gather(1, ids).view_as(q)
        rx = codec.decode(q*mask, mu, rx)
        total.append(torch.stack([mse(x, rx), mse(x, clean), rate]))
        clean, rx = clean.detach(), rx.detach()
    stats = torch.stack(total).mean((0, 2))
    loss = stats[0]+PLAN['alpha']*stats[2]
    return loss, stats.detach()


@torch.no_grad()
def check(codec, frames):
    x, ref = frames[:BATCH, 1], frames[:BATCH, 0]
    q, mu, y, _ = codec.encode(x, ref)
    native = codec.native(x, ref)
    err = max(float((v-native).abs().max()) for v in (y, codec.decode(q, mu, ref)))
    require(err <= 1e-5 and torch.equal(q, q.round()), f"full delivery {err}")
    return err


@torch.no_grad()
def evaluate(codec, frames, events, full):
    from pytorch_msssim import ssim
    k = len(CHANNELS) if full else 1
    errors, clean, structural = [], [], []
    for start in range(0, len(frames), 4):
        seq = frames[start:start+4]
        b = len(seq)
        keep = events[start:start+b, :k]
        count = 4*k*REPS
        def expand(z):
            return z[:, None].expand(-1, count, *z.shape[1:]).flatten(0, 1)
        sender = seq[:, 0]
        rx = expand(sender)
        e, ref, ss = [], [], []
        for t in range(5):
            x = seq[:, t+1]
            q, mu, sender, rate = codec.encode(x, sender)
            ref.append(torch.stack([mse(x, sender), rate], 1))
            ids = assignments(q, 61234+5*start+t)
            index = ids[:, :, None, None].expand(-1, -1, k, REPS, -1)
            masks = keep[:, None, :, :, t].expand(-1, 4, -1, -1, -1).gather(4, index)
            erased = (q[:, None]*masks.reshape(b, count, *q.shape[1:])).flatten(0, 1)
            rx = codec.decode(erased, None if mu is None else expand(mu), rx)
            target = expand(x)
            e.append(mse(target, rx).view(b, 4, k, REPS))
            if full:
                val = ssim(target, rx.clamp(0, 1), data_range=1., size_average=False)
                ss.append(val.reshape(b, 4, k, REPS))
        errors.append(torch.stack(e, -1).cpu())
        clean.append(torch.stack(ref, 1).cpu())
        if full:
            structural.append(torch.stack(ss, -1).cpu())
    row = dict(mse=torch.cat(errors).numpy(), clean=torch.cat(clean).numpy())
    if full:
        row["ssim"] = torch.cat(structural).numpy()
    require(all(np.isfinite(v).all() for v in row.values()), "nonfinite evaluation")
    return row


def run(codec, pretrained, arm, seed, train, test, events, checkpoints, out):
    codec.net.load_state_dict(pretrained)
    torch.manual_seed(seed)
    params = parameters(codec)
    optimizer = torch.optim.Adam(params, lr=PLAN['lr'])
    history = []
    counts = np.zeros(7, dtype=np.int64)
    torch.cuda.reset_peak_memory_stats()
    schedule = hashlib.sha256()
    elapsed = 0.
    for step in range(1, STEPS[-1]+1):
        if step-1 in STEPS:
            torch.cuda.synchronize()
            start = time.monotonic()
        frames, keep, salt, record = batch(train, seed, step)
        schedule.update(record.tobytes())
        if ARMS[arm] == "clean":
            keep = torch.ones_like(keep)
            counts[0] += BATCH*2
        else:
            drops = 10-record[BATCH*5:-1].reshape(-1, 10).sum(1)
            counts += np.bincount(drops, minlength=7)
        if step == PLAN["decay_after"]+1:
            optimizer.param_groups[0]["lr"] *= PLAN["decay"]
        optimizer.zero_grad(set_to_none=True)
        loss, stats = train_step(codec, arm, frames, keep, salt)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(torch.cat([stats, norm.detach().view(1)]))
        if step not in STEPS:
            continue
        torch.cuda.synchronize()
        elapsed += time.monotonic()-start
        tag = f"{seed}-{arm}-{step}"
        state = {key: value for key, value in codec.net.state_dict().items()
                 if key.split(".")[0] in codec.blocks}
        changes = {name: sum(float((value-pretrained[key]).square().sum())
                             for key, value in state.items() if key.startswith(name+"."))
                   for name in codec.blocks}
        require(all(0 < v < float("inf") for v in changes.values()), "missing gradient")
        file = checkpoints/(tag+".pt")
        torch.save(state, file)
        err = check(codec, test)
        print("TRAIN", tag, round(elapsed, 2), "seconds", "full", err)
        row = evaluate(codec, test, events, step == STEPS[-1])
        np.savez_compressed(out/(tag+".npz"), **row, schedule=schedule.hexdigest(),
                            seconds=elapsed, counts=counts, peak=torch.cuda.max_memory_allocated(),
                            checkpoint=digest(file), diff=err,
                            changed=list(changes.values()), history=torch.stack(history).cpu().numpy())
        print("SCORED", tag)


def restore(base, config, previous, arm, seed, out, ckpt):
    if not previous:
        return False
    src = base/"reports"/("robust-"+previous)
    weights = base/"checkpoints"/("robust-"+previous)
    origin = json.loads((src/"lock.json").read_text())
    expected = json.loads(json.dumps(config))
    for field in ("job", "rev", "parent"):
        origin.pop(field, None)
        expected.pop(field, None)
    require(origin == expected, "recovery configuration")
    tags = [f"{seed}-{arm}-{step}" for step in STEPS[1:]]
    if not all((src/(t+".npz")).is_file() and (weights/(t+".pt")).is_file() for t in tags):
        return False
    for t in tags:
        with np.load(src/(t+".npz"), allow_pickle=False) as z:
            require(str(z["checkpoint"]) == digest(weights/(t+".pt")), "checkpoint digest")
    for t in tags:
        shutil.copyfile(src/(t+".npz"), out/(t+".npz"))
        shutil.copyfile(weights/(t+".pt"), ckpt/(t+".pt"))
    print("RESTORED", previous, seed, arm)
    return True


def main():
    job = os.environ["SLURM_JOB_ID"]
    name = sys.argv[1]
    out = root()/"reports"/("robust-"+job)
    ckpt = root()/"checkpoints"/("robust-"+job)
    for folder in (out, ckpt):
        folder.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(100)
    codec = {"gracep": GraceP, "ssf5": Flow}[name](root())
    params = parameters(codec)
    init = {k: v.detach().clone() for k, v in codec.net.state_dict().items()}
    # Exercise forward, backward and reset before reading the full panel.
    fake = torch.rand((BATCH, 3, 3, *TRAIN), device="cuda")
    check(codec, torch.rand((BATCH, 2, 3, *TEST), device="cuda"))
    check(codec, fake)
    loss, _ = train_step(codec, 2, fake, torch.rand(2, BATCH, 10, device="cuda") > .3, 42)
    loss.backward()
    require(all(p.grad is not None for p in params), "gradients")
    if sys.argv[2:] == ["probe"]:
        torch.optim.Adam(params, lr=PLAN["lr"]).step()
        torch.cuda.synchronize()
        print("PROBE", name, BATCH, "allocated_GiB", torch.cuda.max_memory_allocated()/2**30,
              "reserved_GiB", torch.cuda.max_memory_reserved()/2**30,
              "total_GiB", torch.cuda.get_device_properties(0).total_memory/2**30)
        return
    codec.net.zero_grad(set_to_none=True)
    codec.net.load_state_dict(init)
    print("SMOKE", name, float(loss.detach()), sum(p.numel() for p in params))
    train, test, ev, records, sources = load(root())
    events = torch.tensor(ev, device="cuda")
    config = dict(job=job, rev=os.environ["PACKET_REV"], codec=name, layouts=LAYOUTS,
                  arms=ARMS, plan=PLAN, steps=STEPS, seeds=SEEDS, channels=CHANNELS, samples=records, train=sources,
                  blocks=codec.blocks, parameters=sum(p.numel() for p in params))
    previous = sys.argv[2] if len(sys.argv) > 2 else ""
    if previous:
        require(previous.isdecimal(), "previous job")
        old = json.loads((root()/"reports"/("robust-"+previous)/"lock.json").read_text())
        require(old["job"] == previous and old["rev"] in (config["rev"],
                "f09dc7a1653b7201283521b01a1413f407ff8b5a"), "parent revision")
        config["parent"] = [previous, old["rev"]]
    (out/"lock.json").write_text(json.dumps(config))
    baseline = evaluate(codec, test, events, True)
    np.savez_compressed(out/"baseline.npz", **baseline, events=ev, diff=check(codec, test))
    print("BASELINE", name)
    for j, seed in enumerate(SEEDS):
        for i in range(len(ARMS)):
            arm = (i+j) % len(ARMS)
            if not restore(root(), config, previous, arm, seed, out, ckpt):
                run(codec, init, arm, seed, train, test, events, ckpt, out)
    print("COMPLETE", job)


if __name__ == "__main__":
    main()
