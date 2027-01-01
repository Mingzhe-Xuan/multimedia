"""Paired loss-aware P-frame training with ten logical data packets."""
import os

import torch

LAYOUTS = ("random", "concentration", "ranked", "multi3")
STEPS = (0, 32, 128, 256, 512)
SEEDS = (2027, 2028, 2029)
CHANNELS = ("iid30", "iid10", "long30")
BATCH = 32
ARMS = LAYOUTS + ("clean",)
LR = {"main": 1e-4, "low": 1e-5}[os.environ.get("VIMEO_LR", "main")]
PLAN = dict(batch=BATCH, lr=LR, decay_after=384, decay=.1, alpha=1/128, frames=2)
REPS = 3


@torch.no_grad()
def assignments(q, seed):
    """Rows are [batch, layout, CHW position]. Public packet order per frame."""
    b, c, h, w = q.shape
    n = c*h*w
    top = (c//10)*h*w
    if top == 0:
        raise ValueError("not enough channels")
    gen = torch.Generator(device=q.device).manual_seed(seed)

    def perm(k):
        return torch.rand((b, k), generator=gen, device=q.device).argsort(1)

    order = perm(10)
    pos = torch.arange(n, device=q.device)
    sizes = torch.diff(torch.arange(11, device=q.device)*n//10)
    # Slot i belongs to group ceil(10*(i+1)/n)-1.
    labels = order[:, ((pos+1)*10-1)//n]
    rank = q.square().sum((2, 3)).argsort(dim=1, descending=True, stable=True)
    ids = (rank[:, :, None]*(h*w)+pos[:h*w]).flatten(1)
    core = ids[:, :top]
    rest = ids[:, top:].sort(1).values.gather(1, perm(n-top))

    def place(idx):
        return torch.empty_like(labels).scatter_(1, idx, labels)

    random = place(perm(n))
    single = place(torch.cat([core, rest], 1))
    ranked = place(ids)
    # Insert equal numbers of shuffled core elements at the start of three groups.
    starts = sizes.cumsum(0)-sizes
    j = pos[:top]
    where = starts[j % 3]+j//3
    indices = torch.empty_like(ids)
    indices[:, where] = core.gather(1, perm(top))
    available = torch.ones(n, dtype=torch.bool, device=q.device)
    available[where] = False
    indices[:, available] = rest
    return torch.stack((random, single, ranked, place(indices)), 1)


def ste(x):
    return x.round().detach()+(x-x.detach())
