"""Deterministic packet reception traces. True means received."""
from dataclasses import dataclass
import hashlib
import random

import numpy as np


@dataclass(frozen=True)
class Parameters:
    good_stay: float
    intermediate_stay: float
    bad_exit_good: float
    bad_stay: float

    def transition(self):
        # The upstream if-tests share one draw. EP2/3/5 can never take B -> I.
        g, i, p = self.good_stay, self.intermediate_stay, self.bad_exit_good
        q = min(self.bad_stay, 1 - p)
        return np.array([[g, 1-g, 0], [p, q, max(0, 1-p-q)], [0, 1-i, i]])

    def equilibrium(self):
        a = self.transition().T - np.eye(3)
        a[-1] = 1
        return np.linalg.solve(a, [0., 0., 1.])


# Q, Q', p, q from network/packet_tracer.py at 4db1d6e.
EP = {
    "EP1": Parameters(.99968, 0, .1538, .8462),
    "EP2": Parameters(.9798, .3333, .6304, .372),
    "EP3": Parameters(.95, .6, .8, .8),
    "EP4": Parameters(.9363, .5662, .3631, .4072),
    "EP5": Parameters(.9, .1, .4, .9),
    "EP6": Parameters(.8507, .2, .2982, .6305),
}
IID = {"iid10": .1, "iid20": .2, "iid30": .3}
PAIRED = {"burst2": 2, "burst8": 8}
PRIMARY = (*IID, *EP)
STEADY = {f"steady_{name}": name for name in EP}
CONTROLS = ("clean", "erase", "single", "consecutive")


def derive_seed(*parts):
    data = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(data.encode()).digest()[:8], "big")


def trace_id(keep):
    a = np.asarray(keep, dtype=np.bool_)
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def rates(name):
    """Long-run loss probability and expected bad-run length."""
    name = STEADY.get(name, name)
    if name in EP:
        law = EP[name]
        return float(law.equilibrium()[1]), 1 / (1 - law.transition()[1, 1])
    if name in IID:
        return IID[name], 1 / (1 - IID[name])
    if name in PAIRED:
        return .1, float(PAIRED[name])
    raise ValueError(name)


def trace(name, seed, frames, events):
    """One stream for the entire clip. Last event may represent an intra patch."""
    if frames < 1 or events < 1:
        raise ValueError("empty trace")
    rng = random.Random(int(seed))
    n = frames * events
    if name in EP or name in STEADY:
        par = EP[STEADY.get(name, name)]
        state = rng.randint(1, 3)
        if name in STEADY:
            # Retain the native transition draws for paired initialization controls.
            init = random.Random(derive_seed("equilibrium", seed))
            state = init.choices([1, 2, 3], weights=par.equilibrium(), k=1)[0]
        out = np.empty(n, dtype=np.bool_)
        for j in range(n):
            x = rng.random()
            if state == 1:
                state = 2 if x < 1 - par.good_stay else 1
            elif state == 2:
                if x < par.bad_exit_good:
                    state = 1
                elif x > par.bad_exit_good + par.bad_stay:
                    state = 3
            elif x > par.intermediate_stay:
                state = 2
            out[j] = state != 2
    elif name in IID:
        out = np.fromiter((rng.random() > IID[name] for _ in range(n)), bool, n)
    elif name in PAIRED:
        exit_bad = 1. / PAIRED[name]
        enter_bad = exit_bad / 9.
        bad = rng.random() < .1
        out = np.empty(n, dtype=np.bool_)
        for j in range(n):
            out[j] = not bad
            bad = rng.random() < (1-exit_bad if bad else enter_bad)
    elif name in CONTROLS:
        out = np.full((frames, events), name != "erase")
        if name == "single":
            out[:, 0] = False
        if name == "consecutive":
            out[:, :min(3, events)] = False
    else:
        raise ValueError(f"unknown channel {name}")
    out = out.reshape(frames, events)
    out.setflags(write=False)
    return out
