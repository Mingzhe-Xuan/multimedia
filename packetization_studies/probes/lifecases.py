"""010. Received-primary and count-matched controls, after the lost arm."""
import numpy as np

from packetization.configs import root
from packetization_studies.audit import require
from packetization_studies.offline import load_controls
from . import lifeline

SOURCES = lifeline.SOURCES
FIXED = ("clean", "time", "main", "quota", "packets", "active", "layout_sha", "seed", "shape")


def contrast(dropped, received, three=None):
    lost = lifeline.summarize(dropped)
    require(lost["decision"], "original arm failed")
    same = lifeline.summarize(received)
    for key in FIXED:
        require(np.array_equal(dropped[key], received[key]), "unpaired "+key)
    for b, l, r in zip(dropped["main"].flat, dropped["kept"].reshape(-1, 2, 9, 10),
                       received["kept"].reshape(-1, 2, 9, 10)):
        require(np.array_equal(l, lifeline.cases(b)) and np.array_equal(
            r, lifeline.exposures(b, "received")), "mismatched main packet")

    def counts(stat):
        return np.array([stat["paired"][v]["net"][1] for v in ("R", "P")])

    gaps = counts(lost)-counts(same)
    a1 = bool(gaps[0] >= 41)
    stats = dict(lost_net=counts(lost).tolist(), received=same, A1=a1,
                 diff_pp=(100*gaps/1350).tolist(), decision=False,
                 measured=same["measured"], intact=same["intact"])
    if three is not None:
        require(a1, "premature triple")
        for key in FIXED:
            require(np.array_equal(dropped[key], three[key]), "mismatch "+key)
        require(np.array_equal(three["kept"], received["kept"].all(2, keepdims=True)),
                "wrong equal-count masks")
        triple = lifeline.summarize(three, repeats=1)
        delta = counts(lost)-2*counts(triple)
        stats.update(A2=bool(delta[0] > 0), decision=bool(delta[0] > 0), triple=triple,
                     count_matched_pp=(100*delta/1350).tolist(),
                     measured=same["measured"]+triple["measured"],
                     intact=same["intact"]+triple["intact"])
    return stats


def measure(source):
    meta, original = load_controls(root(), "lifeline-669")
    require(meta["model_sha"] == source.codec.model_sha and meta["inputs"] ==
            [dict(sample=p.name, source_sha=h) for p, h in source.items], "unpaired model/inputs")
    first = lifeline.measure(source, "received")
    if contrast(original, first)["A1"]:
        print("A1 PASS, starting equal count", flush=True)
        second = lifeline.measure(source, "triple")
        first.update({"triple_"+k: v for k, v in second.items()})
    return first


def summarize(x):
    _, original = load_controls(root(), "lifeline-669")
    triple = {k[7:]: a for k, a in x.items() if k.startswith("triple_")}
    result = contrast(original, x, triple or None)
    require(result["A1"] == bool(triple), "incomplete second control")
    return result
