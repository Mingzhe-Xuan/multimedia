"""Trusted v1 development inputs. No discovery of additional directories or splits."""
from hashlib import sha256
import json

import numpy as np

from packetization.strategies.baselines import NAMES, SPATIAL
from packetization_studies.offline.prefix_fit import RULES

CHANNELS = ("iid10", "iid20", "iid30", "EP1", "EP2", "EP3", "EP4", "EP5", "EP6")
PINS = {
    "area-731/controls.npz": "8bb04d2d93fa892031cba13bd227f6091fc75d2a1d71133bd62e5ac1c7f80963",
    "offline-switch-712.json": "e1b6e498630d47cb1ca323d53b76374c6d9a79e34a4921be38807eef611ae26c",
    "offline-switch-712.npz": "667ddd6b23e00e61889ea89c8ce1daab0221c58ca2cc4c9e93b6d634bc9d1474",
    "decision_rev-708/controls.npz": "7535e79187730bf97b8fd3e6ac018c1abab29c1fa7baf7e15787eb4c6c81d092",
    "decision-706/controls.npz": "55a625b61dc21d0f705b3d4a56bdb9b7cdd52a8a01ffb46b1cee6c5cc182527f",
    "moments-697/controls.npz": "122cd303b6d04be7e43fd33323181f5fc80c8c3ff0cdb75287f81150abbebd1a",
    "support-652/controls.npz": "c78d9fe8eb532ac826f3c5179b396a8b033576863479b3163101501b116c02fa",
    "breadth-659/controls.npz": "1e8aa823f9a6b603aa9330c31e4ed111f8fd8a5ea7f9df9e74945b946a915d31",
    "branches-696/controls.npz": "143f1b7eaf5033e64b8b0e85755be11fb595a13aaa4b004517afe0194d301de1",
    "quota-check-661/results.json": "a369c0b6af12a311b80c3a42c825a74e5fafb26c893ba1416038baef27391cf6",
    "vid-main-636/results.json": "d2b04f6bb47803176c3e793923915cc1fa7bd9b2b1dfcabeb7126ab2f306ec30",
    "img-main-627/results.json": "0fc5274f7de3e68a3dadc99e94c0c5ed10cfb1b95b25603cf6750618efeeafbe",
    "coupling-650/controls.npz": "e369246fcfce62c500b6ae26662014d0c55b54e2fb22044818555cbfa0271d00",
    "recover-676/controls.npz": "894ed4414625a68e987df19b3555cec7f6fe5bb03cb14006b206b10df1ca5901",
    "sequence-670/controls.npz": "cc75dbcd6057fa3490f233c658c3122c6ab78c1551bb297f5436647fba39a008",
    "offline-prefix-667.json": "a97a6427ecf175af42c3ab506a724891f434e6ea68fcf8fdfd29839f8e4cda97",
    "offline-sequencer-674.json": "8c123356320860936300af5e970ea32c8114ce95556e4c9eb30e4ca6ef2c0e89",
    "complement-681/controls.npz": "cb3c4c98c99dcb3752910edc63a32c09fcec04186e740a9f89c4c6c586dbe3ba",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(root, name, digest=None):
    path = root / name
    check(sha256(path.read_bytes()).hexdigest() == (digest or PINS[name]), name)
    if path.suffix == ".json":
        return json.loads(path.read_bytes())
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def check_pairs(a, b, methods):
    for key in ("samples", "channels", "events", "clean_mse"):
        check(np.array_equal(a[key], b[key]), "pairing " + key)
    for name in methods:
        i, j = [d["methods"].tolist().index(name) for d in (a, b)]
        for key in ("passed", "mse", "psnr", "ssim", "bpp", "selector_bytes"):
            check(np.array_equal(a[key][i], b[key][j]), name + " " + key)


def audit(root, folder, video, methods):
    r = read(root, folder + "/results.json")
    d = r["design"]
    check(r["protocol"] == "v1" and d == dict(run="primary", split="dev", packets=10, repeats=3,
          channels=list(CHANNELS), codec="grace" if video else "resicomp",
          model="2048" if video else "0.0017"), "wrong protocol or design")
    check(r["code_sha"] == "47475e938ac66bb7161b43f8300aa90833cb531d5e22cdf574e5e5f17da07cc1",
          "changed environment code")
    a = read(root, folder + "/matrix.npz", r["matrix_sha256"])
    samples = ([f"video-{i}.mp4" for i in range(61) if i % 5 < 2] if video else
               [f"kodim{i:02}.png" for i in range(1, 17)])
    check(a["samples"].tolist() == samples == [item["sample"] for item in r["sources"]]
          and a["methods"].tolist() == r["methods"] == list(methods)
          and a["channels"].tolist() == list(CHANNELS), "axes")
    shape = (len(methods), len(samples), len(CHANNELS), 3, 15 if video else 1)
    check(a["passed"].shape == shape and a["passed"].dtype == bool and a["passed"].size == r["rows"]
          and a["events"].shape == a["clean_mse"].shape == shape[1:], "coverage")
    check(np.isfinite(a["clean_mse"]).all() and np.all(a["clean_mse"] >= 0), "clean")
    check(np.array_equal(a["passed"], a["mse"] <= 2 * a["clean_mse"]), "threshold")
    for i, method in enumerate(methods):
        # These pinned jobs had no decoder failures. A future failed observation must
        # remain in the denominator, with its flag verified against the original run.
        check(r["failures"][method] == 0, "requires failure flags")
        check(np.isclose(a["passed"][i].mean()*100, r["score"][method], rtol=0, atol=1e-10), "score")
        for j, channel in enumerate(CHANNELS):
            check(np.isclose(a["passed"][i, :, j].mean()*100, r["by_channel"][method][channel],
                             rtol=0, atol=1e-10), channel)
        for key in ("mse", "psnr", "ssim", "bpp", "selector_bytes", "selection_ms",
                    "receive_ms", "crop_mse", "lpips"):
            check(a[key].shape == shape, "shape " + key)
            x = a[key][i]
            if key == "lpips":
                check(np.isnan(x).all() and r["auxiliary"][method][key]["n"] == 0, key)
                continue
            check(np.isfinite(x).all(), "missing " + key)
            if key != "mse":
                ref = r["auxiliary"][method][key]
                check(x.size == ref["n"] and np.isclose(x.mean(), ref["mean"], rtol=1e-10), key)
    check(np.all(a["mse"] > 0) and np.allclose(a["psnr"], -10*np.log10(a["mse"])), "PSNR")
    return a


def primary(root):
    public = audit(root, "vid-main-636", True, NAMES)
    full = audit(root, "quota-check-661", True, (*NAMES, "idea_901"))
    check_pairs(public, full, NAMES)
    return full, audit(root, "img-main-627", False, SPATIAL)


def pick(mse, actions):
    """All three repetitions use the same action for the five-frame window."""
    n, s, r, f = mse.shape
    ids = np.asarray(actions)
    check(ids.shape == (s, f//5) and f % 5 == 0 and ids.dtype.kind in "iu"
          and ids.min() >= 0 and ids.max() < n, "window actions")
    return mse[ids.repeat(5, axis=1), np.arange(s)[:, None], :, np.arange(f)].transpose(0, 2, 1)


def verify_panel(v, x, channel):
    c = CHANNELS.index(channel)
    check(np.array_equal(x["samples"], v["samples"]), "sample order")
    events = (x["events"] * (2**np.arange(10, -1, -1))).sum(-1)
    check(np.array_equal(events, v["events"][:, c]), "events")
    clean = v["clean_mse"][:, c]
    check(np.array_equal(clean, np.broadcast_to(x["clean"][:, None], clean.shape)), "reference")
    check(x["mse"].shape == x["passed"].shape == (len(x["methods"]), *clean.shape)
          and np.all(np.isfinite(x["mse"])) and np.all(x["mse"] > 0)
          and np.array_equal(x["passed"], x["mse"] <= 2*clean), "raw score")
    check(np.array_equal(x["methods"][-len(NAMES):], NAMES)
          and np.array_equal(x["mse"][-len(NAMES):], v["mse"][:len(NAMES), :, c]), "public anchors")
    return clean, dict(zip(x["methods"].tolist(), x["mse"]))


def panels(root, v, *, prefix_root=None):
    base = read(root, "coupling-650/controls.npz")
    pred = read(prefix_root or root, "offline-prefix-667.json")
    check(not base["failed"].any() and pred["sources"] == v["samples"].tolist(), "prefix")
    for j, channel in enumerate(("iid10", "iid30")):
        check(channel == base["channels"][j], "IID channel")
        x = dict(base, events=base["events"][:, j], mse=base["mse"][:, :, j],
                 passed=base["passed"][:, :, j])
        clean, arms = verify_panel(v, x, channel)
        if channel == "iid30":
            x = read(root, "recover-676/controls.npz")
            clean, extended = verify_panel(v, x, channel)
            check(all(np.array_equal(extended[k], arr) for k, arr in arms.items()), "replay 650")
            arms = extended
        z = pred["channels"][channel]
        check(np.array_equal(arms.pop("quota"), v["mse"][-1, :, CHANNELS.index(channel)]), "quota")
        arms["idea_901"] = v["mse"][-1, :, CHANNELS.index(channel)]
        check(z["selector_names"][:len(RULES)] == list(RULES), "rule order")
        for i, rule in enumerate(RULES):
            for h, endpoint in enumerate(("global_energy", "global_energy_rev")):
                arr = pick(np.stack([arms["element_random"], arms[endpoint]]),
                           np.asarray(z["masks"][i], dtype=int))
                check(np.array_equal((arr <= 2*clean).sum((1, 2)), z["counts"][i][h+1]),
                      "selector " + rule)
                arms[f"006/{rule}·C{h}"] = arr
        yield channel, clean, arms
    x = read(root, "sequence-670/controls.npz")
    y = read(root, "offline-sequencer-674.json")
    clean, arms = verify_panel(v, x, "EP6")
    check(y["order"][:len(arms)] == x["methods"].tolist()
          and sorted(y["order"][len(arms):]) == sorted(y["fits"]), "action order")
    for name, fit in y["fits"].items():
        arr = pick(x["mse"], fit["choices"])
        check(int((arr <= 2*clean).sum()) == y["native"]["scores"][name], name)
        arms["009/" + name] = arr
    arms["idea_901"] = v["mse"][-1, :, CHANNELS.index("EP6")]
    xyz = read(root, "complement-681/controls.npz")
    _, extra = verify_panel(v, xyz, "EP6")
    check(list(extra)[:3] == ["X", "Y", "Z"]
          and all(np.array_equal(extra[k], arms[k]) for k in x["methods"]), "replay 670")
    arms.update({"017/" + k: extra[k] for k in "XYZ"})
    yield "EP6", clean, arms


def branches(v, x):
    c = CHANNELS.index("iid20")
    clean = v["clean_mse"][:, c]
    methods = x["methods"].tolist()
    check(len(methods) == len(set(methods)) == 50 and methods[0] == "main", "B1 methods")
    check(np.array_equal(x["samples"], v["samples"]) and
          np.array_equal(np.broadcast_to(x["clean"][:, None], clean.shape), clean), "B1 sources")
    events = (x["events"] * (2**np.arange(10, -1, -1))).sum(-1)
    check(np.array_equal(events, v["events"][:, c]), "B1 events")
    check(np.array_equal(x["passed"], x["mse"] <= 2*clean)
          and x["ssim"].shape == x["mse"].shape == (50, 25, 3, 15)
          and np.isfinite(x["ssim"]).all() and np.all(x["mse"] > 0)
          and np.isfinite(x["mse"]).all(), "B1 measures")
    for i, k in enumerate(v["methods"]):
        for key in ("ssim", "mse"):
            check(np.array_equal(x[key][methods.index(k)], v[key][i, :, c]), "B1 benchmark")
    for i, choice in enumerate(x["window_ids"]):
        for key in ("ssim", "mse"):
            check(np.array_equal(pick(x[key][:32], choice), x[key][32+i]), "B1 selection")
    chosen = [i for i, k in enumerate(methods) if k not in ("u_gate", "ungated")]

    def key(k):
        return k if k in v["methods"] or k.startswith("006/") else "016/" + k

    groups = [{key(methods[i]): x[k][i] for i in chosen} for k in ("mse", "ssim")]
    return clean, *groups


def breadth(v, x, prior):
    s = x["source_index"]
    check(np.array_equal(s, np.arange(5, 25)) and np.array_equal(x["samples"], v["samples"])
          and np.array_equal(x["widths"], [22, 44, 66]), "005 source panel")
    c = CHANNELS.index("EP6")
    events = (x["events"] * (2**np.arange(10, -1, -1))).sum(-1)
    clean = v["clean_mse"][s, c]
    check(np.array_equal(events, v["events"][s, c]) and
          np.array_equal(clean, np.broadcast_to(x["clean"][:, None], clean.shape)), "005 pairing")
    check(x["mse"].shape == (20, 3, 2, 3, 15)
          and np.isfinite(x["mse"]).all() and (x["mse"] > 0).all()
          and np.array_equal(x["passed"], x["mse"] <= 2*clean[:, None, None]), "005 scores")
    values = {k: a[s] for k, a in prior.items()}
    for i, width in enumerate(x["widths"]):
        for j, name in enumerate(("原向", "镜像")):
            values[f"005/{width}·{name}"] = x["mse"][:, i, j]
    return clean, values
