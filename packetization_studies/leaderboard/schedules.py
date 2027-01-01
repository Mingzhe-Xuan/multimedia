"""Fixed schedules and causal decisions on complete development prefix trees."""
import numpy as np

from .data import CHANNELS, RULES, check, pick, read

FILES = ("decision-706/controls.npz", "decision_rev-708/controls.npz")
ENDPOINT = ("global_energy", "global_energy_rev")


def verify(x, side, v, clean, arms, ssim):
    """Independently reconstruct node addresses by walking the binary tree."""
    c = CHANNELS.index("iid30")
    check(int(x["side"]) == side and np.array_equal(x["samples"], v["samples"])
          and x["events"].shape == (25, 3, 15, 11) and x["events"].dtype == bool
          and np.array_equal(x["events"] @ (2**np.arange(10, -1, -1)), v["events"][:, c])
          and np.array_equal(np.broadcast_to(x["clean"][:, None], clean.shape), clean),
          "024 direction, sources, channel or clean")
    paths = np.array(list(np.ndindex((2,)*5)))
    address = np.empty_like(paths)
    head = np.zeros(len(paths), dtype=int)
    for t in range(5):
        head = head*2+1+paths[:, t]
        address[:, t] = head-1
    check(np.array_equal(x["indices"], address) and np.array_equal(x["paths"], paths)
          and np.array_equal(x["time"], np.repeat(np.arange(5), [2, 4, 8, 16, 32])),
          "024 prefix indexing")
    for key in ("raw", "structural", "failed", "passed"):
        check(x[key].shape == (25, 3, 3, 62), "024 axes")
    check(not x["failed"].any() and (x["raw"] > 0).all() and np.isfinite(x["raw"]).all()
          and np.isfinite(x["structural"]).all(), "024 missing values")

    def traverse(nodes):
        return nodes[..., address].transpose(3, 0, 2, 1, 4).reshape(32, 25, 3, 15)

    check(np.array_equal(traverse(x["raw"]), x["mse"]) and
          np.array_equal(traverse(x["structural"]), x["ssim"]) and
          np.array_equal(traverse(x["passed"]), x["mse"] <= 2*clean), "024 replay")
    check(np.array_equal(x["mse"][0], arms["element_random"]) and
          np.array_equal(x["mse"][-1], arms[ENDPOINT[side]]) and
          np.array_equal(x["ssim"][0], ssim["element_random"]), "024 endpoints")
    return paths


def schedules(root, v, clean, arms, ssim, *, prefix_root=None):
    pred = read(prefix_root or root, "offline-prefix-667.json")["channels"]["iid30"]
    trees = []
    for side, file in enumerate(FILES):
        x = read(root, file)
        paths = verify(x, side, v, clean, arms, ssim)
        if trees:
            check(all(np.array_equal(x[k], trees[0][k]) for k in (
                "profiles", "feature", "sizes", "seed", "choice")), "024 mirror inputs")
        trees.append(x)
        ssim[ENDPOINT[side]] = x["ssim"][-1]
        for i, rule in enumerate(RULES):
            mask = np.asarray(pred["masks"][i], dtype=int)
            tag = f"006/{rule}·C{side}"
            check(np.array_equal(arms[tag], pick(x["mse"][[0, -1]], mask)), "006 prefix endpoint")
            ssim[tag] = pick(x["ssim"][[0, -1]], mask)
        for i in range(1, 31):
            tag = "024/"+"".join("DC"[int(b)] for b in paths[i])+f"·C{side}"
            arms[tag] = x["mse"][i]
            ssim[tag] = x["ssim"][i]
    return trees
