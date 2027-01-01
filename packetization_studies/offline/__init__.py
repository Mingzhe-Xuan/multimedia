"""CPU-only, paired audits on pinned development controls."""
import hashlib
import io
import json
import tarfile

import numpy as np

from packetization_studies.audit import CORE, DEV, digest, require

PINS = {
    "textures-740": "173be45e79fe0cd52660f921c862237342738428438e5532206ac2b37d4dc63a",
    "boundary-733": "a67e0123cee8c3b924abbd3127c006bf1696d1b35f5d844fb91c312d72c42610",
    "texture-734": "719b8a71ef106a07c9c4675dca6e6e0eb4823f34c95376fa34f8a30b58ad6e51",
    "gain-713": "87bf0f71de0e8b2373fd55ac82899efbaba98ffdaffc2c0f08804940da608e6d",
    "decision-706": "d66c3aa0f9d31ea3fd7db0f6999326abe8b92f7b7e48a804b12a6d04bb44367d",
    "decision_rev-708": "38c58aea3ad32530c8300fe7e0303ce12dafb5f6c9caaebae9eda788848b10b5",
    "twins-709": "533f459333e172f0158dc8e0adfd65ca9d58d0791852b8768ab66ec8afd461a6",
    "neighbor-700": "ec2764f34b6d281d1cb33b600abaf1d5a97b1be3498cdc3df8546d3f12c1d1ba",
    "variance-680": "af0e36b75ff5f96053ebe99c0298907e1c688714e72f0d9f640a45d76a43f2c6",
    "lifecases-671": "afb60de1b289879079d41d6b7e881aea56c9eb0364b76daa2c65b7439d7519fd",
    "focal-668": "be1fc4f0ea841651281628658a17c815dfcc0e0408ebab44263c7b3dbdc94f81",
    "sequence-670": "f54315cac6aecfa7c761d60ca3fedf68e8b147851f3b81f6c58f27c6eb759d89",
    "lifeline-669": "a088197b10e986761e7c48b66a49b3a8ab7d52c537edf598c99b6b9d8ba01b5f",
    "width-653": "409ccdb6037d9967ea0cff79bd3b1e12f70271277f74c9d0c7f52fadba0febe7",
    "coupling-650": "46b42ea56f3a8048ee27fc098a8fd31f487542d24e2e320ad8826d047531dc21",
    "support-652": "f63ed0ad82e54a3fecdd53791ee525fbd6e9c828bb47cd2bb8a32d1ee892fbbb",
}


def load_controls(root, name):
    require(name in PINS, "only pinned development jobs may be read")
    path = root / "reports" / name / "controls.tar.gz"
    require(digest(path) == PINS[name], "control archive changed")
    with tarfile.open(path, "r:gz") as file:
        require(sorted(file.getnames()) == ["controls.npz", "summary.json"], "bad archive")
        meta = json.load(file.extractfile("summary.json"))["metadata"]
        raw = file.extractfile("controls.npz").read()
    require(meta["design"]["split"] == "dev" and meta["code_sha"] == CORE and
            meta["job"] == name.split("-")[1] and meta["experiment"] == name.split("-")[0]
            and meta["sha256"] == hashlib.sha256(raw).hexdigest(), "bad provenance")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        arrays = dict(archive)
    require({k: list(v.shape) for k, v in arrays.items()} == meta["shape"] and
            [v["sample"] for v in meta["inputs"]] == DEV and
            list(arrays["samples"]) == DEV, "inconsistent axes")
    return meta, arrays


def aligned(left, right):
    for key in ("design", "model_sha", "code_sha", "environment_sha", "protocol", "inputs", "upstream"):
        require(left[key] == right[key], "mismatched "+key)
    require(left["design"]["split"] == "dev", "not development sources")


def paired(root):
    cmeta, controls = load_controls(root, "coupling-650")
    smeta, support = load_controls(root, "support-652")
    aligned(cmeta, smeta)
    for key in ("profiles", "samples", "bpp", "clean"):
        require(np.array_equal(controls[key], support[key]), "unpaired "+key)
    require(not controls["failed"].any() and np.isfinite(controls["mse"]).all() and
            np.array_equal(controls["passed"],
                           controls["mse"] <= 2*support["clean"][None, :, None, None, :]),
            "incorrect decision flags")
    for i, key in enumerate(("nonzero", "energy"), start=1):
        v = support[key]
        totals = np.stack([v[..., :128].sum(-1), v[..., 128:].sum(-1)], axis=-1)
        require(np.all(controls["packet"][..., i].sum(-1) == totals[:, :, None]),
                "inconsistent branch activity")
    return controls, support
