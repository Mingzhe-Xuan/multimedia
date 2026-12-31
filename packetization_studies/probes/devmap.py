"""Paired development reference data for non-ranking mechanism tests."""
import json

import numpy as np

from packetization.benchmark.plan import episodes
from packetization.configs import root
from packetization_studies.audit import DEV, IDENTITY, digest, load, require
from . import DESIGN, ENVIRONMENT

ARCHIVE = "5e68449a89a661e626f6069302ce8923ec808577304ad3cbc5eccd8b072d1558"


def inputs(source):
    folder = root() / "reports" / "vid-main-636"
    require(digest(folder / "audit.tar.gz") == ARCHIVE, "public reference replaced")
    public = load(folder)
    require(public.info["environment_sha"] == ENVIRONMENT and
            public.info["model_sha"] == source.codec.model_sha and
            public.info["sources"] == [dict(sample=p.name, source_sha=h)
                                       for p, h in source.items], "unpaired source")
    manifest = root() / "jobs" / "sources-616.json"
    require(digest(manifest) == IDENTITY, "unpaired content strata")
    items = json.loads(manifest.read_text())["items"]
    profiles = np.array([[items[k]["profile"][name] for name in ("spatial", "temporal")]
                         for k in DEV])
    return public, profiles


def check_traces(run, idx, sha, channels, clean):
    controls = episodes(DESIGN, sha)
    flags = np.array([[stream for _, stream in controls[ch]] for ch in channels])
    ids = np.array([DESIGN.channels.index(ch) for ch in channels])
    numbers = (flags.astype(np.int64) << np.arange(10, -1, -1)).sum(-1)
    require(np.array_equal(run.events[idx, ids], numbers), "reference event mismatch")
    require(np.array_equal(run.clean[idx, ids], np.broadcast_to(clean, numbers.shape)),
            "clean distortion changed")
    return flags
