from dataclasses import asdict
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from packetization.benchmark import evaluate_sample
from packetization.benchmark.cli import allocate, check_lock, module_hash, parse
from packetization.benchmark.plan import traces
from packetization.benchmark.report import read_run, summarize, write_json
from packetization.codecs import Frame
from packetization.configs import Design, VERSION
from packetization.datasets import digest
from packetization.metrics import scores
from packetization.metrics.quality import mse
from packetization.network import derive_seed, trace
from packetization.strategies import Strategy, baselines


class Codec:
    initial = torch.zeros(3, 2, 5)
    broken = False

    def __init__(self, n):
        self.n = n

    def encode(self, path):
        zero = self.initial
        frame = Frame(torch.full_like(zero, .25), zero, None, (zero.numpy(),), ((1, 2, 5),))
        return [frame] * self.n

    def decode(self, frame, present, patch, ref):
        if self.broken:
            return None
        return ref - (~present).reshape(1, 2, 5).float()

    def bpp(self, *args):
        return .2


class Measure:
    def measure(self, frame, decoded, clean):
        return scores(clean, mse(frame.original, decoded).item(), .8)


def simulate(backend=None, names=("raster", "random")):
    design = Design("grace", "dev", 10, "2048", 1, ("clean", "erase", "EP4"), "smoke")
    meta = dict(design=asdict(design), strategies=names, protocol=VERSION,
                inputs=[dict(sample="movie", source_sha="123")])
    rows = list(evaluate_sample(design, [Strategy(n) for n in names], backend or Codec(15),
                                Measure(), Path("movie"), "123"))
    return meta, rows


def test_video_windows_and_pairing():
    meta, rows = simulate()
    assert len(rows) == 90
    report, matrix = summarize(meta, rows)
    assert report["failures"] == {"raster": 0, "random": 0}
    assert matrix[:, :, 0].min() == 100.
    assert matrix[:, :, 1].max() == 0.
    lost = [r["mse"] for r in rows if r["strategy"] == "raster" and r["channel"] == "erase"]
    assert lost == [float((i+.25)**2) for i in range(1, 6)] * 3
    _, swapped = simulate(names=("random", "raster"))
    fields = ("strategy", "frame", "channel", "events", "layout", "mask", "mse")
    assert sorted(tuple(r[k] for k in fields) for r in rows) == sorted(
        tuple(r[k] for k in fields) for r in swapped)
    for violation in [dict(events="0"*11), dict(selector_bytes=123), dict(trace="f"),
                      dict(psnr=0), dict(source_sha="0"), dict(mask="x")]:
        with pytest.raises(ValueError):
            summarize(meta, [dict(rows[0], **violation), *rows[1:]])


def test_failure_not_dropped():
    codec = Codec(15)
    codec.broken = True
    meta, rows = simulate(codec)
    report, matrix = summarize(meta, rows)
    assert not matrix.any()
    assert all(v == 45 for v in report["failures"].values())
    assert rows[0]["failure"] == "decoder_no_output"
    assert rows[1]["failure"] == "reference_unavailable"
    assert rows[5]["failure"] == "decoder_no_output"


def test_image_stream():
    d = Design("resicomp", "dev", 10, "0.0017", 12, ("EP4",), "diagnostic")
    seed = derive_seed(VERSION, "erasures", "dev", "foo", "EP4", 10)
    assert np.array_equal(np.vstack(traces(d, "foo", "EP4")), trace("EP4", seed, 12, 10))
    rows = list(evaluate_sample(d, [Strategy("qlds")], Codec(1), Measure(), Path("foo"), "foo"))
    assert len(rows) == 12 and all(len(x["events"]) == 10 for x in rows)


def test_cli_and_lock(tmp_path):
    assert parse(["--strategy", "public"])[1] == baselines.NAMES
    assert parse(["--strategy", "public", "--codec", "resicomp"])[1] == baselines.SPATIAL
    assert parse(["--strategy", "idea_042", "--mode", "smoke"])[0].limit == 1
    for bad in ("--strategy ../bad", "--strategy qlds,qlds", "--strategy grid --run-id ../a",
                "--strategy grid --limit 1", "--strategy grid --repeats 0",
                "--strategy grid --split test", "--strategy element_random --codec resicomp",
                "--strategy qlds --mode smoke --channels clean"):
        with pytest.raises(ValueError):
            parse(bad.split())
    assert len(module_hash()) == 64
    meta = dict(revision="rev", protocol="v1", design={"name": "d"}, strategies=("b", "c"),
                inputs=["s"], model_sha="sha", code_sha="src", strategy_shas={},
                environment_sha="env")
    lock = tmp_path / "lock.json"
    write_json(lock, meta)
    check_lock(lock, meta)
    with pytest.raises(ValueError):
        check_lock(lock, dict(meta, strategies=["foo"]))


def test_prepare_lock_without_inference(tmp_path, monkeypatch):
    import json
    from packetization.benchmark import freeze
    from packetization.benchmark.cli import lock_metadata
    chosen = [(tmp_path / "synthetic.mp4", "b" * 64)]
    monkeypatch.setattr(freeze, "samples", lambda *args: chosen)
    monkeypatch.setattr(freeze, "model_files", lambda *args: (None, "c" * 64))
    (tmp_path / "env.freeze").write_text("mock")
    rev = "a" * 40
    options = ["--split", "test", "--strategy", "grid"]
    lock = freeze.freeze(tmp_path, "10", rev, options)
    _, names, d = parse([*options, "--lock", str(lock)])
    expected = lock_metadata(tmp_path, rev, d, names, chosen, "c" * 64)
    check_lock(lock, expected)
    assert json.loads(lock.read_text())["inputs"][0]["sample"] == "synthetic.mp4"
    for key in expected:
        with pytest.raises(ValueError):
            check_lock(lock, {**expected, key: None})
    with pytest.raises(FileExistsError):
        freeze.freeze(tmp_path, "10", rev, options)
    for bad in [["--strategy", "public"], [*options, "--lock", "bad"],
                [*options, "--mode", "diagnostic"], [*options, "--limit", "1"]]:
        with pytest.raises(ValueError):
            freeze.freeze(tmp_path, "11", rev, bad)
    with pytest.raises(ValueError):
        parse(["--strategy", "public", "--lock", "irrelevant"])


def test_output_integrity(tmp_path):
    folder = allocate(tmp_path, "trial", "1")
    assert allocate(tmp_path, "trial", "2") != folder
    with pytest.raises(FileExistsError):
        allocate(tmp_path, "trial", "1")
    meta, rows = simulate()
    write_json(folder / "meta.json", meta)
    write_json(folder / "report.json", summarize(meta, rows)[0])
    with gzip.open(folder / "records.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_json(folder / "complete.json", dict(files={p.name: digest(p) for p in folder.iterdir()}))
    assert read_run(folder)[1]["n_rows"] == 90
    (folder / "report.json").write_text("{}")
    with pytest.raises(ValueError):
        read_run(folder)
