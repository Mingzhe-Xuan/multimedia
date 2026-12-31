import gzip
import json

import numpy as np
import pytest

from packetization.analysis import audit_layout, combine, compare
from packetization.benchmark.cli import module_hash
from packetization.benchmark.report import summarize, write_json
from packetization.datasets import digest
from packetization.metrics import Panel
from packetization.strategies import baselines
from test_runner import simulate


def test_module_hash_tracks_native_code_and_isolates_plugins(tmp_path, monkeypatch):
    from packetization.benchmark import cli
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "benchmark/cli.py"))
    root = tmp_path / "slurm"
    root.mkdir()
    native = root / "x265_cpus.c"
    native.write_text("original")
    before = module_hash()
    native.write_text("new version")
    assert module_hash() != before
    rule = tmp_path / "strategies/idea_123"
    rule.mkdir(parents=True)
    before = module_hash()
    (rule / "settings.json").write_text("{}")
    key = module_hash("idea_123")
    (rule / "settings.json").write_text('{"key": 1}')
    assert key != module_hash("idea_123") and before == module_hash()


def completed(tmp_path, job, names=("grid",), change=None):
    dest = tmp_path / f"r-{job}"
    dest.mkdir()
    meta, rows = simulate(names=names)
    meta.update(job=job, revision="frozen", strategy_shas={}, model_sha="m", environment_sha="env",
                code_sha=module_hash(), gpu="abc", upstream="g", torch="version")
    if change:
        change(meta, rows)
    write_json(dest / "meta.json", meta)
    write_json(dest / "report.json", summarize(meta, rows)[0])
    with gzip.open(dest / "records.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_json(dest / "complete.json", dict(files={p.name: digest(p) for p in dest.iterdir()},
                                           job=job, revision="frozen", seconds=1, audit={}))
    return dest


def test_fresh_receiver_and_exact_repeats(tmp_path):
    base = completed(tmp_path, "1")
    same = completed(tmp_path, "2", change=lambda m, rs: rs[0].update(selection_ms=777.))
    other = completed(tmp_path, "3", names=("random",))
    p, arrays, report = combine([base, same, other])
    assert p.methods == ("grid", "random") and report["rows"] == 90
    assert arrays["passed"].shape == (2, 1, 3, 1, 15)
    assert report["repeats_verified"]["grid"] == ["2"]
    assert arrays["events"][0, 0, 0, 0] == 2047
    with pytest.raises(ValueError):
        combine([base, base])
    with pytest.raises(ValueError):
        compare(p, arrays, report, "random")


def test_cross_job_rejection(tmp_path):
    base = completed(tmp_path, "0")
    for j, modify in enumerate((
            lambda m, rs: m.update(environment_sha="different"),
            lambda m, rs: rs[0].update(public_seed=1),
            lambda m, rs: rs[0].update(ssim=.123),
            lambda m, rs: m.update(model_sha="different"),
            lambda m, rs: m.update(code_sha="different")), 1):
        bad = completed(tmp_path, str(j), change=modify)
        with pytest.raises(ValueError):
            combine([base, bad])
    row = simulate()[1][0]
    with pytest.raises(ValueError):
        audit_layout(dict(row, layout="bad"), 10)


def test_all_opponents_and_scope():
    p = Panel((*baselines.NAMES, "idea_999"), (1, 2, 3), ("x", "y"), 1, 1)
    data = np.zeros((len(p.methods), 3, 2, 1, 1), bool)
    data[0, :, 1] = True
    data[-1, :, 0] = True
    report = compare(p, {"passed": data}, {"design": {"codec": "grace"}},
                     "idea_999", scope=["x"])
    assert report["comparison"]["delta_pp"] == 100.
    assert report["out_of_scope"]["delta_pp"] == -100.
    assert report["baselines_only"]["winner"] == p.methods[0]
