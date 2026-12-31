"""No generated strategy may require an edit to the common strategy registry."""
import json
import subprocess
import sys

import numpy as np
import pytest

import packetization.strategies as public
from packetization.benchmark import evaluate_sample
from packetization.benchmark.cli import parse
from packetization.benchmark.report import summarize
from test_runner import Codec, Measure


@pytest.fixture
def plugin(monkeypatch, tmp_path):
    package = tmp_path / "idea_000"
    package.mkdir()
    # This test fixture only switches between existing baselines, using the
    # public metadata and a header that occupies the exact maximum budget.
    (package / "__init__.py").write_text("""
from packetization.strategies import baselines

def select(spec, planes, history):
    assert len(history) + 1 == spec.frame
    planes[0][...] = 55
    return bytes([spec.frame % 2]) + bytes(15)

def layout(spec, header):
    if len(header) != 16 or header[0] not in (0, 1):
        raise ValueError("invalid fixture header")
    return baselines.layout(("raster", "grid")[header[0]], spec)
""")
    monkeypatch.setattr(public, "__path__", [str(tmp_path), *public.__path__])
    try:
        yield public.Strategy("idea_000")
    finally:
        sys.modules.pop("packetization.strategies.idea_000", None)


def test_only_strategy_changes(plugin, tmp_path):
    original = public.Strategy("grid")
    reports = []
    for implementation in (original, plugin):
        _, methods, design = parse(["--strategy", implementation.name, "--mode", "smoke"])
        assert methods == (implementation.name,)
        codec = Codec(15)
        path = tmp_path / "input"
        rows = list(evaluate_sample(design, [implementation], codec, Measure(), path, "input"))
        assert not codec.initial.any()
        assert {r["selector_bytes"] for r in rows} == ({160} if implementation.impl else {0})
        assert {r["reserved_bytes"] for r in rows} == {160}
        meta = dict(design=vars(design), strategies=methods, protocol="v1",
                    inputs=[dict(sample=path.name, source_sha="input")])
        assert summarize(meta, rows)[0]["n_rows"] == 90
        reports.append(rows)
    assert [r["trace"] for r in reports[0]] == [r["trace"] for r in reports[1]]
    for a, b in zip(*reports):
        if a["frame"] % 2:
            assert a["layout"] == b["layout"]


def test_header_only_in_another_process(plugin, tmp_path):
    spec = public.Spec(((1, 4, 4),), 4, 2, 1, "iid20")
    array = np.zeros((2, 4, 4))
    ids, header = plugin.packetize(spec, [array])
    assert not array.any()
    keep = np.array([True, False, True, True])
    assert np.array_equal(public.receive(plugin, spec, (ids, header), keep), keep[ids])
    assert not plugin.restore_layout(spec, None, keep)[1].any()
    with pytest.raises(ValueError):
        public.receive(plugin, spec, (ids, bytes(16)), keep)
    code = """
import json,sys
import packetization.strategies as p
p.__path__.insert(0,sys.argv[1])
s = p.Spec(((1,4,4),),4,2,1,'iid20')
t = p.Strategy("idea_000")
out, mask = t.restore_layout(s, bytes.fromhex(sys.argv[2]), [True,False,True,True])
print(json.dumps((out.tolist(), mask.tolist())))
"""
    output = subprocess.check_output([sys.executable, "-c", code, str(tmp_path), header.hex()])
    restored, mask = json.loads(output)
    assert np.array_equal(restored, ids) and np.array_equal(mask, keep[ids])


@pytest.mark.parametrize("header", [bytes(17), "not-bytes", bytearray(1), None])
def test_invalid_selector(plugin, header, monkeypatch):
    monkeypatch.setattr(plugin.impl, "select", lambda *args: header)
    spec = public.Spec(((1, 4, 4),), 4, 2, 1, "EP1")
    with pytest.raises(ValueError, match="side information"):
        plugin.packetize(spec, ())
