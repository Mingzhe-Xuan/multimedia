from dataclasses import replace
import json
import numpy as np
import pytest

from packetization_studies import audit as a


def test_window_can_only_switch_at_reference_reset():
    y = np.zeros((2, 2, 1, 1, 10), bool)
    y[0, ..., :5] = True
    y[1, ..., 5:] = True
    r = a.recompute(y)
    assert r["window"] == 100 and r["trace"] == 50
    y.fill(False)
    y[0, ..., ::2] = True
    y[1, ..., 1::2] = True
    assert y.any(0).all()
    assert a.recompute(y)["window"] == 60


def test_channel_selector_excludes_the_held_source():
    y = np.zeros((2, 2, 1, 1, 5), bool)
    y[0, 0] = y[1, 1] = True
    r = a.recompute(y)
    assert r["source"] == r["trace"] == 100
    assert r["channel"] == 50 and r["channel_leave_one_source_out"] == 0
    with pytest.raises(ValueError):
        a.recompute(y[:, :1])


def example(tmp_path):
    labels = a.DEV[:4]
    shape = (len(a.NAMES), 4, 4, 3, 15)
    y = np.ones(shape, dtype=bool)
    y[0, 0, 0, 0, 0] = False
    x = dict(passed=y, mse=np.where(y, 1., np.nan), clean_mse=np.full(shape[1:], 0.5),
             events=np.ones(shape[1:], dtype=np.uint64), bpp=np.ones(shape),
             methods=np.asarray(a.NAMES), samples=np.asarray(labels), channels=np.asarray(a.DIAGNOSTIC))
    info = dict(design=dict(run="diagnostic", packets=10, model="2048", codec="grace",
                            repeats=3, channels=a.DIAGNOSTIC, split="dev"),
                methods=a.NAMES, sources=[dict(sample=s) for s in labels], rows=y.size,
                code_sha=a.CORE, protocol="v1", environment_sha="env", model_sha="model",
                upstream="official", oracle=a.recompute(y), score=a.per_method(y),
                failures={k: int((~v).sum()) for k, v in zip(a.NAMES, y)})
    return info, x


def save(tmp_path, meta, arrays):
    filename = tmp_path / "matrix.npz"
    np.savez(filename, **arrays)
    meta["matrix_sha256"] = a.digest(filename)
    (tmp_path / "results.json").write_text(json.dumps(meta))


@pytest.mark.parametrize("problem", ["split", "method", "source", "size", "shape", "channel",
                                      "mse", "failure", "digest", "oracle"])
def test_reject_malformed_report(tmp_path, problem):
    info, x = example(tmp_path)
    if problem == "split":
        info["design"]["split"] = "test"
    if problem == "method":
        info["methods"] = ["candidate"]
    if problem == "source":
        info["sources"][0]["sample"] = "video-4.mp4"
    if problem == "size":
        info["rows"] -= 1
    if problem == "shape":
        x["passed"] = x["passed"][:, :-1]
    if problem == "channel":
        x["channels"] = x["channels"][::-1]
    if problem == "mse":
        x["mse"].flat[0] = 0.5
    if problem == "failure":
        info["failures"][a.NAMES[0]] = 0
    if problem == "oracle":
        info["oracle"]["trace"] = 99.
    save(tmp_path, info, x)
    if problem == "digest":
        with (tmp_path / "matrix.npz").open("ab") as f:
            f.write(b"altered")
    with pytest.raises(ValueError):
        a.load(tmp_path)


def test_pairing_and_failure_denominator(tmp_path):
    save(tmp_path, *example(tmp_path))
    r = a.load(tmp_path)
    r.compare_channels(r, a.DIAGNOSTIC)
    stats = a.summarize(r)
    assert stats["n"] == 720
    assert stats["paired"][a.NAMES[0]] == [0, 1]
    for field in ("clean", "mse", "bpp", "events"):
        other = replace(r, **{field: getattr(r, field) + 1})
        with pytest.raises(ValueError):
            r.compare_channels(other, a.DIAGNOSTIC)
    lower = replace(r, clean=r.clean+1,
                    info=dict(r.info, design=dict(r.design, model="512")))
    r.compare_channels(lower, a.DIAGNOSTIC)
    with pytest.raises(ValueError, match="different reception"):
        r.compare_channels(replace(lower, events=r.events+1), a.DIAGNOSTIC)


def test_complete_grid_and_predefined_strata(tmp_path, monkeypatch):
    source = tmp_path / "sources.json"
    groups = dict(low=a.DEV[:12], high=a.DEV[12:])
    source.write_text(json.dumps(dict(flags=[], pairs=1830,
                                      development_groups=dict(spatial=groups, temporal=groups))))
    monkeypatch.setattr(a, "IDENTITY", a.digest(source))

    def make(model, packets, channels):
        primary = channels == a.PRIMARY
        subset = a.DEV if primary else a.DEV[:4]
        shape = len(a.NAMES), len(subset), len(channels), 3, 15
        info = dict(environment_sha="env", model_sha="model", upstream="repo",
                    sources=subset, code_sha=a.CORE, protocol="v1", matrix_sha256="matrix",
                    design=dict(model=model, packets=packets, channels=channels,
                                run="primary" if primary else "diagnostic"))
        return a.Run(info, np.ones(shape, bool), np.ones(shape), np.ones(shape[1:]),
                     np.ones(shape[1:], dtype=np.uint64), np.full(shape, float(model)))

    main = make("2048", 10, a.PRIMARY)
    diag = [make(m, k, a.DIAGNOSTIC) for m in ("2048", "512") for k in (4, 10, 20)]
    diag.append(make("2048", 10, a.INIT))
    summary = a.audit(main, diag, source)
    assert summary["primary"]["n"] == 10125
    assert summary["groups"]["temporal_high"]["n"] == 13 * 9 * 45
    assert len(summary["diagnostics"]) == 7
    with pytest.raises(ValueError, match="missing"):
        a.audit(main, diag[:-1], source)
    diag[-1].mse[0, 0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="repeated outcomes"):
        a.audit(main, diag, source)
    source.write_text("{}")
    with pytest.raises(ValueError, match="source audit"):
        a.audit(main, diag, source)
