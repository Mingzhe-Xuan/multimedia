import pytest

from packetization_studies import preflight


def test_weights_and_guard(tmp_path, monkeypatch):
    f = tmp_path / "weights"
    f.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checkpoint"):
        preflight.check_weights(f, f)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(SystemExit):
        preflight.main()


def test_compare():
    good = {"lpips": .5, "mse": .1}
    clean = {"lpips": 0.}
    base = {"lpips": None, "mse": .1}
    preflight.compare(clean, good, base, [good])
    for invalid in ({"lpips": 0., "mse": .1}, {"lpips": float("nan"), "mse": .1},
                    {"lpips": float("inf"), "mse": .1}, {"lpips": .5, "mse": .2}):
        with pytest.raises(ValueError):
            preflight.compare(clean, invalid, base, [invalid])
    with pytest.raises(ValueError, match="unstable"):
        preflight.compare(clean, good, base, [clean])
