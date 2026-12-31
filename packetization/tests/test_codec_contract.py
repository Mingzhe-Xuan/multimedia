from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packetization.codecs import check_parameters, Frame
from packetization.codecs.grace import VideoCodec, driver_directory, load_driver, planes
from packetization.codecs.resicomp import ImageCodec, padding
from packetization.metrics.quality import mse


def test_tensor_geometry():
    assert padding(65, 64) == (0, 0, 31, 32)
    assert padding(128, 128) == (0, 0, 0, 0)
    assert padding(63, 21) == (21, 22, 0, 1)
    assert mse(torch.zeros((3, 4, 5)), torch.ones(3, 4, 5)).item() == 1.
    with pytest.raises(ValueError):
        mse(torch.zeros(3, 4, 5), torch.zeros(3, 1, 5))
    layer = torch.nn.Linear(2, 4)
    assert check_parameters(layer, layer.state_dict()) == 2
    with pytest.raises(RuntimeError):
        check_parameters(layer, {})
    with pytest.raises(RuntimeError):
        check_parameters(layer, {**layer.state_dict(), "weight": torch.ones(4, 2)})


def test_driver_directory(tmp_path, monkeypatch):
    cwd = Path.cwd()
    links = {}
    def emulate_symlink(path, target, target_is_directory):
        assert target_is_directory
        links[path.name] = target
        path.mkdir()
    monkeypatch.setattr(Path, "symlink_to", emulate_symlink)
    with pytest.raises(RuntimeError, match="driver failed"):
        with driver_directory(tmp_path / "repo", tmp_path / "assets"):
            assert Path.cwd() != cwd and Path("libs").is_dir() and Path("models").is_dir()
            assert links == {"libs": tmp_path / "repo/libs", "models": tmp_path / "assets/models"}
            raise RuntimeError("driver failed")
    assert Path.cwd() == cwd


def test_driver_selection(tmp_path):
    p = tmp_path / "driver.py"
    p.write_text("x = 1\nmodels = init_ae_model()\nrun_one_file('unused')\n")
    assert load_driver(p).x == 1
    p.write_text("x = 2")
    with pytest.raises(RuntimeError):
        load_driver(p)


def test_bpg_probe_detects_invalid_streams():
    from packetization.codecs.probe import check_bpg_driver
    sizes = [(4, 8)]
    good = SimpleNamespace(bpg_encode=lambda x: (b"123", *x.shape[1:], 3))
    check_bpg_driver(good, sizes)
    bad = SimpleNamespace(bpg_encode=lambda x: (b"123", *x.shape[1:], 2))
    with pytest.raises(RuntimeError, match="invalid upstream"):
        check_bpg_driver(bad, sizes)
    streams = iter((b"123", b"456"))
    different = SimpleNamespace(bpg_encode=lambda x: (next(streams), *x.shape[1:], 3))
    with pytest.raises(RuntimeError, match="encodes differ"):
        check_bpg_driver(different, sizes)
    with pytest.raises(RuntimeError, match="refresh differs"):
        check_bpg_driver(good, [(128, 128)])


def test_image_missing_inputs_never_visible():
    class Model:
        def forward_with_given_mask(self, received, mask):
            assert torch.all(received[mask == 0] == 0)
            return [torch.full_like(received, -1.)]

    codec = ImageCodec.__new__(ImageCodec)
    codec.net = SimpleNamespace(mim=Model(), g_s=lambda a: a)
    frame = Frame(None, None, torch.ones(1, 2, 2, 2), (), ())
    out = codec.decode(frame, torch.tensor([True, False, False, True]), False, None)
    assert torch.equal(out, torch.tensor([[[1, -1], [-1, 1]]]*2))


def test_grace_intra_refresh_and_isolation():
    class Model:
        def update_reference(self, ref):
            self.ref = ref

        def decode_frame(self, code):
            return (self.ref, code.code, code.ipart)
    codec = VideoCodec.__new__(VideoCodec)
    codec.model = Model()
    code = SimpleNamespace(shapex=(1, 2, 2, 2), shapey=(1, 2, 1, 1),
                           code=torch.arange(1, 11), ipart="patch")
    arrays, shapes = planes(code)
    assert shapes == ((2, 2, 2), (2, 1, 1))
    assert np.array_equal(np.concatenate([a.ravel() for a in arrays]), np.arange(1, 11))
    frame = Frame(None, None, code, arrays, shapes)
    ref, data, patch = codec.decode(frame, torch.zeros(10, dtype=torch.bool), False, "ref")
    assert ref == "ref" and patch is None and not torch.any(data)
    ref, data, patch = codec.decode(frame, torch.ones(10, dtype=torch.bool), True, "prev")
    assert ref == "prev" and patch == "patch" and torch.equal(data, torch.arange(1, 11))
    with pytest.raises(ValueError):
        codec.decode(frame, torch.ones(9, dtype=torch.bool), True, "prev")


def test_native_instability_does_not_pass_as_codec_reproduction():
    clip = VideoCodec.__new__(VideoCodec)
    clip.model = clip.clean = clip.codes = None
    for values, message in (([[torch.zeros(1)] * 4], "incomplete"),
                            ([[torch.zeros(1)] * 5, [torch.tensor([.00048828125])] * 5], "repeated")):
        sequence = iter(values)
        clip.driver = SimpleNamespace(decode_with_loss=lambda *args: next(sequence))
        with pytest.raises(RuntimeError, match=message):
            clip.audit()
