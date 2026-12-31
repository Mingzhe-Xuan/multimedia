import numpy as np
import pytest

from packetization.benchmark.plan import mask_id
from . import aligned, load_controls
from .quota import verify


def dataset():
    x = dict(methods=np.array(["quota"]), channels=np.array(["iid10", "iid30"]),
             samples=np.array(["sample"]), passed=np.ones((1, 1, 2, 1, 1), dtype=bool),
             mse=np.full((1, 1, 2, 1, 1), .03), clean=np.array([[.02]]),
             bpp=np.array([[.1]]), events=np.ones((1, 2, 1, 1, 11), dtype=bool),
             layout_sha=np.array([[["sha"]]]), header=np.array([[[""]]]))
    rows = [dict(strategy="idea_901", channel=channel, sample="sample", frame=1, repeat=0,
                 failure=None, header="", bpp=.1, layout="sha", clean_mse=.02, mse=.03,
                 passed=True, events="1"*11, mask=mask_id("sha", "1"*11)) for channel in x["channels"]]
    return rows, x


@pytest.mark.parametrize("key,value", [
    ("mask", "wrong"), ("layout", "wrong"), ("events", "0"*11), ("sample", "unpaired"),
    ("mse", .031), ("clean_mse", .019), ("bpp", .11), ("passed", False), ("header", "a0"),
    ("frame", 0), ("failure", "lost")])
def test_quota_replay_rejects_corrupt_or_unpaired_records(key, value):
    rows, x = dataset()
    assert verify(rows, x)["matched_decodes"] == 2
    rows[0][key] = value
    with pytest.raises(ValueError):
        verify(rows, x)


def test_completeness_and_splits(tmp_path):
    rows, x = dataset()
    for wrong in (rows[:1], rows + rows, []):
        with pytest.raises(ValueError):
            verify(wrong, x)
    with pytest.raises(ValueError):
        load_controls(tmp_path, "outside")
    meta = dict(design={"split": "test"}, model_sha="a", code_sha="b", environment_sha="c",
                protocol="v1", inputs=["s"], upstream="d")
    with pytest.raises(ValueError):
        aligned(meta, meta)
    meta["design"]["split"] = "dev"
    aligned(meta, meta)
    with pytest.raises(ValueError):
        aligned(meta, {**meta, "inputs": ["t"]})
