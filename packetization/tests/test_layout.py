import numpy as np
import pytest

from packetization.strategies import Spec, Strategy, baselines, validate, receive


@pytest.mark.parametrize("name", baselines.NAMES)
@pytest.mark.parametrize("k", [1, 4, 7, 10, 20])
def test_planes(name, k):
    spec = Spec(((3, 7, 11), (5, 11, 13)), k, 10, 0, "EP4")
    s = Strategy(name)
    pkt = s.packetize(spec, ())
    ids, header = pkt
    assert np.array_equal(np.bincount(ids), spec.sizes)
    assert not ids.flags.writeable
    assert receive(s, spec, pkt, np.ones(k, bool)).all()
    assert not receive(s, spec, pkt, np.zeros(k, bool)).any()
    surviving = np.arange(k) % 2 == 0
    assert np.array_equal(receive(s, spec, pkt, surviving), ids % 2 == 0)
    assert np.array_equal(s.restore_layout(spec, header, np.ones(k, bool))[0], ids)
    assert not s.restore_layout(spec, None, np.ones(k, bool))[1].any()


@pytest.mark.parametrize("name", baselines.SPATIAL)
def test_spatial_order(name):
    spec = Spec(((1, 4, 4),), 4, 2, 1, "iid10")
    ids, _ = Strategy(name).packetize(spec, ())
    if name == "grid":
        assert np.array_equal(ids.reshape(4, 4), np.tile([[0, 1], [2, 3]], (2, 2)))
    if name == "block":
        assert np.array_equal(ids.reshape(4, 4), np.kron([[0, 1], [2, 3]], np.ones((2, 2))))
    if name == "row":
        assert np.array_equal(ids.reshape(4, 4), np.tile(np.arange(4), (4, 1)))
    if name == "row_groups":
        assert np.array_equal(ids.reshape(4, 4), np.tile(np.arange(4), (4, 1)).T)
    if name == "fixed_random":
        assert np.array_equal(ids, np.random.default_rng(0).permutation(16) % 4)
    assert np.array_equal(np.bincount(ids), [4]*4)


@pytest.mark.parametrize("name", baselines.NAMES)
@pytest.mark.parametrize("packets", [4, 6])
def test_exhaustive_receipt_and_exact_positions(name, packets):
    spec = Spec(((2, 1, 2), (2, 1, 1)), packets, 17, 1, "EP4")
    strategy = Strategy(name)
    ids, selector = strategy.packetize(spec, ())
    capacity = [1, 2, 1, 2] if packets == 4 else [1] * 6
    assert [int((ids == i).sum()) for i in range(packets)] == capacity
    for bits in range(1 << packets):
        surviving = [i for i in range(packets) if bits & (1 << i)]
        events = np.array([i in surviving for i in range(packets)])
        present = receive(strategy, spec, (ids, selector), events)
        expected = [i for i, packet in enumerate(ids) if packet in surviving]
        assert np.flatnonzero(present).tolist() == expected
        restored, missing_header = strategy.restore_layout(spec, None, events)
        assert restored is None and not missing_header.any()


def test_grace_contiguous_controls():
    spec = Spec(((3, 2, 5), (5, 2, 7)), 4, 12, 1, "iid10")
    assert np.array_equal(baselines.layout("flat_block", spec), np.arange(100)//25)
    assert np.array_equal(baselines.layout("flat_interleave", spec), np.arange(100) % 4)


def test_invalid_and_distinct():
    with pytest.raises(ValueError):
        Spec(((1, 2, 2),), 5, 1, 0, "clean")
    spec = Spec(((12, 8, 12),), 6, 123, 0, "EP6")
    for bad in [np.zeros(spec.units, int), np.array([0]), np.ones(spec.units),
                np.full(spec.units, spec.packets), np.full(spec.units, -1)]:
        with pytest.raises(ValueError):
            validate(spec, bad)
    # With W divisible by K, flattened CHW index modulo K equals column modulo K.
    assert np.array_equal(baselines.layout("row", spec), baselines.layout("flat_interleave", spec))
    assert len({baselines.layout(n, spec).tobytes() for n in baselines.NAMES}) == len(baselines.NAMES)-1
    for planes in (((12, 8, 13),), ((12, 8, 12), (5, 4, 7))):
        distinct = Spec(planes, 6, 123, 0, "EP6")
        assert len({baselines.layout(n, distinct).tobytes() for n in baselines.NAMES}) == len(baselines.NAMES)
    with pytest.raises(ValueError):
        Strategy("../anything")


def test_sender_receiver_consistency():
    spec = Spec(((1, 4, 4),), 4, 2, 1, "iid10")
    s = Strategy("grid")
    ids, _ = s.packetize(spec, ())
    with pytest.raises(ValueError):
        receive(s, spec, (ids[::-1], b""), np.ones(4, bool))
    with pytest.raises(ValueError):
        s.restore_layout(spec, b"", np.ones(3, bool))
