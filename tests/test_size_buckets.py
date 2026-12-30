"""Tests for padding GPU passes to a few working sizes (MPS compiles anew for every new size)."""

import statistics
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import projection_gpu  # noqa: E402
from src.projection_gpu import TorchProjector, _padded, available_gpu_devices  # noqa: E402

DEVICES = ["cpu", *available_gpu_devices()]
SHAPE = (90, 80, 70)


def random_plane(rng, low=1.0, high=130.0):
    """A valid triangle or trapezoid at any angle, partly outside the volume, with sides that are not whole numbers."""
    v, u = rng.normal(size=(2, 3))
    v /= np.linalg.norm(v)
    u -= (u @ v) * v
    u /= np.linalg.norm(u)
    centre, height, base = rng.uniform(0, 80, 3), rng.uniform(low, high), rng.uniform(low, high) / 2
    top = base * rng.choice([0, rng.uniform(0.1, 1)])
    above, below = centre + v * height / 2, centre - v * height / 2
    return above - top * u, above + top * u, below - base * u, below + base * u


def rectangle(height, width):
    return tuple(np.array(p, dtype=float) for p in ([2, 2, 30], [2, 2 + width, 30], [2 + height, 2, 30],
                                                    [2 + height, 2 + width, 30]))


def projector(device, mode, pad):
    volume = np.random.default_rng(0).integers(0, 256, SHAPE, dtype=np.uint8)
    p = TorchProjector(volume, device, mode)
    p._pad_sizes = pad
    return p


def test_padded_sizes_are_few_and_at_most_a_quarter_larger():
    sizes = [_padded(n) for n in range(1, 4097)]
    assert all(n <= size < 1.25 * n for n, size in enumerate(sizes, 1))
    assert sizes == sorted(sizes) and all(_padded(size) == size for size in sizes)
    assert len(set(sizes)) <= 4 * 12 + 1


def test_padding_is_on_for_mps_only():
    volume = np.zeros((4, 4, 4), dtype=np.uint8)
    assert {d: TorchProjector(volume, d)._pad_sizes for d in DEVICES} == {d: d == "mps" for d in DEVICES}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["nearest", "trilinear"])
@pytest.mark.parametrize("batch", [1, 7])
def test_padding_does_not_change_a_single_byte(device, mode, batch):
    rng = np.random.default_rng(batch)
    planes = [random_plane(rng) for _ in range(84)]
    # around a bucket edge, one pixel wide, and already aligned
    planes += [rectangle(h, w) for h, w in ((63, 65), (64, 64), (65, 63), (1, 97), (97, 1), (1, 1), (41, 57))]
    padded, plain = projector(device, mode, True), projector(device, mode, False)
    for start in range(0, len(planes), batch):
        part = planes[start:start + batch]
        for a, b in zip(padded.project_batch(part), plain.project_batch(part)):
            assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("mode", ["nearest", "trilinear"])
def test_new_image_sizes_reuse_a_few_working_sizes(monkeypatch, mode):
    """Deterministic form of the speed check: how many different tensor sizes does the engine create?"""
    grids, outputs = set(), set()
    p = projector("cpu", mode, True)
    sample, zeros = getattr(p, f"_sample_{mode}"), torch.zeros

    def spy_sample(pos):
        grids.add(tuple(pos.shape))
        return sample(pos)

    def spy_zeros(*size, **options):
        outputs.add(size)
        return zeros(*size, **options)

    monkeypatch.setattr(p, f"_sample_{mode}", spy_sample)
    monkeypatch.setattr(projection_gpu.torch, "zeros", spy_zeros)
    for i in range(60):   # 60 different sizes, as while dragging a point
        assert p.project(*rectangle(65 + i, 66 + i)).shape == (65 + i, 66 + i)
    assert len(grids) <= 8 and len(outputs) <= 10


@pytest.mark.skipif("mps" not in DEVICES, reason="needs an Apple GPU")
def test_new_image_sizes_are_as_fast_as_known_ones():
    p = projector("mps", "trilinear", True)

    def milliseconds(planes):
        times = []
        for plane in planes:
            start = time.perf_counter()
            p.project(*plane)
            times.append((time.perf_counter() - start) * 1e3)
        return statistics.median(times)

    new = [rectangle(131 + i, 137 + 2 * i) for i in range(30)]   # sizes no other test uses
    p.project(*rectangle(131, 137))
    first, again = milliseconds(new), milliseconds(new)
    assert first < 3 * again + 3   # without padding: about 17 ms against 2 ms
