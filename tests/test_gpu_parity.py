"""CPU (Numba) vs. PyTorch parity and trilinear interpolation tests.

Every torch test runs on the torch CPU device (float64, always available) and
on each GPU found on the machine (``mps`` and/or ``cuda``).  On float64
devices nearest-neighbour output must match the Numba kernel bit for bit; on
MPS (float32 only) a tiny fraction of ``.5``-tie samples may round differently.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import projection_gpu as pg  # noqa: E402
from src.projection_cpu import project_plane_kernel  # noqa: E402
from src.projection_gpu import Projector, TorchProjector, select_device  # noqa: E402

DEVICES = ["cpu"] + pg.available_gpu_devices()
FLOAT32_DEVICES = {"mps"}
# Fraction of pixels allowed to differ on float32 devices.  Real datasets stay
# below 1e-4; the adversarial "half_offset_rows" plane reaches ~2e-3.
MPS_MAX_MISMATCH = 5e-3

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _p(*xyz):
    return np.array(xyz, dtype=np.float64)


PLANES = {
    "axis_aligned_3pt": (_p(2, 2, 10), _p(2, 2, 10), _p(30, 2, 10), _p(2, 30, 10)),
    "oblique_3pt": (_p(3.3, 4.1, 2.7), _p(3.3, 4.1, 2.7), _p(28.9, 9.4, 30.2), _p(6.2, 40.8, 25.5)),
    "rectangle_4pt": (_p(1, 1, 5), _p(1, 40, 5), _p(35, 1, 5), _p(35, 40, 5)),
    "trapezoid_4pt": (_p(10, 15, 3), _p(10, 25, 3), _p(30, 5, 20), _p(30, 35, 20)),
    "partly_outside": (_p(-10, -5, 8), _p(-10, -5, 8), _p(60, 10, 8), _p(-5, 70, 30)),
    "fully_outside": (_p(500, 500, 500), _p(500, 500, 500), _p(520, 500, 500), _p(500, 520, 500)),
    # From data/head.csv: rows alternate between a 0 and an exact .5 column
    # offset, so two samples round to the same column (last one must win).
    "half_offset_rows": (
        _p(41.16764732, 74.15394919, 42.11867422),
        _p(41.16764732, 74.15394919, 42.11867422),
        _p(170.66617634, 119.35386361, 158.6823852),
        _p(170.66617634, 188.9921872, -7.30105942),
    ),
}

DEGENERATE_PLANES = {
    "zero_height": (_p(5, 5, 5), _p(5, 5, 5), _p(5, 5, 5), _p(10, 10, 10)),
    "zero_width": (_p(0, 0, 0), _p(0, 0, 0), _p(9, 0, 0), _p(9, 0, 0)),
}


@pytest.fixture(scope="module")
def random_volume():
    rng = np.random.default_rng(1234)
    return rng.integers(0, 256, size=(180, 200, 170), dtype=np.uint8)


def _mismatch_fraction(a, b):
    return float(np.count_nonzero(a != b)) / a.size


def _assert_nearest_parity(device, expected, actual):
    assert actual.shape == expected.shape
    assert actual.dtype == np.float32
    if device in FLOAT32_DEVICES:
        assert _mismatch_fraction(expected, actual) <= MPS_MAX_MISMATCH
    else:
        np.testing.assert_array_equal(actual, expected)


# --------------------------------------------------------------------------- devices
def test_select_device_auto_prefers_gpu():
    gpus = pg.available_gpu_devices()
    assert select_device("auto") == (gpus[0] if gpus else "cpu")
    assert select_device(None) == select_device("auto")


def test_select_device_cpu_and_invalid():
    assert select_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        select_device("tpu")


def test_select_device_gpu_without_gpu_raises():
    if pg.available_gpu_devices():
        assert select_device("gpu") in ("mps", "cuda")
    else:
        with pytest.raises(RuntimeError):
            select_device("gpu")


def test_mps_priority_over_cuda(monkeypatch):
    monkeypatch.setattr(pg, "available_gpu_devices", lambda: ["mps", "cuda"])
    assert select_device("auto") == "mps"
    monkeypatch.setattr(pg, "available_gpu_devices", lambda: [])
    assert select_device("auto") == "cpu"


@pytest.mark.parametrize("device", DEVICES)
def test_round_half_even_matches_python_round(device):
    values = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 0.49, 0.51, 7.0, -3.2, 128.5]
    t = torch.tensor(values, dtype=torch.float32, device=device)
    assert pg._round_half_even(t).cpu().tolist() == [float(round(v)) for v in values]


# --------------------------------------------------------------------------- nearest parity
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("plane_name", sorted(PLANES))
def test_nearest_parity_with_numba(random_volume, device, plane_name):
    plane = PLANES[plane_name]
    expected = project_plane_kernel(random_volume, *plane)
    actual = TorchProjector(random_volume, device=device).project(*plane)
    _assert_nearest_parity(device, expected, actual)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", pg.INTERPOLATION_MODES)
@pytest.mark.parametrize("plane_name", sorted(DEGENERATE_PLANES))
def test_degenerate_planes_return_fallback(random_volume, device, interpolation, plane_name):
    out = TorchProjector(random_volume, device=device, interpolation=interpolation).project(
        *DEGENERATE_PLANES[plane_name]
    )
    assert out.shape == (10, 10)
    assert out.dtype == np.float32
    assert np.all(out == 0)


@pytest.mark.parametrize("device", DEVICES)
def test_random_planes_parity(device):
    rng = np.random.default_rng(7)
    volume = rng.integers(0, 256, size=(48, 40, 36), dtype=np.uint8)
    projector = TorchProjector(volume, device=device)
    for _ in range(25):
        a = rng.uniform(-5, 45, 3)
        b = rng.uniform(-5, 45, 3)
        c = rng.uniform(-5, 45, 3)
        expected = project_plane_kernel(volume, a, a.copy(), b, c)
        _assert_nearest_parity(device, expected, projector.project(a, a.copy(), b, c))


def test_projector_cpu_nearest_uses_numba(random_volume):
    projector = Projector(random_volume, backend="cpu", interpolation="nearest")
    assert projector.engine == "numba"
    plane = PLANES["oblique_3pt"]
    np.testing.assert_array_equal(projector.project(*plane), project_plane_kernel(random_volume, *plane))


def test_projector_cpu_trilinear_uses_torch(random_volume):
    projector = Projector(random_volume, backend="cpu", interpolation="trilinear")
    assert projector.engine == "torch"
    assert projector.device_name == "cpu"


def test_projector_rejects_unknown_interpolation(random_volume):
    with pytest.raises(ValueError):
        Projector(random_volume, interpolation="cubic")


@pytest.mark.parametrize("device", DEVICES)
def test_project_plane_gpu_wrapper(random_volume, device):
    plane = PLANES["axis_aligned_3pt"]
    out = pg.project_plane_gpu(random_volume, *plane, interpolation="nearest", device=device)
    _assert_nearest_parity(device, project_plane_kernel(random_volume, *plane), out)


# --------------------------------------------------------------------------- trilinear
def _linear_volume(shape=(40, 44, 36)):
    x, y, z = np.meshgrid(*(np.arange(s, dtype=np.float32) for s in shape), indexing="ij")
    return (2.0 * x + 3.0 * y + 5.0 * z + 1.0).astype(np.float32)


@pytest.mark.parametrize("device", DEVICES)
def test_trilinear_is_exact_on_linear_field(device):
    # Rectangle plane: pixel E[y, x] samples point (x0 + y + 1, y0 + x, z0).
    volume = _linear_volume()
    x0, y0, z0, h, w = 3.25, 4.6, 7.3, 20, 25
    a1, a2 = _p(x0, y0, z0), _p(x0, y0 + w, z0)
    b, c = _p(x0 + h, y0, z0), _p(x0 + h, y0 + w, z0)
    out = TorchProjector(volume, device=device, interpolation="trilinear").project(a1, a2, b, c)
    assert out.shape == (h, w)
    ys, xs = np.mgrid[0:h, 0:w]
    expected = 2.0 * (x0 + ys + 1) + 3.0 * (y0 + xs) + 5.0 * z0 + 1.0
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_trilinear_differs_from_nearest_off_grid(device):
    volume = _linear_volume()
    plane = (_p(3.25, 4.6, 7.3), _p(3.25, 29.6, 7.3), _p(23.25, 4.6, 7.3), _p(23.25, 29.6, 7.3))
    nearest = TorchProjector(volume, device=device, interpolation="nearest").project(*plane)
    trilinear = TorchProjector(volume, device=device, interpolation="trilinear").project(*plane)
    assert np.abs(trilinear - nearest).max() > 0.5


@pytest.mark.parametrize("device", DEVICES)
def test_trilinear_equals_nearest_on_integer_grid(random_volume, device):
    # Axis-aligned rectangle with integer corners: every sample is on a voxel centre.
    plane = PLANES["rectangle_4pt"]
    nearest = project_plane_kernel(random_volume, *plane)
    trilinear = TorchProjector(random_volume, device=device, interpolation="trilinear").project(*plane)
    # grid_sample normalises coordinates in float32 -> ~1e-3 grey-level noise.
    np.testing.assert_allclose(trilinear, nearest, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_trilinear_outside_volume_is_zero(random_volume, device):
    out = TorchProjector(random_volume, device=device, interpolation="trilinear").project(
        *PLANES["fully_outside"]
    )
    assert np.all(out == 0)


@pytest.mark.parametrize("device", DEVICES)
def test_trilinear_is_bounded_by_volume_range(random_volume, device):
    out = TorchProjector(random_volume, device=device, interpolation="trilinear").project(
        *PLANES["oblique_3pt"]
    )
    assert out.min() >= 0.0
    assert out.max() <= 255.0 + 1e-3


def test_trilinear_gather_matches_grid_sample(random_volume):
    """The manual 8-corner path (used on MPS) must agree with grid_sample."""
    projector = TorchProjector(random_volume, device="cpu", interpolation="trilinear")
    for name in ("oblique_3pt", "trapezoid_4pt", "partly_outside"):
        projector._use_grid_sample = True
        via_grid_sample = projector.project(*PLANES[name])
        projector._use_grid_sample = False
        via_gather = projector.project(*PLANES[name])
        np.testing.assert_allclose(via_gather, via_grid_sample, atol=1e-2)


# --------------------------------------------------------------------------- real data
@pytest.mark.parametrize("device", DEVICES)
def test_real_data_nearest_parity(device):
    nrrd_path = os.path.join(ROOT, "data", "onion.nrrd")
    csv_path = os.path.join(ROOT, "data", "onion.csv")
    if not (os.path.isfile(nrrd_path) and os.path.isfile(csv_path)):
        pytest.skip("sample data not available")
    from src.io_utils import load_nrrd_volume, parse_csv_planes

    volume, _, _ = load_nrrd_volume(nrrd_path)
    projector = TorchProjector(volume, device=device)
    for plane in parse_csv_planes(csv_path)[::10]:
        _assert_nearest_parity(device, project_plane_kernel(volume, *plane), projector.project(*plane))


# --------------------------------------------------------------------------- batching
def _mixed_planes():
    names = sorted(PLANES)
    planes = [PLANES[n] for n in names]
    # Interleave degenerate planes to check ordering and fallback frames.
    planes.insert(0, DEGENERATE_PLANES["zero_height"])
    planes.insert(4, DEGENERATE_PLANES["zero_width"])
    planes.append(DEGENERATE_PLANES["zero_height"])
    return planes


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", pg.INTERPOLATION_MODES)
@pytest.mark.parametrize("max_samples", [1, 5000, pg.DEFAULT_MAX_SAMPLES])
def test_batch_matches_single_plane(random_volume, device, interpolation, max_samples):
    planes = _mixed_planes()
    projector = TorchProjector(random_volume, device=device, interpolation=interpolation,
                               max_samples=max_samples)
    batch = projector.project_batch(planes)
    assert len(batch) == len(planes)
    for plane, frame in zip(planes, batch):
        single = projector.project(*plane)
        assert frame.shape == single.shape and frame.dtype == np.float32
        np.testing.assert_array_equal(frame, single)


@pytest.mark.parametrize("device", DEVICES)
def test_batch_nearest_parity_with_numba(random_volume, device):
    planes = _mixed_planes()
    frames = TorchProjector(random_volume, device=device, max_samples=20000).project_batch(planes)
    for plane, frame in zip(planes, frames):
        _assert_nearest_parity(device, project_plane_kernel(random_volume, *plane), frame)


def test_chunking_splits_and_covers_every_plane(random_volume):
    planes = _mixed_planes()
    projector = TorchProjector(random_volume, device="cpu", max_samples=5000)
    chunks = list(projector._chunks(planes))
    assert len(chunks) > 1
    covered = sorted([pos for chunk, _ in chunks for pos, _ in chunk] + [p for _, fb in chunks for p in fb])
    assert covered == list(range(len(planes)))


@pytest.mark.parametrize("device", DEVICES)
def test_batch_empty_and_iterator(random_volume, device):
    projector = TorchProjector(random_volume, device=device)
    assert projector.project_batch([]) == []
    it = projector.project_iter(_mixed_planes())
    assert next(it).shape == (10, 10)  # lazily yields frames in order


@pytest.mark.parametrize("backend", ["cpu"] + pg.available_gpu_devices())
def test_projector_batch_api(random_volume, backend):
    planes = _mixed_planes()
    projector = Projector(random_volume, backend=backend, interpolation="nearest")
    frames = projector.project_batch(planes)
    assert len(frames) == len(planes)
    for plane, frame in zip(planes, frames):
        _assert_nearest_parity(projector.device_name, project_plane_kernel(random_volume, *plane), frame)


@pytest.mark.skipif("mps" not in DEVICES, reason="MPS not available")
@pytest.mark.parametrize("interpolation", pg.INTERPOLATION_MODES)
def test_mps_int64_index_path_matches_f32_path(random_volume, interpolation):
    """Volumes >= 2**24 voxels use int64 indexing on MPS; both paths must agree."""
    projector = TorchProjector(random_volume, device="mps", interpolation=interpolation)
    assert projector._f32_index
    planes = list(PLANES.values())
    fast = projector.project_batch(planes)
    projector._f32_index = False
    slow = projector.project_batch(planes)
    for a, b in zip(fast, slow):
        np.testing.assert_array_equal(a, b)
