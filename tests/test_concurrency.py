"""Projection must be safe when many threads render at once (server, Streamlit)."""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from src.projection_cpu import project_plane_kernel
from src.projection_gpu import DeviceVolume, TorchProjector, available_gpu_devices, device_volume_nbytes

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Run in a subprocess: without the lock Numba aborts the whole interpreter.
HAMMER = """
import threading, numpy as np
from Ex0 import project_plane_kernel as kernel
volume = np.random.default_rng(0).integers(0, 256, (64, 64, 64), dtype=np.uint8)
a, b, c = np.array([2., 2, 9]), np.array([50., 2, 9]), np.array([2., 50, 9])
expected = kernel(volume, a, a, b, c)
start, bad = threading.Barrier(8), []
def work():
    start.wait()
    for _ in range(300):
        if not np.array_equal(kernel(volume, a, a, b, c), expected):
            bad.append(1)
threads = [threading.Thread(target=work) for _ in range(8)]
[t.start() for t in threads]; [t.join() for t in threads]
print("wrong frames:", len(bad))
"""


def _planes():
    return [(np.array([2.0, 2, z]), np.array([2.0, 2, z]), np.array([30.0, 2, z + 5]), np.array([2.0, 30, z + 5]))
            for z in range(3, 13)]


def test_numba_kernel_survives_concurrent_threads():
    result = subprocess.run([sys.executable, "-c", HAMMER], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "wrong frames: 0" in result.stdout


@pytest.mark.parametrize("device", ["cpu"] + available_gpu_devices())
def test_torch_projectors_share_a_volume_across_threads(device):
    volume = np.random.default_rng(1).integers(0, 256, (40, 44, 36), dtype=np.uint8)
    shared = DeviceVolume(volume, device)
    projectors = {m: TorchProjector(shared, interpolation=m) for m in ("nearest", "trilinear")}
    planes = _planes()
    expected = {m: p.project_batch(planes) for m, p in projectors.items()}
    failures = []

    def work(mode):
        try:
            for _ in range(10):
                for got, want in zip(projectors[mode].project_batch(planes), expected[mode]):
                    np.testing.assert_array_equal(got, want)
        except Exception as err:  # noqa: BLE001 - reported by the main thread
            failures.append(err)

    threads = [threading.Thread(target=work, args=(m,)) for m in ("nearest", "trilinear") * 3]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failures


@pytest.mark.parametrize("device", ["cpu"] + available_gpu_devices())
def test_device_volume_is_uint8_and_matches_the_size_estimate(device):
    volume = np.random.default_rng(2).integers(0, 256, (30, 20, 10), dtype=np.uint8)
    shared = DeviceVolume(volume, device)
    assert shared.flat.element_size() == 1
    assert shared.nbytes == 34 * 24 * 14
    for mode in ("nearest", "trilinear"):
        projector = TorchProjector(shared, interpolation=mode)
        assert projector.device_volume is shared
        projector.project_batch(_planes())
    assert shared.nbytes == device_volume_nbytes(volume.shape, device)


def test_float_volumes_keep_their_precision():
    volume = np.full((12, 12, 12), 0.25, dtype=np.float32)
    plane = (np.array([1.0, 1, 5]), np.array([1.0, 1, 5]), np.array([9.0, 1, 5]), np.array([1.0, 9, 5]))
    frame = TorchProjector(volume, "cpu").project(*plane)
    np.testing.assert_array_equal(frame, project_plane_kernel(volume, *plane))
    assert frame.max() == 0.25
