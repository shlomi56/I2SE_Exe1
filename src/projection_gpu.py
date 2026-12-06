"""PyTorch projection engine (Apple ``mps`` / NVIDIA ``cuda`` / CPU fallback).

Reproduces the sampling geometry of :func:`src.projection_cpu.project_plane_kernel`
in vectorised form and adds trilinear interpolation.

* ``nearest``   - sample positions are rounded half-to-even (like Numba's
  ``round``) and gathered directly from the volume.  Output matches the
  Numba kernel exactly on float64 devices (CPU, CUDA); on MPS, which has no
  float64, positions are float32 and rare ``.5`` ties can round differently.
* ``trilinear`` - ``torch.nn.functional.grid_sample`` (``mode="bilinear"`` on a
  5-D input is trilinear).  ``grid_sample`` 3-D is not implemented on MPS, so
  there an equivalent 8-corner gather is used instead.  Samples outside the
  volume fade to 0 over one voxel (zero padding).

Device selection (``select_device``): ``auto`` tries ``mps`` -> ``cuda`` ->
``cpu``.  On ``cpu`` nearest projection uses the Numba kernel; trilinear uses
PyTorch on the CPU (Numba has no trilinear kernel).
"""

import math

import numpy as np

from .projection_cpu import project_plane_kernel

try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch is in requirements.txt
    torch = None
    F = None
    TORCH_AVAILABLE = False

INTERPOLATION_MODES = ("nearest", "trilinear")
_FALLBACK_SHAPE = (10, 10)


def available_gpu_devices():
    """Return the GPU device names usable on this machine, in priority order."""
    if not TORCH_AVAILABLE:
        return []
    devices = []
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def select_device(preference="auto"):
    """Resolve a backend preference to a device name: ``mps``, ``cuda`` or ``cpu``.

    ``auto`` picks the first available GPU (mps -> cuda) and falls back to
    ``cpu``.  ``gpu`` does the same but raises if no GPU is present.  An
    explicit ``mps``/``cuda``/``cpu`` is validated and returned.
    """
    preference = (preference or "auto").lower()
    gpus = available_gpu_devices()
    if preference == "auto":
        return gpus[0] if gpus else "cpu"
    if preference == "gpu":
        if not gpus:
            raise RuntimeError("No GPU backend (mps/cuda) is available.")
        return gpus[0]
    if preference == "cpu":
        return "cpu"
    if preference in ("mps", "cuda"):
        if preference not in gpus:
            raise RuntimeError(f"Requested device '{preference}' is not available.")
        return preference
    raise ValueError(f"Unknown backend preference '{preference}'. Use auto, gpu, cpu, mps or cuda.")


def _round_half_even(x):
    """Round to nearest integer, ties to even (matches Python/Numba ``round``).

    ``torch.round`` on MPS rounds ties away from zero, so it is not used.
    """
    f = torch.floor(x)
    diff = x - f
    tie_up = torch.remainder(f, 2.0)  # 1 if floor is odd -> round up to even
    up = torch.where(diff > 0.5, torch.ones_like(f), torch.where(diff < 0.5, torch.zeros_like(f), tie_up))
    return f + up


def _plane_rows(a1_init, a2_init, b, c):
    """Per-row scan-line parameters, computed in float64 exactly as the Numba kernel does.

    Returns ``None`` for degenerate planes, else
    ``(height, width, row_start (H,3), row_dir (H,3), row_limit (H,),
    offset_floor (H,), round_mode (H,))``.
    """
    a1_init = np.asarray(a1_init, dtype=np.float64)
    a2_init = np.asarray(a2_init, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)

    vec_ab = b - a1_init
    vec_ac = c - a2_init
    d_ab = math.sqrt(float(vec_ab @ vec_ab))
    d_ac = math.sqrt(float(vec_ac @ vec_ac))
    d_bc = math.sqrt(float((c - b) @ (c - b)))

    height = int(round(d_ab))
    width = int(round(d_bc))
    if height <= 0 or width <= 0:
        return None

    v_ab = vec_ab / d_ab
    v_ac = vec_ac / d_ac if d_ac > 0 else np.zeros(3)

    step = np.arange(1, height + 1, dtype=np.float64)[:, None]
    row_a1 = a1_init + step * v_ab
    row_a2 = a2_init + step * v_ac
    delta = row_a2 - row_a1
    d12 = np.sqrt(np.sum(delta * delta, axis=1))
    safe = d12 > 1e-6
    row_dir = np.zeros_like(delta)
    row_dir[safe] = delta[safe] / d12[safe, None]
    row_limit = d12.astype(np.int64)  # int() truncation, d12 >= 0
    row_offset = d_bc * 0.5 - d12 * 0.5
    # Column index is round(row_offset + x1) for integer x1.  Decide the
    # rounding per row here in float64 so the device only needs integer math
    # (float32 on MPS cannot resolve offsets lying ~1e-9 from a .5 tie):
    # round(n + f + x1) = n + x1 + (1 if f > .5, 0 if f < .5, parity if tie).
    offset_floor = np.floor(row_offset)
    frac = row_offset - offset_floor
    round_mode = np.where(frac > 0.5, 1, np.where(frac < 0.5, 0, 2)).astype(np.int64)
    return height, width, row_a1, row_dir, row_limit, offset_floor.astype(np.int64), round_mode


class TorchProjector:
    """Projects cutting planes through a volume kept resident on a torch device.

    Create once per volume and call :meth:`project` per plane so the volume is
    uploaded to the device only once.
    """

    def __init__(self, volume, device="auto", interpolation="nearest"):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed.")
        if interpolation not in INTERPOLATION_MODES:
            raise ValueError(f"interpolation must be one of {INTERPOLATION_MODES}")
        self.device_name = select_device(device)
        self.device = torch.device(self.device_name)
        self.interpolation = interpolation
        # MPS has no float64; everywhere else use float64 for exact Numba parity.
        self.dtype = torch.float32 if self.device_name == "mps" else torch.float64

        volume = np.ascontiguousarray(volume)
        self.shape = tuple(int(s) for s in volume.shape)
        self.volume = torch.as_tensor(volume, dtype=torch.float32, device=self.device)
        self._flat = self.volume.reshape(-1)
        # Zero-padded copy (1 voxel per side) for trilinear: always >= 3 voxels
        # per axis and samples just outside the volume fade smoothly to 0.
        self._padded = None
        if interpolation == "trilinear":
            self._padded = F.pad(self.volume[None, None], (1, 1, 1, 1, 1, 1))
        self._use_grid_sample = self.device_name != "mps"

    # ------------------------------------------------------------------ sampling
    def _sample_nearest(self, pos):
        idx = _round_half_even(pos).to(torch.int64)
        sx, sy, sz = self.shape
        px, py, pz = idx[..., 0], idx[..., 1], idx[..., 2]
        inside = (px >= 0) & (px < sx) & (py >= 0) & (py < sy) & (pz >= 0) & (pz < sz)
        flat = (px.clamp(0, sx - 1) * sy + py.clamp(0, sy - 1)) * sz + pz.clamp(0, sz - 1)
        return torch.where(inside, self._flat[flat], torch.zeros((), dtype=torch.float32, device=self.device))

    def _sample_trilinear(self, pos):
        # Coordinates in the padded volume.
        pos = (pos + 1.0).to(torch.float32)
        if self._use_grid_sample:
            return self._trilinear_grid_sample(pos)
        return self._trilinear_gather(pos)

    def _trilinear_grid_sample(self, pos):
        dims = torch.tensor([s + 2 for s in self.shape], dtype=torch.float32, device=self.device)
        norm = pos / (dims - 1) * 2.0 - 1.0  # align_corners=True normalisation
        # grid's last dim is (x, y, z) = (W, H, D) = volume axes (2, 1, 0).
        grid = norm.flip(-1).reshape(1, 1, -1, 1, 3)
        out = F.grid_sample(self._padded, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return out.reshape(pos.shape[:-1])

    def _trilinear_gather(self, pos):
        padded = self._padded[0, 0]
        dx, dy, dz = padded.shape
        flat = padded.reshape(-1)
        base = torch.floor(pos)
        frac = pos - base
        base = base.to(torch.int64)
        out = torch.zeros(pos.shape[:-1], dtype=torch.float32, device=self.device)
        for ox in (0, 1):
            wx = frac[..., 0] if ox else 1.0 - frac[..., 0]
            ix = base[..., 0] + ox
            for oy in (0, 1):
                wy = frac[..., 1] if oy else 1.0 - frac[..., 1]
                iy = base[..., 1] + oy
                for oz in (0, 1):
                    wz = frac[..., 2] if oz else 1.0 - frac[..., 2]
                    iz = base[..., 2] + oz
                    inside = (ix >= 0) & (ix < dx) & (iy >= 0) & (iy < dy) & (iz >= 0) & (iz < dz)
                    lin = (ix.clamp(0, dx - 1) * dy + iy.clamp(0, dy - 1)) * dz + iz.clamp(0, dz - 1)
                    val = torch.where(inside, flat[lin], torch.zeros((), dtype=torch.float32, device=self.device))
                    out = out + wx * wy * wz * val
        return out

    # ------------------------------------------------------------------ public
    def project(self, a1, a2, b, c):
        """Project one plane; returns a float32 numpy array like the Numba kernel."""
        rows = _plane_rows(a1, a2, b, c)
        if rows is None:
            return np.zeros(_FALLBACK_SHAPE, dtype=np.float32)
        height, width, row_a1, row_dir, row_limit, offset_floor, round_mode = rows

        dev, dt = self.device, self.dtype
        row_a1 = torch.as_tensor(row_a1, dtype=dt, device=dev)
        row_dir = torch.as_tensor(row_dir, dtype=dt, device=dev)
        offset_floor = torch.as_tensor(offset_floor, device=dev)
        round_mode = torch.as_tensor(round_mode, device=dev)
        row_limit_t = torch.as_tensor(row_limit, device=dev)

        x1 = torch.arange(int(row_limit.max()) + 1, device=dev)
        pos = row_a1[:, None, :] + x1.to(dt)[None, :, None] * row_dir[:, None, :]  # (H, L, 3)
        base = offset_floor[:, None] + x1[None, :]
        mode = round_mode[:, None]
        x_idx = base + torch.where(mode == 2, torch.remainder(base, 2), mode)
        valid = (x1[None, :] <= row_limit_t[:, None]) & (x_idx >= 0) & (x_idx < width)
        # With a .5 row offset, half-to-even rounding maps two consecutive x1
        # to the same column (e.g. 3.5 -> 4 and 4.5 -> 4).  The Numba loop
        # overwrites, so the last sample wins; scatter with duplicate indices
        # is undefined (and differs on MPS), so drop the overwritten ones.
        overwritten = torch.zeros_like(valid)
        overwritten[:, :-1] = valid[:, 1:] & (x_idx[:, 1:] == x_idx[:, :-1])
        valid = valid & ~overwritten

        if self.interpolation == "nearest":
            values = self._sample_nearest(pos[valid])
        else:
            values = self._sample_trilinear(pos[valid])

        rows_idx = torch.arange(height, device=dev)[:, None].expand_as(x_idx)[valid]
        out = torch.zeros(height * width, dtype=torch.float32, device=dev)
        out[rows_idx * width + x_idx[valid]] = values
        return out.reshape(height, width).cpu().numpy()


class Projector:
    """Backend-agnostic projector: torch on mps/cuda, Numba on cpu for nearest.

    ``backend`` is ``auto``, ``gpu``, ``cpu``, ``mps`` or ``cuda``.
    """

    def __init__(self, volume, backend="auto", interpolation="nearest"):
        if interpolation not in INTERPOLATION_MODES:
            raise ValueError(f"interpolation must be one of {INTERPOLATION_MODES}")
        device = select_device(backend) if TORCH_AVAILABLE else "cpu"
        if device == "cpu" and interpolation == "trilinear" and not TORCH_AVAILABLE:
            raise RuntimeError("Trilinear interpolation requires PyTorch.")
        self.interpolation = interpolation
        self.device_name = device
        if device == "cpu" and interpolation == "nearest":
            self.engine = "numba"
            self._volume = np.ascontiguousarray(volume)
            self._torch = None
        else:
            self.engine = "torch"
            self._torch = TorchProjector(volume, device=device, interpolation=interpolation)

    def project(self, a1, a2, b, c):
        if self._torch is None:
            return project_plane_kernel(self._volume, a1, a2, b, c)
        return self._torch.project(a1, a2, b, c)


def project_plane_gpu(volume, a1, a2, b, c, interpolation="nearest", device="auto"):
    """One-shot convenience wrapper (uploads the volume each call)."""
    return Projector(volume, backend=device, interpolation=interpolation).project(a1, a2, b, c)
