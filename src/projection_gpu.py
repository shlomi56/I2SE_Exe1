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

Memory: a :class:`DeviceVolume` holds one zero-padded copy of the volume in its
own dtype (uint8 in the pipeline, i.e. ~1 byte per voxel) and can be shared by
any number of projectors, e.g. nearest and trilinear.

Working sizes: on MPS the tensors of a pass are padded to a few fixed sizes
(``_padded``), because MPS compiles every operation again for each new size.
The padding never reaches the output.

Thread safety: device passes are serialised by a process-wide lock, held for
one chunk at a time, so projectors may be used from several threads.
"""

import math
import threading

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
# Grid samples (rows x longest row) per device pass; bounds peak device memory
# to a few hundred MB (positions, indices and temporaries per sample).
DEFAULT_MAX_SAMPLES = 1 << 22
# Zero voxels around the volume on the device.  Nearest needs 1, the 8-corner
# trilinear gather needs 2; both share one copy, so 2 is used throughout.
VOLUME_PAD = 2
_DEVICE_LOCK = threading.Lock()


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

    ``torch.round`` is half-to-even on CPU and CUDA but rounds ties away from
    zero on MPS.  MPS is float32-only, where adding and subtracting 1.5 * 2**23
    makes the IEEE adder do round-half-even in one cheap pass (exact for
    ``|x| < 2**22``; voxel coordinates are far below that).
    """
    if x.device.type == "mps":
        return (x + _RINT_MAGIC_F32) - _RINT_MAGIC_F32
    return torch.round(x)


_RINT_MAGIC_F32 = 12582912.0  # 1.5 * 2**23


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


def uses_grid_sample(device_name):
    """True if trilinear runs through ``grid_sample`` (3-D is missing on MPS)."""
    return device_name != "mps"


def device_volume_nbytes(shape, device_name, itemsize=1):
    """Most device memory a :class:`DeviceVolume` of ``shape`` can occupy, in bytes.

    Includes the float32 copy that ``grid_sample`` needs on cpu/cuda.
    """
    voxels = math.prod(int(s) + 2 * VOLUME_PAD for s in shape)
    extra = 4 if uses_grid_sample(device_name) and itemsize != 4 else 0
    return voxels * (itemsize + extra)


def _padded(n):
    """``n`` rounded up to one of four sizes per power of two, i.e. by less than 25%: 8, 10, 12, 14, 16, 20, ..."""
    step = max(1, 1 << max(0, int(n - 1).bit_length() - 3))
    return -(-int(n) // step) * step


class DeviceVolume:
    """One zero-padded volume on a torch device, shareable between projectors.

    uint8 volumes are stored as uint8; any other dtype is stored as float32.
    The zero border lets samplers clamp out-of-volume indices instead of
    masking them.
    """

    def __init__(self, volume, device="auto"):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed.")
        self.device_name = select_device(device)
        self.device = torch.device(self.device_name)
        volume = np.asarray(volume)
        self.shape = tuple(int(s) for s in volume.shape)
        dtype = np.uint8 if volume.dtype == np.uint8 else np.float32
        padded = np.zeros([s + 2 * VOLUME_PAD for s in self.shape], dtype=dtype)
        padded[(slice(VOLUME_PAD, -VOLUME_PAD),) * 3] = volume
        self.padded_shape = padded.shape
        with _DEVICE_LOCK:
            self.flat = torch.from_numpy(padded).to(self.device).reshape(-1)
        self._float_grid = None

    def float_grid(self):
        """float32 ``(1, 1, D, H, W)`` tensor for ``grid_sample``, built on first use.

        Call with the device lock held (as :class:`TorchProjector` does).
        """
        if self._float_grid is None:
            self._float_grid = self.flat.to(torch.float32).reshape(1, 1, *self.padded_shape)
        return self._float_grid

    @property
    def nbytes(self):
        """Device memory currently held, in bytes."""
        total = self.flat.numel() * self.flat.element_size()
        if self._float_grid is not None and self._float_grid.data_ptr() != self.flat.data_ptr():
            total += self._float_grid.numel() * 4
        return total


class TorchProjector:
    """Projects cutting planes through a volume kept resident on a torch device.

    Create once per volume so the volume is uploaded to the device only once.
    Prefer :meth:`project_iter` / :meth:`project_batch` for many planes: they
    project whole chunks of planes per device pass with a single copy back.

    ``volume`` is a numpy array, or a :class:`DeviceVolume` to share one device
    copy between projectors (``device`` is then taken from it).
    """

    def __init__(self, volume, device="auto", interpolation="nearest", max_samples=DEFAULT_MAX_SAMPLES):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed.")
        if interpolation not in INTERPOLATION_MODES:
            raise ValueError(f"interpolation must be one of {INTERPOLATION_MODES}")
        if not isinstance(volume, DeviceVolume):
            volume = DeviceVolume(volume, device)
        self.device_volume = volume
        self.device_name = volume.device_name
        self.device = volume.device
        self.interpolation = interpolation
        self.max_samples = int(max_samples)
        # MPS has no float64; everywhere else use float64 for exact Numba parity.
        self.dtype = torch.float32 if self.device_name == "mps" else torch.float64
        self.shape = volume.shape
        self._padded_shape = volume.padded_shape
        self._padded_flat = volume.flat
        self._use_grid_sample = uses_grid_sample(self.device_name)
        self._pad_sizes = self.device_name == "mps"  # see _project_chunk_locked
        # float32 index arithmetic is exact only below 2**24 elements.
        self._f32_index = self.device_name == "mps" and self._padded_flat.numel() < (1 << 24)

    # ------------------------------------------------------------------ sampling
    def _flat_index(self, ix, iy, iz):
        """Flat int64 index into the padded volume, clamping into the zero border."""
        dx, dy, dz = self._padded_shape
        return (ix.clamp_(0, dx - 1) * dy + iy.clamp_(0, dy - 1)) * dz + iz.clamp_(0, dz - 1)

    def _flat_index_f32(self, pos_int, upper):
        """Clamp integral float32 coordinates to ``[0, upper]`` and build the flat
        index in float32 (exact below 2**24), converting to int64 once.  MPS is
        natively 32-bit, so this is ~40% faster there than int64 arithmetic."""
        _, dy, dz = self._padded_shape
        hi = torch.tensor(upper, dtype=torch.float32, device=self.device)
        r = torch.minimum(torch.clamp_min(pos_int, 0.0), hi)
        return ((r[..., 0] * dy + r[..., 1]) * dz + r[..., 2]).to(torch.int64)

    def _sample_nearest(self, pos):
        if self._f32_index:
            dx, dy, dz = self._padded_shape
            idx = self._flat_index_f32(_round_half_even(pos) + VOLUME_PAD, (dx - 1, dy - 1, dz - 1))
            return self._padded_flat[idx]
        idx = (_round_half_even(pos) + VOLUME_PAD).to(torch.int64)
        return self._padded_flat[self._flat_index(idx[..., 0], idx[..., 1], idx[..., 2])]

    def _sample_trilinear(self, pos):
        pos = (pos + VOLUME_PAD).to(torch.float32)  # coordinates in the padded volume
        if self._use_grid_sample:
            return self._trilinear_grid_sample(pos)
        return self._trilinear_gather(pos)

    def _trilinear_grid_sample(self, pos):
        dims = torch.tensor(self._padded_shape, dtype=torch.float32, device=self.device)
        norm = pos / (dims - 1) * 2.0 - 1.0  # align_corners=True normalisation
        # grid's last dim is (x, y, z) = (W, H, D) = volume axes (2, 1, 0).
        grid = norm.flip(-1).reshape(1, 1, -1, 1, 3)
        out = F.grid_sample(self.device_volume.float_grid(), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return out.reshape(pos.shape[:-1])

    def _trilinear_gather(self, pos):
        # 8-corner trilinear (grid_sample 3-D is not implemented on MPS).  A
        # base clamped into the 2-voxel zero border has 8 zero corners, so no
        # out-of-bounds masks are needed.
        base_f = torch.floor(pos)
        frac = pos - base_f
        flat = self._padded_flat
        dx, dy, dz = self._padded_shape
        if self._f32_index:
            i000 = self._flat_index_f32(base_f, (dx - 2, dy - 2, dz - 2))
        else:
            base = base_f.to(torch.int64)
            bx = base[..., 0].clamp_(0, dx - 2)
            by = base[..., 1].clamp_(0, dy - 2)
            bz = base[..., 2].clamp_(0, dz - 2)
            i000 = (bx * dy + by) * dz + bz
        fx, fy, fz = frac[..., 0], frac[..., 1], frac[..., 2]
        gx, gy, gz = 1.0 - fx, 1.0 - fy, 1.0 - fz
        sy, sx = dz, dy * dz  # strides along y and x
        c00 = flat[i000] * gz + flat[i000 + 1] * fz
        c01 = flat[i000 + sy] * gz + flat[i000 + sy + 1] * fz
        c10 = flat[i000 + sx] * gz + flat[i000 + sx + 1] * fz
        c11 = flat[i000 + sx + sy] * gz + flat[i000 + sx + sy + 1] * fz
        return (c00 * gy + c01 * fy) * gx + (c10 * gy + c11 * fy) * fx

    # ------------------------------------------------------------------ batching
    def _chunks(self, planes):
        """Group planes into chunks of at most ``max_samples`` grid samples.

        Yields ``(chunk_rows, fallbacks)`` where ``chunk_rows`` is a list of
        ``(plane_position, rows)`` and ``fallbacks`` the positions of degenerate
        planes; together they cover every plane of the chunk in order.
        """
        chunk, fallbacks = [], []
        n_rows, max_len = 0, 0
        for i, plane in enumerate(planes):
            rows = _plane_rows(*plane)
            if rows is None:
                fallbacks.append(i)
                continue
            h, plane_len = rows[0], int(rows[4].max()) + 1
            new_rows, new_len = n_rows + h, max(max_len, plane_len)
            if chunk and new_rows * new_len > self.max_samples:
                yield chunk, fallbacks
                chunk, fallbacks = [], []
                new_rows, new_len = h, plane_len
            chunk.append((i, rows))
            n_rows, max_len = new_rows, new_len
        if chunk or fallbacks:
            yield chunk, fallbacks

    def _project_chunk(self, chunk):
        """Project a chunk of planes in one device pass; returns host frames."""
        with _DEVICE_LOCK:
            return self._project_chunk_locked(chunk)

    def _project_chunk_locked(self, chunk):
        floats, ints, shapes = [], [], []
        out_size = 0
        for _, (height, width, row_a1, row_dir, row_limit, offset_floor, round_mode) in chunk:
            floats.append(np.hstack([row_a1, row_dir]))
            row_base = out_size + np.arange(height, dtype=np.int64) * width
            ints.append(np.stack([row_limit, offset_floor, round_mode,
                                  np.full(height, width, dtype=np.int64), row_base], axis=1))
            shapes.append((out_size, height, width))
            out_size += height * width

        dev, dt = self.device, self.dtype
        length = int(max(int(rows[4].max()) for _, rows in chunk)) + 1
        total = out_size
        if self._pad_sizes:
            # MPS compiles every operation again for each new tensor size, which takes longer
            # than the projection.  Rounding the sizes up leaves only a few different ones.
            n_rows = sum(len(part) for part in ints)
            extra = _padded(n_rows) - n_rows
            length, total = _padded(length), _padded(out_size)
            floats.append(np.zeros((extra, 6)))
            ints.append(np.tile(np.array([-1, 0, 0, 0, 0], dtype=np.int64), (extra, 1)))  # limit -1: no valid sample
        # Two host->device copies per chunk.
        f = torch.as_tensor(np.concatenate(floats), dtype=dt, device=dev)
        i = torch.as_tensor(np.concatenate(ints), device=dev)
        row_a1, row_dir = f[:, :3], f[:, 3:]
        row_limit, offset_floor, round_mode, row_width, row_base = i.unbind(1)

        x1 = torch.arange(length, device=dev)
        pos = row_a1[:, None, :] + x1.to(dt)[None, :, None] * row_dir[:, None, :]  # (R, L, 3)
        base = offset_floor[:, None] + x1[None, :]
        mode = round_mode[:, None]
        x_idx = base + torch.where(mode == 2, torch.remainder(base, 2), mode)
        valid = (x1[None, :] <= row_limit[:, None]) & (x_idx >= 0) & (x_idx < row_width[:, None])
        # With a .5 row offset, half-to-even rounding maps two consecutive x1
        # to the same column (e.g. 3.5 -> 4 and 4.5 -> 4).  The Numba loop
        # overwrites, so the last sample wins; scatter with duplicate indices
        # is undefined (and differs on MPS), so drop the overwritten ones.
        overwritten = torch.zeros_like(valid)
        overwritten[:, :-1] = valid[:, 1:] & (x_idx[:, 1:] == x_idx[:, :-1])
        valid = valid & ~overwritten

        if self.interpolation == "nearest":
            values = self._sample_nearest(pos)
        else:
            values = self._sample_trilinear(pos)

        # No boolean indexing (it forces a device sync): every grid sample is
        # scattered, invalid ones into a trailing dump slot that is discarded.
        target = torch.where(valid, row_base[:, None] + x_idx, torch.full_like(x_idx, total))
        out = torch.zeros(total + 1, dtype=torch.float32, device=dev)
        out.scatter_(0, target.reshape(-1), values.reshape(-1).to(torch.float32))
        host = out.cpu().numpy()  # the one device->host copy
        return [host[start:start + h * w].reshape(h, w) for start, h, w in shapes]

    # ------------------------------------------------------------------ public
    def project_iter(self, planes):
        """Yield one float32 frame per plane, in order, projecting in batches.

        Planes are grouped into chunks of at most ``max_samples`` samples; each
        chunk costs one device pass and one copy back to the host, so memory
        stays bounded while per-frame sync overhead disappears.
        """
        for chunk, fallbacks in self._chunks(planes):
            frames = dict(zip((pos for pos, _ in chunk), self._project_chunk(chunk) if chunk else []))
            for pos in sorted(frames.keys() | set(fallbacks)):
                yield frames[pos] if pos in frames else np.zeros(_FALLBACK_SHAPE, dtype=np.float32)

    def project_batch(self, planes):
        """Project all planes; returns a list of float32 frames."""
        return list(self.project_iter(planes))

    def project(self, a1, a2, b, c):
        """Project one plane; returns a float32 numpy array like the Numba kernel."""
        return next(self.project_iter([(a1, a2, b, c)]))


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

    def project_iter(self, planes):
        """Yield one frame per plane (batched on torch, per plane on Numba)."""
        if self._torch is None:
            for plane in planes:
                yield project_plane_kernel(self._volume, *plane)
        else:
            yield from self._torch.project_iter(planes)

    def project_batch(self, planes):
        return list(self.project_iter(planes))


def release_device_cache():
    """Return freed device memory to the system (after dropping a volume)."""
    with _DEVICE_LOCK:
        for name in available_gpu_devices():
            getattr(torch, name).empty_cache()


def project_plane_gpu(volume, a1, a2, b, c, interpolation="nearest", device="auto"):
    """One-shot convenience wrapper (uploads the volume each call)."""
    return Projector(volume, backend=device, interpolation=interpolation).project(a1, a2, b, c)
