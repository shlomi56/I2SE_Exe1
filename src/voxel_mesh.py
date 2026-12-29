"""Exact discrete surface voxel extraction and fixed-size extending X-ray box.

Pure NumPy module with zero Streamlit/browser dependency so voxel extraction,
slice cut-caps, and fixed-box invariants can be unit-tested independently.
"""

from dataclasses import dataclass
import math

import numpy as np

from .geometry import oriented_plane_normal, plane_basis, plane_centroid


@dataclass(frozen=True)
class VoxelSurface:
    """Extracted discrete surface voxels in original ``[0, shape - 1]`` voxel coordinates."""

    coords: np.ndarray        # (N, 3) integer voxel coordinates (uint16 or int32)
    intensities: np.ndarray   # (N,) uint8 intensities matching the volume
    is_cut_cap: np.ndarray    # (N,) bool mask: True on Slice Mode cut-face cap voxels
    stride: int               # integer sampling stride (1 = full resolution)
    volume_shape: tuple       # (Sx, Sy, Sz) of the original volume

    @property
    def count(self):
        return int(self.coords.shape[0])

    def to_payload(self):
        """Serialize into a compact, deterministic dictionary for the Three.js viewport."""
        return {
            "count": self.count,
            "stride": int(self.stride),
            "volume_shape": [int(s) for s in self.volume_shape],
            "coords": self.coords.tolist(),
            "intensities": self.intensities.tolist(),
            "is_cut_cap": self.is_cut_cap.tolist(),
        }


def _empty_surface(shape, stride=1):
    coord_dtype = np.uint16 if (len(shape) == 3 and max(shape) < 65536) else np.int32
    return VoxelSurface(
        coords=np.empty((0, 3), dtype=coord_dtype),
        intensities=np.empty((0,), dtype=np.uint8),
        is_cut_cap=np.empty((0,), dtype=bool),
        stride=int(stride),
        volume_shape=tuple(int(s) for s in shape),
    )


def _six_connected_surface(mask):
    """Return boolean mask of active voxels with at least one 6-connected False neighbor."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = (
        padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    return mask & ~interior


def _has_six_neighbor(mask):
    """Return boolean mask of voxels having at least one 6-connected True neighbor in ``mask``."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        padded[:-2, 1:-1, 1:-1]
        | padded[2:, 1:-1, 1:-1]
        | padded[1:-1, :-2, 1:-1]
        | padded[1:-1, 2:, 1:-1]
        | padded[1:-1, 1:-1, :-2]
        | padded[1:-1, 1:-1, 2:]
    )


def _extract_at_stride(vol, threshold, stride, slice_plane, viewer_eye, flip_side, cap_thickness):
    sub = vol[::stride, ::stride, ::stride]
    active = sub >= threshold
    if not np.any(active):
        return _empty_surface(vol.shape, stride=stride)

    if slice_plane is not None and viewer_eye is not None:
        p0 = plane_centroid(*slice_plane)
        n = oriented_plane_normal(slice_plane, viewer_eye, flip_side=flip_side)
        xs = (np.arange(sub.shape[0], dtype=np.float64) * stride - p0[0]) * n[0]
        ys = (np.arange(sub.shape[1], dtype=np.float64) * stride - p0[1]) * n[1]
        zs = (np.arange(sub.shape[2], dtype=np.float64) * stride - p0[2]) * n[2]
        signed_dist = xs[:, None, None] + ys[None, :, None] + zs[None, None, :]
        kept = signed_dist <= 1e-9
        kept_active = active & kept
        if not np.any(kept_active):
            return _empty_surface(vol.shape, stride=stride)
        surface = _six_connected_surface(kept_active)
        removed_active = active & ~kept
        exposed_by_cut = _has_six_neighbor(removed_active)
        cap_mask_3d = surface & exposed_by_cut & (signed_dist >= -float(cap_thickness) * stride)
    else:
        surface = _six_connected_surface(active)
        cap_mask_3d = None

    if not np.any(surface):
        return _empty_surface(vol.shape, stride=stride)

    coord_dtype = np.uint16 if max(vol.shape) < 65536 else np.int32
    coords = (np.argwhere(surface) * stride).astype(coord_dtype)
    intensities = np.clip(sub[surface], 0, 255).astype(np.uint8)
    if cap_mask_3d is None:
        is_cut_cap = np.zeros(coords.shape[0], dtype=bool)
    else:
        is_cut_cap = cap_mask_3d[surface].astype(bool)

    return VoxelSurface(
        coords=coords,
        intensities=intensities,
        is_cut_cap=is_cut_cap,
        stride=int(stride),
        volume_shape=tuple(int(s) for s in vol.shape),
    )


def extract_surface_voxels(
    volume,
    threshold=1,
    max_voxels=None,
    slice_plane=None,
    viewer_eye=None,
    flip_side=False,
    cap_thickness=1.5,
):
    """Extract 6-connected discrete surface voxels from a 3D volume.

    * All-zero or constant uniform volumes return 0 voxels cleanly.
    * Never mutates ``volume``.
    * When ``slice_plane`` and ``viewer_eye`` are provided, removes voxels on
      the viewer side (``dot(v - p0, n_viewer) > 0``) and extracts the solid
      cross-section cut-face cap with ``is_cut_cap=True``.
    * When ``max_voxels`` is set and exceeded, increases integer stride while
      mapping extracted coordinates back into exact original ``[0, shape - 1]``
      voxel space.
    """
    vol = np.asarray(volume)
    if vol.ndim != 3:
        raise ValueError(f"volume must be 3D, got shape {vol.shape}")
    if vol.size == 0 or float(vol.min()) == float(vol.max()):
        return _empty_surface(vol.shape, stride=1)

    if max_voxels is not None and int(max_voxels) < 1:
        raise ValueError(f"max_voxels must be >= 1 or None, got {max_voxels}")

    result = _extract_at_stride(vol, threshold, 1, slice_plane, viewer_eye, flip_side, cap_thickness)
    if max_voxels is None or result.count <= int(max_voxels):
        return result

    budget = int(max_voxels)
    max_dim = max(vol.shape)
    stride = max(2, int(math.ceil(math.sqrt(result.count / budget))))
    while stride <= max_dim:
        result = _extract_at_stride(
            vol, threshold, stride, slice_plane, viewer_eye, flip_side, cap_thickness
        )
        if result.count <= budget:
            return result
        stride += 1
    return result


def build_fixed_extending_box(volume_shape, plane, scale_factor=1.15):
    """Build a visual-only fixed-size extending X-ray reference frame around ``plane``.

    Its dimensions depend **strictly** on ``volume_shape`` (``scale_factor * max(volume_shape)``)
    and NEVER grow or shrink when the cutting plane is scaled.  Never pass this
    frame to ``Projector.project()``.
    """
    shape = tuple(int(s) for s in volume_shape)
    if len(shape) != 3 or any(s <= 0 for s in shape):
        raise ValueError(f"volume_shape must be 3 positive integers, got {volume_shape}")
    sf = float(scale_factor)
    if not math.isfinite(sf) or sf <= 0.0:
        raise ValueError(f"scale_factor must be finite and positive, got {scale_factor}")

    p0 = plane_centroid(*plane)
    u, v, n = plane_basis(*plane)
    span = sf * float(max(shape))
    half = 0.5 * span
    corners = np.array(
        [
            p0 - half * u - half * v,
            p0 + half * u - half * v,
            p0 + half * u + half * v,
            p0 - half * u + half * v,
        ],
        dtype=np.float64,
    )
    return {
        "corners": corners,
        "center": p0,
        "normal": n,
        "width": span,
        "height": span,
        "span": span,
    }
