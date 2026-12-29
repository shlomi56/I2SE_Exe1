"""Symmetry check projection, dual-color overlay compositing, and metrics.

Pure Python/NumPy core (Targets 4 & 4a) that works identically with both
Numba CPU and PyTorch GPU ``Projector`` instances.
"""

import math

import numpy as np

from .geometry import mirror_plane_across
from .viewer import apply_window_level


def project_symmetry_pair(projector, plane, mirror_point, mirror_normal):
    """Project ``plane`` and its reflection across ``(mirror_point, mirror_normal)``.

    Returns ``(left_frame, right_frame, mirrored_plane)``.
    """
    mirrored_plane = mirror_plane_across(plane, mirror_point, mirror_normal)
    frames = projector.project_batch([plane, mirrored_plane])
    return frames[0], frames[1], mirrored_plane


def compose_symmetry_overlay(
    left_frame,
    right_frame,
    window=255.0,
    level=127.5,
    opacity=0.5,
    flicker_phase=None,
    delta_only=False,
    delta_threshold=10.0,
    flip=False,
):
    """Composite Left (Red) and Mirrored Right (Blue) into a single RGB uint8 image.

    * ``opacity = 0.0`` -> Left (Red) only.
    * ``opacity = 0.5`` -> Full-brightness Red + Blue (symmetric regions appear
      balanced magenta/purple; asymmetries stand out as pure Red or pure Blue).
    * ``opacity = 1.0`` -> Mirrored Right (Blue) only.
    * ``flicker_phase`` in ``("left", "right")`` overrides ``opacity`` cleanly
      without re-projecting.
    * ``delta_only=True`` suppresses matched pixels (``|L - R| <= delta_threshold``)
      and highlights only asymmetric deltas in Red/Blue.
    """
    left_arr = np.asarray(left_frame, dtype=np.float32)
    right_arr = np.asarray(right_frame, dtype=np.float32)
    if left_arr.shape != right_arr.shape:
        raise ValueError(
            f"left_frame shape {left_arr.shape} does not match right_frame shape {right_arr.shape}"
        )

    op = float(opacity)
    if not math.isfinite(op) or op < 0.0 or op > 1.0:
        raise ValueError(f"opacity must be in [0.0, 1.0], got {opacity}")

    if flicker_phase is None:
        w_left = min(2.0 * (1.0 - op), 1.0)
        w_right = min(2.0 * op, 1.0)
    elif flicker_phase == "left":
        w_left, w_right = 1.0, 0.0
    elif flicker_phase == "right":
        w_left, w_right = 0.0, 1.0
    else:
        raise ValueError(f"flicker_phase must be None, 'left', or 'right', got '{flicker_phase}'")

    L = apply_window_level(left_arr, window, level).astype(np.float32)
    R = apply_window_level(right_arr, window, level).astype(np.float32)

    if delta_only:
        thresh = float(delta_threshold)
        if not math.isfinite(thresh) or thresh < 0.0:
            raise ValueError(f"delta_threshold must be finite and >= 0, got {delta_threshold}")
        asym_mask = np.abs(L - R) > thresh
        L = np.where(asym_mask, L, 0.0)
        R = np.where(asym_mask, R, 0.0)

    red = np.clip(np.rint(L * w_left), 0, 255).astype(np.uint8)
    green = np.zeros_like(red)
    blue = np.clip(np.rint(R * w_right), 0, 255).astype(np.uint8)
    rgb = np.stack([red, green, blue], axis=-1)
    if flip:
        rgb = np.ascontiguousarray(rgb[:, ::-1, :])
    return rgb


def symmetry_metrics(left_frame, right_frame, threshold=10.0):
    """Compute scalar asymmetry statistics between ``left_frame`` and ``right_frame``."""
    left_arr = np.asarray(left_frame, dtype=np.float64)
    right_arr = np.asarray(right_frame, dtype=np.float64)
    if left_arr.shape != right_arr.shape:
        raise ValueError(
            f"left_frame shape {left_arr.shape} does not match right_frame shape {right_arr.shape}"
        )
    thresh = float(threshold)
    if not math.isfinite(thresh) or thresh < 0.0:
        raise ValueError(f"threshold must be finite and >= 0, got {threshold}")

    if left_arr.size == 0:
        return {
            "mean_abs_diff": 0.0,
            "max_abs_diff": 0.0,
            "asymmetric_pixels": 0,
            "asymmetric_fraction": 0.0,
            "symmetric_fraction": 1.0,
        }

    abs_diff = np.abs(left_arr - right_arr)
    asym_mask = abs_diff > thresh
    asym_pixels = int(np.count_nonzero(asym_mask))
    asym_frac = float(asym_pixels / left_arr.size)
    return {
        "mean_abs_diff": float(abs_diff.mean()),
        "max_abs_diff": float(abs_diff.max()),
        "asymmetric_pixels": asym_pixels,
        "asymmetric_fraction": asym_frac,
        "symmetric_fraction": float(1.0 - asym_frac),
    }
