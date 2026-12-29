"""Tier 1 Symmetry Check Mode, Mirroring Line & Opacity/Flicker tests (Targets 4 & 4a)."""

import math

import numpy as np
import pytest

from src.geometry import (
    auto_center_mirror_plane,
    build_mirror_plane,
    mirror_plane_across,
    mirror_points,
    plane_mirror_intersection_line,
    plane_normal,
    plane_centroid,
    validate_plane_geometry,
)
from src.projection_gpu import Projector, TorchProjector, available_gpu_devices
from src.symmetry import compose_symmetry_overlay, project_symmetry_pair, symmetry_metrics

pytestmark = pytest.mark.geometry


def _axial_plane_for_symmetry(z=16.0):
    """Full-width axial cutting plane spanning both halves of (32, 32, 32)."""
    return (
        np.array([4.0, 4.0, z]),
        np.array([28.0, 4.0, z]),
        np.array([4.0, 28.0, z]),
        np.array([28.0, 28.0, z]),
    )


# ----------------------------------------------------------------------------- mirror math invariants
def test_mirror_points_involution_fixed_points_and_isometry():
    m0 = np.array([15.5, 15.5, 15.5])
    mn = np.array([1.0, 1.0, 0.0])  # oblique 45 deg normal
    pts = np.array(
        [
            [3.0, 7.0, 11.0],
            [20.0, 5.0, 15.0],
            [15.5, 15.5, 15.5],  # on mirror plane
        ]
    )
    reflected = mirror_points(pts, m0, mn)
    double_reflected = mirror_points(reflected, m0, mn)
    # Involution
    np.testing.assert_allclose(double_reflected, pts, atol=1e-12)
    # Fixed point on plane
    np.testing.assert_allclose(reflected[2], pts[2], atol=1e-12)
    # Pairwise distances preserved
    assert math.isclose(
        float(np.linalg.norm(reflected[0] - reflected[1])),
        float(np.linalg.norm(pts[0] - pts[1])),
        abs_tol=1e-12,
    )


def test_mirror_plane_across_preserves_validity():
    plane = _axial_plane_for_symmetry()
    m0, mn = build_mirror_plane((32, 32, 32), axis="x", tilt_deg=20.0)
    mirrored = mirror_plane_across(plane, m0, mn)
    assert validate_plane_geometry(*mirrored)


# ----------------------------------------------------------------------------- 3D mirroring line on cutting plane
def test_plane_mirror_intersection_line_axis_aligned_and_oblique():
    plane = _axial_plane_for_symmetry(z=16.0)
    p_c = plane_centroid(*plane)
    p_n = plane_normal(*plane)

    # Axis-aligned x = 15.5 cuts [4..28] x [4..28] at z=16 from (15.5, 4, 16) to (15.5, 28, 16)
    m0, mn = build_mirror_plane((32, 32, 32), axis="x")
    seg = plane_mirror_intersection_line(plane, m0, mn)
    assert seg is not None
    s0, s1 = seg
    np.testing.assert_allclose(s0, [15.5, 4.0, 16.0], atol=1e-9)
    np.testing.assert_allclose(s1, [15.5, 28.0, 16.0], atol=1e-9)

    # 45-deg oblique mirror plane x = y (normal [1, -1, 0], passing through (15.5, 15.5, 15.5))
    m0_ob = np.array([15.5, 15.5, 15.5])
    mn_ob = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    seg_ob = plane_mirror_intersection_line(plane, m0_ob, mn_ob)
    assert seg_ob is not None
    o0, o1 = seg_ob
    np.testing.assert_allclose(o0, [4.0, 4.0, 16.0], atol=1e-9)
    np.testing.assert_allclose(o1, [28.0, 28.0, 16.0], atol=1e-9)
    # Endpoints lie on BOTH the cutting plane and the mirror plane
    for pt in (o0, o1):
        assert abs(float(np.dot(pt - p_c, p_n))) < 1e-6
        assert abs(float(np.dot(pt - m0_ob, mn_ob))) < 1e-6


def test_plane_mirror_intersection_line_disjoint_coplanar_and_triangle():
    plane = _axial_plane_for_symmetry(z=16.0)
    # Disjoint mirror plane at x = 30
    assert plane_mirror_intersection_line(plane, [30.0, 16.0, 16.0], [1.0, 0.0, 0.0]) is None
    # Coplanar mirror plane z = 16
    assert plane_mirror_intersection_line(plane, [16.0, 16.0, 16.0], [0.0, 0.0, 1.0]) is None
    # Single-vertex touch at (4, 4, 16) along x + y = 8
    assert plane_mirror_intersection_line(plane, [4.0, 4.0, 16.0], [1.0, 1.0, 0.0]) is None

    # 3-point triangle cut down its axis of symmetry x = 16
    tri = (
        np.array([16.0, 4.0, 16.0]),
        np.array([16.0, 4.0, 16.0]),
        np.array([6.0, 24.0, 16.0]),
        np.array([26.0, 24.0, 16.0]),
    )
    seg = plane_mirror_intersection_line(tri, [16.0, 16.0, 16.0], [1.0, 0.0, 0.0])
    assert seg is not None
    np.testing.assert_allclose(seg[0], [16.0, 4.0, 16.0], atol=1e-9)
    np.testing.assert_allclose(seg[1], [16.0, 24.0, 16.0], atol=1e-9)


# ----------------------------------------------------------------------------- symmetric vs asymmetric projection
def test_symmetric_casing_zero_asymmetry(vol_symmetric_casing):
    proj = Projector(vol_symmetric_casing, backend="cpu", interpolation="nearest")
    m0, mn = build_mirror_plane(vol_symmetric_casing.shape, axis="x")
    left, right, _ = project_symmetry_pair(proj, _axial_plane_for_symmetry(), m0, mn)

    stats = symmetry_metrics(left, right, threshold=10.0)
    assert stats["mean_abs_diff"] == 0.0
    assert stats["asymmetric_fraction"] == 0.0
    assert stats["symmetric_fraction"] == 1.0

    rgb = compose_symmetry_overlay(left, right, opacity=0.5)
    assert np.array_equal(rgb[:, :, 0], rgb[:, :, 2])  # equal Red and Blue everywhere
    assert np.all(rgb[:, :, 1] == 0)


def test_asymmetric_casing_detects_boss_in_red_and_blue(vol_asymmetric_casing):
    proj = Projector(vol_asymmetric_casing, backend="cpu", interpolation="nearest")
    m0, mn = build_mirror_plane(vol_asymmetric_casing.shape, axis="x")
    left, right, _ = project_symmetry_pair(proj, _axial_plane_for_symmetry(), m0, mn)

    stats = symmetry_metrics(left, right, threshold=10.0)
    assert stats["asymmetric_fraction"] > 0.0
    assert stats["mean_abs_diff"] > 0.0

    rgb = compose_symmetry_overlay(left, right, opacity=0.5)
    red_only = (rgb[:, :, 0] > 0) & (rgb[:, :, 2] == 0)
    blue_only = (rgb[:, :, 2] > 0) & (rgb[:, :, 0] == 0)
    assert np.any(red_only)
    assert np.any(blue_only)


def test_oblique_45_deg_mirror_plane_zero_asymmetry():
    # Build a 32x32x32 volume strictly symmetric across x == y (V[x, y, z] == V[y, x, z])
    vol = np.zeros((32, 32, 32), dtype=np.uint8)
    for x in range(6, 26):
        for y in range(6, 26):
            if abs(x - y) <= 5:
                vol[x, y, 8:24] = 190
    assert np.array_equal(vol, np.swapaxes(vol, 0, 1))

    proj = Projector(vol, backend="cpu", interpolation="nearest")
    m0 = np.array([15.5, 15.5, 15.5])
    mn = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    left, right, _ = project_symmetry_pair(proj, _axial_plane_for_symmetry(z=16.0), m0, mn)
    stats = symmetry_metrics(left, right, threshold=1.0)
    assert stats["mean_abs_diff"] == 0.0
    assert stats["asymmetric_fraction"] == 0.0


# ----------------------------------------------------------------------------- opacity, flicker & delta-only (Target 4a)
def test_opacity_and_flicker_controls():
    left = np.full((8, 8), 200.0, dtype=np.float32)
    right = np.full((8, 8), 255.0, dtype=np.float32)

    # opacity = 0.0 -> Left (Red) only
    rgb0 = compose_symmetry_overlay(left, right, opacity=0.0)
    assert np.all(rgb0[:, :, 0] == 200)
    assert np.all(rgb0[:, :, 2] == 0)

    # opacity = 1.0 -> Right (Blue) only
    rgb1 = compose_symmetry_overlay(left, right, opacity=1.0)
    assert np.all(rgb1[:, :, 0] == 0)
    assert np.all(rgb1[:, :, 2] == 255)

    # opacity = 0.5 -> full-brightness Red + Blue without uint8 overflow
    rgb_mid = compose_symmetry_overlay(left, right, opacity=0.5)
    assert np.all(rgb_mid[:, :, 0] == 200)
    assert np.all(rgb_mid[:, :, 2] == 255)

    # flicker_phase overrides opacity cleanly
    fl_left = compose_symmetry_overlay(left, right, opacity=0.9, flicker_phase="left")
    assert np.all(fl_left[:, :, 0] == 200) and np.all(fl_left[:, :, 2] == 0)
    fl_right = compose_symmetry_overlay(left, right, opacity=0.1, flicker_phase="right")
    assert np.all(fl_right[:, :, 0] == 0) and np.all(fl_right[:, :, 2] == 255)


def test_delta_only_suppresses_matched_and_highlights_asymmetric(vol_symmetric_casing, vol_asymmetric_casing):
    m0, mn = build_mirror_plane((32, 32, 32), axis="x")
    plane = _axial_plane_for_symmetry()

    # Symmetric control -> all-black under delta_only=True
    proj_sym = Projector(vol_symmetric_casing, backend="cpu", interpolation="nearest")
    l_sym, r_sym, _ = project_symmetry_pair(proj_sym, plane, m0, mn)
    delta_sym = compose_symmetry_overlay(l_sym, r_sym, delta_only=True, delta_threshold=10.0)
    assert np.all(delta_sym == 0)

    # Asymmetric casing -> matched walls suppressed, boss pixels brightly lit
    proj_asym = Projector(vol_asymmetric_casing, backend="cpu", interpolation="nearest")
    l_asym, r_asym, _ = project_symmetry_pair(proj_asym, plane, m0, mn)
    delta_asym = compose_symmetry_overlay(l_asym, r_asym, delta_only=True, delta_threshold=10.0)
    full_asym = compose_symmetry_overlay(l_asym, r_asym, delta_only=False)
    assert np.any(delta_asym > 0)
    assert np.count_nonzero(delta_asym) < np.count_nonzero(full_asym)


# ----------------------------------------------------------------------------- auto-center mirror plane
def test_auto_center_mirror_plane_finds_shifted_object_center():
    # Build a symmetric hollow shell shifted off-center in x: [12:28] -> true center x = 19.5
    vol = np.zeros((32, 32, 32), dtype=np.uint8)
    vol[12:28, 8:24, 8:24] = 200
    vol[15:25, 11:21, 11:21] = 0

    m0, mn = auto_center_mirror_plane(vol, threshold=1, axis="x")
    assert math.isclose(float(m0[0]), 19.5, abs_tol=1e-6)
    assert not math.isclose(float(m0[0]), 15.5, abs_tol=1e-3)

    # Projecting across the auto-centered mirror plane yields zero asymmetry
    plane = (
        np.array([10.0, 6.0, 16.0]),
        np.array([29.0, 6.0, 16.0]),
        np.array([10.0, 25.0, 16.0]),
        np.array([29.0, 25.0, 16.0]),
    )
    proj = Projector(vol, backend="cpu", interpolation="nearest")
    left, right, _ = project_symmetry_pair(proj, plane, m0, mn)
    stats = symmetry_metrics(left, right, threshold=1.0)
    assert stats["mean_abs_diff"] == 0.0
    assert stats["asymmetric_fraction"] == 0.0


# ----------------------------------------------------------------------------- Numba CPU vs PyTorch parity
@pytest.mark.parametrize("torch_device", ["cpu"] + available_gpu_devices())
def test_symmetry_pair_numba_torch_parity(vol_asymmetric_casing, torch_device):
    m0, mn = build_mirror_plane(vol_asymmetric_casing.shape, axis="x")
    plane = _axial_plane_for_symmetry()

    l_cpu, r_cpu, _ = project_symmetry_pair(
        Projector(vol_asymmetric_casing, backend="cpu", interpolation="nearest"), plane, m0, mn
    )
    l_torch, r_torch, _ = project_symmetry_pair(
        TorchProjector(vol_asymmetric_casing, device=torch_device, interpolation="nearest"), plane, m0, mn
    )
    np.testing.assert_allclose(l_torch, l_cpu, atol=1e-5)
    np.testing.assert_allclose(r_torch, r_cpu, atol=1e-5)
