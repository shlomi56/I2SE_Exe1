"""Tier 1 pure geometry unit tests (Targets 1a, 1b, 3)."""

import math

import numpy as np
import pytest

from src.geometry import (
    PlaneHistory,
    apply_scrub_delta,
    clamp_focal_point,
    decompose_plane_transform,
    default_focal_point,
    drag_plane_edge,
    pan_plane_from_2d_drag,
    plane_basis,
    plane_centroid,
    plane_normal,
    rotate_plane,
    scale_plane,
    scroll_plane_along_normal,
    snap_plane_to_point,
    transform_plane,
    translate_plane,
    translate_plane_local,
    validate_plane_geometry,
)

pytestmark = pytest.mark.geometry


def _rect_plane(z=16.0):
    """Axis-aligned 12x12 square centered at (16, 16, z), normal along +z."""
    a1 = np.array([10.0, 10.0, z])
    a2 = np.array([22.0, 10.0, z])
    b = np.array([10.0, 22.0, z])
    c = np.array([22.0, 22.0, z])
    return (a1, a2, b, c)


def _trapezoid_plane(z=16.0):
    """Valid isosceles trapezoid centered at (16, 16, z): top width 8, base width 16, height 10."""
    a1 = np.array([12.0, 11.0, z])
    a2 = np.array([20.0, 11.0, z])
    b = np.array([8.0, 21.0, z])
    c = np.array([24.0, 21.0, z])
    return (a1, a2, b, c)


def _triangle_plane(z=16.0):
    """Valid 3-point isosceles triangle (a1 == a2)."""
    a = np.array([16.0, 8.0, z])
    b = np.array([8.0, 22.0, z])
    c = np.array([24.0, 22.0, z])
    return (a, a.copy(), b, c)


def _pairwise_distances(plane):
    pts = [np.asarray(p, dtype=np.float64) for p in plane]
    return [float(np.linalg.norm(pts[i] - pts[j])) for i in range(4) for j in range(i + 1, 4)]


# ----------------------------------------------------------------------------- basis & centroid
def test_plane_basis_orthonormal_and_right_handed():
    p = _rect_plane(16.0)
    u, v, n = plane_basis(*p)
    np.testing.assert_allclose(u, [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(v, [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(n, [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(np.cross(u, v), n, atol=1e-12)
    np.testing.assert_allclose(plane_normal(*p), n, atol=1e-12)
    np.testing.assert_allclose(plane_centroid(*p), [16.0, 16.0, 16.0], atol=1e-12)


def test_plane_centroid_triangle_matches_three_unique_vertices():
    tri = _triangle_plane(10.0)
    expected = (tri[0] + tri[2] + tri[3]) / 3.0
    np.testing.assert_allclose(plane_centroid(*tri), expected, atol=1e-12)


def test_plane_basis_rejects_degenerate_planes():
    zero_base = (np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        plane_basis(*zero_base)
    collinear = (
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
        np.array([3.0, 0.0, 0.0]),
    )
    with pytest.raises(ValueError):
        plane_basis(*collinear)


# ----------------------------------------------------------------------------- translation (global & local)
def test_translate_plane_preserves_geometry():
    p = _trapezoid_plane()
    moved = translate_plane(p, 3.5, -2.25, 4.0)
    delta = np.array([3.5, -2.25, 4.0])
    for orig, new in zip(p, moved):
        np.testing.assert_allclose(new - orig, delta, atol=1e-12)
    np.testing.assert_allclose(plane_centroid(*moved) - plane_centroid(*p), delta, atol=1e-12)
    np.testing.assert_allclose(plane_normal(*moved), plane_normal(*p), atol=1e-12)
    np.testing.assert_allclose(_pairwise_distances(moved), _pairwise_distances(p), atol=1e-12)
    assert validate_plane_geometry(*moved)


def test_translate_plane_local_on_tilted_plane():
    tilted = rotate_plane(_trapezoid_plane(), rx_deg=30.0)
    u, v, n = plane_basis(*tilted)
    moved = translate_plane_local(tilted, 2.5, -1.5, 4.0)
    expected_shift = 2.5 * u - 1.5 * v + 4.0 * n
    np.testing.assert_allclose(plane_centroid(*moved) - plane_centroid(*tilted), expected_shift, atol=1e-12)
    np.testing.assert_allclose(plane_normal(*moved), n, atol=1e-12)
    assert validate_plane_geometry(*moved)


# ----------------------------------------------------------------------------- rotation
@pytest.mark.parametrize("angle", [-5.0, 5.0, 30.0, 45.0, -90.0, 180.0])
def test_rotate_plane_exact_normal_angle_and_rigid_invariants(angle):
    p = _trapezoid_plane()
    c0 = plane_centroid(*p)
    n0 = plane_normal(*p)
    rot = rotate_plane(p, rx_deg=angle)
    n1 = plane_normal(*rot)

    measured = math.degrees(math.acos(np.clip(float(np.dot(n0, n1)), -1.0, 1.0)))
    assert math.isclose(measured, abs(angle), abs_tol=1e-6)
    np.testing.assert_allclose(plane_centroid(*rot), c0, atol=1e-12)
    np.testing.assert_allclose(_pairwise_distances(rot), _pairwise_distances(p), atol=1e-12)
    assert validate_plane_geometry(*rot)


def test_rotate_plane_reversibility_and_full_revolution():
    p = _trapezoid_plane()
    back = rotate_plane(rotate_plane(p, ry_deg=5.0), ry_deg=-5.0)
    for orig, cur in zip(p, back):
        np.testing.assert_allclose(cur, orig, atol=1e-10)

    cur = p
    for _ in range(72):
        cur = rotate_plane(cur, rx_deg=5.0)
    for orig, end in zip(p, cur):
        np.testing.assert_allclose(end, orig, atol=1e-9)


def test_rotate_plane_local_vs_global_space():
    tilted = rotate_plane(_rect_plane(), rx_deg=45.0)
    # Local Z rotation spins plane around its own normal -> normal stays invariant!
    spun_local = rotate_plane(tilted, rz_deg=35.0, space="local")
    np.testing.assert_allclose(plane_normal(*spun_local), plane_normal(*tilted), atol=1e-12)
    assert validate_plane_geometry(*spun_local)


# ----------------------------------------------------------------------------- scale & round-trip
@pytest.mark.parametrize("k", [0.2, 0.5, 1.0, 2.5])
def test_scale_plane_valid_factors(k):
    p = _trapezoid_plane()
    c0 = plane_centroid(*p)
    scaled = scale_plane(p, k)
    np.testing.assert_allclose(plane_centroid(*scaled), c0, atol=1e-12)
    np.testing.assert_allclose(_pairwise_distances(scaled), [d * k for d in _pairwise_distances(p)], atol=1e-12)
    assert validate_plane_geometry(*scaled)


@pytest.mark.parametrize("bad_k", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_scale_plane_rejects_invalid_factors(bad_k):
    with pytest.raises(ValueError):
        scale_plane(_rect_plane(), bad_k)


def test_transform_and_decompose_round_trip():
    base = _trapezoid_plane()
    params = dict(tx=3.2, ty=-4.5, tz=1.8, rx_deg=15.0, ry_deg=-25.0, rz_deg=40.0, scale=1.35)
    transformed = transform_plane(base, **params, space="global")
    recovered = decompose_plane_transform(base, transformed)
    for key, expected in params.items():
        assert math.isclose(recovered[key], expected, abs_tol=1e-6), f"{key}: {recovered[key]} vs {expected}"

    rebuilt = transform_plane(base, **recovered, space="global")
    for a, b in zip(transformed, rebuilt):
        np.testing.assert_allclose(a, b, atol=1e-6)


# ----------------------------------------------------------------------------- scrub delta & 2D pan/scroll
def test_apply_scrub_delta_directions_modifiers_and_deadzone():
    # Right (+x) and up (-y) produce positive change
    assert apply_scrub_delta(10.0, dx_px=10.0, dy_px=0.0, sensitivity=0.5) == pytest.approx(15.0)
    assert apply_scrub_delta(10.0, dx_px=0.0, dy_px=-10.0, sensitivity=0.5) == pytest.approx(15.0)
    # Left (-x) and down (+y) produce negative change
    assert apply_scrub_delta(10.0, dx_px=-10.0, dy_px=0.0, sensitivity=0.5) == pytest.approx(5.0)
    assert apply_scrub_delta(10.0, dx_px=0.0, dy_px=10.0, sensitivity=0.5) == pytest.approx(5.0)
    # Shift fine = 0.1x
    assert apply_scrub_delta(10.0, dx_px=10.0, dy_px=0.0, sensitivity=1.0, fine=True) == pytest.approx(11.0)
    # Ctrl snap
    assert apply_scrub_delta(0.0, dx_px=12.0, dy_px=0.0, sensitivity=1.0, snap_step=5.0) == pytest.approx(10.0)
    # Deadzone (zero-drag click) leaves value unchanged
    assert apply_scrub_delta(42.0, dx_px=1.0, dy_px=-1.0, deadzone_px=3.0) == pytest.approx(42.0)


def test_2d_pan_respects_flip_and_scroll_steps_normal():
    p = rotate_plane(_rect_plane(), rx_deg=25.0)
    u, v, n = plane_basis(*p)

    # Grab-and-drag semantics: dragging image right (+dx) / down (+dy) shifts the
    # sampling plane in (-u, -v) when flip=False, and (+u, -v) when flip=True.
    panned_no_flip = pan_plane_from_2d_drag(p, dx_px=20.0, dy_px=10.0, view_width_px=120.0, view_height_px=120.0, flip=False)
    expected_no_flip = -(20.0 / 120.0) * 12.0 * u - (10.0 / 120.0) * 12.0 * v
    np.testing.assert_allclose(plane_centroid(*panned_no_flip) - plane_centroid(*p), expected_no_flip, atol=1e-12)

    panned_flip = pan_plane_from_2d_drag(p, dx_px=20.0, dy_px=10.0, view_width_px=120.0, view_height_px=120.0, flip=True)
    expected_flip = (20.0 / 120.0) * 12.0 * u - (10.0 / 120.0) * 12.0 * v
    np.testing.assert_allclose(plane_centroid(*panned_flip) - plane_centroid(*p), expected_flip, atol=1e-12)

    # Canonical scroll (viewer_eye=None) steps along +n
    scrolled = scroll_plane_along_normal(p, wheel_steps=3.0, step_voxels=1.0, fine=False)
    np.testing.assert_allclose(plane_centroid(*scrolled) - plane_centroid(*p), 3.0 * n, atol=1e-12)

    scrolled_fine = scroll_plane_along_normal(p, wheel_steps=-2.0, step_voxels=1.0, fine=True)
    np.testing.assert_allclose(plane_centroid(*scrolled_fine) - plane_centroid(*p), -0.5 * n, atol=1e-12)

    # Camera-oriented scroll: positive wheel_steps always advances deeper along gaze (-n_to_viewer)
    c0 = plane_centroid(*p)
    eye_pos = c0 + 50.0 * n
    eye_neg = c0 - 50.0 * n
    fwd_from_pos = scroll_plane_along_normal(p, wheel_steps=2.0, viewer_eye=eye_pos)
    fwd_from_neg = scroll_plane_along_normal(p, wheel_steps=2.0, viewer_eye=eye_neg)
    np.testing.assert_allclose(plane_centroid(*fwd_from_pos) - c0, -2.0 * n, atol=1e-12)
    np.testing.assert_allclose(plane_centroid(*fwd_from_neg) - c0, +2.0 * n, atol=1e-12)


# ----------------------------------------------------------------------------- undo/redo history & focal point
def test_plane_history_undo_redo_branching_and_capacity():
    p0 = _rect_plane(10.0)
    hist = PlaneHistory(p0, max_size=25)
    assert len(hist) == 1
    assert not hist.can_undo
    assert not hist.can_redo

    for i in range(1, 30):
        hist.push(translate_plane(p0, float(i), 0.0, 0.0))
    assert len(hist) == 25  # capped at max_size >= 20
    assert hist.can_undo
    assert not hist.can_redo

    prev = hist.undo()
    assert prev is not None
    assert hist.can_redo
    np.testing.assert_allclose(plane_centroid(*prev)[0], 16.0 + 28.0, atol=1e-12)

    redone = hist.redo()
    np.testing.assert_allclose(plane_centroid(*redone)[0], 16.0 + 29.0, atol=1e-12)

    # Branching after undo clears redo stack
    hist.undo()
    hist.undo()
    branched = translate_plane(p0, 99.0, 0.0, 0.0)
    hist.push(branched)
    assert not hist.can_redo
    np.testing.assert_allclose(plane_centroid(*hist.current)[0], 16.0 + 99.0, atol=1e-12)


def test_focal_point_clamping_default_and_snap():
    shape = (32, 40, 24)
    np.testing.assert_allclose(default_focal_point(shape), [15.5, 19.5, 11.5])
    np.testing.assert_allclose(clamp_focal_point([-5.0, 50.0, 10.0], shape), [0.0, 39.0, 10.0])
    with pytest.raises(ValueError):
        clamp_focal_point([float("nan"), 1.0, 1.0], shape)
    with pytest.raises(ValueError):
        clamp_focal_point([1.0, float("inf"), 1.0], shape)

    p = rotate_plane(_trapezoid_plane(), rx_deg=20.0)
    target = np.array([12.0, 20.0, 16.0])
    snapped = snap_plane_to_point(p, target)
    np.testing.assert_allclose(plane_centroid(*snapped), target, atol=1e-12)
    np.testing.assert_allclose(plane_normal(*snapped), plane_normal(*p), atol=1e-12)
    np.testing.assert_allclose(_pairwise_distances(snapped), _pairwise_distances(p), atol=1e-12)
    assert validate_plane_geometry(*snapped)


# ----------------------------------------------------------------------------- edge-hinge dragging (Target 3)
@pytest.mark.parametrize(
    "edge,hinge_indices",
    [("top", (2, 3)), ("bottom", (0, 1)), ("left", (1, 3)), ("right", (0, 2))],
)
def test_drag_plane_edge_preserves_coplanarity_hinge_and_validity(edge, hinge_indices):
    p = _trapezoid_plane()
    tilted = drag_plane_edge(p, edge, angle_deg=25.0)
    assert validate_plane_geometry(*tilted)

    # Opposite hinge endpoints stay anchored
    for idx in hinge_indices:
        np.testing.assert_allclose(tilted[idx], p[idx], atol=1e-9)

    # All 4 corners strictly coplanar
    p0 = plane_centroid(*tilted)
    n = plane_normal(*tilted)
    for corner in tilted:
        assert abs(float(np.dot(corner - p0, n))) < 1e-6

    # Normal rotated by exact 25 deg
    n0 = plane_normal(*p)
    angle = math.degrees(math.acos(np.clip(float(np.dot(n0, n)), -1.0, 1.0)))
    assert math.isclose(angle, 25.0, abs_tol=1e-6)


def test_drag_plane_edge_vertical_delta_equals_span_gives_45_deg():
    p = _rect_plane(16.0)  # height span from bottom (y=22) to top (y=10) is 12.0
    tilted = drag_plane_edge(p, "top", delta=[0.0, 0.0, 12.0])
    n0 = plane_normal(*p)
    n1 = plane_normal(*tilted)
    angle = math.degrees(math.acos(np.clip(float(np.dot(n0, n1)), -1.0, 1.0)))
    assert math.isclose(angle, 45.0, abs_tol=1e-6)
    assert validate_plane_geometry(*tilted)
    np.testing.assert_allclose(tilted[2], p[2], atol=1e-9)
    np.testing.assert_allclose(tilted[3], p[3], atol=1e-9)


def test_drag_plane_edge_degenerate_guards():
    rect = _rect_plane(16.0)
    # Collapsing top edge (y=10) onto bottom hinge (y=22) -> delta = [0, +12, 0]
    with pytest.raises(ValueError):
        drag_plane_edge(rect, "top", delta=[0.0, 12.0, 0.0])

    # Dragging bottom of 3-point triangle (zero-length top hinge a1 == a2)
    tri = _triangle_plane(16.0)
    with pytest.raises(ValueError):
        drag_plane_edge(tri, "bottom", angle_deg=15.0)

    # Non-finite inputs
    with pytest.raises(ValueError):
        drag_plane_edge(rect, "top", angle_deg=float("nan"))
    with pytest.raises(ValueError):
        drag_plane_edge(rect, "top", delta=[0.0, float("inf"), 0.0])
