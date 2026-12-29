"""Contract tests for the Python <-> Three.js voxel viewport and 2D slice canvas (Phase 3)."""

import base64
import json
import math

import numpy as np
import pytest

from components.slice_canvas import build_slice_canvas_payload, encode_rgb_png_b64
from components.voxel_viewport import (
    VALID_GIZMO_MODES,
    VALID_GIZMO_SPACES,
    build_viewport_payload,
    pack_voxel_surface_b64,
)
from src.geometry import (
    PlaneHistory,
    build_mirror_plane,
    build_overscan_plane,
    decompose_plane_transform,
    default_focal_point,
    pan_plane_from_2d_drag,
    plane_centroid,
    scale_plane,
    scroll_plane_along_normal,
    snap_plane_to_point,
    transform_plane,
    validate_plane_geometry,
)
from src.voxel_mesh import extract_surface_voxels

pytestmark = [pytest.mark.ui, pytest.mark.geometry]


def _base_plane():
    return (
        np.array([8.0, 8.0, 16.0]),
        np.array([24.0, 8.0, 16.0]),
        np.array([8.0, 24.0, 16.0]),
        np.array([24.0, 24.0, 16.0]),
    )


def test_voxel_binary_packing_round_trip(vol_unit_cube):
    surf = extract_surface_voxels(vol_unit_cube, threshold=1)
    packed = pack_voxel_surface_b64(surf)
    assert packed["count"] == surf.count == 1352
    assert packed["stride"] == 1
    assert packed["volume_shape"] == [32, 32, 32]

    coords = np.frombuffer(base64.b64decode(packed["coords_b64"]), dtype="<u2").reshape(-1, 3)
    intens = np.frombuffer(base64.b64decode(packed["intensities_b64"]), dtype=np.uint8)
    caps = np.frombuffer(base64.b64decode(packed["cut_cap_b64"]), dtype=np.uint8)
    assert np.array_equal(coords, surf.coords)
    assert np.array_equal(intens, surf.intensities)
    assert np.array_equal(caps, surf.is_cut_cap.astype(np.uint8))


def test_viewport_payload_is_json_serializable_and_deterministic(vol_unit_cube):
    plane = _base_plane()
    surf = extract_surface_voxels(vol_unit_cube, threshold=1)
    p1 = build_viewport_payload(
        volume_shape=vol_unit_cube.shape,
        surface=surf,
        mesh_key="unit:T1",
        active_plane=plane,
        base_plane=plane,
        planes=[plane],
        gizmo_mode="rotate",
        gizmo_space="local",
        camera_roll_deg=90.0,
    )
    p2 = build_viewport_payload(
        volume_shape=vol_unit_cube.shape,
        surface=surf,
        mesh_key="unit:T1",
        active_plane=plane,
        base_plane=plane,
        planes=[plane],
        gizmo_mode="rotate",
        gizmo_space="local",
        camera_roll_deg=90.0,
    )
    s1 = json.dumps(p1, sort_keys=True)
    s2 = json.dumps(p2, sort_keys=True)
    assert s1 == s2
    assert p1["gizmo_mode"] == "rotate"
    assert p1["gizmo_space"] == "local"
    assert p1["camera_roll_deg"] == pytest.approx(90.0)


def test_viewport_payload_fixed_box_invariant_across_scales(vol_unit_cube):
    base = _base_plane()
    surf = extract_surface_voxels(vol_unit_cube, threshold=1)
    ref = build_viewport_payload(vol_unit_cube.shape, surf, "k", base)["extending_box"]

    for scale in (0.2, 0.5, 1.0, 2.5):
        scaled = scale_plane(base, scale)
        payload = build_viewport_payload(vol_unit_cube.shape, surf, "k", scaled, base_plane=base)
        assert payload["extending_box"]["width"] == pytest.approx(ref["width"], abs=1e-12)
        assert payload["extending_box"]["height"] == pytest.approx(ref["height"], abs=1e-12)
        assert payload["extending_box"]["span"] == pytest.approx(ref["span"], abs=1e-12)
        np.testing.assert_allclose(payload["extending_box"]["corners"], ref["corners"], atol=1e-12)
        assert payload["plane_transform"]["scale"] == pytest.approx(scale, abs=1e-6)


def test_viewport_payload_focal_point_clamping_orbit_target_and_snap(vol_unit_cube):
    base = _base_plane()
    surf = extract_surface_voxels(vol_unit_cube, threshold=1)

    # Default orbit_target is volume center when focal_active=False
    p_default = build_viewport_payload(
        vol_unit_cube.shape, surf, "k", base, focal_point=[50.0, -5.0, 12.0], focal_active=False
    )
    np.testing.assert_allclose(p_default["focal_point"], [31.0, 0.0, 12.0])
    np.testing.assert_allclose(p_default["orbit_target"], default_focal_point(vol_unit_cube.shape))

    # Active focal point updates orbit_target to clamped voxel coordinates
    p_active = build_viewport_payload(
        vol_unit_cube.shape, surf, "k", base, focal_point=[10.0, 19.0, 15.0], focal_active=True
    )
    np.testing.assert_allclose(p_active["orbit_target"], [10.0, 19.0, 15.0])

    # Clearing focal_point restores volume center
    p_cleared = build_viewport_payload(
        vol_unit_cube.shape, surf, "k", base, focal_point=None, focal_active=True
    )
    np.testing.assert_allclose(p_cleared["orbit_target"], [15.5, 15.5, 15.5])

    # Non-finite focal_point raises ValueError
    with pytest.raises(ValueError):
        build_viewport_payload(vol_unit_cube.shape, surf, "k", base, focal_point=[float("nan"), 1.0, 1.0])

    # Snap plane to focal point preserves orientation and validity
    snapped = snap_plane_to_point(base, p_active["focal_point"])
    np.testing.assert_allclose(plane_centroid(*snapped), [10.0, 19.0, 15.0], atol=1e-12)
    assert validate_plane_geometry(*snapped)


def test_viewport_payload_validates_gizmo_modes_spaces_and_camera_roll(vol_unit_cube):
    base = _base_plane()
    surf = extract_surface_voxels(vol_unit_cube, threshold=1)
    for mode in VALID_GIZMO_MODES:
        for space in VALID_GIZMO_SPACES:
            p = build_viewport_payload(vol_unit_cube.shape, surf, "k", base, gizmo_mode=mode, gizmo_space=space)
            assert p["gizmo_mode"] == mode
            assert p["gizmo_space"] == space

    with pytest.raises(ValueError):
        build_viewport_payload(vol_unit_cube.shape, surf, "k", base, gizmo_mode="bogus")
    with pytest.raises(ValueError):
        build_viewport_payload(vol_unit_cube.shape, surf, "k", base, gizmo_space="tangent")
    with pytest.raises(ValueError):
        build_viewport_payload(vol_unit_cube.shape, surf, "k", base, camera_roll_deg=float("nan"))

    # Roll normalization wraps cleanly into [-180, 180)
    wrapped = build_viewport_payload(vol_unit_cube.shape, surf, "k", base, camera_roll_deg=270.0)
    assert wrapped["camera_roll_deg"] == pytest.approx(-90.0)


def test_viewport_payload_includes_mirror_intersection_line_when_enabled(vol_symmetric_casing):
    base = _base_plane()
    surf = extract_surface_voxels(vol_symmetric_casing, threshold=1)
    mirror = build_mirror_plane(vol_symmetric_casing.shape, axis="x")
    p = build_viewport_payload(vol_symmetric_casing.shape, surf, "k", base, mirror_plane=mirror)
    assert p["mirror_plane"] is not None
    seg = p["mirror_plane"]["intersection_line"]
    assert seg is not None and len(seg) == 2
    np.testing.assert_allclose(seg[0], [15.5, 8.0, 16.0], atol=1e-9)
    np.testing.assert_allclose(seg[1], [15.5, 24.0, 16.0], atol=1e-9)


def test_two_way_canonical_sync_and_history_round_trip(vol_unit_cube):
    base = _base_plane()
    hist = PlaneHistory(base, max_size=30)
    edited = transform_plane(base, tx=2.0, ty=-3.0, tz=1.5, rx_deg=5.0, ry_deg=-10.0, rz_deg=15.0, scale=0.8)
    hist.push(edited)
    surf = extract_surface_voxels(vol_unit_cube, threshold=1)
    payload = build_viewport_payload(
        vol_unit_cube.shape, surf, "k", edited, base_plane=base, can_undo=hist.can_undo, can_redo=hist.can_redo
    )
    assert payload["can_undo"] is True
    assert payload["can_redo"] is False
    recovered = payload["plane_transform"]
    rebuilt = transform_plane(base, **recovered)
    for a, b in zip(edited, rebuilt):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_slice_canvas_payload_and_2d_pan_scroll_contract():
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[10:20, 15:30] = [200, 180, 160]
    b64 = encode_rgb_png_b64(img)
    assert len(b64) > 20
    payload = build_slice_canvas_payload(img, flip=True, height=580)
    assert payload["img_width"] == 48
    assert payload["img_height"] == 32
    assert payload["flip"] is True
    assert payload["height"] == 580

    # Pan & scroll stay valid and update canonical plane state cleanly
    base = _base_plane()
    panned = pan_plane_from_2d_drag(base, dx_px=32.0, dy_px=-16.0, view_width_px=512.0, view_height_px=512.0, flip=True)
    assert validate_plane_geometry(*panned)
    scrolled = scroll_plane_along_normal(panned, wheel_steps=2, step_voxels=1.0, fine=False)
    assert validate_plane_geometry(*scrolled)
    assert math.isclose(float(plane_centroid(*scrolled)[2] - plane_centroid(*panned)[2]), 2.0, abs_tol=1e-9)

    # Verify visual pan direction on a real projected image (feature moves right/down with cursor!)
    from src.projection_gpu import Projector
    from src.viewer import style_frame

    vol = np.zeros((32, 32, 32), dtype=np.uint8)
    vol[15:18, 15:18, 15:18] = 250
    proj = Projector(vol, backend="cpu", interpolation="nearest")
    for flip_mode in (False, True):
        img0 = style_frame(proj.project(*base), flip=flip_mode)[:, :, 0]
        r0, c0 = np.argwhere(img0 > 100).mean(axis=0)
        moved = pan_plane_from_2d_drag(base, dx_px=64.0, dy_px=32.0, view_width_px=256.0, view_height_px=256.0, flip=flip_mode)
        img1 = style_frame(proj.project(*moved), flip=flip_mode)[:, :, 0]
        r1, c1 = np.argwhere(img1 > 100).mean(axis=0)
        assert c1 > c0, f"dragging right must move image feature right (flip={flip_mode})"
        assert r1 > r0, f"dragging down must move image feature down (flip={flip_mode})"


def test_viewport_payload_live_update_and_event_ack(vol_unit_cube):
    base = _base_plane()
    surf = extract_surface_voxels(vol_unit_cube, threshold=1)
    p = build_viewport_payload(
        vol_unit_cube.shape, surf, "k", base, live_update=False, last_handled_event_id=7
    )
    assert p["live_update"] is False
    assert p["last_handled_event_id"] == 7


def test_overscan_plane_center_matches_active_plane_and_payload(vol_unit_cube):
    from src.projection_gpu import Projector

    base = _base_plane()  # 16x16 square at z=16
    os_plane, ox, oy = build_overscan_plane(base, margin_ratio=0.5, max_dim=256)
    assert validate_plane_geometry(*os_plane)
    assert ox == pytest.approx(2.0)
    assert oy == pytest.approx(2.0)

    # Center crop of overscanned projection matches active_plane projection identically
    proj = Projector(vol_unit_cube, backend="cpu", interpolation="nearest")
    f_base = proj.project(*base)
    f_os = proj.project(*os_plane)
    pad_y = (f_os.shape[0] - f_base.shape[0]) // 2
    pad_x = (f_os.shape[1] - f_base.shape[1]) // 2
    center_crop = f_os[pad_y : pad_y + f_base.shape[0], pad_x : pad_x + f_base.shape[1]]
    assert np.array_equal(center_crop, f_base)

    # Triangular plane returns 1.0x unchanged
    tri = (np.array([16.0, 8.0, 16.0]), np.array([16.0, 8.0, 16.0]), np.array([8.0, 24.0, 16.0]), np.array([24.0, 24.0, 16.0]))
    _, tox, toy = build_overscan_plane(tri)
    assert tox == 1.0 and toy == 1.0

    # Slice canvas payload carries view dimensions and overscan factors
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    sc_payload = build_slice_canvas_payload(img, overscan_x=2.0, overscan_y=2.0)
    assert sc_payload["overscan_x"] == 2.0
    assert sc_payload["view_width"] == 32
    assert sc_payload["view_height"] == 32
