"""Tier 1 3D Slice Mode tests (Target 2)."""

import numpy as np
import pytest

from src.geometry import classify_half_space, rotate_plane, slice_volume_half_space
from src.voxel_mesh import extract_surface_voxels

pytestmark = pytest.mark.geometry


def _z_plane(z):
    return (
        np.array([4.0, 4.0, z]),
        np.array([28.0, 4.0, z]),
        np.array([4.0, 28.0, z]),
        np.array([28.0, 28.0, z]),
    )


def test_classify_half_space_viewer_awareness_and_flip():
    plane = _z_plane(16.0)
    pts = np.array(
        [
            [16.0, 16.0, 10.0],  # z < 16
            [16.0, 16.0, 16.0],  # z == 16 (on plane -> kept)
            [16.0, 16.0, 22.0],  # z > 16
        ]
    )
    eye_pos_z = np.array([16.0, 16.0, 60.0])
    mask_pos = classify_half_space(pts, plane, eye_pos_z)
    assert mask_pos.tolist() == [True, True, False]

    # Flipping camera to the opposite side flips which half is removed
    eye_neg_z = np.array([16.0, 16.0, -40.0])
    mask_neg = classify_half_space(pts, plane, eye_neg_z)
    assert mask_neg.tolist() == [False, True, True]

    # Explicit flip_side toggle also flips the clipped side
    mask_flipped = classify_half_space(pts, plane, eye_pos_z, flip_side=True)
    assert mask_flipped.tolist() == [False, True, True]


def test_unit_cube_midpoint_cut_exposes_solid_cap(vol_unit_cube):
    plane = _z_plane(16.0)
    eye = np.array([16.0, 16.0, 60.0])
    surf = extract_surface_voxels(vol_unit_cube, threshold=1, slice_plane=plane, viewer_eye=eye)
    coords = surf.coords.astype(np.int64)

    # All z > 16 removed; z <= 16 kept
    assert coords[:, 2].max() == 16
    assert coords[:, 2].min() == 8

    # Solid 16x16 cut-face cap at z = 16 (256 voxels, no hollow interior gap!)
    at_cut = coords[:, 2] == 16
    assert int(np.count_nonzero(at_cut)) == 16 * 16
    assert np.all(surf.is_cut_cap[at_cut])

    # Non-cut bottom face z = 8 is NOT marked as cut cap
    at_bottom = coords[:, 2] == 8
    assert not np.any(surf.is_cut_cap[at_bottom])


def test_oblique_cut_on_hollow_casing_exposes_walls(vol_symmetric_casing):
    oblique = rotate_plane(_z_plane(16.0), rx_deg=35.0, ry_deg=20.0)
    eye = np.array([40.0, 40.0, 50.0])
    surf = extract_surface_voxels(vol_symmetric_casing, threshold=1, slice_plane=oblique, viewer_eye=eye)
    assert surf.count > 0
    assert np.any(surf.is_cut_cap)
    # Every extracted voxel must satisfy the half-space keep condition
    kept = classify_half_space(surf.coords.astype(np.float64), oblique, eye)
    assert np.all(kept)


def test_slice_boundary_cases_all_clipped_and_all_kept(vol_unit_cube):
    eye = np.array([16.0, 16.0, 60.0])

    # Plane behind object (z = 2): entire cube [8..23] is on viewer side -> all clipped
    surf_behind = extract_surface_voxels(vol_unit_cube, threshold=1, slice_plane=_z_plane(2.0), viewer_eye=eye)
    assert surf_behind.count == 0

    # Plane in front of object (z = 30): entire cube is behind plane -> all 1352 surface voxels kept
    surf_front = extract_surface_voxels(vol_unit_cube, threshold=1, slice_plane=_z_plane(30.0), viewer_eye=eye)
    assert surf_front.count == 1352
    assert not np.any(surf_front.is_cut_cap)


def test_slice_mode_is_non_destructive(vol_unit_cube):
    snapshot = vol_unit_cube.copy()
    plane = _z_plane(16.0)
    eye = np.array([16.0, 16.0, 60.0])

    sliced_vol = slice_volume_half_space(vol_unit_cube, plane, eye)
    assert np.array_equal(vol_unit_cube, snapshot)
    assert np.all(sliced_vol[:, :, 17:] == 0)
    assert np.array_equal(sliced_vol[:, :, :17], snapshot[:, :, :17])

    _ = extract_surface_voxels(vol_unit_cube, threshold=1, slice_plane=plane, viewer_eye=eye)
    assert np.array_equal(vol_unit_cube, snapshot)
