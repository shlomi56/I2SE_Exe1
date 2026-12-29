"""Tier 1 voxel extraction and fixed-size extending X-ray box tests (Targets 1 & 1a)."""

import numpy as np
import pytest

from src.geometry import scale_plane
from src.projection_gpu import Projector
from src.voxel_mesh import build_fixed_extending_box, extract_surface_voxels

pytestmark = pytest.mark.geometry


def _sample_plane():
    return (
        np.array([10.0, 10.0, 16.0]),
        np.array([22.0, 10.0, 16.0]),
        np.array([10.0, 22.0, 16.0]),
        np.array([22.0, 22.0, 16.0]),
    )


def test_unit_cube_exact_six_outer_faces_only(vol_unit_cube):
    surf = extract_surface_voxels(vol_unit_cube, threshold=1)
    # 16^3 - 14^3 = 4096 - 2744 = 1352 surface voxels on [8..23]^3
    assert surf.count == 1352
    assert surf.stride == 1
    assert not np.any(surf.is_cut_cap)

    coords = surf.coords.astype(np.int64)
    # Every coordinate strictly inside [8..23]
    assert coords.min() == 8
    assert coords.max() == 23
    # Every voxel lies on at least one of the 6 outer faces (zero interior voxels)
    on_face = (
        (coords[:, 0] == 8)
        | (coords[:, 0] == 23)
        | (coords[:, 1] == 8)
        | (coords[:, 1] == 23)
        | (coords[:, 2] == 8)
        | (coords[:, 2] == 23)
    )
    assert np.all(on_face)
    assert np.all(surf.intensities == 200)


def test_multi_feature_coordinate_and_intensity_fidelity(vol_multi_feature):
    surf = extract_surface_voxels(vol_multi_feature, threshold=200)
    coords = surf.coords.astype(np.int64)
    # Bright cluster is [10:14, 18:22, 14:18] (4x4x4 cube: 4^3 - 2^3 = 56 surface voxels)
    assert surf.count == 56
    assert coords[:, 0].min() == 10 and coords[:, 0].max() == 13
    assert coords[:, 1].min() == 18 and coords[:, 1].max() == 21
    assert coords[:, 2].min() == 14 and coords[:, 2].max() == 17

    # Exact intensity preservation and coordinate alignment with Projector
    for (x, y, z), val in zip(coords, surf.intensities):
        assert vol_multi_feature[x, y, z] == val == 230

    # Projecting a z=15 slice through the cluster hits the exact same voxel intensities
    plane = (
        np.array([8.0, 16.0, 15.0]),
        np.array([16.0, 16.0, 15.0]),
        np.array([8.0, 24.0, 15.0]),
        np.array([16.0, 24.0, 15.0]),
    )
    proj = Projector(vol_multi_feature, backend="cpu", interpolation="nearest")
    img = proj.project(*plane)
    assert np.max(img) == 230.0


def test_gradient_intensity_preservation(vol_gradient):
    surf = extract_surface_voxels(vol_gradient, threshold=50)
    assert surf.count > 0
    for (x, y, z), val in zip(surf.coords.astype(np.int64), surf.intensities):
        assert val == vol_gradient[x, y, z] == x + 2 * y + 4 * z


def test_empty_and_constant_volumes_return_zero_voxels():
    zeros = np.zeros((16, 16, 16), dtype=np.uint8)
    const = np.full((16, 16, 16), 128, dtype=np.uint8)
    for vol in (zeros, const):
        surf = extract_surface_voxels(vol, threshold=1)
        assert surf.count == 0
        assert surf.coords.shape == (0, 3)
        assert surf.intensities.shape == (0,)
        assert surf.is_cut_cap.shape == (0,)


def test_voxel_budget_striding_maps_back_to_original_bounds(vol_unit_cube):
    surf = extract_surface_voxels(vol_unit_cube, threshold=1, max_voxels=400)
    assert 0 < surf.count <= 400
    assert surf.stride >= 2
    coords = surf.coords.astype(np.int64)
    assert np.all(coords >= 0)
    assert np.all(coords < np.array(vol_unit_cube.shape))
    # All coordinates remain exact multiples of stride and match underlying volume values
    assert np.all(coords % surf.stride == 0)
    for (x, y, z), val in zip(coords, surf.intensities):
        assert val == vol_unit_cube[x, y, z]


def test_fixed_size_extending_box_invariant_across_plane_scales(vol_unit_cube):
    base_plane = _sample_plane()
    ref = build_fixed_extending_box(vol_unit_cube.shape, base_plane, scale_factor=1.15)
    expected_span = 1.15 * 32.0
    assert ref["width"] == pytest.approx(expected_span)
    assert ref["height"] == pytest.approx(expected_span)
    assert ref["span"] == pytest.approx(expected_span)

    for k in (0.2, 0.5, 1.0, 2.5):
        scaled_plane = scale_plane(base_plane, k)
        box = build_fixed_extending_box(vol_unit_cube.shape, scaled_plane, scale_factor=1.15)
        assert box["width"] == pytest.approx(ref["width"], abs=1e-12)
        assert box["height"] == pytest.approx(ref["height"], abs=1e-12)
        assert box["span"] == pytest.approx(ref["span"], abs=1e-12)
        np.testing.assert_allclose(box["corners"], ref["corners"], atol=1e-12)


def test_fixed_box_decoupled_from_2d_projection(vol_unit_cube):
    plane = _sample_plane()
    proj = Projector(vol_unit_cube, backend="cpu", interpolation="nearest")
    frame_before = proj.project(*plane)
    _ = build_fixed_extending_box(vol_unit_cube.shape, plane, scale_factor=1.15)
    frame_after = proj.project(*plane)
    assert np.array_equal(frame_before, frame_after)
