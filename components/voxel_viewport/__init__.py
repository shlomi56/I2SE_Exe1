"""Three.js WebGL2 custom Streamlit component for discrete voxel inspection."""

import base64
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components

from src.geometry import (
    default_focal_point,
    plane_basis,
    plane_centroid,
)
from src.voxel_mesh import VoxelSurface, build_fixed_extending_box

_FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

_voxel_viewport_component = components.declare_component(
    "voxel_viewport",
    path=str(_FRONTEND_DIR),
)


def pack_voxel_surface_b64(surface: VoxelSurface) -> dict:
    """Pack a ``VoxelSurface`` into compact little-endian base64 typed arrays for WebGL."""
    coords_u16 = np.ascontiguousarray(surface.coords, dtype="<u2")
    intens_u8 = np.ascontiguousarray(surface.intensities, dtype=np.uint8)
    cap_u8 = np.ascontiguousarray(surface.is_cut_cap, dtype=np.uint8)
    return {
        "count": surface.count,
        "stride": int(surface.stride),
        "volume_shape": [int(s) for s in surface.volume_shape],
        "coords_b64": base64.b64encode(coords_u16.tobytes()).decode("ascii"),
        "intensities_b64": base64.b64encode(intens_u8.tobytes()).decode("ascii"),
        "cut_cap_b64": base64.b64encode(cap_u8.tobytes()).decode("ascii"),
    }


def build_viewport_payload(
    volume_shape,
    surface: VoxelSurface,
    mesh_key: str,
    active_plane,
    planes=None,
    active_index: int = 0,
    model_opacity: float = 1.0,
    slice_mode: bool = False,
    flip_cut_side: bool = False,
    viewer_side: int = 1,
    show_extending_box: bool = True,
    show_xray_plane: bool = True,
    orbit_target=None,
    camera_command=None,
    height: int = 540,
) -> dict:
    """Build the strictly-typed JSON payload sent from Python to the Three.js viewport."""
    shape = [int(s) for s in volume_shape]
    p_arr = [np.asarray(p, dtype=np.float64) for p in active_plane]
    p0 = plane_centroid(*p_arr)
    u, v, n = plane_basis(*p_arr)
    ext_box = build_fixed_extending_box(shape, p_arr)

    trajectory = []
    if planes:
        trajectory = [plane_centroid(*pl).tolist() for pl in planes]

    target = (
        default_focal_point(shape).tolist()
        if orbit_target is None
        else [float(x) for x in orbit_target]
    )

    return {
        "volume_shape": shape,
        "mesh_key": str(mesh_key),
        "voxels": pack_voxel_surface_b64(surface),
        "active_plane": [pt.tolist() for pt in p_arr],
        "plane_center": p0.tolist(),
        "plane_normal": n.tolist(),
        "plane_basis": {"u": u.tolist(), "v": v.tolist(), "n": n.tolist()},
        "extending_box": {
            "corners": ext_box["corners"].tolist(),
            "width": float(ext_box["width"]),
            "height": float(ext_box["height"]),
            "span": float(ext_box["span"]),
        },
        "show_extending_box": bool(show_extending_box),
        "show_xray_plane": bool(show_xray_plane),
        "trajectory": trajectory,
        "active_index": int(active_index),
        "model_opacity": float(np.clip(model_opacity, 0.2, 1.0)),
        "slice_mode": bool(slice_mode),
        "flip_cut_side": bool(flip_cut_side),
        "viewer_side": 1 if int(viewer_side) >= 0 else -1,
        "orbit_target": target,
        "camera_command": camera_command,
        "height": int(height),
    }


def voxel_viewport(payload: dict, key: str = "voxel_viewport", default=None):
    """Render the interactive Three.js voxel viewport component in Streamlit."""
    return _voxel_viewport_component(**payload, key=key, default=default)
