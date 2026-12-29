"""Three.js WebGL2 custom Streamlit component for discrete voxel inspection and gizmos."""

import base64
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components

from src.geometry import (
    clamp_focal_point,
    decompose_plane_transform,
    default_focal_point,
    plane_basis,
    plane_centroid,
    plane_mirror_intersection_line,
)
from src.voxel_mesh import VoxelSurface, build_fixed_extending_box

_FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

VALID_GIZMO_MODES = ("translate", "rotate", "scale", "edge_drag", "focal", "none")
VALID_GIZMO_SPACES = ("global", "local")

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
    base_plane=None,
    planes=None,
    active_index: int = 0,
    model_opacity: float = 1.0,
    slice_mode: bool = False,
    flip_cut_side: bool = False,
    viewer_side: int = 1,
    show_extending_box: bool = True,
    show_xray_plane: bool = True,
    gizmo_mode: str = "translate",
    gizmo_space: str = "global",
    focal_point=None,
    focal_active: bool = False,
    camera_roll_deg: float = 0.0,
    can_undo: bool = False,
    can_redo: bool = False,
    live_update: bool = True,
    last_handled_event_id: int = 0,
    mirror_plane=None,
    camera_command=None,
    height: int = 580,
) -> dict:
    """Build the strictly-typed JSON payload sent from Python to the Three.js viewport."""
    mode = (gizmo_mode or "translate").lower()
    if mode not in VALID_GIZMO_MODES:
        raise ValueError(f"Unknown gizmo_mode '{gizmo_mode}'. Choose from {VALID_GIZMO_MODES}.")
    space = (gizmo_space or "global").lower()
    if space not in VALID_GIZMO_SPACES:
        raise ValueError(f"Unknown gizmo_space '{gizmo_space}'. Choose from {VALID_GIZMO_SPACES}.")

    roll = float(camera_roll_deg)
    if not np.isfinite(roll):
        raise ValueError(f"camera_roll_deg must be finite, got {camera_roll_deg}")
    # Normalize to [-180, 180]
    roll = ((roll + 180.0) % 360.0) - 180.0

    shape = [int(s) for s in volume_shape]
    p_arr = [np.asarray(p, dtype=np.float64) for p in active_plane]
    ref_arr = p_arr if base_plane is None else [np.asarray(p, dtype=np.float64) for p in base_plane]
    p0 = plane_centroid(*p_arr)
    u, v, n = plane_basis(*p_arr)
    ext_box = build_fixed_extending_box(shape, p_arr)
    xform = decompose_plane_transform(ref_arr, p_arr)

    trajectory = []
    if planes:
        trajectory = [plane_centroid(*pl).tolist() for pl in planes]

    vol_center = default_focal_point(shape)
    if focal_point is None:
        focal_vec = vol_center
    else:
        focal_vec = clamp_focal_point(focal_point, shape)
    orbit_target = focal_vec if focal_active else vol_center

    mirror_payload = None
    if mirror_plane is not None:
        mp, mn = mirror_plane
        mp_arr = np.asarray(mp, dtype=np.float64)
        mn_arr = np.asarray(mn, dtype=np.float64)
        mn_arr = mn_arr / max(float(np.linalg.norm(mn_arr)), 1e-12)
        seg = plane_mirror_intersection_line(p_arr, mp_arr, mn_arr)
        mirror_payload = {
            "point": mp_arr.tolist(),
            "normal": mn_arr.tolist(),
            "intersection_line": [seg[0].tolist(), seg[1].tolist()] if seg is not None else None,
        }

    return {
        "volume_shape": shape,
        "mesh_key": str(mesh_key),
        "voxels": pack_voxel_surface_b64(surface),
        "active_plane": [pt.tolist() for pt in p_arr],
        "base_plane": [pt.tolist() for pt in ref_arr],
        "plane_center": p0.tolist(),
        "plane_normal": n.tolist(),
        "plane_basis": {"u": u.tolist(), "v": v.tolist(), "n": n.tolist()},
        "plane_transform": xform,
        "extending_box": {
            "corners": ext_box["corners"].tolist(),
            "width": float(ext_box["width"]),
            "height": float(ext_box["height"]),
            "span": float(ext_box["span"]),
        },
        "show_extending_box": bool(show_extending_box),
        "show_xray_plane": bool(show_xray_plane),
        "gizmo_mode": mode,
        "gizmo_space": space,
        "focal_point": focal_vec.tolist(),
        "focal_active": bool(focal_active),
        "orbit_target": orbit_target.tolist(),
        "camera_roll_deg": float(roll),
        "can_undo": bool(can_undo),
        "can_redo": bool(can_redo),
        "live_update": bool(live_update),
        "last_handled_event_id": int(last_handled_event_id),
        "trajectory": trajectory,
        "active_index": int(active_index),
        "model_opacity": float(np.clip(model_opacity, 0.2, 1.0)),
        "slice_mode": bool(slice_mode),
        "flip_cut_side": bool(flip_cut_side),
        "viewer_side": 1 if int(viewer_side) >= 0 else -1,
        "mirror_plane": mirror_payload,
        "camera_command": camera_command,
        "height": int(height),
    }


def voxel_viewport(payload: dict, key: str = "voxel_viewport", default=None):
    """Render the interactive Three.js voxel viewport component in Streamlit."""
    return _voxel_viewport_component(**payload, key=key, default=default)
