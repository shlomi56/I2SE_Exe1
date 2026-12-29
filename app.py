"""Interactive Streamlit viewer for the volume slicing pipeline (v3).

Run with:  streamlit run app.py
"""

import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import benchmark
from components.slice_canvas import build_slice_canvas_payload, slice_canvas
from components.voxel_viewport import build_viewport_payload, voxel_viewport
from src import projection_gpu as pg
from src.geometry import (
    PlaneHistory,
    build_overscan_plane,
    clamp_focal_point,
    decompose_plane_transform,
    default_focal_point,
    pan_plane_from_2d_drag,
    plane_centroid,
    plane_normal,
    scroll_plane_along_normal,
    snap_plane_to_point,
    transform_plane,
    validate_plane_geometry,
)
from src.projection_gpu import Projector
from src.viewer import (
    CHART_BLUE,
    COLORMAPS,
    export_mp4,
    load_plane_report,
    load_volume_bytes,
    load_volume_path,
    skipped_rows_table,
    style_frame,
    upscale_for_display,
)
from src.voxel_mesh import extract_surface_voxels

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEFAULT_DATASET = "onion"
CSV_FOR_VOLUME = {"MRHead_1": "head.csv"}  # sample volumes whose CSV has another name
DEFAULT_MAX_VOXELS = 150_000

st.set_page_config(page_title="Volume Slicer", page_icon=":material/view_in_ar:", layout="wide")


# ----------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading volume...")
def load_volume(key, _source):
    """``key`` identifies the file (path+mtime or upload id); ``_source`` is a path or bytes."""
    if isinstance(_source, (bytes, bytearray)):
        return load_volume_bytes(bytes(_source))
    return load_volume_path(str(_source))


@st.cache_resource(show_spinner="Parsing cutting planes...")
def load_planes(key, _source):
    """Valid planes plus every skipped CSV row (``PlaneReport``)."""
    return load_plane_report(_source)


@st.cache_resource(show_spinner="Preparing projection backend...")
def get_projector(volume_key, backend, interpolation, _volume):
    return Projector(_volume, backend=backend, interpolation=interpolation)


@st.cache_resource(show_spinner=False)
def get_voxel_surface(
    mesh_key,
    _volume,
    threshold,
    max_voxels,
    slice_plane,
    viewer_eye,
    flip_cut_side,
):
    """Extract and cache discrete surface voxels (plus cut-face cap in Slice Mode)."""
    return extract_surface_voxels(
        _volume,
        threshold=threshold,
        max_voxels=max_voxels,
        slice_plane=slice_plane,
        viewer_eye=viewer_eye,
        flip_side=flip_cut_side,
    )


def _path_key(path):
    return f"{path}:{os.path.getmtime(path)}"


def _default_camera_eye(volume_shape):
    sx, sy, sz = (float(s) for s in volume_shape)
    cx, cy, cz = (sx - 1.0) * 0.5, (sy - 1.0) * 0.5, (sz - 1.0) * 0.5
    diag = math.sqrt(sx * sx + sy * sy + sz * sz)
    return np.array([cx + diag * 0.95, cy + diag * 0.85, cz + diag * 0.55], dtype=np.float64)


def _clone_plane(plane):
    return tuple(np.asarray(p, dtype=np.float64).copy() for p in plane)


def sample_files():
    nrrds = sorted(p.stem for p in DATA_DIR.glob("*.nrrd")) if DATA_DIR.is_dir() else []
    csvs = sorted(p.name for p in DATA_DIR.glob("*.csv")) if DATA_DIR.is_dir() else []
    return nrrds, csvs


# ----------------------------------------------------------------------------- canonical v3 plane state
def _sync_numeric_widgets_from_plane(base_plane, active_plane):
    xform = decompose_plane_transform(base_plane, active_plane)
    st.session_state["num_tx"] = round(xform["tx"], 3)
    st.session_state["num_ty"] = round(xform["ty"], 3)
    st.session_state["num_tz"] = round(xform["tz"], 3)
    st.session_state["num_rx"] = round(xform["rx_deg"], 2)
    st.session_state["num_ry"] = round(xform["ry_deg"], 2)
    st.session_state["num_rz"] = round(xform["rz_deg"], 2)
    st.session_state["num_scale"] = round(max(0.1, min(5.0, xform["scale"])), 3)


def _sync_focal_widgets(focal_pt):
    st.session_state["focal_x"] = round(float(focal_pt[0]), 2)
    st.session_state["focal_y"] = round(float(focal_pt[1]), 2)
    st.session_state["focal_z"] = round(float(focal_pt[2]), 2)


def _ensure_plane_state(volume_key, planes_key, volume_shape, base_plane, index):
    ctx = (volume_key, planes_key, index)
    if st.session_state.get("plane_ctx") != ctx:
        st.session_state["plane_ctx"] = ctx
        cloned = _clone_plane(base_plane)
        st.session_state["active_plane"] = cloned
        st.session_state["plane_history"] = PlaneHistory(cloned, max_size=50)
        st.session_state.pop("_pending_plane_commit", None)
        st.session_state.pop("_pending_plane_preview", None)
        st.session_state.pop("_pending_plane_sync_only", None)
        _sync_numeric_widgets_from_plane(base_plane, cloned)

    if st.session_state.get("focal_vol_key") != volume_key:
        st.session_state["focal_vol_key"] = volume_key
        center = default_focal_point(volume_shape)
        st.session_state["focal_point"] = center
        st.session_state["focal_active"] = False
        st.session_state.pop("_pending_focal", None)
        _sync_focal_widgets(center)

    # Apply any queued plane / focal edits BEFORE any numeric widgets are instantiated
    if "_pending_plane_commit" in st.session_state:
        cand = _clone_plane(st.session_state.pop("_pending_plane_commit"))
        if validate_plane_geometry(*cand):
            st.session_state["active_plane"] = cand
            hist = st.session_state.get("plane_history")
            if isinstance(hist, PlaneHistory):
                hist.push(cand)
            _sync_numeric_widgets_from_plane(base_plane, cand)
    elif "_pending_plane_preview" in st.session_state:
        cand = _clone_plane(st.session_state.pop("_pending_plane_preview"))
        if validate_plane_geometry(*cand):
            st.session_state["active_plane"] = cand
            _sync_numeric_widgets_from_plane(base_plane, cand)
    elif "_pending_plane_sync_only" in st.session_state:
        cand = _clone_plane(st.session_state.pop("_pending_plane_sync_only"))
        if validate_plane_geometry(*cand):
            st.session_state["active_plane"] = cand
            _sync_numeric_widgets_from_plane(base_plane, cand)

    if "_pending_focal" in st.session_state:
        pt, activate = st.session_state.pop("_pending_focal")
        clamped = clamp_focal_point(pt, volume_shape)
        st.session_state["focal_point"] = clamped
        if activate is not None:
            st.session_state["focal_active"] = bool(activate)
        _sync_focal_widgets(clamped)

    st.session_state.setdefault("gizmo_mode", "translate")
    st.session_state.setdefault("gizmo_space", "global")
    st.session_state.setdefault("camera_roll_deg", 0.0)


def _queue_plane_commit(new_plane):
    """Queue a validated plane commit + widget sync for the next rerun (safe after widget instantiation)."""
    candidate = _clone_plane(new_plane)
    if not validate_plane_geometry(*candidate):
        return False
    st.session_state["_pending_plane_commit"] = candidate
    return True


def _queue_plane_preview(new_plane):
    """Queue a live mid-drag plane preview without pushing onto PlaneHistory."""
    candidate = _clone_plane(new_plane)
    if not validate_plane_geometry(*candidate):
        return False
    st.session_state["_pending_plane_preview"] = candidate
    return True


# ----------------------------------------------------------------------------- sidebar: data
def choose_dataset():
    """Return ``(name, volume_key, volume_source, planes_key, planes_source)`` or None."""
    st.sidebar.header("Data")
    nrrds, csvs = sample_files()
    sources = (["Sample data"] if nrrds and csvs else []) + ["Upload"]
    source = st.sidebar.radio("Source", sources, horizontal=True, key="source")

    def default_csv(volume_name):
        name = CSV_FOR_VOLUME.get(volume_name, f"{volume_name}.csv")
        return name if name in csvs else csvs[0]

    def follow_volume():  # picking a sample volume also picks its matching CSV
        st.session_state["sample_csv"] = default_csv(st.session_state["sample_volume"])

    if source == "Sample data":
        volume_name = st.sidebar.selectbox(
            "Volume", nrrds, key="sample_volume", on_change=follow_volume,
            index=nrrds.index(DEFAULT_DATASET) if DEFAULT_DATASET in nrrds else 0)
        csv_name = st.sidebar.selectbox(
            "Cutting planes", csvs, key="sample_csv", index=csvs.index(default_csv(volume_name)))
        nrrd_path, csv_path = DATA_DIR / f"{volume_name}.nrrd", DATA_DIR / csv_name
        return volume_name, _path_key(nrrd_path), nrrd_path, _path_key(csv_path), csv_path

    nrrd_file = st.sidebar.file_uploader("Volume (.nrrd)", type=["nrrd"], key="upload_nrrd")
    csv_file = st.sidebar.file_uploader("Cutting planes (.csv)", type=["csv"], key="upload_csv")
    if nrrd_file is None or csv_file is None:
        return None
    return (Path(nrrd_file.name).stem, f"upload:{nrrd_file.file_id}", nrrd_file.getvalue(),
            f"upload:{csv_file.file_id}", csv_file.getvalue())


# ----------------------------------------------------------------------------- sidebar: controls
def choose_controls(n_planes):
    st.sidebar.header("Slice")
    # Seed/clamp through session state only (no widget default), so loading a
    # dataset with fewer planes cannot leave the slider out of range.
    if "slice" not in st.session_state:
        st.session_state["slice"] = min(n_planes // 2, n_planes - 1)
    elif st.session_state["slice"] > n_planes - 1:
        st.session_state["slice"] = n_planes - 1
    index = st.sidebar.slider("Plane", 0, n_planes - 1, key="slice") if n_planes > 1 else 0

    st.sidebar.header("Rendering")
    gpus = pg.available_gpu_devices()
    backend = st.sidebar.radio(
        "Backend", ["auto", "cpu", "gpu"], horizontal=True, key="backend",
        help=f"auto picks the GPU when available. Detected GPU: {', '.join(gpus) or 'none'}. "
             "CPU nearest uses the Numba kernel; CPU trilinear uses PyTorch on the CPU.")
    interpolation = st.sidebar.radio("Interpolation", list(pg.INTERPOLATION_MODES),
                                     horizontal=True, key="interpolation")

    st.sidebar.header("Display")
    window = st.sidebar.slider("Window (contrast width)", 1, 255, 255, key="window")
    level = st.sidebar.slider("Level (centre)", 0, 255, 128, key="level")
    colormap = st.sidebar.selectbox("Colormap", list(COLORMAPS), key="colormap")
    flip = st.sidebar.toggle("Flip horizontally (match video export)", value=True, key="flip")

    st.sidebar.header("3D Voxel View")
    voxel_threshold = st.sidebar.slider(
        "Voxel visibility threshold", 1, 250, 30, key="voxel_threshold",
        help="Hide background voxels below this intensity so internal and outer structure read crisply.")
    model_opacity = st.sidebar.slider(
        "Model opacity", 0.20, 1.00, 1.00, step=0.05, key="model_opacity",
        help="Lower opacity to ghost the voxel shell and inspect internal features and the cutting plane.")
    slice_mode = st.sidebar.toggle(
        "Slice Mode (3D cutout)", value=False, key="slice_mode",
        help="Remove voxels on the viewer side of the active plane and tint the exposed cross-section.")
    flip_cut_side = st.sidebar.toggle(
        "Flip cut side", value=False, disabled=not slice_mode, key="flip_cut_side")
    show_extending_box = st.sidebar.toggle(
        "Fixed-size extending X-ray box", value=True, key="show_extending_box",
        help="Reference frame anchored strictly to volume size; never scales when resizing the plane.")
    camera_roll_deg = st.sidebar.slider(
        "Camera roll (°)", -180.0, 180.0, step=5.0, key="camera_roll_deg",
        help="Roll the 3D camera around its line of sight (e.g. orient horizontal scans upright).")
    live_update = st.sidebar.toggle(
        "Live 2D/3D update while dragging", key="live_update",
        help="Stream live 2D slice and 3D cutout updates while dragging gizmos. Turn off for very large models.")

    return dict(
        index=index,
        backend=backend,
        interpolation=interpolation,
        window=window,
        level=level,
        colormap=colormap,
        flip=flip,
        voxel_threshold=voxel_threshold,
        model_opacity=model_opacity,
        slice_mode=slice_mode,
        flip_cut_side=flip_cut_side,
        show_extending_box=show_extending_box,
        camera_roll_deg=camera_roll_deg,
        live_update=live_update,
    )


def resolve_projector(volume_key, volume, backend, interpolation):
    """Cached projector; falls back to CPU when the requested GPU is unavailable."""
    try:
        return get_projector(volume_key, backend, interpolation, volume), None
    except RuntimeError as err:
        return get_projector(volume_key, "cpu", interpolation, volume), f"{err} Using CPU instead."


# ----------------------------------------------------------------------------- tabs
def _render_numeric_transform_controls(volume_shape, base_plane):
    """Two-way exact numeric transform & focal point controls synced with the 3D gizmos."""
    def _apply_plane_nums():
        # Callback runs BEFORE widgets are instantiated on the new rerun — do not
        # overwrite sibling widget keys here so Tab / Shift+Tab navigation never desyncs.
        new_plane = transform_plane(
            base_plane,
            tx=st.session_state["num_tx"],
            ty=st.session_state["num_ty"],
            tz=st.session_state["num_tz"],
            rx_deg=st.session_state["num_rx"],
            ry_deg=st.session_state["num_ry"],
            rz_deg=st.session_state["num_rz"],
            scale=st.session_state["num_scale"],
            space="global",
        )
        candidate = _clone_plane(new_plane)
        if validate_plane_geometry(*candidate):
            st.session_state["active_plane"] = candidate
            hist = st.session_state.get("plane_history")
            if isinstance(hist, PlaneHistory):
                hist.push(candidate)

    def _apply_focal_nums():
        pt = clamp_focal_point(
            [st.session_state["focal_x"], st.session_state["focal_y"], st.session_state["focal_z"]],
            volume_shape,
        )
        st.session_state["focal_point"] = pt
        st.session_state["focal_active"] = True

    with st.expander("Exact plane & focal transform"):
        p_cols = st.columns(3)
        p_cols[0].number_input("ΔX (vox)", step=1.0, format="%.2f", key="num_tx", on_change=_apply_plane_nums)
        p_cols[1].number_input("ΔY (vox)", step=1.0, format="%.2f", key="num_ty", on_change=_apply_plane_nums)
        p_cols[2].number_input("ΔZ (vox)", step=1.0, format="%.2f", key="num_tz", on_change=_apply_plane_nums)

        r_cols = st.columns(4)
        r_cols[0].number_input("Rot X (°)", step=5.0, format="%.2f", key="num_rx", on_change=_apply_plane_nums)
        r_cols[1].number_input("Rot Y (°)", step=5.0, format="%.2f", key="num_ry", on_change=_apply_plane_nums)
        r_cols[2].number_input("Rot Z (°)", step=5.0, format="%.2f", key="num_rz", on_change=_apply_plane_nums)
        r_cols[3].number_input(
            "Scale", min_value=0.1, max_value=5.0, step=0.05, format="%.2f",
            key="num_scale", on_change=_apply_plane_nums,
        )

        b_cols = st.columns(3)
        if b_cols[0].button("Reset plane", key="reset_plane_btn", width="stretch"):
            _queue_plane_commit(base_plane)
            st.rerun()
        if b_cols[1].button("Snap plane → focal", key="snap_focal_btn", width="stretch"):
            snapped = snap_plane_to_point(
                st.session_state["active_plane"], st.session_state["focal_point"]
            )
            _queue_plane_commit(snapped)
            st.rerun()
        if b_cols[2].button("Reset focal", key="reset_focal_btn", width="stretch"):
            center = default_focal_point(volume_shape)
            st.session_state["_pending_focal"] = (center, False)
            st.rerun()

        f_cols = st.columns(3)
        f_cols[0].number_input(
            "Focal X", min_value=0.0, max_value=float(volume_shape[0] - 1),
            step=1.0, format="%.1f", key="focal_x", on_change=_apply_focal_nums,
        )
        f_cols[1].number_input(
            "Focal Y", min_value=0.0, max_value=float(volume_shape[1] - 1),
            step=1.0, format="%.1f", key="focal_y", on_change=_apply_focal_nums,
        )
        f_cols[2].number_input(
            "Focal Z", min_value=0.0, max_value=float(volume_shape[2] - 1),
            step=1.0, format="%.1f", key="focal_z", on_change=_apply_focal_nums,
        )
        st.toggle("Orbit around Focal Point", key="focal_active")


def viewer_tab(volume_key, planes_key, volume, planes, projector, ctl):
    base_plane = planes[ctl["index"]]
    _ensure_plane_state(volume_key, planes_key, volume.shape, base_plane, ctl["index"])
    active_plane = st.session_state["active_plane"]
    hist: PlaneHistory = st.session_state["plane_history"]

    # Project an overscanned buffer around active_plane so 2D panning reveals
    # seamless live slice data with no visible capture edges.
    overscan_plane, overscan_x, overscan_y = build_overscan_plane(active_plane)
    start = time.perf_counter()
    frame_os = projector.project(*overscan_plane)
    render_ms = (time.perf_counter() - start) * 1e3
    image = style_frame(frame_os, ctl["window"], ctl["level"], ctl["colormap"], flip=ctl["flip"])
    active_w = max(1, int(round(frame_os.shape[1] / overscan_x)))
    active_h = max(1, int(round(frame_os.shape[0] / overscan_y)))

    # Determine viewer side for Slice Mode cut-face cap extraction
    eye_key = f"viewport_camera_eye:{volume_key}"
    camera_eye = np.asarray(
        st.session_state.get(eye_key, _default_camera_eye(volume.shape)), dtype=np.float64
    )
    p0 = plane_centroid(*active_plane)
    n = plane_normal(*active_plane)
    viewer_side = 1 if float(np.dot(camera_eye - p0, n)) >= 0.0 else -1

    if ctl["slice_mode"]:
        plane_sig = ",".join(f"{x:.2f}" for pt in active_plane for x in pt)
        mesh_key = (
            f"{volume_key}:T{ctl['voxel_threshold']}:S1:{viewer_side}:"
            f"F{int(ctl['flip_cut_side'])}:{plane_sig}"
        )
        surface = get_voxel_surface(
            mesh_key,
            volume,
            ctl["voxel_threshold"],
            DEFAULT_MAX_VOXELS,
            active_plane,
            camera_eye,
            ctl["flip_cut_side"],
        )
    else:
        mesh_key = f"{volume_key}:T{ctl['voxel_threshold']}:S0"
        surface = get_voxel_surface(
            mesh_key,
            volume,
            ctl["voxel_threshold"],
            DEFAULT_MAX_VOXELS,
            None,
            None,
            False,
        )

    left, right = st.columns(2, gap="medium")
    with left:
        hdr_l, hdr_r = st.columns([1.8, 1.2])
        hdr_l.subheader("3D voxel view")
        if hdr_r.button("Look Normal To", key="look_normal_btn", width="stretch"):
            cmd_id = int(st.session_state.get("camera_cmd_id", 0)) + 1
            st.session_state["camera_cmd_id"] = cmd_id
            st.session_state["camera_command"] = {"id": cmd_id, "type": "look_normal"}

        payload = build_viewport_payload(
            volume_shape=volume.shape,
            surface=surface,
            mesh_key=mesh_key,
            active_plane=active_plane,
            base_plane=base_plane,
            planes=planes,
            active_index=ctl["index"],
            model_opacity=ctl["model_opacity"],
            slice_mode=ctl["slice_mode"],
            flip_cut_side=ctl["flip_cut_side"],
            viewer_side=viewer_side,
            show_extending_box=ctl["show_extending_box"],
            gizmo_mode=st.session_state["gizmo_mode"],
            gizmo_space=st.session_state["gizmo_space"],
            focal_point=st.session_state["focal_point"],
            focal_active=st.session_state["focal_active"],
            camera_roll_deg=ctl["camera_roll_deg"],
            can_undo=hist.can_undo,
            can_redo=hist.can_redo,
            live_update=ctl["live_update"],
            last_handled_event_id=int(st.session_state.get("last_vp_event_id", 0)),
            camera_command=st.session_state.get("camera_command"),
            height=580,
        )
        vp_event = voxel_viewport(payload, key="voxel_viewport")
        if isinstance(vp_event, dict):
            ev_id = vp_event.get("event_id")
            if ev_id is not None and ev_id != st.session_state.get("last_vp_event_id"):
                st.session_state["last_vp_event_id"] = ev_id
                ev_type = vp_event.get("type")
                if ev_type == "plane_update" and vp_event.get("active_plane"):
                    _queue_plane_commit(vp_event["active_plane"])
                    st.rerun()
                elif ev_type == "plane_preview" and vp_event.get("active_plane"):
                    _queue_plane_preview(vp_event["active_plane"])
                    st.rerun()
                elif ev_type == "focal_update" and vp_event.get("focal_point"):
                    st.session_state["_pending_focal"] = (vp_event["focal_point"], True)
                    st.rerun()
                elif ev_type == "gizmo_mode_change" and vp_event.get("gizmo_mode"):
                    st.session_state["gizmo_mode"] = vp_event["gizmo_mode"]
                    st.rerun()
                elif ev_type == "gizmo_space_change" and vp_event.get("gizmo_space"):
                    st.session_state["gizmo_space"] = vp_event["gizmo_space"]
                    st.rerun()
                elif ev_type == "live_update_change" and vp_event.get("live_update") is not None:
                    st.session_state["_pending_live_update"] = bool(vp_event["live_update"])
                    st.rerun()
                elif ev_type == "camera_roll" and vp_event.get("camera_roll_deg") is not None:
                    st.session_state["_pending_camera_roll_deg"] = float(vp_event["camera_roll_deg"])
                    st.rerun()
                elif ev_type == "undo":
                    prev = hist.undo()
                    if prev is not None:
                        st.session_state["_pending_plane_sync_only"] = prev
                        st.rerun()
                elif ev_type == "redo":
                    nxt = hist.redo()
                    if nxt is not None:
                        st.session_state["_pending_plane_sync_only"] = nxt
                        st.rerun()
                elif ev_type == "snap_to_focal":
                    snapped = snap_plane_to_point(active_plane, st.session_state["focal_point"])
                    _queue_plane_commit(snapped)
                    st.rerun()
                elif ev_type == "viewer_side_change" and vp_event.get("camera_eye"):
                    st.session_state[eye_key] = vp_event["camera_eye"]
                    st.rerun()

        _render_numeric_transform_controls(volume.shape, base_plane)

    with right:
        st.subheader("Projected slice")
        sc_payload = build_slice_canvas_payload(
            upscale_for_display(image),
            flip=ctl["flip"],
            height=580,
            overscan_x=overscan_x,
            overscan_y=overscan_y,
        )
        sc_event = slice_canvas(sc_payload, key="slice_canvas")
        if isinstance(sc_event, dict):
            sc_id = sc_event.get("event_id")
            if sc_id is not None and sc_id != st.session_state.get("last_sc_event_id"):
                st.session_state["last_sc_event_id"] = sc_id
                sc_type = sc_event.get("type")
                if sc_type == "pan_2d":
                    moved = pan_plane_from_2d_drag(
                        active_plane,
                        dx_px=sc_event.get("dx_px", 0.0),
                        dy_px=sc_event.get("dy_px", 0.0),
                        view_width_px=sc_event.get("view_width_px", 512.0),
                        view_height_px=sc_event.get("view_height_px", 512.0),
                        flip=ctl["flip"],
                    )
                    _queue_plane_commit(moved)
                    st.rerun()
                elif sc_type == "scroll_2d":
                    scrolled = scroll_plane_along_normal(
                        active_plane,
                        wheel_steps=sc_event.get("wheel_steps", 0.0),
                        step_voxels=1.0,
                        fine=bool(sc_event.get("fine", False)),
                        viewer_eye=camera_eye,
                    )
                    _queue_plane_commit(scrolled)
                    st.rerun()

        engine = "Numba" if projector.engine == "numba" else f"PyTorch {projector.device_name}"
        st.caption(f"Plane {ctl['index']} of {len(planes) - 1} · {active_w}×{active_h} px · "
                   f"{ctl['interpolation']} · {engine} · {render_ms:.1f} ms")
        corners = pd.DataFrame([p for p in active_plane], index=["a1", "a2", "b", "c"], columns=["x", "y", "z"])
        with st.expander("Plane coordinates"):
            st.dataframe(corners.round(3))


def export_tab(name, planes, projector, ctl):
    st.subheader("Export MP4")
    st.write(f"Renders all **{len(planes)}** planes with the current backend, interpolation, "
             "window/level, colormap and flip settings. Frames stream straight into the video "
             "file, so memory use stays low.")
    fps = st.number_input("Frames per second", min_value=1, max_value=120, value=30, key="export_fps")
    settings = (name, len(planes), ctl["backend"], ctl["interpolation"], ctl["window"],
                ctl["level"], ctl["colormap"], ctl["flip"], fps)

    if st.button("Render video", type="primary", icon=":material/movie:", key="export"):
        progress = st.progress(0.0, text="Rendering...")
        fd, path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            start = time.perf_counter()
            written = export_mp4(
                projector, planes, path, fps=float(fps), window=ctl["window"], level=ctl["level"],
                colormap=ctl["colormap"], flip=ctl["flip"],
                progress=lambda done, total: progress.progress(done / total, text=f"Frame {done}/{total}"))
            elapsed = time.perf_counter() - start
            with open(path, "rb") as f:
                st.session_state["export_result"] = dict(settings=settings, data=f.read(), frames=written,
                                                  seconds=elapsed)
        finally:
            os.remove(path)
        progress.empty()

    export = st.session_state.get("export_result")
    if export:
        stale = export["settings"] != settings
        st.success(f"{export['frames']} frames rendered in {export['seconds']:.2f}s "
                   f"({export['frames'] / max(export['seconds'], 1e-9):.0f} FPS), "
                   f"{len(export['data']) / 1e6:.1f} MB."
                   + (" Settings changed since — render again to update." if stale else ""))
        st.download_button("Download MP4", export["data"], file_name=f"{name}_{ctl['interpolation']}.mp4",
                           mime="video/mp4", icon=":material/download:", key="download")
        st.caption("Encoded with the mp4v codec (same as the CLI). Some browsers cannot play it "
                   "inline; desktop players such as VLC or QuickTime can.")


def _bar_chart(df, value, title, fmt, reference=None):
    fig = go.Figure(go.Bar(
        x=df[value], y=df["Backend"], orientation="h", marker=dict(color=CHART_BLUE, cornerradius=4),
        text=[fmt.format(v) for v in df[value]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>" + title + ": %{x:,.2f}<extra></extra>"))
    if reference is not None:
        fig.add_vline(x=reference, line=dict(color="#9c9c9c", width=1, dash="dash"))
    fig.update_layout(title=title, height=60 + 44 * len(df), margin=dict(l=10, r=40, t=40, b=10),
                      bargap=0.35, showlegend=False,
                      yaxis=dict(autorange="reversed"), xaxis=dict(showgrid=True, zeroline=False))
    return fig


def benchmarks_tab(name, volume, planes, ctl):
    st.subheader("Backend benchmark")
    st.write("Times every plane through Numba CPU and the PyTorch engine (per-frame and batched, "
             "nearest and trilinear) on the selected GPU. The median of the repeats is reported; "
             "warm-up is excluded.")
    repeats = st.slider("Repeats", 1, 10, 3, key="bench_repeats")
    if st.button("Run benchmark", type="primary", icon=":material/speed:", key="run_benchmark"):
        if not pg.TORCH_AVAILABLE:
            st.error("PyTorch is not installed, so there are no GPU backends to compare.")
            return
        device = "gpu" if pg.available_gpu_devices() else "cpu"
        with st.spinner("Benchmarking..."):
            results, frames = benchmark.run_benchmarks(volume, planes, repeats, device)
        comparison = benchmark.build_comparison(frames["nearest"][ctl["index"]],
                                                frames["trilinear"][ctl["index"]], flip=ctl["flip"])
        st.session_state["benchmark_result"] = dict(dataset=name, results=results, repeats=repeats,
                                             index=ctl["index"], comparison=comparison[..., ::-1])

    bench = st.session_state.get("benchmark_result")
    if not bench:
        return
    if bench["dataset"] != name:
        st.info(f"Showing results for **{bench['dataset']}**. Run again for the current dataset.")
    df = pd.DataFrame([{
        "Backend": r["backend"], "Device": r["device"], "Frames": r["frames"],
        "Total (s)": r["seconds"], "FPS": r["fps"], "Speedup vs CPU": r["speedup"],
        "Match vs CPU (%)": r["match"] * 100, "Mean |diff|": r["mad"]} for r in bench["results"]])

    c1, c2 = st.columns(2, gap="medium")
    c1.plotly_chart(_bar_chart(df, "FPS", "Frames per second (higher is better)", "{:,.0f}"), key="fps_chart")
    c2.plotly_chart(_bar_chart(df, "Speedup vs CPU", "Speedup vs. Numba CPU (1× = CPU)", "{:.2f}×",
                               reference=1.0), key="speedup_chart")
    st.dataframe(df, hide_index=True, column_config={
        "Total (s)": st.column_config.NumberColumn(format="%.4f"),
        "FPS": st.column_config.NumberColumn(format="%.1f"),
        "Speedup vs CPU": st.column_config.NumberColumn(format="%.2fx"),
        "Match vs CPU (%)": st.column_config.NumberColumn(format="%.3f"),
        "Mean |diff|": st.column_config.NumberColumn(format="%.3f"),
    })
    gains = benchmark.batching_gains(bench["results"])
    if gains:
        st.caption("Batching speedup over per-frame: "
                   + ", ".join(f"{mode} {g:.1f}×" for mode, g in gains.items())
                   + f" · median of {bench['repeats']} run(s)")
    st.markdown(f"**Nearest vs. trilinear** (plane {bench['index']}, zoom on the sharpest edges)")
    st.image(bench["comparison"], width="stretch")


def skipped_banner(report):
    """Warning banner listing every CSV row that is not rendered, with line and reason."""
    if not report.skipped:
        return
    st.warning(f"{report.summary()}. These rows are not rendered.", icon=":material/warning:")
    with st.expander(f"Show the {len(report.skipped)} skipped row(s)"):
        st.dataframe(pd.DataFrame(skipped_rows_table(report)), hide_index=True, key="skipped_rows")


# ----------------------------------------------------------------------------- main
def main():
    st.title("Volume Slicer")
    dataset = choose_dataset()
    if dataset is None:
        st.info("Upload a `.nrrd` volume and a `.csv` of cutting planes in the sidebar to begin.")
        return
    name, volume_key, volume_source, planes_key, planes_source = dataset

    try:
        volume, raw_dtype = load_volume(volume_key, volume_source)
        report = load_planes(planes_key, planes_source)
    except Exception as err:  # bad upload: show it instead of a traceback
        st.error(f"Could not load the dataset: {err}")
        return
    planes = report.planes
    skipped_banner(report)
    if not planes:
        st.error("The CSV contains no valid cutting planes.")
        return

    if st.session_state.get("_roll_vol_key") != volume_key:
        st.session_state["_roll_vol_key"] = volume_key
        st.session_state["camera_roll_deg"] = 0.0
    if "_pending_camera_roll_deg" in st.session_state:
        st.session_state["camera_roll_deg"] = float(st.session_state.pop("_pending_camera_roll_deg"))
    if "_pending_live_update" in st.session_state:
        st.session_state["live_update"] = bool(st.session_state.pop("_pending_live_update"))
    st.session_state.setdefault("camera_roll_deg", 0.0)
    st.session_state.setdefault("live_update", True)
    ctl = choose_controls(len(planes))
    projector, warning = resolve_projector(volume_key, volume, ctl["backend"], ctl["interpolation"])
    if warning:
        st.sidebar.warning(warning)

    shape = "×".join(str(s) for s in volume.shape)
    st.caption(f"**{name}** · volume {shape} ({raw_dtype}) · {len(planes)} planes"
               + (f" · {len(report.skipped)} CSV row(s) skipped" if report.skipped else ""))

    view, export, bench = st.tabs(["Viewer", "Export", "Benchmarks"])
    with view:
        viewer_tab(volume_key, planes_key, volume, planes, projector, ctl)
    with export:
        export_tab(name, planes, projector, ctl)
    with bench:
        benchmarks_tab(name, volume, planes, ctl)


main()
