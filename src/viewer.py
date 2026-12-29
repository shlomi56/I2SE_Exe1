"""UI-independent helpers for the Streamlit viewer (app.py).

Display styling (window/level, colormaps, flip), the 3D Plotly scene, loading
uploaded files and the streaming MP4 export live here so they can be unit
tested without running Streamlit.
"""

import os
import tempfile

import cv2
import numpy as np

from .geometry import validate_plane_geometry
from .io_utils import load_nrrd_volume, parse_csv_planes
from .pipeline import load_valid_planes
from .video import StreamingVideoWriter

# None = plain grayscale; others are OpenCV colormaps (output is BGR).
COLORMAPS = {
    "Grayscale": None,
    "Bone": cv2.COLORMAP_BONE,
    "Viridis": cv2.COLORMAP_VIRIDIS,
    "Inferno": cv2.COLORMAP_INFERNO,
}

CHART_BLUE = "#257de0"  # single-series chart hue (reads on light and dark surfaces)
PLANE_COLOR = "#e8833a"


# ----------------------------------------------------------------------------- styling
def apply_window_level(frame, window, level):
    """Map intensities in ``[level - window/2, level + window/2]`` to 0..255 (uint8)."""
    window = max(float(window), 1e-6)
    low = float(level) - window / 2.0
    scaled = (np.asarray(frame, dtype=np.float32) - low) * (255.0 / window)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def style_frame(frame, window=255, level=127.5, colormap="Grayscale", flip=False, rgb=True):
    """Window/level + colormap (+ optional horizontal flip) for display or export.

    Returns uint8 ``(H, W, 3)``: RGB when ``rgb`` (for display), BGR otherwise
    (for OpenCV / the video writer).
    """
    if colormap not in COLORMAPS:
        raise ValueError(f"Unknown colormap '{colormap}'. Choose from {list(COLORMAPS)}.")
    img = apply_window_level(frame, window, level)
    cmap = COLORMAPS[colormap]
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if cmap is None else cv2.applyColorMap(img, cmap)
    if flip:
        bgr = cv2.flip(bgr, 1)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if rgb else bgr


def upscale_for_display(img, target=512):
    """Nearest-neighbour upscale so voxel structure stays visible in the browser."""
    h, w = img.shape[:2]
    factor = max(1, int(target // max(h, w)))
    if factor == 1:
        return img
    return cv2.resize(img, (w * factor, h * factor), interpolation=cv2.INTER_NEAREST)


# ----------------------------------------------------------------------------- data
def sample_csv_name(volume_name):
    """File name of the planes CSV that belongs to a sample volume in ``data/``."""
    return {"MRHead_1": "head.csv"}.get(volume_name, f"{volume_name}.csv")


def split_valid_planes(planes):
    """Return ``(valid_planes, invalid_indices)`` using the geometry check."""
    valid, invalid = [], []
    for i, plane in enumerate(planes):
        (valid.append(plane) if validate_plane_geometry(*plane) else invalid.append(i))
    return valid, invalid


def _with_temp_file(data, suffix, reader):
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return reader(path)
    finally:
        os.remove(path)


def load_volume_bytes(data):
    """Load an uploaded .nrrd (bytes) -> ``(uint8_volume, raw_dtype)``."""
    volume, raw, _ = _with_temp_file(data, ".nrrd", load_nrrd_volume)
    return volume, raw.dtype


def load_volume_path(path):
    volume, raw, _ = load_nrrd_volume(path)
    return volume, raw.dtype


def parse_planes_bytes(data):
    """Parse an uploaded .csv (bytes) into planes."""
    return _with_temp_file(data, ".csv", parse_csv_planes)


def load_plane_report(source):
    """Valid planes plus every skipped CSV row, from a path or uploaded bytes.

    Returns a :class:`src.pipeline.PlaneReport`.
    """
    if isinstance(source, (bytes, bytearray)):
        return _with_temp_file(bytes(source), ".csv", load_valid_planes)
    return load_valid_planes(str(source))


def skipped_rows_table(report):
    """Rows for a table of skipped CSV lines: line number, kind and reason."""
    labels = {"format": "Unreadable row", "geometry": "Invalid geometry"}
    return [{"CSV line": s.line, "Problem": labels.get(s.kind, s.kind),
             "Reason": s.reason.replace("invalid geometry: ", "", 1)} for s in report.skipped]


# ----------------------------------------------------------------------------- 3D scene
def plane_polygon(plane):
    """Outline of a cutting plane as an ordered (N, 3) array: a1 -> b -> c -> a2.

    3-point planes (a1 == a2) give a triangle.
    """
    a1, a2, b, c = (np.asarray(p, dtype=float) for p in plane)
    pts = [a1, b, c] if np.allclose(a1, a2) else [a1, b, c, a2]
    return np.array(pts)


def box_edges(shape):
    """12 edges of the volume's bounding box in voxel index coordinates."""
    sx, sy, sz = (s - 1 for s in shape)
    corners = np.array([[x, y, z] for x in (0, sx) for y in (0, sy) for z in (0, sz)], dtype=float)
    edges = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(corners[i] != corners[j]) == 1:
                edges.append((corners[i], corners[j]))
    return edges


def build_scene_figure(shape, planes, index, height=520):
    """Plotly 3D figure: volume bounding box, plane-centre trajectory and active plane."""
    import plotly.graph_objects as go

    fig = go.Figure()
    xs, ys, zs = [], [], []
    for p, q in box_edges(shape):
        xs += [p[0], q[0], None]
        ys += [p[1], q[1], None]
        zs += [p[2], q[2], None]
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name="Volume bounds",
                               line=dict(color="#9c9c9c", width=3), hoverinfo="skip"))

    centres = np.array([plane_polygon(p).mean(axis=0) for p in planes])
    fig.add_trace(go.Scatter3d(
        x=centres[:, 0], y=centres[:, 1], z=centres[:, 2], mode="lines", name="Plane trajectory",
        line=dict(color=CHART_BLUE, width=2, dash="dot"),
        hovertemplate="plane %{text}<extra></extra>", text=[str(i) for i in range(len(planes))]))

    poly = plane_polygon(planes[index])
    n = len(poly)
    tri_i, tri_j, tri_k = ([0], [1], [2]) if n == 3 else ([0, 0], [1, 2], [2, 3])
    fig.add_trace(go.Mesh3d(x=poly[:, 0], y=poly[:, 1], z=poly[:, 2], i=tri_i, j=tri_j, k=tri_k,
                            color=PLANE_COLOR, opacity=0.45, name="Active plane", hoverinfo="skip",
                            showlegend=True))
    loop = np.vstack([poly, poly[:1]])
    labels = ["a1", "b", "c"] if n == 3 else ["a1", "b", "c", "a2"]
    fig.add_trace(go.Scatter3d(
        x=loop[:, 0], y=loop[:, 1], z=loop[:, 2], mode="lines+markers+text", name="Plane outline",
        line=dict(color=PLANE_COLOR, width=5), marker=dict(size=4, color=PLANE_COLOR),
        text=labels + [""], textposition="top center", showlegend=False,
        hovertemplate="(%{x:.1f}, %{y:.1f}, %{z:.1f})<extra></extra>"))

    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.0, x=0.0),
        scene=dict(aspectmode="data",
                   xaxis_title="x (axis 0)", yaxis_title="y (axis 1)", zaxis_title="z (axis 2)",
                   camera=dict(eye=dict(x=1.6, y=1.4, z=1.0))),
        uirevision="scene",  # keep the user's camera when the slice changes
    )
    return fig


# ----------------------------------------------------------------------------- export
def export_mp4(projector, planes, path, fps=30.0, window=255, level=127.5, colormap="Grayscale",
               flip=True, progress=None):
    """Stream every plane from ``projector.project_iter`` straight into an MP4.

    Frames are styled (window/level + colormap) and written as they arrive, so
    memory stays bounded by one projection chunk.  ``flip`` is applied by the
    writer.  ``progress(done, total)`` is called after each frame.  Returns the
    number of frames written.
    """
    if not planes:
        raise ValueError("No planes to export.")
    total = len(planes)
    writer = None
    try:
        for i, frame in enumerate(projector.project_iter(planes)):
            styled = style_frame(frame, window, level, colormap, flip=False, rgb=False)
            if writer is None:  # first frame fixes the video size, as in run_pipeline
                writer = StreamingVideoWriter(path, styled.shape[:2], fps=fps, flip=flip)
                if not writer.is_opened():
                    raise RuntimeError(f"Could not open video writer for '{path}'.")
            writer.write(styled)
            if progress is not None:
                progress(i + 1, total)
        return writer.frames_written
    finally:
        if writer is not None:
            writer.release()
