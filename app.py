"""Interactive Streamlit viewer for the volume slicing pipeline.

Run with:  streamlit run app.py
"""

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import benchmark
from components.plane_editor import plane_editor, preset_planes, read_orientation, read_value
from src import projection_gpu as pg
from src.projection_gpu import Projector
from src.viewer import (
    CHART_BLUE,
    COLORMAPS,
    build_scene_figure,
    export_mp4,
    load_volume_bytes,
    load_volume_path,
    load_plane_report,
    sample_csv_name,
    skipped_rows_table,
    style_frame,
    upscale_for_display,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEFAULT_DATASET = "onion"
# Sample volumes without planes of their own: use those of a volume with the same size and orientation.
BORROWED_CSV = dict.fromkeys(("nautilus", "pomegranate", "gyroid_bone"), "croissant.csv")
CSV_MODE, INTERACTIVE_MODE = "CSV planes", "Interactive 3D"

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


@st.cache_resource(show_spinner=False)
def load_orientation(key, _source):
    return read_orientation(_source)


@st.cache_resource(show_spinner="Preparing projection backend...")
def get_projector(volume_key, backend, interpolation, _volume):
    return Projector(_volume, backend=backend, interpolation=interpolation)


def _path_key(path):
    return f"{path}:{os.path.getmtime(path)}"


def sample_files():
    nrrds = sorted(p.stem for p in DATA_DIR.glob("*.nrrd")) if DATA_DIR.is_dir() else []
    csvs = sorted(p.name for p in DATA_DIR.glob("*.csv")) if DATA_DIR.is_dir() else []
    return nrrds, csvs


# ----------------------------------------------------------------------------- sidebar: data
def choose_dataset(interactive=False):
    """Return ``(name, volume_key, volume_source, planes_key, planes_source)`` or None.

    ``interactive``: the plane is placed by hand, so the last two are None.
    """
    st.sidebar.header("Data")
    nrrds, csvs = sample_files()
    sources = (["Sample data"] if nrrds and (csvs or interactive) else []) + ["Upload"]
    source = st.sidebar.radio("Source", sources, horizontal=True, key="source")

    def default_csv(volume_name):
        name = BORROWED_CSV.get(volume_name) or sample_csv_name(volume_name)
        return name if name in csvs else csvs[0]

    def follow_volume():  # picking a sample volume also picks its matching CSV
        st.session_state["sample_csv"] = default_csv(st.session_state["sample_volume"])

    if source == "Sample data":
        volume_name = st.sidebar.selectbox(
            "Volume", nrrds, key="sample_volume", on_change=None if interactive else follow_volume,
            index=nrrds.index(DEFAULT_DATASET) if DEFAULT_DATASET in nrrds else 0)
        if interactive:
            nrrd_path = DATA_DIR / f"{volume_name}.nrrd"
            return volume_name, _path_key(nrrd_path), nrrd_path, None, None
        csv_name = st.sidebar.selectbox(
            "Cutting planes", csvs, key="sample_csv", index=csvs.index(default_csv(volume_name)))
        nrrd_path, csv_path = DATA_DIR / f"{volume_name}.nrrd", DATA_DIR / csv_name
        return volume_name, _path_key(nrrd_path), nrrd_path, _path_key(csv_path), csv_path

    nrrd_file = st.sidebar.file_uploader("Volume (.nrrd)", type=["nrrd"], key="upload_nrrd")
    if interactive:
        if nrrd_file is None:
            return None
        return Path(nrrd_file.name).stem, f"upload:{nrrd_file.file_id}", nrrd_file.getvalue(), None, None
    csv_file = st.sidebar.file_uploader("Cutting planes (.csv)", type=["csv"], key="upload_csv")
    if nrrd_file is None or csv_file is None:
        return None
    return (Path(nrrd_file.name).stem, f"upload:{nrrd_file.file_id}", nrrd_file.getvalue(),
            f"upload:{csv_file.file_id}", csv_file.getvalue())


# ----------------------------------------------------------------------------- sidebar: controls
def choose_plane(n_planes):
    st.sidebar.header("Slice")
    # Seed/clamp through session state only (no widget default), so loading a
    # dataset with fewer planes cannot leave the slider out of range.
    if "slice" not in st.session_state:
        st.session_state["slice"] = min(n_planes // 2, n_planes - 1)
    elif st.session_state["slice"] > n_planes - 1:
        st.session_state["slice"] = n_planes - 1
    return st.sidebar.slider("Plane", 0, n_planes - 1, key="slice") if n_planes > 1 else 0


def choose_controls(index=None):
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
    return dict(index=index, backend=backend, interpolation=interpolation,
                window=window, level=level, colormap=colormap, flip=flip)


def resolve_projector(volume_key, volume, backend, interpolation):
    """Cached projector; falls back to CPU when the requested GPU is unavailable."""
    try:
        return get_projector(volume_key, backend, interpolation, volume), None
    except RuntimeError as err:
        return get_projector(volume_key, "cpu", interpolation, volume), f"{err} Using CPU instead."


# ----------------------------------------------------------------------------- tabs
def show_slice(frame, plane, title, projector, ctl, render_ms):
    image = style_frame(frame, ctl["window"], ctl["level"], ctl["colormap"], flip=ctl["flip"])
    st.image(upscale_for_display(image), width="stretch")
    engine = "Numba" if projector.engine == "numba" else f"PyTorch {projector.device_name}"
    st.caption(f"{title} · {frame.shape[1]}×{frame.shape[0]} px · "
               f"{ctl['interpolation']} · {engine} · {render_ms:.1f} ms")
    corners = pd.DataFrame([p for p in plane], index=["a1", "a2", "b", "c"], columns=["x", "y", "z"])
    with st.expander("Plane coordinates"):
        st.dataframe(corners.round(3))


def viewer_tab(volume, planes, projector, ctl):
    plane = planes[ctl["index"]]
    start = time.perf_counter()
    frame = projector.project(*plane)
    render_ms = (time.perf_counter() - start) * 1e3

    left, right = st.columns(2, gap="medium")
    with left:
        st.subheader("3D view")
        st.plotly_chart(build_scene_figure(volume.shape, planes, ctl["index"]), key="scene")
    with right:
        st.subheader("Projected slice")
        show_slice(frame, plane, f"Plane {ctl['index']} of {len(planes) - 1}", projector, ctl, render_ms)


@st.fragment
def interactive_view(volume, orientation, projector, ctl):
    """Slice of a plane that is dragged in 3D.  Dragging reruns only this function."""
    try:
        presets = preset_planes(volume.shape, orientation)
    except ValueError as err:
        st.error(f"Interactive mode needs a thicker volume: {err}")
        return
    # Volumes of the same size and orientation share a plane, so they can be compared.
    space = "x".join(map(str, volume.shape)) + "-" + "".join(orientation)
    key, kept = f"plane_editor_{space}", f"last_plane_{space}"
    value = st.session_state.get(key) or st.session_state.get(kept)
    left, right = st.columns(2, gap="medium")
    with right:
        st.subheader("Projected slice")
        try:
            plane, start, seq = read_value(value, presets)
        except ValueError as err:  # the editor only makes valid planes; never pass on anything else
            st.warning(f"This plane cannot be sliced: {err}")
            plane, start, seq = read_value(None, presets)[0], None, value["seq"]
        else:
            st.session_state[kept] = value
        begin = time.perf_counter()
        frame = projector.project(*plane)
        show_slice(frame, plane, "Interactive plane", projector, ctl, (time.perf_counter() - begin) * 1e3)
    with left:  # after the slice: this tells the browser that the slice is done
        st.subheader("3D view")
        plane_editor(volume.shape, orientation, presets, start, seq, key)
        st.caption("Drag an orange point to tilt or resize the plane, the centre to move it along its normal, "
                   "and anywhere else to turn the view.")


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
def interactive_main(dataset):
    if dataset is None:
        st.info("Upload a `.nrrd` volume in the sidebar to begin.")
        return
    name, volume_key, volume_source, _, _ = dataset
    # Fixed places: a loading spinner must not push the editor aside, which would reload it and reset the view.
    caption, view = st.empty(), st.container()
    try:
        volume, raw_dtype = load_volume(volume_key, volume_source)
        orientation = load_orientation(volume_key, volume_source)
    except Exception as err:  # bad upload: show it instead of a traceback
        st.error(f"Could not load the dataset: {err}")
        return
    if volume.ndim != 3:
        st.error(f"This file is not a 3D volume (sizes {list(volume.shape)}).")
        return
    ctl = choose_controls()
    projector, warning = resolve_projector(volume_key, volume, ctl["backend"], ctl["interpolation"])
    if warning:
        st.sidebar.warning(warning)
    caption.caption(f"**{name}** · volume {'×'.join(map(str, volume.shape))} ({raw_dtype}) · "
                    f"video export and benchmarks are in the mode “{CSV_MODE}”")
    with view:
        interactive_view(volume, orientation, projector, ctl)


def main():
    st.title("Volume Slicer")
    mode = st.sidebar.radio("Cutting plane from", [CSV_MODE, INTERACTIVE_MODE], horizontal=True, key="plane_mode")
    dataset = choose_dataset(interactive=mode == INTERACTIVE_MODE)
    if mode == INTERACTIVE_MODE:
        interactive_main(dataset)
        return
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

    ctl = choose_controls(choose_plane(len(planes)))
    projector, warning = resolve_projector(volume_key, volume, ctl["backend"], ctl["interpolation"])
    if warning:
        st.sidebar.warning(warning)

    shape = "×".join(str(s) for s in volume.shape)
    st.caption(f"**{name}** · volume {shape} ({raw_dtype}) · {len(planes)} planes"
               + (f" · {len(report.skipped)} CSV row(s) skipped" if report.skipped else ""))

    view, export, bench = st.tabs(["Viewer", "Export", "Benchmarks"])
    with view:
        viewer_tab(volume, planes, projector, ctl)
    with export:
        export_tab(name, planes, projector, ctl)
    with bench:
        benchmarks_tab(name, volume, planes, ctl)


main()
