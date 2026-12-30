"""Interactive 3D mode of the web UI: component, presets, checks and headless app runs."""

import io
import math
import os
import re

import nrrd
import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from components import plane_editor as editor  # noqa: E402
from server.drags import corners, move_corner  # noqa: E402
from server.planes import MAX_SIDE  # noqa: E402
from src.geometry import validate_plane_geometry  # noqa: E402
from src.projection_gpu import Projector  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HAS_SAMPLES = os.path.isfile(os.path.join(ROOT, "data", "onion.nrrd"))
needs_samples = pytest.mark.skipif(not HAS_SAMPLES, reason="sample data not available")
ORIENTATIONS = [["L", "P", "S"], ["P", "I", "R"], ["R", "A", "S"]]
SHAPE = (40, 50, 30)


def _value(browser_plane, seq=1):
    return dict(seq=seq, plane=browser_plane, points=[list(p) for p in corners(browser_plane).values()])


# =========================================================================== browser code
def _source(*path):
    with open(os.path.join(ROOT, *path), encoding="utf-8") as f:
        return f.read()


SHARED = ["corners", "tidy", "moveCorner", "withEdges", "insideRange", "anatomy", "project", "unproject", "line"]


@pytest.mark.parametrize("name", SHARED + ["constants"])
def test_geometry_is_the_same_as_on_the_phone_page(name):
    pattern = r"^const MIN_HALF.*?^const clamp[^\n]*\n" if name == "constants" else rf"^function {name}\(.*?^\}}\n"
    ours, phone = (re.findall(pattern, _source(*path), re.S | re.M)
                   for path in (("components", "plane_editor", "index.html"), ("server", "static", "index.html")))
    assert len(phone) == 1 and ours == phone


def test_component_loads_nothing_from_the_network():
    assert not re.search(r"https?://|<link|<script src|@import", _source("components", "plane_editor", "index.html"))


# =========================================================================== presets and checks
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_presets_cut_across_the_right_axis(orientation):
    presets = editor.preset_planes(SHAPE, orientation)
    assert list(presets) == ["axial", "coronal", "sagittal"]
    for (name, preset), letters in zip(presets.items(), ("SI", "PA", "LR")):
        across = next(i for i, letter in enumerate(orientation) if letter in letters)
        plane, _, _ = editor.read_value(_value(preset), presets)
        assert validate_plane_geometry(*plane), name
        assert {p[across] for p in plane} == {(SHAPE[across] - 1) / 2}
        height, width = Projector(np.ones(SHAPE, dtype=np.uint8), backend="cpu").project(*plane).shape
        assert sorted((height, width)) == sorted(s - 1 for i, s in enumerate(SHAPE) if i != across)


def test_volume_too_thin_for_the_presets():
    with pytest.raises(ValueError, match="no coronal plane"):
        editor.preset_planes((40, 50, 1), ["L", "P", "S"])


def test_first_plane_is_axial():
    presets = editor.preset_planes(SHAPE, ORIENTATIONS[0])
    plane, browser_plane, seq = editor.read_value(None, presets)
    assert np.allclose(plane, editor.read_value(_value(presets["axial"]), presets)[0])
    assert browser_plane is None and seq == 0


def test_dragged_triangle_and_trapezoid_are_accepted():
    presets = editor.preset_planes(SHAPE, ORIENTATIONS[1])
    for top, name in ((0, "a"), (8, "a2"), (8, "b")):
        dragged = move_corner(dict(presets["coronal"], top=top), name, (12.0, 30.0, 21.0), MAX_SIDE)
        plane, browser_plane, seq = editor.read_value(_value(dragged, 7), presets)
        assert validate_plane_geometry(*plane) and browser_plane is dragged and seq == 7
        assert np.array_equal(plane[0], plane[1]) == (top == 0)


@pytest.mark.parametrize("points", [
    [[0, 0, 0], [0, 9, 0], [5, 0, 0]],              # legs of different length
    [[0, 0, 0], [0, 9, 0]],
    [[0, 0, 0], [0, 9, 0], [9, 0, math.nan]],
    [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 5000, 0], [5000, 0, 0]],        # too large
    "abc",
])
def test_invalid_points_are_refused(points):
    with pytest.raises(ValueError):
        editor.read_value(dict(seq=1, plane={}, points=points), {})


def test_orientation_from_a_path_and_from_uploaded_bytes(tmp_path):
    header = {"space": "left-posterior-superior", "space directions": [[0, 1, 0], [0, 0, -1], [-1.3, 0, 0]]}
    path = tmp_path / "v.nrrd"
    nrrd.write(str(path), np.zeros((4, 5, 6), dtype=np.uint8), header)
    assert editor.read_orientation(path) == editor.read_orientation(path.read_bytes()) == ["P", "I", "R"]


# =========================================================================== the app
@pytest.fixture
def browser(monkeypatch):
    """Stands in for the browser: records what the component is given, and sends planes."""
    class Browser:
        calls = []

        def send(self, at, value):
            at.session_state[self.calls[-1]["key"].replace("plane_editor", "last_plane")] = value
            return at.run()

    monkeypatch.setattr(editor, "_component", lambda **args: Browser.calls.append(args))
    Browser.calls = []
    return Browser()


def _interactive(volume="onion"):
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
    at.radio(key="plane_mode").set_value("Interactive 3D").run()
    if volume != "onion":
        at.selectbox(key="sample_volume").set_value(volume).run()
    assert not at.exception and not at.error
    return at


def _slice_caption(at):
    return next(c.value for c in at.caption if c.value.startswith("Interactive plane"))


def _coordinates(at):
    return at.dataframe[0].value.to_numpy()


@needs_samples
def test_csv_mode_is_the_default():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
    assert at.radio(key="plane_mode").value == "CSV planes"
    assert [t.label for t in at.tabs] == ["Viewer", "Export", "Benchmarks"]


@needs_samples
def test_app_renders_with_the_real_component():
    at = _interactive()
    assert len(at.get("component_instance")) == 1 and "129×255 px" in _slice_caption(at)


@needs_samples
def test_interactive_mode_needs_no_csv(browser):
    at = _interactive("nautilus")
    assert [s.key for s in at.selectbox] == ["sample_volume", "colormap"]
    assert "Interactive plane · 499×499 px" in _slice_caption(at)
    assert browser.calls[-1]["ack"] == 0 and browser.calls[-1]["start"] is None


@needs_samples
def test_sent_plane_is_sliced_acknowledged_and_kept(browser):
    at = _interactive()
    dragged = move_corner(browser.calls[-1]["presets"]["axial"], "a1", (40.0, 90.0, 20.0), MAX_SIDE)
    browser.send(at, _value(dragged, seq=5))
    assert not at.exception and not at.warning
    assert np.allclose(_coordinates(at), [corners(dragged)[k] for k in ("a1", "a2", "b", "c")], atol=0.001)
    assert browser.calls[-1]["ack"] == 5 and browser.calls[-1]["start"] == dragged

    before = _coordinates(at)
    at.selectbox(key="sample_volume").set_value("MRHead_1").run()   # same size and orientation: same plane
    assert np.array_equal(_coordinates(at), before)
    at.radio(key="plane_mode").set_value("CSV planes").run()
    assert not at.exception and at.selectbox(key="sample_csv").value == "head.csv"
    at.radio(key="plane_mode").set_value("Interactive 3D").run()
    assert np.array_equal(_coordinates(at), before)
    at.selectbox(key="sample_volume").set_value("croissant").run()  # another size: back to the start
    assert browser.calls[-1]["start"] is None and "499×499" in _slice_caption(at)


@needs_samples
def test_invalid_plane_is_reported_and_never_sliced(browser):
    at = _interactive()
    browser.send(at, dict(seq=9, plane={}, points=[[0, 0, 0], [0, 9, 0], [5, 0, 0]]))
    assert not at.exception and "cannot be sliced" in at.warning[0].value
    assert "129×255" in _slice_caption(at)  # the axial preset instead
    assert browser.calls[-1]["ack"] == 9     # or the browser would wait for its answer


@needs_samples
def test_rendering_controls_apply_to_the_interactive_plane(browser):
    at = _interactive()
    at.radio(key="backend").set_value("cpu")
    at.radio(key="interpolation").set_value("trilinear").run()
    assert not at.exception and "trilinear" in _slice_caption(at)


def test_upload_asks_only_for_a_volume():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
    at.radio(key="plane_mode").set_value("Interactive 3D").run()
    if HAS_SAMPLES:
        at.radio(key="source").set_value("Upload").run()
    assert not at.exception
    assert [i.value for i in at.info] == ["Upload a `.nrrd` volume in the sidebar to begin."]


def test_uploaded_bytes_are_a_valid_source():
    buffer = io.BytesIO()
    nrrd.write(buffer, np.zeros((4, 5, 6), dtype=np.uint8))
    assert editor.read_orientation(buffer.getvalue()) == ["L", "P", "S"]
