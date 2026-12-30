"""Headless tests of the Streamlit app (streamlit.testing AppTest)."""

import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP = os.path.join(ROOT, "app.py")
HAS_SAMPLES = os.path.isfile(os.path.join(ROOT, "data", "onion.nrrd"))
needs_samples = pytest.mark.skipif(not HAS_SAMPLES, reason="sample data not available")


def _app():
    return AppTest.from_file(APP, default_timeout=180).run()


def _no_errors(at):
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@needs_samples
def test_app_starts_with_sample_data():
    at = _app()
    _no_errors(at)
    assert at.selectbox(key="sample_volume").value == "onion"
    assert "120 planes" in at.caption[0].value
    assert [t.label for t in at.tabs] == ["Viewer", "Export", "Benchmarks"]


@needs_samples
def test_controls_rerender_slice():
    at = _app()
    at.slider(key="slice").set_value(5)
    at.radio(key="backend").set_value("cpu")
    at.radio(key="interpolation").set_value("trilinear")
    at.slider(key="window").set_value(100)
    at.slider(key="level").set_value(90)
    at.selectbox(key="colormap").set_value("Inferno")
    at.toggle(key="flip").set_value(False)
    at.run()
    _no_errors(at)
    assert "Plane 5 of 119" in at.caption[1].value
    assert "trilinear" in at.caption[1].value


@needs_samples
def test_switching_volume_follows_csv_and_clamps_slice():
    at = _app()
    at.selectbox(key="sample_volume").set_value("MRHead_1").run()
    assert at.selectbox(key="sample_csv").value == "head.csv"
    at.slider(key="slice").set_value(250).run()
    at.selectbox(key="sample_volume").set_value("onion").run()
    _no_errors(at)
    assert at.slider(key="slice").value == 119


@needs_samples
@pytest.mark.parametrize("volume", ["nautilus", "pomegranate", "gyroid_bone"])
def test_volumes_without_csv_borrow_the_croissant_planes(volume):
    at = _app()
    at.selectbox(key="sample_volume").set_value(volume).run()
    _no_errors(at)
    assert at.selectbox(key="sample_csv").value == "croissant.csv"
    assert "100 planes" in at.caption[0].value


@needs_samples
def test_export_produces_downloadable_mp4():
    at = _app()
    at.button(key="export").click().run()
    _no_errors(at)
    result = at.session_state["export_result"]
    assert result["frames"] == 120
    assert len(result["data"]) > 10_000
    assert len(at.success) == 1


@needs_samples
def test_benchmark_tab_runs():
    at = _app()
    at.slider(key="bench_repeats").set_value(1)
    at.button(key="run_benchmark").click().run()
    _no_errors(at)
    results = at.session_state["benchmark_result"]["results"]
    assert results[0]["backend"] == "Numba CPU"
    assert len(results) == 5


def test_upload_mode_prompts_for_files():
    at = _app()
    if HAS_SAMPLES:
        at.radio(key="source").set_value("Upload").run()
    _no_errors(at)
    assert any("Upload a `.nrrd`" in i.value for i in at.info)


@needs_samples
def test_skipped_rows_banner():
    at = _app()
    assert not at.warning  # onion.csv: nothing skipped, no banner
    at.selectbox(key="sample_csv").set_value("edge_cases.csv").run()
    _no_errors(at)
    assert len(at.warning) == 1
    assert "8 CSV row(s) skipped: 4 unreadable, 4 with invalid geometry" in at.warning[0].value
    table = at.dataframe[0].value
    assert list(table["CSV line"]) == [27, 29, 31, 33, 37, 39, 41, 43]
    assert "8 CSV row(s) skipped" in at.caption[0].value
