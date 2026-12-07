"""Tests for the v1 grading remarks closed in v2.

1. A 3-point triangle that is NOT isosceles is rejected by the geometry check
   and is never rendered by the pipeline / CLI, with a clear warning.
2. CSV rows with an unsupported point count (e.g. 5 points) or a mismatched
   column count are never dropped silently: each one triggers a warning naming
   the line and the reason, and is reported by the CLI and the UI helpers.
"""

import logging

import cv2
import nrrd
import numpy as np
import pytest

import Ex0
from src import pipeline, viewer
from src.geometry import plane_geometry_error, validate_plane_geometry
from src.io_utils import SkippedRow, parse_csv_planes, parse_csv_planes_detailed

ISOSCELES = "50,10,20,10,90,20,90,90,20"          # |a-b| = |a-c| = 89.44
NON_ISOSCELES = "60,0,20,0,90,20,90,90,20"        # |a-b| = 108.17, |a-c| = 94.87
FIVE_POINTS = "1,1,1,2,2,2,3,3,3,4,4,4,5,5,5"     # 15 coordinates


def _pt(*xyz):
    return np.array(xyz, dtype=np.float64)


@pytest.fixture
def volume_path(tmp_path):
    path = tmp_path / "vol.nrrd"
    nrrd.write(str(path), np.full((100, 100, 40), 150, dtype=np.uint8))
    return path


def _write_csv(tmp_path, *rows):
    path = tmp_path / "planes.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _frame_count(path):
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


# =========================================================================== 1. non-isosceles triangles
@pytest.mark.parametrize(
    "a, b, c",
    [
        ((60, 0, 20), (0, 90, 20), (90, 90, 20)),       # scalene
        ((0, 0, 0), (20, 0, 0), (0, 10, 0)),            # right triangle, legs 20 and 10
        ((0, 0, 0), (10, 0, 0), (0, 10.01, 0)),         # legs differ by 0.01 (> eps)
        ((5, 5, 5), (5, 5, 50), (40, 5, 5)),            # 3D, legs 45 and 35
    ],
)
def test_validator_rejects_non_isosceles_triangle(a, b, c):
    a, b, c = _pt(*a), _pt(*b), _pt(*c)
    assert validate_plane_geometry(a, a.copy(), b, c) is False
    reason = plane_geometry_error(a, a.copy(), b, c)
    assert "triangle is not isosceles" in reason


@pytest.mark.parametrize(
    "a, b, c",
    [
        ((50, 10, 20), (10, 90, 20), (90, 90, 20)),
        ((0, 0, 0), (10, 0, 0), (0, 10, 0)),
        ((0, 0, 0), (10, 0, 0), (0, 10.0005, 0)),       # within eps = 0.001
    ],
)
def test_validator_accepts_isosceles_triangle(a, b, c):
    a, b, c = _pt(*a), _pt(*b), _pt(*c)
    assert validate_plane_geometry(a, a.copy(), b, c) is True
    assert plane_geometry_error(a, a.copy(), b, c) is None


def test_geometry_reasons_for_trapezoids_and_bad_numbers():
    a1, a2 = _pt(0, 0, 0), _pt(0, 4, 0)
    assert "trapezoid is not isosceles" in plane_geometry_error(a1, a2, _pt(9, 0, 0), _pt(5, 4, 0))
    wide = plane_geometry_error(_pt(0, 0, 0), _pt(20, 0, 0), _pt(5, 5, 0), _pt(15, 5, 0))
    assert "longer than the base" in wide
    assert "finite" in plane_geometry_error(_pt(0, 0, np.inf), _pt(0, 0, np.inf), _pt(1, 0, 0), _pt(0, 1, 0))


def test_load_valid_planes_rejects_non_isosceles_triangle(tmp_path):
    csv_path = _write_csv(tmp_path, ISOSCELES, NON_ISOSCELES, ISOSCELES)
    report = pipeline.load_valid_planes(str(csv_path))
    assert len(report.planes) == 2 and report.lines == [1, 3]
    assert len(report.skipped) == 1
    skipped = report.skipped[0]
    assert (skipped.line, skipped.kind) == (2, "geometry")
    assert "triangle is not isosceles" in skipped.reason


def test_filter_valid_planes_warns_with_reason(tmp_path, capsys):
    planes = parse_csv_planes(str(_write_csv(tmp_path, ISOSCELES, NON_ISOSCELES)))
    assert len(pipeline.filter_valid_planes(planes)) == 1
    err = capsys.readouterr().err
    assert "Plane 2 has invalid geometry" in err and "triangle is not isosceles" in err


def test_pipeline_never_renders_non_isosceles_triangle(tmp_path, volume_path, capsys, monkeypatch):
    csv_path = _write_csv(tmp_path, ISOSCELES, NON_ISOSCELES, ISOSCELES)
    bad_a = _pt(60, 0, 20)
    rendered = []
    real_kernel = pipeline.project_plane_kernel

    def spy(volume, a1, a2, b, c):
        rendered.append(a1.copy())
        return real_kernel(volume, a1, a2, b, c)

    monkeypatch.setattr(pipeline, "project_plane_kernel", spy)
    mp4_path = tmp_path / "out.mp4"
    pipeline.run_pipeline(str(volume_path), str(csv_path), str(mp4_path))

    assert rendered and not any(np.array_equal(a, bad_a) for a in rendered)
    assert _frame_count(mp4_path) == 2
    captured = capsys.readouterr()
    assert "Warning: CSV line 2 skipped: invalid geometry: triangle is not isosceles" in captured.err
    assert "Loaded 2 cutting planes" in captured.out
    assert "1 CSV row(s) skipped: 1 with invalid geometry" in captured.out


def test_cli_rejects_non_isosceles_triangle(tmp_path, volume_path, capsys, monkeypatch):
    csv_path = _write_csv(tmp_path, NON_ISOSCELES, ISOSCELES)
    mp4_path = tmp_path / "cli.mp4"
    monkeypatch.setattr(Ex0.sys, "argv", ["Ex0.py", str(volume_path), str(csv_path), str(mp4_path)])
    Ex0.main()
    assert _frame_count(mp4_path) == 1
    assert "CSV line 1 skipped: invalid geometry: triangle is not isosceles" in capsys.readouterr().err


def test_cli_exits_when_only_non_isosceles_triangles(tmp_path, volume_path, capsys, monkeypatch):
    csv_path = _write_csv(tmp_path, NON_ISOSCELES)
    mp4_path = tmp_path / "none.mp4"
    monkeypatch.setattr(Ex0.sys, "argv", ["Ex0.py", str(volume_path), str(csv_path), str(mp4_path)])
    with pytest.raises(SystemExit) as error:
        Ex0.main()
    assert error.value.code == 1
    err = capsys.readouterr().err
    assert "triangle is not isosceles" in err and "All cutting planes have invalid geometry" in err
    assert not mp4_path.exists()


# =========================================================================== 2. unsupported rows
def test_five_point_row_triggers_warning_with_line_and_reason(tmp_path, caplog):
    csv_path = _write_csv(tmp_path, ISOSCELES, "# comment", FIVE_POINTS, ISOSCELES)
    with caplog.at_level(logging.WARNING, logger="src.io_utils"):
        planes = parse_csv_planes(str(csv_path))
    assert len(planes) == 2
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "CSV line 3 skipped" in message
    assert "expected 3 or 4 points" in message and "got 5 points" in message


def test_five_point_row_is_reported_not_dropped(tmp_path):
    result = parse_csv_planes_detailed(str(_write_csv(tmp_path, ISOSCELES, FIVE_POINTS)), warn=False)
    assert len(result.planes) == 1 and result.lines == [1]
    assert result.skipped == [SkippedRow(2, "expected 3 or 4 points (9 or 12 coordinates), "
                                            "got 5 points (15 coordinates)")]
    assert result.skipped[0].kind == "format"


@pytest.mark.parametrize(
    "row, expected",
    [
        (FIVE_POINTS, "got 5 points (15 coordinates)"),
        ("5," + FIVE_POINTS, "expected 3 or 4 points, got 5 points (15 coordinates)"),
        ("1,1,1,2,2,2", "got 2 points (6 coordinates)"),
        ("1,1,1,2,2,2,3,3", "got 8 values"),
        ("1.5,1,1,2,2,2,3,3,3,4", "got 10 values"),
        ("4,1,1,1,2,2,2,3,3,3", "row declares 4 points (12 coordinates) but has 9 coordinates"),
        ("3,1,1,1,2,2,2,3,3,3,4,4,4", "row declares 3 points (9 coordinates) but has 12 coordinates"),
        ("1,1,1,2,2,2,3,3,abc", "non-numeric value 'abc'"),
        ("1,1,1,2,2,2,3,3,inf", "non-finite value"),
        ("1,1,1,2,2,2,3,3,nan", "non-finite value"),
    ],
)
def test_unreadable_rows_are_reported_with_reason(tmp_path, caplog, row, expected):
    csv_path = _write_csv(tmp_path, row)
    with caplog.at_level(logging.WARNING, logger="src.io_utils"):
        result = parse_csv_planes_detailed(str(csv_path))
    assert result.planes == []
    assert len(result.skipped) == 1 and result.skipped[0].line == 1
    assert expected in result.skipped[0].reason
    assert "CSV line 1 skipped" in caplog.text and expected in caplog.text


def test_headers_comments_and_blank_lines_are_not_reported(tmp_path, caplog):
    csv_path = _write_csv(
        tmp_path,
        "Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4",
        "# a comment",
        "",
        "3," + ISOSCELES + ",,,",
        "4,0,0,5,0,40,5,30,0,5,30,40,5",
        " 3 , 5e1 , 10 , 20 , 10 , 90 , 20 , 90 , 90 , 20 ",
    )
    with caplog.at_level(logging.WARNING, logger="src.io_utils"):
        result = parse_csv_planes_detailed(str(csv_path))
    assert len(result.planes) == 3 and result.lines == [4, 5, 6]
    assert result.skipped == [] and caplog.records == []


def test_warn_false_is_silent_but_still_reports(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="src.io_utils"):
        result = parse_csv_planes_detailed(str(_write_csv(tmp_path, FIVE_POINTS)), warn=False)
    assert len(result.skipped) == 1 and caplog.records == []


def test_cli_reports_five_point_row(tmp_path, volume_path, capsys, monkeypatch):
    csv_path = _write_csv(tmp_path, ISOSCELES, FIVE_POINTS, NON_ISOSCELES, ISOSCELES)
    mp4_path = tmp_path / "cli.mp4"
    monkeypatch.setattr(Ex0.sys, "argv", ["Ex0.py", str(volume_path), str(csv_path), str(mp4_path)])
    Ex0.main()
    captured = capsys.readouterr()
    assert ("Warning: CSV line 2 skipped: expected 3 or 4 points (9 or 12 coordinates), "
            "got 5 points (15 coordinates)") in captured.err
    assert "Warning: CSV line 3 skipped: invalid geometry" in captured.err
    assert "Loaded 2 cutting planes" in captured.out
    assert "2 CSV row(s) skipped: 1 unreadable, 1 with invalid geometry" in captured.out
    assert _frame_count(mp4_path) == 2


def test_cli_exits_when_every_row_is_unreadable(tmp_path, volume_path, capsys, monkeypatch):
    csv_path = _write_csv(tmp_path, FIVE_POINTS)
    monkeypatch.setattr(Ex0.sys, "argv", ["Ex0.py", str(volume_path), str(csv_path), str(tmp_path / "x.mp4")])
    with pytest.raises(SystemExit) as error:
        Ex0.main()
    assert error.value.code == 1
    err = capsys.readouterr().err
    assert "CSV line 1 skipped" in err and "No valid plane coordinates" in err


def test_ui_report_lists_every_skipped_row():
    data = "\n".join([ISOSCELES, FIVE_POINTS, NON_ISOSCELES]).encode()
    report = viewer.load_plane_report(data)          # the uploaded-file path of the UI
    assert len(report.planes) == 1
    assert report.summary() == "2 CSV row(s) skipped: 1 unreadable, 1 with invalid geometry"
    table = viewer.skipped_rows_table(report)
    assert [row["CSV line"] for row in table] == [2, 3]
    assert table[0]["Problem"] == "Unreadable row" and "got 5 points" in table[0]["Reason"]
    assert table[1]["Problem"] == "Invalid geometry" and "not isosceles" in table[1]["Reason"]


def test_report_summary_empty_when_nothing_skipped(tmp_path):
    report = pipeline.load_valid_planes(str(_write_csv(tmp_path, ISOSCELES)))
    assert report.summary() == "" and report.skipped == []
