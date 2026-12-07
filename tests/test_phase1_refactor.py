"""Tests for the Phase 1 modular refactor."""

import cv2
import nrrd
import numpy as np
import pytest

import Ex0
from src import geometry, io_utils, pipeline, projection_cpu
from src.video import StreamingVideoWriter


def test_ex0_reexports_src_functions():
    assert Ex0.project_plane_kernel is projection_cpu.project_plane_kernel
    assert Ex0.validate_plane_geometry is geometry.validate_plane_geometry
    assert Ex0.parse_csv_planes is io_utils.parse_csv_planes
    assert Ex0.normalize_volume_to_uint8 is io_utils.normalize_volume_to_uint8
    assert Ex0.run_pipeline is pipeline.run_pipeline
    assert callable(Ex0.main)


@pytest.mark.parametrize(
    "a1, a2, b, c, expected",
    [
        ([0, 0, 0], [0, 0, 0], [10, 0, 0], [0, 10, 0], True),
        ([0, 0, 0], [2, 0, 0], [0, 10, 0], [2, 10, 0], True),
        ([0, 0, 0], [0, 0, 0], [20, 0, 0], [0, 10, 0], False),   # unequal legs
        ([0, 0, 0], [20, 0, 0], [5, 5, 0], [15, 5, 0], False),   # top wider than base
    ],
)
def test_validate_returns_native_bool(a1, a2, b, c, expected):
    result = geometry.validate_plane_geometry(*(np.array(p, dtype=float) for p in (a1, a2, b, c)))
    assert type(result) is bool
    assert result is expected


def test_streaming_writer_flips_by_default(tmp_path):
    frame = np.zeros((16, 16), dtype=np.uint8)
    frame[:, :4] = 255  # bright stripe on the left
    for flip, bright_left in ((True, False), (False, True)):
        out = tmp_path / f"flip_{flip}.mp4"
        with StreamingVideoWriter(str(out), (16, 16), flip=flip) as writer:
            assert writer.is_opened()
            for _ in range(3):
                writer.write(frame)
            assert writer.frames_written == 3
        cap = cv2.VideoCapture(str(out))
        ok, decoded = cap.read()
        cap.release()
        assert ok
        gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
        left, right = gray[:, :4].mean(), gray[:, -4:].mean()
        assert bool(left > right) is bright_left


def test_pipeline_skips_invalid_planes(tmp_path, capsys):
    nrrd_path = tmp_path / "vol.nrrd"
    nrrd.write(str(nrrd_path), np.full((20, 20, 20), 100, dtype=np.uint8))
    csv_path = tmp_path / "planes.csv"
    csv_path.write_text(
        "0,0,0,10,0,0,0,10,0\n"            # valid 3-point plane
        "0,0,0,0,0,0,20,0,0,0,10,0\n"      # invalid: unequal legs
        "1,1,1,11,1,1,1,11,1\n",           # valid
        encoding="utf-8",
    )
    mp4_path = tmp_path / "out.mp4"
    pipeline.run_pipeline(str(nrrd_path), str(csv_path), str(mp4_path))
    captured = capsys.readouterr()
    assert "CSV line 2 skipped: invalid geometry" in captured.err
    assert "2 cutting planes" in captured.out
    cap = cv2.VideoCapture(str(mp4_path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    cap.release()


def test_pipeline_exits_when_all_planes_invalid(tmp_path, capsys):
    nrrd_path = tmp_path / "vol.nrrd"
    nrrd.write(str(nrrd_path), np.zeros((5, 5, 5), dtype=np.uint8))
    csv_path = tmp_path / "planes.csv"
    csv_path.write_text("0,0,0,0,0,0,20,0,0,0,10,0\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        pipeline.run_pipeline(str(nrrd_path), str(csv_path), str(tmp_path / "out.mp4"))
    assert error.value.code == 1
    assert "invalid geometry" in capsys.readouterr().err
