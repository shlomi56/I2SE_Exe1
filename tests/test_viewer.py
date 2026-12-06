"""Tests for the UI-independent viewer helpers (src/viewer.py)."""

import cv2
import nrrd
import numpy as np
import pytest

from src import viewer
from src.projection_gpu import Projector
from src.video import StreamingVideoWriter


def test_window_level_maps_range_and_clips():
    frame = np.array([[0, 50, 100, 150, 200, 255]], dtype=np.float32)
    out = viewer.apply_window_level(frame, window=100, level=100)  # 50..150 -> 0..255
    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 0, 128, 255, 255, 255]]


def test_full_window_is_identity():
    frame = np.arange(256, dtype=np.float32).reshape(16, 16)
    out = viewer.apply_window_level(frame, window=255, level=127.5)
    assert np.abs(out.astype(int) - frame.astype(int)).max() <= 1


@pytest.mark.parametrize("colormap", list(viewer.COLORMAPS))
def test_style_frame_shapes(colormap):
    frame = np.tile(np.linspace(0, 255, 32, dtype=np.float32), (8, 1))
    rgb = viewer.style_frame(frame, colormap=colormap)
    assert rgb.shape == (8, 32, 3) and rgb.dtype == np.uint8
    bgr = viewer.style_frame(frame, colormap=colormap, rgb=False)
    np.testing.assert_array_equal(bgr[..., ::-1], rgb)
    if colormap == "Grayscale":
        assert np.all(rgb[..., 0] == rgb[..., 1])
    else:
        assert not np.all(rgb[..., 0] == rgb[..., 1])


def test_style_frame_flip_and_unknown_colormap():
    frame = np.zeros((4, 6), dtype=np.float32)
    frame[:, 0] = 255
    assert viewer.style_frame(frame, flip=True)[0, -1, 0] == 255
    with pytest.raises(ValueError):
        viewer.style_frame(frame, colormap="Rainbow")


def test_upscale_for_display():
    img = np.zeros((100, 50, 3), dtype=np.uint8)
    assert viewer.upscale_for_display(img, 512).shape == (500, 250, 3)
    assert viewer.upscale_for_display(np.zeros((600, 600, 3), np.uint8)).shape == (600, 600, 3)


def test_plane_polygon_and_box():
    tri = viewer.plane_polygon((np.zeros(3), np.zeros(3), np.array([5.0, 0, 0]), np.array([0, 5.0, 0])))
    assert tri.shape == (3, 3)
    quad = viewer.plane_polygon((np.zeros(3), np.array([0, 4.0, 0]), np.array([5.0, 0, 0]), np.array([5.0, 4, 0])))
    assert quad.shape == (4, 3)
    edges = viewer.box_edges((10, 20, 30))
    assert len(edges) == 12
    assert all(np.count_nonzero(p != q) == 1 for p, q in edges)


def test_build_scene_figure():
    planes = [(np.zeros(3), np.zeros(3), np.array([5.0, 0, z]), np.array([0, 5.0, z])) for z in range(3)]
    fig = viewer.build_scene_figure((10, 10, 10), planes, 1)
    names = [t.name for t in fig.data]
    assert {"Volume bounds", "Plane trajectory", "Active plane"} <= set(names)
    assert fig.layout.scene.aspectmode == "data"


def test_split_valid_planes():
    good = (np.zeros(3), np.zeros(3), np.array([10.0, 0, 0]), np.array([0, 10.0, 0]))
    bad4 = (np.zeros(3), np.array([0, 0, 0.0]), np.array([20.0, 0, 0]), np.array([0, 10.0, 0]))
    valid, invalid = viewer.split_valid_planes([good, bad4, good])
    assert len(valid) == 2 and invalid == [1]


def test_load_from_bytes(tmp_path):
    vol = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    path = tmp_path / "v.nrrd"
    nrrd.write(str(path), vol)
    loaded, dtype = viewer.load_volume_bytes(path.read_bytes())
    assert loaded.dtype == np.uint8 and loaded.shape == (2, 3, 4) and dtype == np.int16
    planes = viewer.parse_planes_bytes(b"0,0,0,10,0,0,0,10,0\n1,1,1,11,1,1,1,11,1\n")
    assert len(planes) == 2


def _read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


@pytest.mark.parametrize("backend", ["cpu", "auto"])
def test_export_mp4_streams_all_frames(tmp_path, backend):
    rng = np.random.default_rng(0)
    volume = rng.integers(0, 256, size=(40, 40, 30), dtype=np.uint8)
    planes = [(np.array([2.0, 2, z]), np.array([2.0, 2, z]), np.array([30.0, 2, z]), np.array([2.0, 30, z]))
              for z in range(5, 15)]
    projector = Projector(volume, backend=backend)
    seen = []
    out = tmp_path / "out.mp4"
    written = viewer.export_mp4(projector, planes, str(out), fps=10, colormap="Viridis",
                                progress=lambda done, total: seen.append((done, total)))
    assert written == len(planes)
    assert seen[-1] == (len(planes), len(planes))
    frames = _read_video(out)
    assert len(frames) == len(planes)
    assert not np.all(frames[0][..., 0] == frames[0][..., 2])  # colormap made it colour


def test_export_mp4_flip(tmp_path):
    """Export flips by default, like the CLI."""
    volume = np.zeros((40, 40, 10), dtype=np.uint8)
    volume[:, :10, :] = 255  # bright where the frame's left columns sample
    planes = [(np.array([0.0, 0, 5]), np.array([0.0, 32, 5]), np.array([32.0, 0, 5]), np.array([32.0, 32, 5]))] * 3
    means = {}
    for flip in (True, False):
        out = tmp_path / f"f{flip}.mp4"
        viewer.export_mp4(Projector(volume, backend="cpu"), planes, str(out), flip=flip)
        gray = cv2.cvtColor(_read_video(out)[0], cv2.COLOR_BGR2GRAY)
        means[flip] = (gray[:, :8].mean(), gray[:, -8:].mean())
    assert means[False][0] > means[False][1]
    assert means[True][0] < means[True][1]


def test_export_mp4_rejects_empty(tmp_path):
    with pytest.raises(ValueError):
        viewer.export_mp4(Projector(np.zeros((4, 4, 4), np.uint8), backend="cpu"), [], str(tmp_path / "x.mp4"))


def test_writer_accepts_colour_frames(tmp_path):
    out = tmp_path / "c.mp4"
    with StreamingVideoWriter(str(out), (16, 16), flip=False) as writer:
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        frame[..., 2] = 255  # red in BGR
        writer.write(frame)
        writer.write(np.zeros((8, 8, 3), dtype=np.uint8))  # resized
    frames = _read_video(out)
    assert len(frames) == 2 and frames[0][..., 2].mean() > 200 and frames[0][..., 0].mean() < 50
