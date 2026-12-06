"""Smoke tests for benchmark.py on a small synthetic dataset."""

import cv2
import nrrd
import numpy as np
import pytest

pytest.importorskip("torch")

import benchmark  # noqa: E402


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    nrrd_path = tmp_path / "vol.nrrd"
    nrrd.write(str(nrrd_path), rng.integers(0, 256, size=(40, 40, 30), dtype=np.uint8))
    csv_path = tmp_path / "planes.csv"
    csv_path.write_text(
        "".join(f"2,2,{z},30,2,{z},2,30,{z}\n" for z in range(5, 15))
        + "0,0,0,0,0,0,20,0,0,0,10,0\n",  # invalid plane, must be skipped
        encoding="utf-8",
    )
    return nrrd_path, csv_path


def test_benchmark_prints_table_and_writes_png(dataset, tmp_path, capsys):
    nrrd_path, csv_path = dataset
    png = tmp_path / "cmp.png"
    code = benchmark.main([str(nrrd_path), str(csv_path), "--png", str(png), "--repeats", "1", "--device", "cpu"])
    assert code == 0
    out = capsys.readouterr().out
    for label in ("Numba CPU", "GPU Nearest (per-frame)", "GPU Nearest (batched)",
                  "GPU Trilinear (per-frame)", "GPU Trilinear (batched)", "FPS", "Speedup", "1.00x",
                  "Batching speedup over per-frame"):
        assert label in out
    assert "planes=10" in out
    image = cv2.imread(str(png))
    assert image is not None and image.shape[0] > 100 and image.shape[1] > 100


def test_benchmark_nearest_matches_cpu(dataset):
    nrrd_path, csv_path = dataset
    from src.io_utils import load_nrrd_volume, parse_csv_planes
    from src.pipeline import filter_valid_planes

    volume, _, _ = load_nrrd_volume(str(nrrd_path))
    planes = filter_valid_planes(parse_csv_planes(str(csv_path)))
    results, _ = benchmark.run_benchmarks(volume, planes, repeats=1, device_pref="cpu")
    by_key = {r["key"]: r for r in results}
    assert by_key["cpu"]["speedup"] == pytest.approx(1.0)
    assert by_key["nearest"]["match"] == 1.0
    assert by_key["nearest_frame"]["match"] == 1.0
    assert set(benchmark.batching_gains(results)) == {"nearest", "trilinear"}
    assert all(r["fps"] > 0 and r["frames"] == len(planes) for r in results)


def test_benchmark_missing_file_returns_error(tmp_path, capsys):
    assert benchmark.main([str(tmp_path / "nope.nrrd"), str(tmp_path / "nope.csv")]) == 1
    assert "not found" in capsys.readouterr().err


def test_sharpest_window_finds_edge():
    img = np.zeros((60, 60), dtype=np.uint8)
    img[:, 45:] = 255  # single vertical edge at x=45
    y, x = benchmark.sharpest_window(img, 10)
    assert 35 <= x <= 45
