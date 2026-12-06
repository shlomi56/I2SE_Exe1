"""Benchmark the projection backends on one dataset.

Usage:
    python3 benchmark.py <file.nrrd> <file.csv> [--png out.png] [--repeats N]
                         [--device auto|gpu|cpu|mps|cuda] [--frame K] [--no-flip]
                         [--batch-samples N]

Runs every cutting plane through:
  * Numba CPU      - src.projection_cpu.project_plane_kernel (the reference)
  * GPU Nearest    - src.projection_gpu.TorchProjector, nearest-neighbour
  * GPU Trilinear  - src.projection_gpu.TorchProjector, trilinear
each GPU mode both per-frame (project() per plane) and batched
(project_batch(): many planes per device pass, one copy back per chunk);
prints a summary table (total render time, FPS, speedup vs. Numba CPU and a
quality check against the CPU output) and saves a PNG comparing nearest vs.
trilinear on one frame, with a zoomed crop of its sharpest edges.

Timings exclude volume upload and JIT/GPU warm-up, and include copying each
frame back to host memory (what the video writer needs).  Each backend is
timed ``--repeats`` times and the median is reported.
"""

import argparse
import os
import statistics
import sys
import time

import cv2
import numpy as np

from src.io_utils import load_nrrd_volume, parse_csv_planes
from src.pipeline import filter_valid_planes
from src.projection_cpu import project_plane_kernel

try:
    from src.projection_gpu import TORCH_AVAILABLE, TorchProjector, select_device
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark Numba CPU vs. PyTorch GPU projection.")
    parser.add_argument("nrrd", help="input .nrrd volume")
    parser.add_argument("csv", help="input .csv cutting planes")
    parser.add_argument("--png", help="comparison image path "
                        "(default: benchmark_results/<dataset>_nearest_vs_trilinear.png)")
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per backend (median reported)")
    parser.add_argument("--device", default="auto", help="torch device for the GPU rows (default: auto)")
    parser.add_argument("--frame", type=int, help="plane index for the PNG (default: middle plane)")
    parser.add_argument("--no-flip", action="store_true", help="do not mirror the PNG like the video export")
    parser.add_argument("--batch-samples", type=int, default=None,
                        help="max grid samples per batched device pass (default: engine default)")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.batch_samples is not None and args.batch_samples < 1:
        parser.error("--batch-samples must be >= 1")
    return args


# ----------------------------------------------------------------------------- timing
def time_backend(render, planes, repeats):
    """Warm up, then time ``repeats`` full passes of ``render(planes) -> frames``.

    Returns ``(median_seconds, frames_of_last_run)``.
    """
    render(planes)  # JIT compile / GPU kernel warm-up (full pass: batch shapes match)
    times = []
    frames = None
    for _ in range(repeats):
        start = time.perf_counter()
        frames = render(planes)
        times.append(time.perf_counter() - start)
    return statistics.median(times), frames


def per_frame(project):
    """Render planes one ``project(a1, a2, b, c)`` call (and host copy) at a time."""
    return lambda planes: [project(*plane) for plane in planes]


def compare_frames(reference, frames):
    """Return (pixel match fraction, mean absolute difference) vs. the reference frames."""
    equal = total = 0
    abs_diff = 0.0
    for ref, out in zip(reference, frames):
        if ref.shape != out.shape:
            out = cv2.resize(out, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST)
        equal += int(np.count_nonzero(ref == out))
        total += ref.size
        abs_diff += float(np.abs(ref.astype(np.float64) - out).sum())
    return equal / total, abs_diff / total


def run_benchmarks(volume, planes, repeats, device_pref, max_samples=None):
    """Run all backends; returns list of result dicts and the frames per backend.

    GPU rows come in two flavours: ``per-frame`` (one device pass and one copy
    back per plane) and ``batched`` (``project_batch``: chunks of planes per
    device pass, one copy back per chunk).
    """
    results, frames = [], {}

    def add(key, label, device, render):
        seconds, frames[key] = time_backend(render, planes, repeats)
        results.append(dict(key=key, backend=label, device=device, seconds=seconds))

    add("cpu", "Numba CPU", "cpu", per_frame(lambda a1, a2, b, c: project_plane_kernel(volume, a1, a2, b, c)))

    if TORCH_AVAILABLE:
        device = select_device(device_pref)
        kwargs = {} if max_samples is None else {"max_samples": max_samples}
        for mode, label in (("nearest", "GPU Nearest"), ("trilinear", "GPU Trilinear")):
            projector = TorchProjector(volume, device=device, interpolation=mode, **kwargs)
            add(f"{mode}_frame", f"{label} (per-frame)", device, per_frame(projector.project))
            add(mode, f"{label} (batched)", device, projector.project_batch)
    else:
        print("Warning: PyTorch not installed; skipping GPU backends.", file=sys.stderr)

    base = results[0]["seconds"]
    for r in results:
        r["frames"] = len(planes)
        r["fps"] = len(planes) / r["seconds"] if r["seconds"] > 0 else float("inf")
        r["speedup"] = base / r["seconds"] if r["seconds"] > 0 else float("inf")
        r["match"], r["mad"] = compare_frames(frames["cpu"], frames[r["key"]])
    return results, frames


def batching_gains(results):
    """Per-frame / batched time ratio for each GPU interpolation mode."""
    by_key = {r["key"]: r for r in results}
    return {mode: by_key[f"{mode}_frame"]["seconds"] / by_key[mode]["seconds"]
            for mode in ("nearest", "trilinear")
            if mode in by_key and f"{mode}_frame" in by_key and by_key[mode]["seconds"] > 0}


def format_table(results):
    headers = ["Backend", "Device", "Frames", "Total (s)", "FPS", "Speedup", "Match vs CPU", "Mean |diff|"]
    rows = [
        [r["backend"], r["device"], str(r["frames"]), f"{r['seconds']:.4f}", f"{r['fps']:.1f}",
         f"{r['speedup']:.2f}x", f"{r['match'] * 100:.3f}%", f"{r['mad']:.3f}"]
        for r in results
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    align = ["<", "<"] + [">"] * (len(headers) - 2)

    def line(cells):
        return "| " + " | ".join(f"{c:{a}{w}}" for c, a, w in zip(cells, align, widths)) + " |"

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    return "\n".join([sep, line(headers), sep, *(line(r) for r in rows), sep])


# ----------------------------------------------------------------------------- PNG
def _to_uint8(frame):
    return np.clip(np.rint(frame), 0, 255).astype(np.uint8)


def sharpest_window(image, size):
    """Top-left (y, x) of the size x size window with the most edge energy."""
    gx = cv2.Sobel(image.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(image.astype(np.float32), cv2.CV_32F, 0, 1)
    energy = cv2.boxFilter(np.hypot(gx, gy), -1, (size, size), normalize=False,
                           anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    h, w = image.shape
    energy = energy[: h - size + 1, : w - size + 1]
    y, x = np.unravel_index(int(np.argmax(energy)), energy.shape)
    return int(y), int(x)


def _label(img, text):
    bar = np.full((28, img.shape[1], 3), 32, dtype=np.uint8)
    cv2.putText(bar, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def build_comparison(nearest, trilinear, flip=True, panel=384, gap=8):
    """2x2 image: full frames (top) and zoomed sharpest-edge crop (bottom)."""
    near, tri = _to_uint8(nearest), _to_uint8(trilinear)
    if flip:  # match the orientation of the exported video
        near, tri = cv2.flip(near, 1), cv2.flip(tri, 1)
    h, w = near.shape
    crop = max(8, min(48, h // 3, w // 3))
    y, x = sharpest_window(tri, crop)

    def full(img):
        scale = panel / max(h, w)
        out = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_NEAREST)
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        p0 = (round(x * scale), round(y * scale))
        p1 = (round((x + crop) * scale) - 1, round((y + crop) * scale) - 1)
        cv2.rectangle(out, p0, p1, (0, 200, 255), 2)
        canvas = np.zeros((panel, panel, 3), dtype=np.uint8)
        canvas[: out.shape[0], : out.shape[1]] = out
        return canvas

    def zoom(img):
        patch = img[y: y + crop, x: x + crop]
        return cv2.cvtColor(cv2.resize(patch, (panel, panel), interpolation=cv2.INTER_NEAREST),
                            cv2.COLOR_GRAY2BGR)

    zoom_txt = f"zoom x{panel / crop:.0f}"
    left = np.vstack([_label(full(near), "Nearest neighbour"),
                      np.zeros((gap, panel, 3), np.uint8),
                      _label(zoom(near), f"Nearest - {zoom_txt}")])
    right = np.vstack([_label(full(tri), "Trilinear"),
                       np.zeros((gap, panel, 3), np.uint8),
                       _label(zoom(tri), f"Trilinear - {zoom_txt}")])
    return np.hstack([left, np.zeros((left.shape[0], gap, 3), np.uint8), right])


# ----------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    for path in (args.nrrd, args.csv):
        if not os.path.isfile(path):
            print(f"Error: file not found: '{path}'", file=sys.stderr)
            return 1

    volume, raw, _ = load_nrrd_volume(args.nrrd)
    planes = filter_valid_planes(parse_csv_planes(args.csv))
    if not planes:
        print("Error: no valid cutting planes in the CSV file.", file=sys.stderr)
        return 1
    dataset = os.path.splitext(os.path.basename(args.nrrd))[0]
    print(f"Dataset: {dataset}  volume={volume.shape} ({raw.dtype})  planes={len(planes)}  "
          f"repeats={args.repeats}")

    results, frames = run_benchmarks(volume, planes, args.repeats, args.device, args.batch_samples)
    print(format_table(results))
    gains = batching_gains(results)
    if gains:
        print("Batching speedup over per-frame: "
              + ", ".join(f"{mode} {g:.1f}x" for mode, g in gains.items()))

    if "nearest" in frames and "trilinear" in frames:
        idx = len(planes) // 2 if args.frame is None else args.frame
        if not 0 <= idx < len(planes):
            print(f"Error: --frame must be in [0, {len(planes) - 1}]", file=sys.stderr)
            return 1
        png = args.png or os.path.join("benchmark_results", f"{dataset}_nearest_vs_trilinear.png")
        os.makedirs(os.path.dirname(png) or ".", exist_ok=True)
        image = build_comparison(frames["nearest"][idx], frames["trilinear"][idx], flip=not args.no_flip)
        if not cv2.imwrite(png, image):
            print(f"Error: could not write '{png}'", file=sys.stderr)
            return 1
        print(f"Saved nearest vs. trilinear comparison (plane {idx}) to '{png}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
