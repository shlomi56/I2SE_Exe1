"""End-to-end pipeline: NRRD + CSV -> projected slices -> MP4 (streamed)."""

import os
import sys
import time

from .geometry import validate_plane_geometry
from .io_utils import load_nrrd_volume, parse_csv_planes
from .projection_cpu import project_plane_kernel
from .video import StreamingVideoWriter


def filter_valid_planes(planes):
    """Return only geometrically valid planes, warning about each skipped one."""
    valid = []
    for idx, plane in enumerate(planes):
        if validate_plane_geometry(*plane):
            valid.append(plane)
        else:
            print(f"Warning: Plane {idx + 1} has invalid geometry. Skipping.", file=sys.stderr)
    return valid


def run_pipeline(nrrd_path, csv_path, mp4_path, flip=True):
    if not os.path.isfile(nrrd_path):
        print(f"Error: NRRD file not found at '{nrrd_path}'", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(csv_path):
        print(f"Error: CSV file not found at '{csv_path}'", file=sys.stderr)
        sys.exit(1)

    print(f"Loading 3D volume from '{nrrd_path}'...")
    volume, raw_volume, _ = load_nrrd_volume(nrrd_path)
    print(f"Volume loaded: shape={volume.shape}, original_dtype={raw_volume.dtype}")

    planes = parse_csv_planes(csv_path)
    if not planes:
        print("Error: No valid plane coordinates found in the CSV file.", file=sys.stderr)
        sys.exit(1)
    total = len(planes)
    planes = filter_valid_planes(planes)
    if not planes:
        print("Error: All cutting planes have invalid geometry.", file=sys.stderr)
        sys.exit(1)
    skipped = total - len(planes)
    print(f"Loaded {len(planes)} cutting planes from '{csv_path}'"
          + (f" ({skipped} invalid skipped)." if skipped else "."))

    # First projection fixes the output frame size (and warms up the JIT).
    frame_h, frame_w = project_plane_kernel(volume, *planes[0]).shape

    with StreamingVideoWriter(mp4_path, (frame_h, frame_w), fps=30.0, flip=flip) as writer:
        if not writer.is_opened():
            print(f"Error: Could not open video writer for '{mp4_path}'", file=sys.stderr)
            sys.exit(1)

        projection_time = 0.0
        for a1, a2, b, c in planes:
            t0 = time.perf_counter()
            proj = project_plane_kernel(volume, a1, a2, b, c)
            projection_time += time.perf_counter() - t0
            writer.write(proj)

    fps = len(planes) / projection_time if projection_time > 0 else float("inf")
    print(f"Projection completed: {len(planes)} frames in {projection_time:.4f}s ({fps:.2f} FPS)")
    print(f"Successfully saved output video to '{mp4_path}'.")
    return fps
