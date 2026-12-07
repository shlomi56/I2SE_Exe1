"""End-to-end pipeline: NRRD + CSV -> projected slices -> MP4 (streamed)."""

import os
import sys
import time
from dataclasses import dataclass, field

from .geometry import plane_geometry_error
from .io_utils import SkippedRow, load_nrrd_volume, parse_csv_planes_detailed
from .projection_cpu import project_plane_kernel
from .video import StreamingVideoWriter


@dataclass
class PlaneReport:
    """Planes that will be rendered, plus every CSV row that will not be and why."""

    planes: list = field(default_factory=list)
    lines: list = field(default_factory=list)      # CSV line number of each rendered plane
    skipped: list = field(default_factory=list)    # SkippedRow (kind "format" or "geometry"), by line

    @property
    def format_skipped(self):
        return [s for s in self.skipped if s.kind == "format"]

    @property
    def geometry_skipped(self):
        return [s for s in self.skipped if s.kind == "geometry"]

    def summary(self):
        """One-line description of the skipped rows, or '' if there are none."""
        if not self.skipped:
            return ""
        parts = []
        if self.format_skipped:
            parts.append(f"{len(self.format_skipped)} unreadable")
        if self.geometry_skipped:
            parts.append(f"{len(self.geometry_skipped)} with invalid geometry")
        return f"{len(self.skipped)} CSV row(s) skipped: " + ", ".join(parts)


def load_valid_planes(csv_path):
    """Parse a planes CSV and keep only valid planes; nothing is dropped silently.

    Returns a :class:`PlaneReport`.  A row is skipped (and recorded with its
    line number and reason) when it cannot be read as a 3- or 4-point plane, or
    when the plane fails the geometry check (e.g. a non-isosceles triangle).
    Emits no output itself; callers decide how to show ``report.skipped``.
    """
    parsed = parse_csv_planes_detailed(csv_path, warn=False)
    report = PlaneReport(skipped=list(parsed.skipped))
    for plane, line in zip(parsed.planes, parsed.lines):
        reason = plane_geometry_error(*plane)
        if reason is None:
            report.planes.append(plane)
            report.lines.append(line)
        else:
            report.skipped.append(SkippedRow(line, f"invalid geometry: {reason}", kind="geometry"))
    report.skipped.sort(key=lambda s: s.line)
    return report


def filter_valid_planes(planes):
    """Return only geometrically valid planes, warning about each skipped one."""
    valid = []
    for idx, plane in enumerate(planes):
        reason = plane_geometry_error(*plane)
        if reason is None:
            valid.append(plane)
        else:
            print(f"Warning: Plane {idx + 1} has invalid geometry ({reason}). Skipping.", file=sys.stderr)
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

    report = load_valid_planes(csv_path)
    for skipped in report.skipped:  # every skipped row is reported, with line and reason
        print(f"Warning: {skipped}", file=sys.stderr)
    planes = report.planes
    if not planes:
        if report.geometry_skipped:
            print("Error: All cutting planes have invalid geometry.", file=sys.stderr)
        else:
            print("Error: No valid plane coordinates found in the CSV file.", file=sys.stderr)
        sys.exit(1)
    summary = report.summary()
    print(f"Loaded {len(planes)} cutting planes from '{csv_path}'"
          + (f" ({summary})." if summary else "."))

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
