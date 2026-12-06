"""Backwards-compatible CLI entry point.

Usage: python3 Ex0.py <file.nrrd> <file.csv> <file.mp4> [--no-flip]

The implementation lives in ``src/``; the original public functions are
re-exported here so existing imports (``from Ex0 import ...``) keep working.
"""

import sys

from src.geometry import validate_plane_geometry
from src.io_utils import normalize_volume_to_uint8, parse_csv_planes
from src.pipeline import run_pipeline
from src.projection_cpu import project_plane_kernel

__all__ = [
    "project_plane_kernel",
    "validate_plane_geometry",
    "parse_csv_planes",
    "normalize_volume_to_uint8",
    "run_pipeline",
    "main",
]


def main():
    args = sys.argv[1:]
    flip = True
    if "--no-flip" in args:
        args.remove("--no-flip")
        flip = False
    if len(args) != 3:
        print("Usage: python Ex0.py <file.nrrd> <file.csv> <file.mp4> [--no-flip]", file=sys.stderr)
        sys.exit(1)
    run_pipeline(args[0], args[1], args[2], flip=flip)


if __name__ == "__main__":
    main()
