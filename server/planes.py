"""Planes that clients place themselves, preset planes for volumes without a CSV, and orientation."""

import itertools
import math

import numpy as np

from src.geometry import plane_geometry_error

from .drags import corners, preset_plane

EPS = 0.001             # voxels, as in src/geometry.py
MAX_SIDE = 1024         # largest output width and height; the diagonal of a 500^3 volume is 866
MAX_COORDINATE = 10_000  # far outside any volume (sizes are below 1024)

DEFAULT_ORIENTATION = ("L", "P", "S")  # for files that do not say


def parse_points(value, max_side=MAX_SIDE):
    """Turn a client's ``[a, b, c]`` or ``[a1, a2, b, c]`` into a plane ``(a1, a2, b, c)``.

    Raises ValueError unless the points form an isosceles triangle or a flat
    isosceles trapezoid whose image is from 1 to ``max_side`` pixels on each side.
    """
    if not isinstance(value, list) or len(value) not in (3, 4):
        raise ValueError("points must be a list of 3 points [a, b, c] or 4 points [a1, a2, b, c]")
    for point in value:
        if not isinstance(point, list) or len(point) != 3:
            raise ValueError("each point must be a list of 3 coordinates")
        for x in point:
            # The comparison is also false for nan, and works for integers of any length.
            if type(x) not in (int, float) or not -MAX_COORDINATE <= x <= MAX_COORDINATE:
                raise ValueError(f"coordinates must be numbers from {-MAX_COORDINATE} to {MAX_COORDINATE}")
    points = [np.array(point, dtype=np.float64) for point in value]
    plane = tuple(points if len(points) == 4 else [points[0], *points])
    error = plane_geometry_error(*plane, eps=EPS) or _size_error(plane, max_side) or _shape_error(plane)
    if error:
        raise ValueError(error)
    return plane


def image_size(plane):
    """``(height, width)`` in pixels of the projected plane: leg length x base length."""
    a1, _, b, c = plane
    return round(math.dist(a1, b)), round(math.dist(b, c))


def _size_error(plane, max_side):
    height, width = image_size(plane)
    if height < 1 or width < 1:
        return "the plane is too small: legs and base must be at least 1 voxel long"
    if height > max_side or width > max_side:
        return f"the plane is too large: {width} x {height} pixels, at most {max_side} x {max_side}"
    return None


def _shape_error(plane):
    """What the leg and edge lengths alone cannot tell: is a 4-point plane flat and symmetric?"""
    a1, a2, b, c = plane
    along_base = (c - b) / np.linalg.norm(c - b)
    top = a2 - a1
    if np.linalg.norm(top) <= EPS:
        return None  # a triangle: equal legs are enough
    if np.linalg.norm(top - (top @ along_base) * along_base) > EPS:
        return "the top edge a1-a2 is not parallel to the base b-c, so the points are not a flat trapezoid"
    if top @ along_base < 0:
        return "the legs a1-b and a2-c cross each other"
    if abs((a1 + a2 - b - c) @ along_base) / 2 > EPS:
        return "the trapezoid is not symmetric: the middle of a1-a2 must be above the middle of b-c"
    return None


def volume_orientation(header):
    """Patient direction in which each voxel axis grows, e.g. ``["P", "I", "R"]``.

    Letters: L/R (left/right), P/A (posterior/anterior), S/I (superior/inferior).
    Lets a client offer true axial, coronal and sagittal views.
    """
    letters = [("L", "R"), ("P", "A"), ("S", "I")]
    space = str(header.get("space", "")).lower()
    short = {"las": "left-anterior-superior", "ras": "right-anterior-superior", "lps": "left-posterior-superior"}
    names = short.get(space, space).split("-")[:3]
    try:
        # Rows: voxel axes. Columns: the axes of the file's space, turned into left, posterior, superior.
        directions = np.array(header["space directions"], dtype=np.float64)
        signs = [1 if names[0] == "left" else -1, 1 if names[1] == "posterior" else -1, 1]
        if (directions.shape != (3, 3) or not np.all(np.isfinite(directions)) or names[0] not in ("left", "right")
                or names[1] not in ("posterior", "anterior") or names[2] != "superior"):
            raise ValueError
        with np.errstate(divide="ignore", invalid="ignore"):  # an axis of length 0 is caught below
            directions = directions * signs / np.linalg.norm(directions, axis=1, keepdims=True)
        if not np.all(np.isfinite(directions)):
            raise ValueError
    except (KeyError, IndexError, TypeError, ValueError):
        return list(DEFAULT_ORIENTATION)
    # Oblique scans: give each voxel axis the patient axis it is closest to, using each one once.
    best = max(itertools.permutations(range(3)), key=lambda p: sum(abs(directions[i, p[i]]) for i in range(3)))
    return [letters[axis][int(directions[i, axis] < 0)] for i, axis in enumerate(best)]


def axial_planes(header, flip=True):
    """An axial sweep for a volume without a planes CSV: one plane per voxel layer, in file order.

    Each plane is the "Axial" preset of the phone page, moved along the body
    axis.  Raises ValueError if the volume is not 3D or too thin to slice.
    """
    shape = [int(s) for s in header["sizes"]]
    if len(shape) != 3:
        raise ValueError(f"not a 3D volume (sizes {shape})")
    orientation = volume_orientation(header)
    axis = next(i for i, letter in enumerate(orientation) if letter in "SI")
    if min(size for i, size in enumerate(shape) if i != axis) < 2:
        raise ValueError(f"too thin for axial slices (sizes {shape})")
    preset = preset_plane(dict(shape=shape, orientation=orientation), "axial", False, flip, MAX_SIDE)
    planes = []
    for layer in range(shape[axis]):
        centre = list(preset["centre"])
        centre[axis] = float(layer)
        points = corners(dict(preset, centre=centre))
        planes.append(parse_points([list(points[name]) for name in ("a1", "a2", "b", "c")]))
    return planes
