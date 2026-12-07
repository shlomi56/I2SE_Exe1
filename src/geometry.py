"""Cutting-plane geometry validation."""

import numpy as np


def plane_geometry_error(a1, a2, b, c, eps=0.001):
    """Return ``None`` if the plane is valid, else a short reason it is not.

    A plane is an isosceles triangle ``a, b, c`` (given as ``a1 == a2 == a``)
    or an isosceles trapezoid ``a1, a2, b, c``.  It is valid when

    * every coordinate is finite,
    * the two legs are equal: ``| |a1-b| - |a2-c| | < eps``
      (for a triangle: ``|a-b| == |a-c|``, i.e. the triangle is isosceles), and
    * the top edge is not longer than the base: ``|a1-a2| <= |b-c| + eps``.
    """
    a1, a2, b, c = (np.asarray(p, dtype=np.float64) for p in (a1, a2, b, c))
    if not all(np.all(np.isfinite(p)) for p in (a1, a2, b, c)):
        return "a coordinate is not a finite number"
    dab = float(np.linalg.norm(b - a1))
    dac = float(np.linalg.norm(c - a2))
    da1a2 = float(np.linalg.norm(a2 - a1))
    dbc = float(np.linalg.norm(c - b))
    if not abs(dab - dac) < eps:
        if da1a2 == 0.0:
            return f"triangle is not isosceles: legs |a-b| = {dab:.3f} and |a-c| = {dac:.3f} differ"
        return f"trapezoid is not isosceles: legs |a1-b| = {dab:.3f} and |a2-c| = {dac:.3f} differ"
    if not da1a2 <= dbc + eps:
        return f"top edge |a1-a2| = {da1a2:.3f} is longer than the base |b-c| = {dbc:.3f}"
    return None


def validate_plane_geometry(a1, a2, b, c, eps=0.001):
    """Return True if the plane (a1, a2, b, c) is a valid isosceles triangle/trapezoid.

    See :func:`plane_geometry_error` for the rules.  Always returns a native
    Python ``bool`` (never ``numpy.bool_``).
    """
    return plane_geometry_error(a1, a2, b, c, eps) is None
