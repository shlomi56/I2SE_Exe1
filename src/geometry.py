"""Cutting-plane geometry validation."""

import numpy as np


def validate_plane_geometry(a1, a2, b, c, eps=0.001):
    """Return True if the plane (a1, a2, b, c) is a valid isosceles trapezoid.

    The two legs |a1-b| and |a2-c| must be equal (within ``eps``) and the
    top edge |a1-a2| must not be longer than the base |b-c|.  Always returns a
    native Python ``bool`` (never ``numpy.bool_``).
    """
    dab = np.linalg.norm(b - a1)
    dac = np.linalg.norm(c - a2)
    da1a2 = np.linalg.norm(a2 - a1)
    dbc = np.linalg.norm(c - b)
    return bool((abs(dab - dac) < eps) and (da1a2 <= dbc + eps))
