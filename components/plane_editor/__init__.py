"""Streamlit component: drag the 3 or 4 points of a cutting plane in 3D.

``index.html`` keeps the plane valid while it is dragged and sends its points;
this module gives it the presets and checks what comes back.  Orientation,
presets and checks are those of the phone page (``server/planes.py`` and
``server/drags.py``, which need no server packages).
"""

import io
from pathlib import Path

import nrrd
import streamlit.components.v1 as components

from server.drags import corners, preset_plane
from server.planes import MAX_SIDE, parse_points, volume_orientation

PRESETS = ("axial", "coronal", "sagittal")

_component = components.declare_component("plane_editor", path=str(Path(__file__).resolve().parent))


def read_orientation(source):
    """Patient direction of each voxel axis, from the header of an NRRD path or uploaded bytes."""
    header = nrrd.read_header(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source))
    return volume_orientation(header)


def preset_planes(shape, orientation):
    """The preset planes of a volume by name, in the form that the browser uses.

    As in the video export, their images are mirrored back by the flip setting.
    Raises ValueError if the volume is too thin to be cut along every preset.
    """
    volume = dict(shape=[int(s) for s in shape], orientation=list(orientation))
    presets = {name: preset_plane(volume, name, False, True, MAX_SIDE) for name in PRESETS}
    for name, preset in presets.items():
        try:
            parse_points([list(p) for p in corners(preset).values()])
        except ValueError as err:
            raise ValueError(f"this volume has no {name} plane: {err}") from None
    return presets


def read_value(value, presets):
    """``(plane, browser_plane, seq)`` for what the component returned.

    ``plane`` is ``(a1, a2, b, c)`` for a projector, and ``browser_plane`` the same
    plane as the browser describes it.  Before the first change ``value`` is None:
    then it is the axial preset.  Raises ValueError if the points are not a valid plane.
    """
    if value is None:
        start = presets["axial"]
        return parse_points([list(p) for p in corners(start).values()]), None, 0
    return parse_points(value["points"]), value["plane"], value["seq"]


def plane_editor(shape, orientation, presets, start, ack, key):
    """Show the 3D editor.  Its value is None or ``{"seq", "points", "plane"}``.

    ``ack`` is the ``seq`` of the plane whose slice is already on the page: call
    this *after* drawing the slice, because it lets the browser send the next one.
    ``start`` is the plane to show if the browser has just (re)loaded the editor.
    """
    return _component(shape=[int(s) for s in shape], orientation=list(orientation), presets=presets, start=start,
                      ack=ack, max_side=MAX_SIDE, default=None, key=key)
