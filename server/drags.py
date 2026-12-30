"""Simulated fingers on the 3D view of the phone page, for load tests.

The plane geometry is a port of ``static/index.html`` (same function names, in
snake case), so simulated phones send the planes that real ones can send.  Plain
tuples instead of numpy arrays: that is faster for single 3D vectors.
"""

import math
import random

PRESETS = ("axial", "coronal", "sagittal", "oblique")
MIN_HALF, MIN_HEIGHT = 2, 4        # voxels, as on the page
MARGIN = 0.15                      # points may leave the box by this share of its longest side
DRAG_SECONDS = 1.0
DRAGS_PER_PRESET = 5


def _add(p, q, k=1.0):
    return (p[0] + k * q[0], p[1] + k * q[1], p[2] + k * q[2])


def _scale(p, k):
    return (p[0] * k, p[1] * k, p[2] * k)


def _dot(p, q):
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]


def _cross(p, q):
    return (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0])


def _unit(p):
    return _scale(p, 1 / math.sqrt(_dot(p, p)))


# A plane is a dict: centre, u (from b to c), v (from the base to the top), and in
# voxels the half lengths top and base (top = 0: a triangle) and the height.
def corners(plane):
    centre, u, v, half = plane["centre"], plane["u"], plane["v"], plane["height"] / 2

    def at(x, y):
        return _add(_add(centre, u, x), v, y)

    top, base = plane["top"], plane["base"]
    upper = dict(a1=at(-top, half), a2=at(top, half)) if top else dict(a=at(0, half))
    return dict(upper, b=at(-base, -half), c=at(base, -half))


def tidy(plane, max_side):
    limit, v = max_side - 1, _unit(plane["v"])
    u = _unit(_add(plane["u"], v, -_dot(plane["u"], v)))
    base = min(plane["base"], limit / 2)
    top = min(plane["top"], base)
    height = min(plane["height"], math.sqrt(limit * limit - (base - top) ** 2))
    return dict(centre=plane["centre"], u=u, v=v, top=top, base=base, height=height)


def _with_edges(plane, above, below, top_moved, max_side):
    result = tidy(dict(plane, height=above + below), max_side)
    cut = above + below - result["height"]
    above, below = (above - cut, below) if top_moved else (above, below - cut)
    result["centre"] = _add(plane["centre"], result["v"], (above - below) / 2)
    return result


def move_corner(plane, name, target, max_side):
    u, v, half, d = plane["u"], plane["v"], plane["height"] / 2, _add(target, plane["centre"], -1)
    if name == "a":
        length = math.sqrt(_dot(d, d))
        if length < 1e-6:
            return plane
        to = _scale(d, 1 / length)
        c = _dot(v, to)
        turned = u if c < -0.9999 else _add(u, _add(v, to), -_dot(u, to) / (1 + c))
        return _with_edges(dict(plane, u=turned, v=to), max(length, MIN_HEIGHT - half), half, True, max_side)
    is_top, sx = name[0] == "a", -1 if name in ("a1", "b") else 1
    sy = 1 if is_top else -1
    n = _cross(u, v)
    out = _dot(d, n)
    x, y = max(sx * _dot(d, u), MIN_HALF), max(sy * _dot(d, v), MIN_HEIGHT - half)
    flat = math.hypot(x, y)
    stretch = math.hypot(flat, out) / flat
    e = _scale(_add(_scale(u, sx * x), v, sy * y), 1 / flat)
    f = _cross(n, e)
    tilted = _add(_scale(e, 1 / stretch), n, out / flat / stretch)

    def turn(w):
        return _add(_scale(tilted, _dot(w, e)), f, _dot(w, f))

    x, y = x * stretch, max(y * stretch, MIN_HEIGHT - half)
    base, top = (max(plane["base"], x), x) if is_top else (x, min(plane["top"], x))
    return _with_edges(dict(plane, u=turn(u), v=turn(v), base=base, top=top),
                       y if is_top else half, half if is_top else y, is_top, max_side)


def inside_range(centre, direction, shape):
    low, high = -math.inf, math.inf
    for p, d, size in zip(centre, direction, shape):
        if abs(d) > 1e-9:
            ends = (-p / d, (size - 1 - p) / d)
            low, high = max(low, min(ends)), min(high, max(ends))
    return (low, high) if low <= high else (0.0, 0.0)


def preset_plane(volume, name, triangle, flip, max_side):
    axes = {}
    for i, letter in enumerate(volume["orientation"]):
        sign = -1.0 if letter in "RPI" else 1.0
        axes[{"R": "L", "P": "A", "I": "S"}.get(letter, letter)] = tuple(sign * (i == k) for k in range(3))
    left, up, back = axes["L"], axes["A" if name == "axial" else "S"], _scale(axes["A"], -1)
    right = back if name == "sagittal" else left
    spans = [size - 1 for size in volume["shape"]]
    if name == "oblique":
        up = _unit(_add(axes["S"], axes["A"], 0.6))
        right = _unit(_add(left, back, -0.5))
        right = _unit(_add(right, up, -_dot(right, up)))
    base, height = (sum(abs(x) * s for x, s in zip(w, spans)) for w in (right, up))
    base /= 2
    if name == "oblique":
        fit = min(s / (2 * base * abs(r) + height * abs(w)) for s, r, w in zip(spans, right, up))
        base, height = base * fit, height * fit
    return tidy(dict(centre=tuple(s / 2 for s in spans), u=_scale(right, -1) if flip else right, v=up,
                     base=base, top=0 if triangle else base, height=height), max_side)


class Finger:
    """Drags the plane of one simulated phone, one slider-like position at a time.

    Starts from a random preset with 3 or 4 points.  Each drag takes a random
    handle to a random place that the page allows: a point to anywhere in the box
    or its margin, the centre along the normal inside the box.  After a few drags
    it starts again from another preset.

    Without a ``seed`` every run drags differently.  Load tests need that: the
    engine is faster for image sizes it has seen before, so repeating the same
    drags in every step would flatter the later steps.
    """

    def __init__(self, volume, fps, max_side, flip, seed=None):
        self._volume, self._max_side, self._flip = volume, max_side, flip
        self._random = random.Random(seed)
        self._steps = max(1, round(DRAG_SECONDS * fps))
        self._drags = 0
        self._begin()
        # Phones are in the middle of things when a measurement starts, not all at a preset.
        for _ in range(self._random.randrange(DRAGS_PER_PRESET)):
            self._finish()
        self._step = self._random.randrange(self._steps)

    def _begin(self):
        rng, shape = self._random, self._volume["shape"]
        if self._drags % DRAGS_PER_PRESET == 0:
            self._plane = preset_plane(self._volume, rng.choice(PRESETS), rng.random() < 0.5, self._flip, self._max_side)
        self._drags += 1
        self._step = 0
        points = corners(self._plane)
        self._handle = rng.choice([*points, "centre"])
        if self._handle == "centre":
            normal = _cross(self._plane["u"], self._plane["v"])
            self._from = self._plane["centre"]
            self._to = _add(self._from, normal, rng.uniform(*inside_range(self._from, normal, shape)))
        else:
            margin = MARGIN * max(shape)
            self._from = points[self._handle]
            self._to = tuple(rng.uniform(-margin, size - 1 + margin) for size in shape)

    def _at(self, share):
        target = _add(self._from, _add(self._to, self._from, -1), share)
        if self._handle == "centre":
            return dict(self._plane, centre=target)
        return move_corner(self._plane, self._handle, target, self._max_side)

    def _finish(self):
        self._plane = self._at(1.0)
        self._begin()

    def advance(self):
        """The finger moves on, whether or not the phone gets to send this position."""
        self._step += 1
        if self._step > self._steps:
            self._finish()

    def points(self):
        """The current plane as the page sends it."""
        return [[round(x, 8) for x in p] for p in corners(self._at(self._step / self._steps)).values()]
