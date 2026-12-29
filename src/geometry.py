"""Cutting-plane geometry validation, transforms, slicing, mirroring, and history.

All functions in this module are pure NumPy / Python with zero UI dependency.
"""

import math

import numpy as np


# ----------------------------------------------------------------------------- v2 validation (preserved)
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


# ----------------------------------------------------------------------------- internal helpers
def _as_vec3(point, name="point"):
    arr = np.asarray(point, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_plane(plane):
    if len(plane) != 4:
        raise ValueError(f"plane must have 4 corners (a1, a2, b, c), got {len(plane)}")
    return tuple(_as_vec3(p, f"plane[{i}]") for i, p in enumerate(plane))


def _ensure_finite_scalar(val, name="value"):
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val}")
    return f


def _rotation_matrix_xyz(rx_deg=0.0, ry_deg=0.0, rz_deg=0.0):
    """Extrinsic XYZ rotation matrix ``Rz(rz) @ Ry(ry) @ Rx(rx)``."""
    rx = math.radians(_ensure_finite_scalar(rx_deg, "rx_deg"))
    ry = math.radians(_ensure_finite_scalar(ry_deg, "ry_deg"))
    rz = math.radians(_ensure_finite_scalar(rz_deg, "rz_deg"))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _euler_xyz_from_matrix(R):
    """Extract ``(rx_deg, ry_deg, rz_deg)`` such that ``Rz @ Ry @ Rx == R``."""
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-8:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rz = 0.0
        rx = math.atan2(float(-R[1, 2]), float(R[1, 1]))
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def _rodrigues_rotate(vec, axis, theta_rad):
    """Rotate 3-vector ``vec`` around unit ``axis`` by ``theta_rad``."""
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    return vec * c + np.cross(axis, vec) * s + axis * (float(np.dot(axis, vec)) * (1.0 - c))


# ----------------------------------------------------------------------------- basis & centroid
def plane_centroid(a1, a2, b, c):
    """Return the 3D centroid of a cutting plane ``(a1, a2, b, c)``.

    Matches ``src.viewer.plane_polygon``: 3-point triangles (``a1 == a2``)
    average ``(a1, b, c)``; 4-point quads average ``(a1, a2, b, c)``.
    """
    a1, a2, b, c = _as_plane((a1, a2, b, c))
    if np.allclose(a1, a2):
        return (a1 + b + c) / 3.0
    return 0.25 * (a1 + a2 + b + c)


def plane_basis(a1, a2, b, c):
    """Return right-handed orthonormal ``(u, v, n)`` aligned with the cutting plane.

    * ``u`` runs along the base ``b -> c`` (2D horizontal / local X).
    * ``v`` runs from top midpoint toward base midpoint, orthogonalized against ``u``
      (2D vertical / local Y).
    * ``n = u x v`` is the unit plane normal (local Z).
    """
    a1, a2, b, c = _as_plane((a1, a2, b, c))
    u_raw = c - b
    u_len = float(np.linalg.norm(u_raw))
    if u_len < 1e-12:
        raise ValueError("Degenerate plane: base edge |c - b| is zero.")
    u = u_raw / u_len

    top_mid = 0.5 * (a1 + a2)
    bot_mid = 0.5 * (b + c)
    v_raw = bot_mid - top_mid
    v_orth = v_raw - float(np.dot(v_raw, u)) * u
    v_len = float(np.linalg.norm(v_orth))
    if v_len < 1e-12:
        raise ValueError("Degenerate plane: corners are collinear.")
    v = v_orth / v_len

    n = np.cross(u, v)
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-12:
        raise ValueError("Degenerate plane: zero-length normal.")
    n = n / n_len
    return u, v, n


def plane_normal(a1, a2, b, c):
    """Return the unit normal vector ``n`` of the cutting plane ``(a1, a2, b, c)``."""
    _, _, n = plane_basis(a1, a2, b, c)
    return n


# ----------------------------------------------------------------------------- rigid & scale transforms
def translate_plane(plane, dx, dy, dz):
    """Translate all 4 corners of ``plane`` by exact global ``(dx, dy, dz)``."""
    a1, a2, b, c = _as_plane(plane)
    delta = np.array([
        _ensure_finite_scalar(dx, "dx"),
        _ensure_finite_scalar(dy, "dy"),
        _ensure_finite_scalar(dz, "dz"),
    ], dtype=np.float64)
    return (a1 + delta, a2 + delta, b + delta, c + delta)


def translate_plane_local(plane, du, dv, dn):
    """Translate ``plane`` along its local ``(u, v, n)`` basis by ``(du, dv, dn)``."""
    a1, a2, b, c = _as_plane(plane)
    u, v, n = plane_basis(a1, a2, b, c)
    du = _ensure_finite_scalar(du, "du")
    dv = _ensure_finite_scalar(dv, "dv")
    dn = _ensure_finite_scalar(dn, "dn")
    delta = du * u + dv * v + dn * n
    return (a1 + delta, a2 + delta, b + delta, c + delta)


def rotate_plane(plane, rx_deg=0.0, ry_deg=0.0, rz_deg=0.0, pivot=None, space="global"):
    """Rotate ``plane`` by ``(rx_deg, ry_deg, rz_deg)`` around ``pivot``.

    ``pivot`` defaults to ``plane_centroid(*plane)``.
    ``space`` is ``"global"`` (world X/Y/Z) or ``"local"`` (plane ``u/v/n``).
    """
    a1, a2, b, c = _as_plane(plane)
    origin = plane_centroid(a1, a2, b, c) if pivot is None else _as_vec3(pivot, "pivot")
    R_euler = _rotation_matrix_xyz(rx_deg, ry_deg, rz_deg)
    space_norm = (space or "global").lower()
    if space_norm == "global":
        R = R_euler
    elif space_norm == "local":
        u, v, n = plane_basis(a1, a2, b, c)
        B = np.column_stack((u, v, n))
        R = B @ R_euler @ B.T
    else:
        raise ValueError(f"Unknown rotation space '{space}'. Use 'global' or 'local'.")
    return tuple(origin + R @ (p - origin) for p in (a1, a2, b, c))


def scale_plane(plane, scale_factor, pivot=None):
    """Uniformly scale ``plane`` by positive ``scale_factor`` about ``pivot``."""
    a1, a2, b, c = _as_plane(plane)
    k = _ensure_finite_scalar(scale_factor, "scale_factor")
    if k <= 0.0:
        raise ValueError(f"scale_factor must be strictly positive, got {k}")
    origin = plane_centroid(a1, a2, b, c) if pivot is None else _as_vec3(pivot, "pivot")
    return tuple(origin + k * (p - origin) for p in (a1, a2, b, c))


def transform_plane(
    plane,
    tx=0.0,
    ty=0.0,
    tz=0.0,
    rx_deg=0.0,
    ry_deg=0.0,
    rz_deg=0.0,
    scale=1.0,
    space="global",
):
    """Apply scale -> rotation -> translation to ``plane`` cleanly in one call."""
    out = scale_plane(plane, scale)
    out = rotate_plane(out, rx_deg=rx_deg, ry_deg=ry_deg, rz_deg=rz_deg, space=space)
    space_norm = (space or "global").lower()
    if space_norm == "local":
        out = translate_plane_local(out, tx, ty, tz)
    elif space_norm == "global":
        out = translate_plane(out, tx, ty, tz)
    else:
        raise ValueError(f"Unknown transform space '{space}'. Use 'global' or 'local'.")
    return out


def decompose_plane_transform(base_plane, current_plane):
    """Recover ``{tx, ty, tz, rx_deg, ry_deg, rz_deg, scale}`` mapping ``base_plane`` to ``current_plane``.

    Re-applying ``transform_plane(base_plane, **params, space="global")``
    reconstructs ``current_plane`` within floating-point tolerance.
    """
    ba1, ba2, bb, bc = _as_plane(base_plane)
    ca1, ca2, cb, cc = _as_plane(current_plane)
    base_len = float(np.linalg.norm(bc - bb))
    cur_len = float(np.linalg.norm(cc - cb))
    if base_len < 1e-12 or cur_len < 1e-12:
        raise ValueError("Cannot decompose transform for a degenerate plane.")
    scale = cur_len / base_len

    B_base = np.column_stack(plane_basis(ba1, ba2, bb, bc))
    B_cur = np.column_stack(plane_basis(ca1, ca2, cb, cc))
    R = B_cur @ B_base.T
    rx_deg, ry_deg, rz_deg = _euler_xyz_from_matrix(R)

    delta = plane_centroid(ca1, ca2, cb, cc) - plane_centroid(ba1, ba2, bb, bc)
    return {
        "tx": float(delta[0]),
        "ty": float(delta[1]),
        "tz": float(delta[2]),
        "rx_deg": float(rx_deg),
        "ry_deg": float(ry_deg),
        "rz_deg": float(rz_deg),
        "scale": float(scale),
    }


def snap_plane_to_point(plane, target_point):
    """Translate ``plane`` so its centroid moves exactly to ``target_point``."""
    a1, a2, b, c = _as_plane(plane)
    target = _as_vec3(target_point, "target_point")
    shift = target - plane_centroid(a1, a2, b, c)
    return (a1 + shift, a2 + shift, b + shift, c + shift)


# ----------------------------------------------------------------------------- focal point & input helpers
def default_focal_point(volume_shape):
    """Return the volume center ``(shape - 1) / 2`` in voxel coordinates."""
    shape = np.asarray(volume_shape, dtype=np.float64)
    if shape.shape != (3,) or np.any(shape <= 0):
        raise ValueError(f"volume_shape must be 3 positive integers, got {volume_shape}")
    return (shape - 1.0) / 2.0


def clamp_focal_point(point, volume_shape):
    """Validate finite ``point`` and clamp each axis into ``[0, shape - 1]``."""
    pt = _as_vec3(point, "focal_point")
    shape = np.asarray(volume_shape, dtype=np.float64)
    if shape.shape != (3,) or np.any(shape <= 0):
        raise ValueError(f"volume_shape must be 3 positive integers, got {volume_shape}")
    return np.clip(pt, 0.0, shape - 1.0)


def apply_scrub_delta(
    start_value,
    dx_px,
    dy_px,
    sensitivity=1.0,
    fine=False,
    snap_step=None,
    min_value=None,
    max_value=None,
    deadzone_px=3.0,
):
    """Compute a scrubbed numeric value from a screen-space pointer drag.

    In browser screen coordinates (``+x`` right, ``-y`` up), dragging **up or right**
    yields a positive change and **down or left** yields a negative change.
    Dragging less than ``deadzone_px`` returns ``start_value`` unchanged.
    """
    start = _ensure_finite_scalar(start_value, "start_value")
    dx = _ensure_finite_scalar(dx_px, "dx_px")
    dy = _ensure_finite_scalar(dy_px, "dy_px")
    sens = _ensure_finite_scalar(sensitivity, "sensitivity")
    if math.hypot(dx, dy) < float(deadzone_px):
        return start
    signed_drag = dx - dy
    eff_sens = sens * (0.1 if fine else 1.0)
    val = start + signed_drag * eff_sens
    if snap_step is not None:
        step = _ensure_finite_scalar(snap_step, "snap_step")
        if step <= 0.0:
            raise ValueError(f"snap_step must be positive, got {step}")
        val = round(val / step) * step
    if min_value is not None:
        val = max(val, _ensure_finite_scalar(min_value, "min_value"))
    if max_value is not None:
        val = min(val, _ensure_finite_scalar(max_value, "max_value"))
    return float(val)


def pan_plane_from_2d_drag(plane, dx_px, dy_px, view_width_px, view_height_px, flip=False):
    """Map a 2D slice grab-and-drag ``(dx_px, dy_px)`` to local ``(u, v)`` plane translation.

    Follows natural grab-and-drag semantics so the image content moves with the
    cursor: dragging right/down shifts the sampling window in the opposite local
    direction (with horizontal sign inverted when ``flip=True``).
    """
    a1, a2, b, c = _as_plane(plane)
    dx = _ensure_finite_scalar(dx_px, "dx_px")
    dy = _ensure_finite_scalar(dy_px, "dy_px")
    vw = _ensure_finite_scalar(view_width_px, "view_width_px")
    vh = _ensure_finite_scalar(view_height_px, "view_height_px")
    if vw <= 0.0 or vh <= 0.0:
        raise ValueError("view_width_px and view_height_px must be strictly positive")
    plane_w = float(np.linalg.norm(c - b))
    plane_h = float(np.linalg.norm(b - a1))
    du = (dx if flip else -dx) * (plane_w / vw)
    dv = -dy * (plane_h / vh)
    return translate_plane_local((a1, a2, b, c), du, dv, 0.0)


def scroll_plane_along_normal(plane, wheel_steps, step_voxels=1.0, fine=False, viewer_eye=None):
    """Step ``plane`` along its local normal for 2D mouse-wheel scrolling.

    When ``viewer_eye`` is provided, scrolling forward (``wheel_steps > 0``)
    advances the plane deeper into the model along the camera's viewing
    direction (``-oriented_plane_normal(plane, viewer_eye)``), and scrolling
    backward pulls it toward the viewer.  When ``viewer_eye`` is ``None``,
    steps along the plane's canonical ``+n`` normal.
    """
    steps = _ensure_finite_scalar(wheel_steps, "wheel_steps")
    step_size = _ensure_finite_scalar(step_voxels, "step_voxels")
    dn = steps * step_size * (0.25 if fine else 1.0)
    if viewer_eye is None:
        return translate_plane_local(plane, 0.0, 0.0, dn)
    a1, a2, b, c = _as_plane(plane)
    n_to_viewer = oriented_plane_normal((a1, a2, b, c), viewer_eye)
    view_forward = -n_to_viewer
    delta = dn * view_forward
    return (a1 + delta, a2 + delta, b + delta, c + delta)


def build_overscan_plane(plane, margin_ratio=0.45, max_dim=768):
    """Return ``(overscan_plane, overscan_x, overscan_y)`` padded with integer voxel margins.

    For rectangular planes, pads all 4 sides by exact integer voxel steps along
    ``(u, v)`` so the center ``(1 / overscan_x, 1 / overscan_y)`` crop aligns
    pixel-for-pixel with ``plane`` while giving seamless edge-free 2D panning.
    For triangles, non-rectangular trapezoids, or very large planes already at
    ``max_dim``, returns ``(plane, 1.0, 1.0)`` unchanged.
    """
    a1, a2, b, c = _as_plane(plane)
    top_len = float(np.linalg.norm(a2 - a1))
    bot_len = float(np.linalg.norm(c - b))
    leg_l = float(np.linalg.norm(b - a1))
    leg_r = float(np.linalg.norm(c - a2))
    if top_len < 1.0 or bot_len < 1.0 or leg_l < 1.0:
        return (a1, a2, b, c), 1.0, 1.0
    # Only overscan rectangular planes (matching top/bottom edges & perpendicular legs)
    if abs(top_len - bot_len) > 1e-2 or abs(leg_l - leg_r) > 1e-2:
        return (a1, a2, b, c), 1.0, 1.0
    u, v, _ = plane_basis(a1, a2, b, c)
    if abs(float(np.dot((b - a1) / leg_l, u))) > 1e-2:
        return (a1, a2, b, c), 1.0, 1.0

    w = max(int(round(bot_len)), 1)
    h = max(int(round(leg_l)), 1)
    cap = max(int(max_dim), max(w, h))
    pad_w = min(int(round(float(margin_ratio) * w)), max(0, (cap - w) // 2))
    pad_h = min(int(round(float(margin_ratio) * h)), max(0, (cap - h) // 2))
    if pad_w <= 0 and pad_h <= 0:
        return (a1, a2, b, c), 1.0, 1.0

    du = float(pad_w) * u
    dv = float(pad_h) * v
    overscan_plane = (
        a1 - du - dv,
        a2 + du - dv,
        b - du + dv,
        c + du + dv,
    )
    return overscan_plane, float((w + 2 * pad_w) / w), float((h + 2 * pad_h) / h)


# ----------------------------------------------------------------------------- edge-hinge dragging (Target 3)
_EDGE_MAP = {
    "top": ((0, 1), (2, 3)),     # drag (a1, a2), hinge (b, c)
    "bottom": ((2, 3), (0, 1)),  # drag (b, c), hinge (a1, a2)
    "left": ((0, 2), (1, 3)),    # drag (a1, b), hinge (a2, c)
    "right": ((1, 3), (0, 2)),   # drag (a2, c), hinge (a1, b)
}


def drag_plane_edge(plane, edge, angle_deg=None, delta=None):
    """Tilt ``plane`` by hinging ``edge`` around its opposite edge.

    Supply exactly one of ``angle_deg`` (degrees; positive tilts toward ``+n``)
    or ``delta`` (3D displacement applied to the dragged edge midpoint).
    Preserves strict coplanarity, opposite-edge anchor positions, and
    ``validate_plane_geometry``.
    """
    if (angle_deg is None) == (delta is None):
        raise ValueError("Provide exactly one of 'angle_deg' or 'delta'.")
    edge_key = (edge or "").lower()
    if edge_key not in _EDGE_MAP:
        raise ValueError(f"Unknown edge '{edge}'. Choose from {tuple(_EDGE_MAP)}.")

    corners = list(_as_plane(plane))
    (d0, d1), (h0_idx, h1_idx) = _EDGE_MAP[edge_key]
    h0, h1 = corners[h0_idx], corners[h1_idx]
    hinge_vec = h1 - h0
    hinge_len = float(np.linalg.norm(hinge_vec))
    if hinge_len < 1e-9:
        raise ValueError(f"Cannot hinge edge '{edge_key}': opposite hinge edge has zero length.")
    hinge_dir = hinge_vec / hinge_len

    n = plane_normal(*corners)
    m_edge = 0.5 * (corners[d0] + corners[d1])
    p_proj = h0 + float(np.dot(m_edge - h0, hinge_dir)) * hinge_dir
    r0 = m_edge - p_proj
    span = float(np.linalg.norm(r0))
    if span < 1e-9:
        raise ValueError("Degenerate plane: dragged edge lies on its opposite hinge.")
    r0_hat = r0 / span

    axis = np.cross(r0_hat, n)
    axis_len = float(np.linalg.norm(axis))
    if axis_len < 1e-9:
        raise ValueError("Degenerate hinge axis.")
    axis = axis / axis_len

    if angle_deg is not None:
        theta = math.radians(_ensure_finite_scalar(angle_deg, "angle_deg"))
    else:
        dvec = _as_vec3(delta, "delta")
        v_new = (m_edge + dvec) - p_proj
        r1 = v_new - float(np.dot(v_new, axis)) * axis
        r1_len = float(np.linalg.norm(r1))
        if r1_len < max(1e-6, 1e-6 * span):
            raise ValueError("Degenerate edge drag: dragged edge collapsed onto its opposite hinge.")
        r1_hat = r1 / r1_len
        theta = math.atan2(float(np.dot(r1_hat, n)), float(np.dot(r1_hat, r0_hat)))

    out = [p.copy() for p in corners]
    for idx in (d0, d1):
        out[idx] = h0 + _rodrigues_rotate(corners[idx] - h0, axis, theta)
    return tuple(out)


# ----------------------------------------------------------------------------- half-space slicing (Target 2)
def oriented_plane_normal(plane, viewer_eye, flip_side=False):
    """Return unit plane normal pointing toward ``viewer_eye`` (or flipped if ``flip_side``)."""
    a1, a2, b, c = _as_plane(plane)
    eye = _as_vec3(viewer_eye, "viewer_eye")
    p0 = plane_centroid(a1, a2, b, c)
    n = plane_normal(a1, a2, b, c)
    if float(np.dot(eye - p0, n)) < 0.0:
        n = -n
    if flip_side:
        n = -n
    return n


def classify_half_space(points, plane, viewer_eye, flip_side=False):
    """Classify points against the viewer-side half-space of ``plane``.

    Returns boolean mask: ``True`` for kept points (``dot(p - p0, n_viewer) <= 0``),
    ``False`` for removed viewer-side points (``> 0``).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 0 or pts.shape[-1] != 3:
        raise ValueError(f"points must have last dimension 3, got shape {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points contain non-finite values")
    p0 = plane_centroid(*plane)
    n = oriented_plane_normal(plane, viewer_eye, flip_side=flip_side)
    signed_dist = np.einsum("...i,i->...", pts - p0, n)
    return signed_dist <= 1e-12


def slice_volume_half_space(volume, plane, viewer_eye, flip_side=False):
    """Return a non-destructive copy of ``volume`` with viewer-side voxels zeroed out."""
    vol = np.asarray(volume)
    if vol.ndim != 3:
        raise ValueError(f"volume must be 3D, got shape {vol.shape}")
    p0 = plane_centroid(*plane)
    n = oriented_plane_normal(plane, viewer_eye, flip_side=flip_side)
    sx, sy, sz = vol.shape
    dx = (np.arange(sx, dtype=np.float64) - p0[0]) * n[0]
    dy = (np.arange(sy, dtype=np.float64) - p0[1]) * n[1]
    dz = (np.arange(sz, dtype=np.float64) - p0[2]) * n[2]
    kept = (dx[:, None, None] + dy[None, :, None] + dz[None, None, :]) <= 1e-12
    out = np.zeros_like(vol)
    out[kept] = vol[kept]
    return out


# ----------------------------------------------------------------------------- mirroring (Target 4)
_AXIS_VECTORS = {
    "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}
_DEFAULT_TILT_AXIS = {"x": "z", "y": "z", "z": "x"}


def _mirror_normal_from_axis(axis="x", tilt_deg=0.0, tilt_axis=None):
    ax_key = (axis or "x").lower()
    if ax_key not in _AXIS_VECTORS:
        raise ValueError(f"Unknown mirror axis '{axis}'. Use 'x', 'y', or 'z'.")
    n = _AXIS_VECTORS[ax_key].copy()
    tilt = _ensure_finite_scalar(tilt_deg, "tilt_deg")
    if tilt != 0.0:
        t_key = (_DEFAULT_TILT_AXIS[ax_key] if tilt_axis is None else tilt_axis).lower()
        if t_key not in _AXIS_VECTORS:
            raise ValueError(f"Unknown tilt axis '{tilt_axis}'. Use 'x', 'y', or 'z'.")
        n = _rodrigues_rotate(n, _AXIS_VECTORS[t_key], math.radians(tilt))
        n = n / float(np.linalg.norm(n))
    return n


def build_mirror_plane(volume_shape, axis="x", offset=0.0, tilt_deg=0.0, tilt_axis=None):
    """Build ``(mirror_point, mirror_normal)`` centered on ``volume_shape``."""
    center = default_focal_point(volume_shape)
    ax_key = (axis or "x").lower()
    if ax_key not in _AXIS_VECTORS:
        raise ValueError(f"Unknown mirror axis '{axis}'. Use 'x', 'y', or 'z'.")
    off = _ensure_finite_scalar(offset, "offset")
    mirror_point = center + off * _AXIS_VECTORS[ax_key]
    mirror_normal = _mirror_normal_from_axis(axis=ax_key, tilt_deg=tilt_deg, tilt_axis=tilt_axis)
    return mirror_point, mirror_normal


def auto_center_mirror_plane(volume, threshold=1, axis="x", tilt_deg=0.0, tilt_axis=None):
    """Place the mirror plane at the intensity-weighted center-of-mass of active voxels.

    Falls back to the bounding-box center if no voxels satisfy ``volume >= threshold``.
    """
    vol = np.asarray(volume)
    if vol.ndim != 3:
        raise ValueError(f"volume must be 3D, got shape {vol.shape}")
    mask = vol >= threshold
    if not np.any(mask):
        center = default_focal_point(vol.shape)
    else:
        coords = np.argwhere(mask).astype(np.float64)
        weights = vol[mask].astype(np.float64)
        total = float(weights.sum())
        if total <= 0.0:
            center = coords.mean(axis=0)
        else:
            center = (coords * weights[:, None]).sum(axis=0) / total
    mirror_normal = _mirror_normal_from_axis(axis=axis, tilt_deg=tilt_deg, tilt_axis=tilt_axis)
    return center, mirror_normal


def mirror_points(points, mirror_point, mirror_normal):
    """Reflect 3D ``points`` (shape ``(3,)`` or ``(..., 3)``) across ``(mirror_point, mirror_normal)``."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 0 or pts.shape[-1] != 3:
        raise ValueError(f"points must have last dimension 3, got shape {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points contain non-finite values")
    m0 = _as_vec3(mirror_point, "mirror_point")
    mn = _as_vec3(mirror_normal, "mirror_normal")
    mn_len = float(np.linalg.norm(mn))
    if mn_len < 1e-12:
        raise ValueError("mirror_normal must be non-zero.")
    n = mn / mn_len
    signed = np.einsum("...i,i->...", pts - m0, n)
    return pts - 2.0 * signed[..., None] * n


def mirror_plane_across(plane, mirror_point, mirror_normal):
    """Reflect cutting plane ``(a1, a2, b, c)`` across ``(mirror_point, mirror_normal)``."""
    a1, a2, b, c = _as_plane(plane)
    pts = np.stack((a1, a2, b, c), axis=0)
    reflected = mirror_points(pts, mirror_point, mirror_normal)
    return tuple(reflected[i] for i in range(4))


def plane_mirror_intersection_line(plane, mirror_point, mirror_normal, eps=1e-9):
    """Compute the 3D line segment where ``(mirror_point, mirror_normal)`` cuts ``plane``.

    Used in Symmetry Projection mode to draw the mirroring line directly on the
    3D cutting plane.  Returns ``(p_start, p_end)`` or ``None`` when the mirror
    plane is disjoint from, coplanar with, or only touches a single vertex of
    the cutting plane polygon.
    """
    a1, a2, b, c = _as_plane(plane)
    m0 = _as_vec3(mirror_point, "mirror_point")
    mn = _as_vec3(mirror_normal, "mirror_normal")
    mn_len = float(np.linalg.norm(mn))
    if mn_len < 1e-12:
        raise ValueError("mirror_normal must be non-zero.")
    n = mn / mn_len

    verts = [a1, b, c] if np.allclose(a1, a2, atol=eps) else [a1, b, c, a2]
    dists = [float(np.dot(v - m0, n)) for v in verts]
    if all(abs(d) <= eps for d in dists):
        return None  # coplanar

    hits = []
    num_v = len(verts)
    for i in range(num_v):
        v0, d0 = verts[i], dists[i]
        v1, d1 = verts[(i + 1) % num_v], dists[(i + 1) % num_v]
        if abs(d0) <= eps:
            hits.append(v0.copy())
        if (d0 > eps and d1 < -eps) or (d0 < -eps and d1 > eps):
            t = d0 / (d0 - d1)
            hits.append(v0 + t * (v1 - v0))

    unique = []
    for pt in hits:
        if not any(float(np.linalg.norm(pt - existing)) <= 1e-7 for existing in unique):
            unique.append(pt)
    if len(unique) < 2:
        return None

    # Pick the two farthest endpoints (exact for convex quads/triangles, including edge-aligned).
    best_pair = (unique[0], unique[1])
    best_dist = -1.0
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            d = float(np.linalg.norm(unique[j] - unique[i]))
            if d > best_dist:
                best_dist = d
                best_pair = (unique[i], unique[j])
    if best_dist <= 1e-7:
        return None

    p0, p1 = best_pair
    if tuple(np.round(p1, 9)) < tuple(np.round(p0, 9)):
        p0, p1 = p1, p0
    return (p0, p1)


# ----------------------------------------------------------------------------- Undo / Redo history (FR-1a.9)
def _clone_plane(plane):
    a1, a2, b, c = _as_plane(plane)
    return (a1.copy(), a2.copy(), b.copy(), c.copy())


class PlaneHistory:
    """Bounded in-memory undo/redo stack for canonical ``(a1, a2, b, c)`` plane states."""

    def __init__(self, initial_plane=None, max_size=50):
        if int(max_size) < 2:
            raise ValueError(f"max_size must be >= 2, got {max_size}")
        self.max_size = int(max_size)
        self._stack = []
        self._index = -1
        if initial_plane is not None:
            self.push(initial_plane)

    def __len__(self):
        return len(self._stack)

    @property
    def current(self):
        if self._index < 0:
            return None
        return _clone_plane(self._stack[self._index])

    @property
    def can_undo(self):
        return self._index > 0

    @property
    def can_redo(self):
        return 0 <= self._index < len(self._stack) - 1

    def push(self, plane):
        """Record a new plane state, discarding any redo branch above the cursor."""
        entry = _clone_plane(plane)
        if self._index < len(self._stack) - 1:
            self._stack = self._stack[: self._index + 1]
        self._stack.append(entry)
        if len(self._stack) > self.max_size:
            overflow = len(self._stack) - self.max_size
            self._stack = self._stack[overflow:]
        self._index = len(self._stack) - 1
        return _clone_plane(entry)

    def undo(self):
        """Step back one entry and return it, or ``None`` if already at the start."""
        if not self.can_undo:
            return None
        self._index -= 1
        return self.current

    def redo(self):
        """Step forward one entry and return it, or ``None`` if already at the tip."""
        if not self.can_redo:
            return None
        self._index += 1
        return self.current

    def clear(self, initial_plane=None):
        """Reset history, optionally seeding with ``initial_plane``."""
        self._stack = []
        self._index = -1
        if initial_plane is not None:
            self.push(initial_plane)
