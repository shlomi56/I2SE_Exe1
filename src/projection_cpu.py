"""Numba-accelerated CPU projection kernel (nearest-neighbour sampling).

Thread safety: Numba's default ``workqueue`` threading layer aborts the whole
process (SIGABRT, not an exception) when two Python threads run a
``parallel=True`` function at the same time.  :func:`project_plane_kernel`
therefore takes a process-wide lock around the compiled kernel.  The kernel
already uses every core, so serialising calls costs no throughput.
"""

import math
import threading

import numpy as np
from numba import njit, prange


_KERNEL_LOCK = threading.Lock()


@njit(parallel=True, fastmath=True)
def _project_plane_numba(volume, a1_init, a2_init, b, c):
    # 1. Calculate distances Dab = dist(a1, b) and Dbc = dist(b, c)
    vec_ab_x = b[0] - a1_init[0]
    vec_ab_y = b[1] - a1_init[1]
    vec_ab_z = b[2] - a1_init[2]
    Dab = math.sqrt(vec_ab_x**2 + vec_ab_y**2 + vec_ab_z**2)

    vec_ac_x = c[0] - a2_init[0]
    vec_ac_y = c[1] - a2_init[1]
    vec_ac_z = c[2] - a2_init[2]
    Dac = math.sqrt(vec_ac_x**2 + vec_ac_y**2 + vec_ac_z**2)

    vec_bc_x = c[0] - b[0]
    vec_bc_y = c[1] - b[1]
    vec_bc_z = c[2] - b[2]
    Dbc = math.sqrt(vec_bc_x**2 + vec_bc_y**2 + vec_bc_z**2)

    height = int(round(Dab))
    width = int(round(Dbc))

    if height <= 0 or width <= 0:
        return np.zeros((10, 10), dtype=np.float32)

    # 2. Normalized vectors v(a,b) and v(a,c)
    v_ab_x, v_ab_y, v_ab_z = vec_ab_x / Dab, vec_ab_y / Dab, vec_ab_z / Dab
    v_ac_x, v_ac_y, v_ac_z = vec_ac_x / Dac, vec_ac_y / Dac, vec_ac_z / Dac

    # 3. Output 2D Matrix E
    E = np.zeros((height, width), dtype=np.float32)
    sx, sy, sz = volume.shape

    # 5. Parallelized loop: y runs from 0 up to Dab
    for y in prange(height):
        step = y + 1.0
        a1_x = a1_init[0] + step * v_ab_x
        a1_y = a1_init[1] + step * v_ab_y
        a1_z = a1_init[2] + step * v_ab_z

        a2_x = a2_init[0] + step * v_ac_x
        a2_y = a2_init[1] + step * v_ac_y
        a2_z = a2_init[2] + step * v_ac_z

        dx = a2_x - a1_x
        dy = a2_y - a1_y
        dz = a2_z - a1_z
        d12 = math.sqrt(dx * dx + dy * dy + dz * dz)

        if d12 > 1e-6:
            dp_x = dx / d12
            dp_y = dy / d12
            dp_z = dz / d12
        else:
            dp_x, dp_y, dp_z = 0.0, 0.0, 0.0

        limit_x1 = int(d12)
        offset_x = (Dbc * 0.5) - (d12 * 0.5)

        for x1 in range(limit_x1 + 1):
            px = int(round(a1_x + x1 * dp_x))
            py = int(round(a1_y + x1 * dp_y))
            pz = int(round(a1_z + x1 * dp_z))

            # REQ-05: Out-of-Bounds check
            if 0 <= px < sx and 0 <= py < sy and 0 <= pz < sz:
                v = float(volume[px, py, pz])
            else:
                v = 0.0

            x_idx = int(round(offset_x + x1))
            if 0 <= x_idx < width:
                E[y, x_idx] = v

    return E


def project_plane_kernel(volume, a1_init, a2_init, b, c):
    """Project one plane through ``volume``; safe to call from any thread.

    Returns a float32 ``(height, width)`` image; samples outside the volume are 0.
    """
    with _KERNEL_LOCK:
        return _project_plane_numba(volume, a1_init, a2_init, b, c)
