import os
import sys

import numpy as np
import pytest

# Make the repository root importable (Ex0.py and the src package).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ----------------------------------------------------------------------------- v3 synthetic fixtures
@pytest.fixture
def vol_unit_cube():
    """(32, 32, 32) solid centered cube: [8:24, 8:24, 8:24] = 200."""
    vol = np.zeros((32, 32, 32), dtype=np.uint8)
    vol[8:24, 8:24, 8:24] = 200
    return vol


@pytest.fixture
def vol_symmetric_casing():
    """(32, 32, 32) hollow shell strictly symmetric about x = 15.5."""
    vol = np.zeros((32, 32, 32), dtype=np.uint8)
    vol[6:26, 6:26, 6:26] = 180
    vol[10:22, 10:22, 10:22] = 0
    return vol


@pytest.fixture
def vol_asymmetric_casing(vol_symmetric_casing):
    """Same hollow shell as vol_symmetric_casing with an extra boss on x > 16."""
    vol = vol_symmetric_casing.copy()
    vol[22:28, 12:20, 12:20] = 240
    return vol


@pytest.fixture
def vol_multi_feature():
    """(32, 32, 32) outer shell (100) + bright internal cluster at [10:14, 18:22, 14:18] (230)."""
    vol = np.zeros((32, 32, 32), dtype=np.uint8)
    vol[4:28, 4:28, 4:28] = 100
    vol[6:26, 6:26, 6:26] = 0
    vol[10:14, 18:22, 14:18] = 230
    return vol


@pytest.fixture
def vol_gradient():
    """(16, 16, 16) linear intensity ramp V[x, y, z] = x + 2*y + 4*z."""
    x = np.arange(16, dtype=np.uint8)[:, None, None]
    y = np.arange(16, dtype=np.uint8)[None, :, None]
    z = np.arange(16, dtype=np.uint8)[None, None, :]
    return (x + 2 * y + 4 * z).astype(np.uint8)
