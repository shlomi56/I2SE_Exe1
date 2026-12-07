"""Input helpers: CSV plane parsing, volume normalisation and NRRD loading."""

import csv
import logging
import math
from dataclasses import dataclass, field

import nrrd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkippedRow:
    """A CSV row that produced no rendered plane, and why."""

    line: int        # 1-based line number in the CSV file
    reason: str
    kind: str = "format"   # "format" (unreadable row) or "geometry" (invalid plane)

    def __str__(self):
        return f"CSV line {self.line} skipped: {self.reason}"


@dataclass
class ParsedPlanes:
    """Result of parsing a planes CSV: the planes, their line numbers and every skipped row."""

    planes: list = field(default_factory=list)
    lines: list = field(default_factory=list)      # CSV line number of each plane
    skipped: list = field(default_factory=list)    # SkippedRow, in file order


def _is_number(token):
    try:
        float(token)
        return True
    except ValueError:
        return False


def _row_coordinates(values):
    """Return ``(coords, None)`` for a 3/4-point row, else ``(None, reason)``.

    Accepts 9 or 12 coordinates, optionally preceded by the point count
    (``3`` + 9 values or ``4`` + 12 values, the course CSV format).
    """
    n = len(values)
    if n in (9, 12):
        return values, None
    if (n - 1) % 3 == 0 and float(values[0]).is_integer():
        declared, points = int(values[0]), (n - 1) // 3
        if declared in (3, 4) and declared == points:
            return values[1:], None
        if declared == points:
            return None, f"expected 3 or 4 points, got {declared} points ({n - 1} coordinates)"
        if declared in (3, 4):
            return None, (f"row declares {declared} points ({declared * 3} coordinates) "
                          f"but has {n - 1} coordinates")
    if n % 3 == 0:
        return None, f"expected 3 or 4 points (9 or 12 coordinates), got {n // 3} points ({n} coordinates)"
    return None, f"expected 3 or 4 points (9 or 12 coordinates), got {n} values"


def parse_csv_planes_detailed(csv_path, warn=True):
    """Parse a planes CSV and report every row that was not turned into a plane.

    Blank lines, ``#`` comments and text-only header rows are ignored.  Any
    other row that is not a 3-point or 4-point plane is skipped **and
    recorded** in ``ParsedPlanes.skipped`` with its line number and reason:
    wrong number of points (e.g. 5), a non-numeric value, or a non-finite
    value (``inf``/``nan``).  With ``warn=True`` each skipped row is also
    logged with ``logging.warning``.
    """
    result = ParsedPlanes()
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            line = reader.line_num
            # Clean empty cells (such as trailing ,,, on 3-point rows)
            cleaned = [token.strip() for token in row if token.strip() != ""]
            if not cleaned or cleaned[0].startswith("#"):
                continue
            bad = [token for token in cleaned if not _is_number(token)]
            if len(bad) == len(cleaned):
                continue  # text-only row: a header
            reason = None
            if bad:
                reason = f"non-numeric value {bad[0]!r}"
            else:
                values = [float(token) for token in cleaned]
                if not all(math.isfinite(v) for v in values):
                    reason = "non-finite value (inf or nan)"
                else:
                    coords, reason = _row_coordinates(values)
            if reason is not None:
                skipped = SkippedRow(line, reason)
                result.skipped.append(skipped)
                if warn:
                    logger.warning("%s", skipped)
                continue

            if len(coords) == 9:
                a = np.array(coords[0:3], dtype=np.float64)
                b = np.array(coords[3:6], dtype=np.float64)
                c = np.array(coords[6:9], dtype=np.float64)
                result.planes.append((a, a.copy(), b, c))
            else:
                a1 = np.array(coords[0:3], dtype=np.float64)
                a2 = np.array(coords[3:6], dtype=np.float64)
                b = np.array(coords[6:9], dtype=np.float64)
                c = np.array(coords[9:12], dtype=np.float64)
                result.planes.append((a1, a2, b, c))
            result.lines.append(line)
    return result


def parse_csv_planes(csv_path):
    """Return the list of planes ``(a1, a2, b, c)`` in a CSV file.

    Rows that cannot be read as a 3- or 4-point plane are skipped with a
    ``logging.warning`` naming the line and the reason.  Use
    :func:`parse_csv_planes_detailed` to get the skipped rows as data.
    """
    return parse_csv_planes_detailed(csv_path, warn=True).planes


def normalize_volume_to_uint8(volume):
    if volume.dtype == np.uint8:
        return np.ascontiguousarray(volume)
    v_min = float(np.min(volume))
    v_max = float(np.max(volume))
    if v_max > v_min:
        scaled = ((volume.astype(np.float32) - v_min) / (v_max - v_min) * 255.0).astype(np.uint8)
    else:
        scaled = np.zeros_like(volume, dtype=np.uint8)
    return np.ascontiguousarray(scaled)


def load_nrrd_volume(nrrd_path):
    """Read an NRRD file and return ``(uint8_volume, raw_volume, header)``."""
    raw_volume, header = nrrd.read(nrrd_path)
    return normalize_volume_to_uint8(raw_volume), raw_volume, header
