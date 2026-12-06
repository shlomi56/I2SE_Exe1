"""Input helpers: CSV plane parsing, volume normalisation and NRRD loading."""

import csv

import nrrd
import numpy as np


def parse_csv_planes(csv_path):
    planes = []
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row_idx, row in enumerate(reader):
            if not row:
                continue
            # Clean empty cells (such as trailing ,,, on 3-point rows)
            cleaned = [token.strip() for token in row if token.strip() != ""]
            if not cleaned or cleaned[0].startswith("#"):
                continue
            try:
                coords = [float(val) for val in cleaned]
            except ValueError:
                # Skip header row
                continue

            # Course CSV format: leading column is 3 (10 values) or 4 (13 values)
            if len(coords) == 10 and int(coords[0]) == 3:
                coords = coords[1:]
            elif len(coords) == 13 and int(coords[0]) == 4:
                coords = coords[1:]

            if len(coords) == 9:
                a = np.array(coords[0:3], dtype=np.float64)
                b = np.array(coords[3:6], dtype=np.float64)
                c = np.array(coords[6:9], dtype=np.float64)
                planes.append((a, a.copy(), b, c))
            elif len(coords) == 12:
                a1 = np.array(coords[0:3], dtype=np.float64)
                a2 = np.array(coords[3:6], dtype=np.float64)
                b = np.array(coords[6:9], dtype=np.float64)
                c = np.array(coords[9:12], dtype=np.float64)
                planes.append((a1, a2, b, c))
            else:
                print(f"Warning: Row {row_idx + 1} has {len(coords)} values. Skipping.")
    return planes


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
