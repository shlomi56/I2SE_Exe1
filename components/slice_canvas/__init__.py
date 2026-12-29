"""Interactive 2D projected slice canvas supporting local X/Y pan and local Z wheel scroll."""

import base64
from pathlib import Path

import cv2
import numpy as np
import streamlit.components.v1 as components

_FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

_slice_canvas_component = components.declare_component(
    "slice_canvas",
    path=str(_FRONTEND_DIR),
)


def encode_rgb_png_b64(rgb_image: np.ndarray) -> str:
    """Encode an ``(H, W, 3)`` uint8 RGB image to a base64 PNG string."""
    arr = np.asarray(rgb_image, dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode 2D slice PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_slice_canvas_payload(
    rgb_image: np.ndarray,
    flip: bool = True,
    height: int = 580,
    overscan_x: float = 1.0,
    overscan_y: float = 1.0,
) -> dict:
    """Build payload for the interactive 2D slice canvas component."""
    arr = np.asarray(rgb_image, dtype=np.uint8)
    h, w = arr.shape[:2]
    ox = max(1.0, float(overscan_x))
    oy = max(1.0, float(overscan_y))
    return {
        "image_b64": encode_rgb_png_b64(arr),
        "img_width": int(w),
        "img_height": int(h),
        "view_width": max(1, int(round(w / ox))),
        "view_height": max(1, int(round(h / oy))),
        "overscan_x": ox,
        "overscan_y": oy,
        "flip": bool(flip),
        "height": int(height),
    }


def slice_canvas(payload: dict, key: str = "slice_canvas", default=None):
    """Render the interactive 2D slice canvas component in Streamlit."""
    return _slice_canvas_component(**payload, key=key, default=default)
