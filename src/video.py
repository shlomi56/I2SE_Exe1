"""Streaming MP4 export.

Frames are written to ``cv2.VideoWriter`` as they are produced, so memory use
is constant regardless of the number of frames.
"""

import cv2
import numpy as np


class StreamingVideoWriter:
    """Context manager that writes frames straight to an MP4 file.

    Frames may be grayscale ``(H, W)`` or BGR colour ``(H, W, 3)`` (e.g. after
    a colormap).  Frames whose size differs from ``frame_size`` are resized with
    nearest-neighbour interpolation.  When ``flip`` is True (the default) each
    frame is mirrored horizontally with ``cv2.flip(frame, 1)`` so the output
    video is not mirrored.
    """

    def __init__(self, path, frame_size, fps=30.0, flip=True, fourcc="mp4v"):
        self.path = path
        self.frame_h, self.frame_w = frame_size
        self.flip = flip
        self.frames_written = 0
        self._writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*fourcc), fps,
            (self.frame_w, self.frame_h), isColor=True,
        )

    def is_opened(self):
        return self._writer.isOpened()

    def write(self, frame):
        frame = np.asarray(frame)
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)
        if frame.shape[0] != self.frame_h or frame.shape[1] != self.frame_w:
            frame = cv2.resize(frame, (self.frame_w, self.frame_h), interpolation=cv2.INTER_NEAREST)
        if self.flip:
            frame = cv2.flip(frame, 1)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        self._writer.write(np.ascontiguousarray(frame))
        self.frames_written += 1

    def release(self):
        self._writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False
