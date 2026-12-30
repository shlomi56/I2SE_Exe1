"""Render scheduling: two dedicated threads, one pending request per client.

* The **cpu** lane renders nearest slices with Numba, one at a time.
* The **gpu** lane renders trilinear slices with PyTorch and batches requests
  that wait for the same volume.

A client has at most one request waiting.  A newer one replaces it but keeps
its place in the queue, so fast scrubbing builds no backlog and nobody starves:
the queue is never longer than the number of clients.
"""

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

from .planes import image_size

logger = logging.getLogger(__name__)

LANE_FOR_MODE = {"nearest": "cpu", "trilinear": "gpu"}
JPEG_QUALITY = 80
# Output pixels per GPU batch: about 18 slices of 255x255 or 4 of a 500^3
# volume, i.e. ~20 ms, so one batch never holds up the other clients for long.
MAX_BATCH_PIXELS = 1_200_000


@dataclass
class SliceRequest:
    client_id: int
    seq: int
    volume: str
    index: int
    mode: str
    on_done: object  # called on the render thread with a SliceResult
    received: float = field(default_factory=time.perf_counter)
    plane: tuple = None  # (a1, a2, b, c) placed by the client; otherwise plane ``index`` of the volume

    def plane_in(self, hot):
        return hot.planes[self.index] if self.plane is None else self.plane


@dataclass
class SliceResult:
    request: SliceRequest
    jpeg: bytes = None
    error: str = None
    server_ms: float = 0.0  # from receiving the request to the finished JPEG


@dataclass
class LaneStats:
    completed: int = 0
    failed: int = 0
    batches: int = 0
    busy_seconds: float = 0.0


def encode_jpeg(frame, flip=True, quality=JPEG_QUALITY):
    """Encode a 0-255 float frame, mirrored by default like the video export."""
    image = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
    if flip:
        image = cv2.flip(image, 1)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


class RenderScheduler:
    """Owns the render threads.  ``submit`` and ``cancel`` may be called from any thread."""

    def __init__(self, store, flip=True, max_batch_pixels=MAX_BATCH_PIXELS):
        self._store = store
        self._flip = flip
        self._max_batch_pixels = max_batch_pixels
        self._cond = threading.Condition()
        self._pending = {lane: OrderedDict() for lane in ("cpu", "gpu")}  # lane -> client_id -> request
        self._stats = {lane: LaneStats() for lane in self._pending}
        self._busy_since = dict.fromkeys(self._pending)  # start of the batch being rendered, or None
        self._per_volume = {}  # volume -> lane -> slices completed
        self._superseded = 0
        self._running = False
        self._threads = []

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        if self._threads:
            raise RuntimeError("scheduler already started")
        self._running = True
        self._threads = [threading.Thread(target=self._run, args=(lane,), name=f"render-{lane}", daemon=True)
                         for lane in self._pending]
        for thread in self._threads:
            thread.start()

    def stop(self):
        with self._cond:
            self._running = False
            for queue in self._pending.values():
                queue.clear()
            self._cond.notify_all()
        for thread in self._threads:
            thread.join(timeout=10)
        self._threads = []

    # ------------------------------------------------------------------ requests
    def submit(self, request):
        """Queue a request, replacing the client's waiting one if there is one."""
        lane = LANE_FOR_MODE[request.mode]
        with self._cond:
            if not self._running:
                return
            for name, queue in self._pending.items():
                if request.client_id in queue:
                    self._superseded += 1
                    if name != lane:
                        del queue[request.client_id]
            self._pending[lane][request.client_id] = request  # an existing key keeps its place
            self._cond.notify_all()

    def cancel(self, client_id):
        """Drop whatever a disconnected client still has waiting."""
        with self._cond:
            for queue in self._pending.values():
                queue.pop(client_id, None)

    def stats(self):
        """Counters since the start.  ``busy_seconds`` includes the batch being rendered now."""
        with self._cond:
            now = time.perf_counter()
            lanes = {lane: dict(waiting=len(self._pending[lane]), **vars(stats))
                     for lane, stats in self._stats.items()}
            for lane, since in self._busy_since.items():
                if since is not None:
                    lanes[lane]["busy_seconds"] += now - since
            return dict(superseded=self._superseded, lanes=lanes,
                        volumes={volume: dict(counts) for volume, counts in self._per_volume.items()})

    # ------------------------------------------------------------------ render threads
    def _run(self, lane):
        while True:
            with self._cond:
                while self._running and not self._pending[lane]:
                    self._cond.wait()
                if not self._running:
                    return
                _, first = self._pending[lane].popitem(last=False)
                start = self._busy_since[lane] = time.perf_counter()
            done, results = [first], []
            try:
                with self._store.acquire(first.volume) as hot:
                    if lane == "gpu":
                        done += self._take_batch(first, hot)
                    results = self._render(done, hot)
            except Exception as err:  # a failed render must not kill the lane
                logger.exception("Rendering %s failed", first.volume)
                results = [SliceResult(r, error=f"render failed: {err}") for r in done]
            with self._cond:
                stats = self._stats[lane]
                stats.batches += 1
                stats.busy_seconds += time.perf_counter() - start
                self._busy_since[lane] = None
                completed = sum(r.error is None for r in results)
                stats.completed += completed
                counts = self._per_volume.setdefault(first.volume, dict.fromkeys(self._pending, 0))
                counts[lane] += completed
                stats.failed += sum(r.error is not None for r in results)
            for result in results:
                try:
                    result.request.on_done(result)
                except Exception:  # e.g. the event loop closed during shutdown
                    logger.debug("Could not deliver a slice", exc_info=True)

    def _render(self, requests, hot):
        """Render requests for one volume and mode in one pass."""
        try:
            planes = [request.plane_in(hot) for request in requests]
            frames = hot.projector(requests[0].mode).project_batch(planes)
            jpegs = [encode_jpeg(frame, self._flip) for frame in frames]
        except Exception:
            if len(requests) == 1:
                raise
            # One bad plane must not cost the others their slice.
            logger.exception("A batch of %d slices failed; rendering them one by one", len(requests))
            return [result for request in requests for result in self._render_alone(request, hot)]
        now = time.perf_counter()
        return [SliceResult(r, jpeg=j, server_ms=(now - r.received) * 1e3) for r, j in zip(requests, jpegs)]

    def _render_alone(self, request, hot):
        try:
            return self._render([request], hot)
        except Exception as err:
            return [SliceResult(request, error=f"render failed: {err}")]

    def _take_batch(self, first, hot):
        """Take the other GPU requests waiting for the same volume, up to the pixel limit.

        The engine samples a batch as one grid: all rows, each as long as the
        longest one.  Planes whose shapes fit badly together would waste most of
        it, so the grid is what counts, and a plane that does not fit waits for
        the next batch.
        """
        rows, longest = image_size(first.plane_in(hot))
        batch = []
        with self._cond:
            queue = self._pending["gpu"]
            for request in list(queue.values()):
                if request.volume != first.volume:
                    continue
                height, width = image_size(request.plane_in(hot))
                if (rows + height) * max(longest, width) > self._max_batch_pixels:
                    continue
                rows, longest = rows + height, max(longest, width)
                batch.append(queue.pop(request.client_id))
        return batch
