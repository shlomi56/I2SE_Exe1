"""FastAPI application: phone page, join page, load dashboard, and the slice WebSocket.

WebSocket protocol (``/ws``)
    server -> client, text:    {"type": "hello", "start": id, "volumes": [{"id", "planes", "shape", "orientation"}],
                                "max_side": 1024, "flip": true}
    client -> server, text:    {"seq": 7, "volume": "onion", "index": 60, "mode": "nearest"}
                               optional "points", instead of "index": a plane placed by the client, as
                               [a, b, c] or [a1, a2, b, c] with [x, y, z] in voxels (see planes.py)
                               optional "rtt": the client's previous request-to-image time in ms,
                               which may also be sent on its own as {"rtt": 12.3}
    server -> client, binary:  seq (uint32) + server time in ms (float32), little endian, then a JPEG
    server -> client, text:    {"type": "error", "seq": 7, "message": "..."}
"""

import asyncio
import html
import itertools
import json
import logging
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path

import nrrd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response

from src.projection_gpu import INTERPOLATION_MODES
from src.viewer import sample_csv_name

from .metrics import LoadMonitor
from .network import join_url, qr_svg
from .planes import MAX_SIDE, axial_planes, parse_points, volume_orientation
from .scheduler import RenderScheduler, SliceRequest

logger = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"
FRAME_HEADER = struct.Struct("<If")
MAX_CLIENTS = 250
MAX_ROUND_TRIP_MS = 60_000


# ----------------------------------------------------------------------------- volumes
def preset_source(path, flip=True):
    """Where the preset planes of a volume come from, as arguments for ``VolumeStore.register``.

    Its planes CSV, or a generated axial sweep if there is no such file.
    """
    csv_path = path.with_name(sample_csv_name(path.stem))
    if csv_path.exists():
        return dict(csv_path=csv_path)
    return dict(planes=axial_planes(nrrd.read_header(str(path)), flip))


def register_samples(store, data_dir, flip=True):
    """Register every 3D ``.nrrd`` in ``data_dir``, with or without a planes CSV."""
    for path in sorted(Path(data_dir).glob("*.nrrd")):
        try:
            source = preset_source(path, flip)
            store.register(path.stem, path, **source)
            if "planes" in source:
                logger.warning("%s has no %s: using %d generated axial slices",
                               path.name, sample_csv_name(path.stem), len(source["planes"]))
        except Exception as err:  # one bad file must not stop the server
            logger.warning("Skipping %s: %s", path.name, err)


def preload(store):
    """Load and warm up every registered volume; returns what clients may request."""
    volumes = []
    for volume_id in store.ids():
        try:
            with store.acquire(volume_id) as hot:
                if not hot.planes:
                    raise ValueError("its CSV has no valid planes")
                for mode in INTERPOLATION_MODES:  # compile kernels before the first client
                    hot.projector(mode).project(*hot.planes[0])
                volumes.append(dict(id=volume_id, planes=len(hot.planes), shape=list(hot.shape),
                                    orientation=volume_orientation(hot.header)))
        except Exception as err:
            logger.warning("Skipping volume %s: %s", volume_id, err)
    if not volumes:
        raise RuntimeError("No volume could be loaded.")
    return volumes


# ----------------------------------------------------------------------------- clients
def parse_request(text, planes_of):
    """Validate a client message; returns ``(request, rtt)`` or raises ValueError.

    ``request`` is ``(seq, volume, index, mode)``, where a plane ``(a1, a2, b, c)``
    takes the place of ``index`` if the client sent ``points``.  It is None if the
    message only reports a round trip; ``rtt`` is None if the message reports none.
    """
    try:
        message = json.loads(text)
    except (ValueError, RecursionError):
        raise ValueError("not valid JSON") from None
    if not isinstance(message, dict):
        raise ValueError("expected a JSON object")
    rtt = message.get("rtt")
    if rtt is not None and (type(rtt) not in (int, float) or not 0 <= rtt <= MAX_ROUND_TRIP_MS):
        raise ValueError(f"rtt must be a number from 0 to {MAX_ROUND_TRIP_MS}")
    if rtt is not None and len(message) == 1:
        return None, rtt
    seq, volume, index, mode = (message.get(k) for k in ("seq", "volume", "index", "mode"))
    if type(seq) is not int or not 0 <= seq < 2**32:
        raise ValueError("seq must be an integer from 0 to 4294967295")
    if not isinstance(volume, str) or volume not in planes_of:
        raise ValueError("unknown volume")
    if mode not in INTERPOLATION_MODES:
        raise ValueError(f"mode must be one of {', '.join(INTERPOLATION_MODES)}")
    if message.get("points") is not None:
        return (seq, volume, parse_points(message["points"]), mode), rtt
    if type(index) is not int or not 0 <= index < planes_of[volume]:
        raise ValueError(f"index must be an integer from 0 to {planes_of[volume] - 1}")
    return (seq, volume, index, mode), rtt


class ClientConnection:
    """Outgoing side of one client: only the newest unsent frame is kept.

    A phone on a slow link therefore skips frames instead of falling behind.
    """

    def __init__(self, client_id, websocket, monitor):
        self.id = client_id
        self.volume = None        # what the client is looking at
        self.last_request = None
        self._monitor = monitor
        self._websocket = websocket
        self._loop = asyncio.get_running_loop()
        self._ready = asyncio.Event()
        self._result = None
        self._error = None
        self._last_seq = -1

    def deliver(self, result):
        """Hand over a SliceResult from a render thread."""
        self._loop.call_soon_threadsafe(self._offer, result)

    def _offer(self, result):
        if result.error is not None:
            self.reject(result.request.seq, result.error)
            return
        self._monitor.record_server_time(result.server_ms)
        if result.request.seq > self._last_seq:  # a slow GPU slice may finish after a newer CPU one
            self._last_seq = result.request.seq
            self._result = result
            self._ready.set()

    def reject(self, seq, message):
        self._error = dict(type="error", seq=seq, message=message)
        self._ready.set()

    async def send_forever(self):
        while True:
            await self._ready.wait()
            self._ready.clear()
            error, self._error = self._error, None
            result, self._result = self._result, None
            if error is not None:
                await self._websocket.send_text(json.dumps(error))
            if result is not None:
                await self._websocket.send_bytes(
                    FRAME_HEADER.pack(result.request.seq, result.server_ms) + result.jpeg)


# ----------------------------------------------------------------------------- application
def create_app(store, volumes, host="0.0.0.0", port=8000, flip=True, max_clients=MAX_CLIENTS):
    """Build the app.  ``volumes`` is the list returned by :func:`preload`."""
    planes_of = {v["id"]: v["planes"] for v in volumes}
    scheduler = RenderScheduler(store, flip=flip)
    clients = {}
    client_ids = itertools.count()
    monitor = LoadMonitor(scheduler, store, clients, volumes, lambda: join_url(host, port))

    @asynccontextmanager
    async def lifespan(app):
        scheduler.start()
        sampler = asyncio.create_task(monitor.run())
        yield
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
        scheduler.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.scheduler, app.state.clients = scheduler, clients

    @app.get("/")
    async def phone_page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/join")
    async def join_page():
        url = join_url(host, port)
        if url is None:
            return HTMLResponse("<h1>No network address found</h1><p>Connect this computer to the demo "
                                "network (not --host 127.0.0.1) and reload.</p>", status_code=503)
        page = (STATIC / "join.html").read_text(encoding="utf-8")
        return HTMLResponse(page.replace("{{QR}}", qr_svg(url)).replace("{{URL}}", html.escape(url)),
                            headers={"Cache-Control": "no-store"})

    @app.get("/dashboard")
    async def dashboard_page():
        return FileResponse(STATIC / "dashboard.html", headers={"Cache-Control": "no-cache"})

    @app.get("/dashboard/data")
    async def dashboard_data():
        return Response(monitor.payload, media_type="application/json", headers={"Cache-Control": "no-store"})

    @app.get("/qr.svg")
    async def qr_image():
        url = join_url(host, port)
        if url is None:
            return Response(status_code=503)
        return Response(qr_svg(url), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})

    @app.get("/healthz")
    async def health():
        return dict(status="ok", clients=len(clients), volumes=list(planes_of), scheduler=scheduler.stats())

    @app.websocket("/ws")
    async def slices(websocket: WebSocket):
        await websocket.accept()
        if len(clients) >= max_clients:
            await websocket.close(code=1013, reason="server is full")
            return
        client = ClientConnection(next(client_ids), websocket, monitor)
        clients[client.id] = client
        sender = None
        try:
            # Spread new clients over the volumes, so a room full of phones
            # exercises all of them without anyone touching the picker.
            await websocket.send_text(json.dumps(dict(
                type="hello", start=volumes[client.id % len(volumes)]["id"], volumes=volumes,
                max_side=MAX_SIDE, flip=flip)))
            sender = asyncio.create_task(client.send_forever())
            while True:
                text = await websocket.receive_text()
                try:
                    request, rtt = parse_request(text, planes_of)
                except ValueError as err:
                    client.reject(None, str(err))
                    continue
                if rtt is not None:
                    monitor.record_round_trip(rtt)
                if request is None:
                    continue
                seq, volume, cut, mode = request
                index, plane = (cut, None) if isinstance(cut, int) else (None, cut)
                client.volume, client.last_request = volume, time.perf_counter()
                scheduler.submit(SliceRequest(client.id, seq, volume, index, mode, client.deliver, plane=plane))
        except (WebSocketDisconnect, KeyError, RuntimeError):
            pass  # closed, sent a binary message, or dropped off the network
        finally:
            clients.pop(client.id, None)
            scheduler.cancel(client.id)
            if sender is not None:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)

    return app
