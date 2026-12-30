"""Simulated phones for load tests and for the live demo.

    python3 -m server.loadgen --clients 50 --fps 10 [--trilinear-ratio 0.2] [--duration 30]
                              [--ramp 20] [--mode arbitrary] [--url http://192.168.1.5:8000/]

Every client behaves like the phone page: it drags the slider at ``--fps``
positions per second, has one request on its way at a time, and always asks for
the newest position.  A position that a newer one overtakes while the client
waits is never shown; it counts as *dropped*.  With ``--mode arbitrary`` it drags
the 3D cutting plane instead of the slider (see ``drags.py``).  Clients report their round trips
to the server, so the dashboard shows them exactly like real phones.
"""

import argparse
import asyncio
import json
import math
import multiprocessing
import signal
import struct
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

import numpy as np
import websockets

from .drags import Finger
from .network import raise_file_limit

MODES = ("nearest", "trilinear")
REQUESTS = ("preset", "arbitrary")  # slices of the CSV file, or planes placed in the 3D view
FRAME_HEADER = struct.Struct("<If")
REPLY_TIMEOUT = 2.0            # seconds, as on the phone page
RECONNECT_DELAY = 1.0
LATE_TICK = 0.02               # a tick this late means the generator itself is short of CPU
REQUESTS_PER_PROCESS = 1000    # one Python process handles several times this
MAX_PROCESSES = 4


@dataclass
class LoadSpec:
    url: str = "http://127.0.0.1:8000/"
    clients: int = 20
    fps: float = 10.0
    trilinear_ratio: float = 0.2
    duration: float = 30.0     # seconds at full load, after the ramp
    ramp: float = 0.0          # seconds over which the clients join
    processes: int = 0         # 0: choose automatically
    mode: str = "preset"       # one of REQUESTS

    def process_count(self):
        wanted = self.processes or min(MAX_PROCESSES, 1 + int(self.clients * self.fps // REQUESTS_PER_PROCESS))
        return max(1, min(wanted, self.clients))


def websocket_url(url):
    """``ws://host:port/ws`` for the address people see (``http://host:port/``)."""
    parts = urlsplit(url if "://" in url else f"http://{url}")
    schemes = dict(http="ws", https="wss", ws="ws", wss="wss")
    if parts.scheme not in schemes or not parts.netloc:
        raise ValueError(f"'{url}' is not a server address such as http://192.168.1.5:8000/")
    return f"{schemes[parts.scheme]}://{parts.netloc}/ws"


def client_profile(number, volume_count, trilinear_ratio):
    """``(volume index, mode)`` of a client.

    Any number of clients is spread evenly over the volumes and has the asked
    share of trilinear clients, which are themselves spread over the volumes.
    """
    volume = (number + number // volume_count) % volume_count
    # The epsilon absorbs rounding in products such as 0.29 * 100.
    trilinear = math.floor((number + 1) * trilinear_ratio + 1e-9) > math.floor(number * trilinear_ratio + 1e-9)
    return volume, "trilinear" if trilinear else "nearest"


# ----------------------------------------------------------------------------- counting
def _mode_counts():
    return dict(offered=0, dropped=0, latencies=[])


class Counts:
    """What happened in one second, or in several merged ones."""

    def __init__(self):
        self.modes = {mode: _mode_counts() for mode in MODES}
        self.sizes = defaultdict(lambda: [0, 0])  # (volume, mode) -> [frames, payload bytes]
        self.late = self.errors = self.timeouts = 0
        self.connected = 0

    def merge(self, other):
        for mode, counts in other["modes"].items():
            for key, value in counts.items():
                self.modes[mode][key] += value
        for key, (frames, size) in other["sizes"].items():
            self.sizes[key][0] += frames
            self.sizes[key][1] += size
        for key in ("late", "errors", "timeouts"):
            setattr(self, key, getattr(self, key) + other[key])

    def export(self):
        return dict(modes=self.modes, sizes=dict(self.sizes), late=self.late, errors=self.errors,
                    timeouts=self.timeouts)


def _latency(values):
    if not values:
        return dict(p50=None, p95=None, p99=None)
    return dict(zip(("p50", "p95", "p99"), (round(float(v), 2) for v in np.percentile(values, (50, 95, 99)))))


def summarize(counts, seconds):
    """Rates, latency, drops and payload sizes of ``seconds`` of :class:`Counts`."""
    def figures(offered, dropped, latencies):
        return dict(offered_per_s=round(offered / seconds, 1), delivered_per_s=round(len(latencies) / seconds, 1),
                    dropped=round(dropped / offered, 4) if offered else 0.0, **_latency(latencies))

    modes = {mode: figures(**c) for mode, c in counts.modes.items() if c["offered"] or c["latencies"]}
    offered = sum(c["offered"] for c in counts.modes.values())
    total = figures(offered, sum(c["dropped"] for c in counts.modes.values()),
                    [v for c in counts.modes.values() for v in c["latencies"]])
    frames, size = (sum(v[i] for v in counts.sizes.values()) for i in (0, 1))
    return dict(seconds=seconds, **total, modes=modes,
                mean_payload_bytes=round(size / frames, 1) if frames else None,
                payloads=[dict(volume=v, mode=m, frames=n, mean_bytes=round(b / n, 1))
                          for (v, m), (n, b) in sorted(counts.sizes.items())],
                errors=counts.errors, timeouts=counts.timeouts,
                late_ticks=round(counts.late / offered, 4) if offered else 0.0)


# ----------------------------------------------------------------------------- one client
class SimulatedPhone:
    def __init__(self, number, spec, buckets, start):
        self.number, self.spec, self._buckets, self._start = number, spec, buckets, start
        self.connected = False
        self._seq = 0
        self._report = None

    def _now(self):
        """Counts of the current second."""
        return self._buckets[int(max(0.0, time.monotonic() - self._start))]

    async def run(self):
        await asyncio.sleep(max(0.0, self._start + self.number * self.spec.ramp / self.spec.clients
                                - time.monotonic()))
        while True:
            try:
                async with websockets.connect(websocket_url(self.spec.url), compression=None, open_timeout=10) as ws:
                    await self._use(ws)
            except (OSError, asyncio.TimeoutError, websockets.WebSocketException):
                pass
            finally:
                self.connected = False
            self._now().errors += 1  # refused or cut off; phones reconnect too
            await asyncio.sleep(RECONNECT_DELAY)

    async def _use(self, ws):
        hello = json.loads(await ws.recv())
        volumes = hello["volumes"]
        volume, self.mode = client_profile(self.number, len(volumes), self.spec.trilinear_ratio)
        self.volume, self.planes = volumes[volume]["id"], volumes[volume]["planes"]
        self._position = self.number * 7
        self._finger = None
        if self.spec.mode == "arbitrary":
            self._finger = Finger(volumes[volume], self.spec.fps, hello["max_side"], hello["flip"])
        self._waiting = None   # (seq, time sent) of the request on its way
        self._changed = False  # a newer position is waiting for the reply
        self.connected = True
        ticker = asyncio.create_task(self._drag(ws))
        try:
            async for message in ws:
                await self._receive(ws, message)
        finally:
            ticker.cancel()
            await asyncio.gather(ticker, return_exceptions=True)

    async def _drag(self, ws):
        period = 1.0 / self.spec.fps
        tick = time.monotonic() + period * (self.number * 0.618 % 1.0)  # clients do not tick in step
        while True:
            await asyncio.sleep(max(0.0, tick - time.monotonic()))
            now = time.monotonic()
            counts = self._now()
            counts.late += now - tick > LATE_TICK
            counts.modes[self.mode]["offered"] += 1
            tick = tick + period if now - tick < 1.0 else now + period  # e.g. the laptop slept
            self._position += 1
            if self._finger is not None:
                self._finger.advance()
            if self._waiting is not None and now - self._waiting[1] > REPLY_TIMEOUT:
                counts.timeouts += 1
                self._waiting = None
            if self._waiting is None:
                await self._send(ws)
            else:
                counts.modes[self.mode]["dropped"] += self._changed  # overtaken before it was ever sent
                self._changed = True

    async def _send(self, ws):
        self._seq += 1
        self._changed = False
        request = dict(seq=self._seq, volume=self.volume, mode=self.mode)
        if self._finger is not None:
            request["points"] = self._finger.points()
        else:
            cycle = max(1, 2 * (self.planes - 1))  # to the last slice and back
            step = self._position % cycle
            request["index"] = min(step, cycle - step) % self.planes
        self._waiting = (self._seq, time.monotonic())
        if self._report is not None:
            request["rtt"], self._report = self._report, None
        await ws.send(json.dumps(request))

    async def _receive(self, ws, message):
        if isinstance(message, str):  # {"type": "error"}
            self._now().errors += 1
            self._waiting = None
        else:
            seq, _ = FRAME_HEADER.unpack_from(message)
            if self._waiting is None or seq != self._waiting[0]:
                return  # answer to a request that already timed out
            latency = (time.monotonic() - self._waiting[1]) * 1e3
            self._waiting, self._report = None, round(latency, 1)
            counts = self._now()
            counts.modes[self.mode]["latencies"].append(latency)
            size = counts.sizes[self.volume, self.mode]
            size[0] += 1
            size[1] += len(message)
        if self._changed:
            await self._send(ws)


# ----------------------------------------------------------------------------- processes
def _worker(pipe, spec, numbers):
    """Runs some of the clients and sends the parent one report per second."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent handles Ctrl+C
    raise_file_limit()

    async def work():
        pipe.send("ready")
        while not pipe.poll():
            await asyncio.sleep(0.01)
        # Wall clock, because on macOS time.monotonic() may start at zero in every process.
        start = time.monotonic() + pipe.recv() - time.time()
        buckets = defaultdict(Counts)
        phones = [SimulatedPhone(n, spec, buckets, start) for n in numbers]
        tasks = [asyncio.create_task(phone.run()) for phone in phones]
        second = 0
        while not pipe.poll():  # anything the parent sends means stop, and so does its end
            await asyncio.sleep(0.05)
            while time.monotonic() - start >= second + 1:
                report = buckets.pop(second, None) or Counts()
                pipe.send((second, sum(p.connected for p in phones), report.export()))
                second += 1
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    try:
        asyncio.run(work())
    except (EOFError, BrokenPipeError):
        pass


def check_server(url):
    """The volumes the server offers; raises ConnectionError with a readable reason."""
    async def hello():
        async with websockets.connect(websocket_url(url), compression=None, open_timeout=5) as ws:
            return json.loads(await asyncio.wait_for(ws.recv(), 5))["volumes"]

    try:
        return asyncio.run(hello())
    except (OSError, asyncio.TimeoutError, websockets.WebSocketException, ValueError, KeyError, TypeError) as err:
        raise ConnectionError(f"no slice server at {url} ({err or type(err).__name__})") from err


def run_load(spec, on_second=None, settle=0.0):
    """Run the load and return the summary of the seconds at full load.

    ``on_second(second, connected, Counts)`` is called live.  ``settle`` seconds
    after the ramp are left out of the summary.  Ctrl+C ends the run early.
    """
    check_server(spec.url)
    context = multiprocessing.get_context("spawn")
    count = spec.process_count()
    workers = []
    first = math.ceil(spec.ramp + settle)
    last = first + max(1, round(spec.duration))
    total, seconds, connected, interrupted = Counts(), 0, 0, False
    try:
        for i in range(count):
            here, there = context.Pipe()
            process = context.Process(target=_worker, args=(there, spec, range(i, spec.clients, count)), daemon=True)
            process.start()
            there.close()
            workers.append((process, here))
        for _, pipe in workers:
            pipe.recv()  # ready
        start = time.time() + 0.1
        for _, pipe in workers:
            pipe.send(start)
        for second in range(last):
            merged = Counts()
            for _, pipe in workers:
                _, alive, report = pipe.recv()
                merged.connected += alive
                merged.merge(report)
            if on_second is not None:
                on_second(second, merged.connected, merged)
            if second >= first:
                total.merge(merged.export())
                seconds, connected = seconds + 1, merged.connected
    except KeyboardInterrupt:
        interrupted = True
    except EOFError:
        raise RuntimeError("a load generator process ended unexpectedly") from None
    finally:
        for _, pipe in workers:
            try:
                pipe.send("stop")
            except OSError:
                pass
        for process, pipe in workers:
            deadline = time.monotonic() + 5
            while process.is_alive() and time.monotonic() < deadline:
                try:
                    if pipe.poll(0.05):  # keep reading, so a worker never blocks on a full pipe
                        pipe.recv()
                except (EOFError, OSError):
                    break
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
    return dict(spec=asdict(spec), processes=count, connected=connected, interrupted=interrupted,
                **summarize(total, max(seconds, 1)))


# ----------------------------------------------------------------------------- command line
def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m server.loadgen", description="Simulated phones for load tests.")
    parser.add_argument("--url", default=LoadSpec.url, help="address printed by the server (default: %(default)s)")
    parser.add_argument("--clients", type=int, default=LoadSpec.clients)
    parser.add_argument("--fps", type=float, default=LoadSpec.fps, help="slider positions per second and client")
    parser.add_argument("--trilinear-ratio", type=float, default=LoadSpec.trilinear_ratio,
                        help="share of clients that use trilinear, 0 to 1 (default: %(default)s)")
    parser.add_argument("--mode", choices=REQUESTS, default=LoadSpec.mode,
                        help="preset: scrub through the slices of the CSV file; arbitrary: drag the 3D cutting "
                             "plane, with 3 or 4 points (default: %(default)s)")
    parser.add_argument("--duration", type=float, default=LoadSpec.duration, help="seconds at full load")
    parser.add_argument("--ramp", type=float, nargs="?", const=20.0, default=0.0, metavar="SECONDS",
                        help="let the clients join one by one over this time (20 if no number is given)")
    parser.add_argument("--processes", type=int, default=0, help="default: chosen from the load")
    parser.add_argument("--json", metavar="FILE", help="also save the summary")
    args = parser.parse_args(argv)
    checks = [(args.clients >= 1, "--clients must be at least 1"),
              (0 < args.fps <= 240, "--fps must be above 0 and at most 240"),
              (0 <= args.trilinear_ratio <= 1, "--trilinear-ratio must be from 0 to 1"),
              (1 <= args.duration < math.inf, "--duration must be at least 1 second"),
              (0 <= args.ramp < math.inf, "--ramp must not be negative"),
              (args.processes >= 0, "--processes must not be negative")]
    for ok, message in checks:
        if not ok:
            parser.error(message)
    try:
        websocket_url(args.url)
    except ValueError as err:
        parser.error(str(err))
    return args


def _ms(value):
    return "    -" if value is None else f"{value:5.1f}"


def print_second(second, connected, counts):
    s = summarize(counts, 1)
    errors = f"  errors {s['errors']}" if s["errors"] else ""
    print(f"{second + 1:4d} s  clients {connected:4d}  slices/s {s['delivered_per_s']:6.0f}  "
          f"p50 {_ms(s['p50'])} ms  p95 {_ms(s['p95'])} ms  dropped {s['dropped']:4.0%}{errors}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    path = args.json
    if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:  # inherited when a script starts this with '&'
        signal.signal(signal.SIGINT, signal.default_int_handler)
    spec = LoadSpec(**{k: v for k, v in vars(args).items() if k != "json"})
    print(f"{spec.clients} clients at {spec.fps:g} slices/s, {spec.trilinear_ratio:.0%} trilinear, "
          f"{'arbitrary planes' if spec.mode == 'arbitrary' else 'preset slices'}. "
          "Stop with Ctrl+C.", flush=True)
    try:
        result = run_load(spec, print_second)
    except (ConnectionError, RuntimeError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    if result["offered_per_s"]:
        print(f"\nAt full load: {result['delivered_per_s']:.0f} slices/s, round trip p50 {_ms(result['p50']).strip()} / "
              f"p95 {_ms(result['p95']).strip()} ms, {result['dropped']:.1%} dropped, "
              f"{(result['mean_payload_bytes'] or 0) / 1e3:.1f} KB per slice, {result['errors']} errors")
    if result["late_ticks"] > 0.05:
        print("Warning: the load generator itself ran short of CPU, so the server may do better than this.")
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
