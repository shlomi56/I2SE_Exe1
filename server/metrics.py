"""Live load figures for the dashboard.

One sample per second, whatever the number of dashboards: viewers only fetch the
finished JSON.  Slices and busy time are differences between counters that the
render threads keep anyway, so watching costs them nothing.
"""

import asyncio
import json
import logging
import time
from collections import deque

import numpy as np

logger = logging.getLogger(__name__)

PERIOD = 1.0          # seconds between samples
HISTORY = 120         # samples kept for the charts
LATENCY_SAMPLES = 5   # latency percentiles cover this many of the latest samples
ACTIVE_SECONDS = 2.0  # a client that asked for a slice this recently is slicing "now"
JOIN_EVERY = 5        # samples between look-ups of the network address
MAX_PER_SAMPLE = 20_000


class _Percentiles:
    """p50/p95 over the last few samples, or None without data."""

    def __init__(self):
        self._closed = deque(maxlen=LATENCY_SAMPLES)
        self.current = deque(maxlen=MAX_PER_SAMPLE)

    def close(self):
        self._closed.append(list(self.current))
        self.current.clear()
        values = [v for part in self._closed for v in part]
        if not values:
            return dict(p50=None, p95=None, count=0)
        p50, p95 = np.percentile(values, (50, 95))
        return dict(p50=round(float(p50), 2), p95=round(float(p95), 2), count=len(values))


class LoadMonitor:
    """Samples the scheduler, the volume store and the clients.  Use from the event loop only."""

    def __init__(self, scheduler, store, clients, volumes, find_join_url, clock=time.perf_counter):
        self._scheduler, self._store, self._clients = scheduler, store, clients
        self._volumes = volumes
        self._find_join_url = find_join_url
        self._clock = clock
        self._round_trip, self._server = _Percentiles(), _Percentiles()
        self._history = deque(maxlen=HISTORY)
        self._samples = 0
        self._join = None
        self._previous, self._time = scheduler.stats(), clock()
        self.payload = b"{}"

    def record_round_trip(self, ms):
        """Request-to-image time measured by a client."""
        self._round_trip.current.append(ms)

    def record_server_time(self, ms):
        """Time from receiving a request to the finished JPEG."""
        self._server.current.append(ms)

    def sample(self):
        """Take one sample, and return and cache the snapshot."""
        if self._samples % JOIN_EVERY == 0:
            self._join = self._find_join_url()
        self._samples += 1
        now, stats, memory = self._clock(), self._scheduler.stats(), self._store.stats()
        elapsed = max(now - self._time, 1e-6)
        before, self._previous, self._time = self._previous, stats, now

        lanes = {}
        for name, lane in stats["lanes"].items():
            old = before["lanes"][name]
            busy = (lane["busy_seconds"] - old["busy_seconds"]) / elapsed
            lanes[name] = dict(rate=round((lane["completed"] - old["completed"]) / elapsed, 1),
                               busy=round(100 * min(max(busy, 0.0), 1.0), 1),
                               waiting=lane["waiting"], failed=lane["failed"])

        viewers = {}
        for client in self._clients.values():
            if client.volume is not None:
                viewers[client.volume] = viewers.get(client.volume, 0) + 1
        resident = {v["id"]: v for v in memory["volumes"] if not v["loading"]}

        def volume_rate(volume_id, lane):
            count = stats["volumes"].get(volume_id, {}).get(lane, 0)
            return round((count - before["volumes"].get(volume_id, {}).get(lane, 0)) / elapsed, 1)

        volumes = [dict(id=v["id"], shape=v["shape"], clients=viewers.get(v["id"], 0),
                        cpu=volume_rate(v["id"], "cpu"), gpu=volume_rate(v["id"], "gpu"),
                        nbytes=resident[v["id"]]["nbytes"] if v["id"] in resident else 0)
                   for v in self._volumes]

        round_trip, server = self._round_trip.close(), self._server.close()
        slicing = sum(c.last_request is not None and now - c.last_request <= ACTIVE_SECONDS
                      for c in self._clients.values())
        self._history.append([lanes["cpu"]["rate"], lanes["gpu"]["rate"], round_trip["p50"], round_trip["p95"],
                              lanes["cpu"]["busy"], lanes["gpu"]["busy"]])
        snapshot = dict(
            sample=self._samples, period=PERIOD, history_length=HISTORY, latency_seconds=LATENCY_SAMPLES * PERIOD,
            clients=dict(connected=len(self._clients), slicing=slicing),
            lanes=lanes, round_trip=round_trip, server_time=server,
            memory={k: memory[k] for k in ("used_bytes", "budget_bytes", "evictions", "device")},
            volumes=volumes, join=self._join,
            history=list(self._history),  # cpu/s, gpu/s, p50, p95, cpu busy %, gpu busy %
        )
        self.payload = json.dumps(snapshot, separators=(",", ":")).encode()
        return snapshot

    async def run(self):
        while True:
            try:
                self.sample()
            except Exception:  # the dashboard must never take the server down
                logger.exception("Load sample failed")
            await asyncio.sleep(PERIOD)
