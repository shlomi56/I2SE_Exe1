"""Measure how many clients this machine can serve, and write the capacity report.

    python3 -m server.capacity [--out docs/capacity] [--quick] [--arbitrary-only | --report-only]

Starts a real server on a free port and raises the number of simulated phones
until the service level is missed, for each workload and slider speed.  Writes
``results.json`` (everything), ``steps.csv`` (one row per load step) and
``CAPACITY.md`` (the report).  Takes about ten minutes; close other programs.
``--arbitrary-only`` repeats just the check with planes placed in the 3D view
(two to six minutes) and keeps the other results.
"""

import argparse
import csv
import json
import math
import multiprocessing
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import psutil

from .drags import Finger
from .loadgen import LoadSpec, check_server, run_load
from .planes import MAX_SIDE

ROOT = Path(__file__).resolve().parent.parent
WORKLOADS = {"nearest only": 0.0, "80% nearest / 20% trilinear": 0.2, "trilinear only": 1.0}
MIXED = "80% nearest / 20% trilinear"
SPEEDS = (10, 30)              # slices per second and client
SLA_P95_MS = 100.0
SLA_DROPPED = 0.05
LINKS = {"1 Gbps": 1e9, "10 Gbps": 10e9}
SEGMENT = 1448                 # TCP payload bytes per full Ethernet packet
PACKET_OVERHEAD = 90           # preamble, Ethernet, IPv4 and TCP headers, checksum, gap
MAX_LATE_TICKS = 0.05


# ----------------------------------------------------------------------------- arithmetic
def sla_failures(result):
    """Why a step misses the service level; empty if it passes.

    Each mode must pass by itself: in a mixed load, the many fast nearest slices
    would otherwise hide a trilinear queue that no longer keeps up.
    """
    failures = []
    for mode, m in result["modes"].items():
        if m["p95"] is None or m["p95"] > SLA_P95_MS:
            failures.append(f"{mode} p95 {'-' if m['p95'] is None else round(m['p95'])} ms")
        if m["dropped"] > SLA_DROPPED:
            failures.append(f"{mode} dropped {m['dropped']:.0%}")
    if not result["modes"]:
        failures.append("no slices")
    if result["errors"] or result["timeouts"]:
        failures.append(f"{result['errors']} errors, {result['timeouts']} timeouts")
    return failures


def find_limit(passes, start, tolerance=0.04, grow=1.5):
    """Largest number of clients for which ``passes(n)`` holds, within ``tolerance``."""
    low, high, n = 0, None, max(1, start)
    while high is None or high - low > max(1, tolerance * low):
        if passes(n):
            low = n
        else:
            high = n
        if high is None:
            n = math.ceil(low * grow)
        elif low == 0:
            if high == 1:
                return 0
            n = high // 2
        else:
            n = (low + high) // 2
    return low


def wire_bytes(payload):
    """Bytes a slice occupies on Ethernet, including WebSocket, TCP/IP and Ethernet framing."""
    message = payload + (2 if payload < 126 else 4 if payload < 65536 else 10)
    return message + math.ceil(message / SEGMENT) * PACKET_OVERHEAD


def clients_per_link(bits_per_second, payload, fps):
    return int(bits_per_second / 8 / wire_bytes(payload) / fps)


# ----------------------------------------------------------------------------- memory
def _fill_store(pipe, nrrd_path, csv_path, budget, planes):
    """Child process: load copies of one volume until the store has to evict."""
    from src.volume_store import VolumeStore

    store = VolumeStore(budget)
    store.register("first", nrrd_path, csv_path, planes)
    with store.acquire("first") as hot:  # includes the one-time cost of starting the engines
        for mode in ("nearest", "trilinear"):
            hot.projector(mode).project(*hot.planes[0])
    del hot  # or this reference would keep the volume alive after its eviction

    def used():
        device = 0
        if store.device_name == "mps":
            import torch
            device = torch.mps.current_allocated_memory()
        host = sum(e.hot.volume.nbytes for e in store._entries.values() if e.hot is not None)
        return host + device

    copies = 0
    while store.stats()["evictions"] == 0:
        copies += 1
        store.register(f"copy{copies}", nrrd_path, csv_path, planes)
        store.preload([f"copy{copies}"])
    stats = store.stats()
    pipe.send(dict(resident=len(stats["volumes"]), accounted_bytes=stats["used_bytes"], measured_bytes=used(),
                   bytes_per_volume=store.size_of("first"), budget_bytes=budget))


def check_memory(nrrd_path, csv_path=None, budget=1e9, planes=None):
    """Fill a small budget for real, to check the size the store calculates."""
    context = multiprocessing.get_context("spawn")
    here, there = context.Pipe()
    process = context.Process(target=_fill_store, args=(
        there, str(nrrd_path), csv_path and str(csv_path), int(budget), planes))
    process.start()
    there.close()
    try:
        return here.recv()
    except EOFError:
        raise RuntimeError("the memory check failed") from None
    finally:
        process.join(timeout=30)


# ----------------------------------------------------------------------------- server under test
class ServerProcess:
    """A real ``python3 -m server`` on a free port."""

    def __init__(self, data_dir, max_clients=4000):
        from .__main__ import open_socket
        with open_socket("127.0.0.1", 0) as sock:
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}/"
        self._log = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            [sys.executable, "-m", "server", "--host", "127.0.0.1", "--port", str(port), "--data", str(data_dir),
             "--max-clients", str(max_clients), "--no-browser"], cwd=ROOT, stdout=self._log, stderr=subprocess.STDOUT)

    def __enter__(self):
        deadline = time.monotonic() + 60
        while True:
            try:
                self.data()["volumes"]
                return self
            except (OSError, KeyError):
                if self._process.poll() is not None or time.monotonic() > deadline:
                    self.__exit__()
                    raise RuntimeError(f"the server did not start:\n{self.log()}") from None
                time.sleep(0.2)

    def __exit__(self, *_):
        self._process.terminate()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def log(self):
        self._log.seek(0)
        return self._log.read().decode(errors="replace")

    def data(self):
        with urllib.request.urlopen(self.url + "dashboard/data", timeout=5) as reply:
            return json.load(reply)

    def cpu_seconds(self):
        times = psutil.Process(self._process.pid).cpu_times()
        return times.user + times.system


def measure(server, workload, fps, clients, seconds, phase, mode="preset"):
    """One load step: simulated phones plus the server's own busy figures."""
    settle, ramp = 1.0, 1.0
    cpu = []  # (time, server CPU seconds) at each second

    def on_second(second, connected, counts):
        cpu.append((time.monotonic(), server.cpu_seconds(), psutil.cpu_times()))

    spec = LoadSpec(url=server.url, clients=clients, fps=fps, trilinear_ratio=WORKLOADS[workload],
                    duration=seconds, ramp=ramp, mode=mode)
    result = run_load(spec, on_second, settle=settle)
    history = server.data()["history"][-(int(seconds) + 1):-1]
    begin, end = cpu[-int(seconds) - 1], cpu[-1]
    elapsed = end[0] - begin[0]
    idle = end[2].idle - begin[2].idle
    result.update(workload=workload, phase=phase, server_cores=round((end[1] - begin[1]) / elapsed, 2),
                  machine_busy=round(1 - idle / elapsed / psutil.cpu_count(), 3),
                  cpu_thread_busy=round(sum(row[4] for row in history) / len(history), 1),
                  gpu_thread_busy=round(sum(row[5] for row in history) / len(history), 1))
    result["failures"] = sla_failures(result)
    print(f"  {phase:7s} {clients:4d} clients  {result['delivered_per_s']:6.0f} slices/s  p95 {result['p95']} ms  "
          f"dropped {result['dropped']:.1%}  threads busy {result['cpu_thread_busy']:.0f}% / "
          f"{result['gpu_thread_busy']:.0f}%  {'; '.join(result['failures']) or 'ok'}", flush=True)
    time.sleep(0.5)
    return result


def sweep(server, workload, fps, step_seconds, confirm_seconds, mode="preset"):
    """Search for the limit, then hold it for longer; step down until it holds."""
    print(f"{workload}, {fps} slices/s per client, {mode} planes", flush=True)
    steps = []

    def passes(clients):
        steps.append(measure(server, workload, fps, clients, step_seconds, "search", mode))
        return not steps[-1]["failures"]

    limit = find_limit(passes, start=round((200 if workload == "trilinear only" else 900) / fps))
    while limit > 0:
        steps.append(measure(server, workload, fps, limit, confirm_seconds, "confirm", mode))
        if not steps[-1]["failures"]:
            break
        limit = min(limit - 1, int(limit * 0.96))
    held = steps[-1] if limit else None
    return dict(workload=workload, fps=fps, max_clients=limit, held=held,
                peak_per_s=max(s["delivered_per_s"] for s in steps), steps=steps)


def repeat_holds(server, workload, fps, limit, seconds, mode="preset", repeats=3):
    """Hold the limit again a few times, then lower loads, until one holds every time.

    Close to the limit a load may hold once and fail the next time.  Returns
    ``[{"clients", "failures"}, ...]`` for the report.
    """
    holds, clients = [], limit
    while clients > 0:
        failures = [measure(server, workload, fps, clients, seconds, "repeat", mode)["failures"] for _ in range(repeats)]
        holds += [dict(clients=clients, failures=f) for f in failures]
        if not any(failures):
            break
        clients = min(clients - 1, int(clients * 0.9))
    return holds


def mean_pixels(data_dir, volumes, fps):
    """Mean output pixels per slice, with the clients spread evenly over the volumes."""
    from src.pipeline import load_valid_planes

    from .app import preset_source
    from .planes import image_size, parse_points

    def area(plane):
        height, width = image_size(plane)
        return height * width

    preset, arbitrary = [], []
    for volume in volumes:
        source = preset_source(Path(data_dir) / f"{volume['id']}.nrrd")
        planes = source["planes"] if "planes" in source else load_valid_planes(source["csv_path"]).planes
        preset.append(sum(map(area, planes)) / len(planes))
        fingers = [Finger(volume, fps, MAX_SIDE, True, seed) for seed in range(40)]
        areas = []
        for finger in fingers:
            for _ in range(100):
                finger.advance()
                areas.append(area(parse_points(finger.points())))
        arbitrary.append(sum(areas) / len(areas))
    return dict(preset=round(sum(preset) / len(preset)), arbitrary=round(sum(arbitrary) / len(arbitrary)))


def check_arbitrary(data_dir, step_seconds, confirm_seconds):
    """The mixed load at the lower speed, with planes placed in the 3D view instead of preset slices.

    The repeats run on a fresh server, which still has to compile most working
    sizes (see ``src/projection_gpu.py``), like the server of a demo.
    """
    def failed_renders(server):
        return sum(lane["failed"] for lane in server.data()["lanes"].values())

    with ServerProcess(data_dir) as server:
        time.sleep(1)
        result = sweep(server, MIXED, SPEEDS[0], step_seconds, confirm_seconds, mode="arbitrary")
        failed = failed_renders(server)
        pixels = mean_pixels(data_dir, check_server(server.url), SPEEDS[0])
    with ServerProcess(data_dir) as server:
        time.sleep(1)
        repeats = repeat_holds(server, MIXED, SPEEDS[0], result["max_clients"], confirm_seconds, mode="arbitrary")
        failed += failed_renders(server)
    return dict(result, repeats=repeats, date=time.strftime("%Y-%m-%d"), step_seconds=step_seconds, confirm_seconds=confirm_seconds,
                failed_renders=failed, mean_pixels=pixels)


def _cpu_name():
    if sys.platform == "darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True).stdout.strip()
    return platform.processor() or platform.machine()


def run_all(data_dir, step_seconds, confirm_seconds):
    from .app import preset_source

    with ServerProcess(data_dir) as server:
        time.sleep(1)
        data = server.data()
        sweeps = [sweep(server, workload, fps, step_seconds, confirm_seconds)
                  for workload in WORKLOADS for fps in SPEEDS]
        failed = sum(lane["failed"] for lane in server.data()["lanes"].values())
    arbitrary = check_arbitrary(data_dir, step_seconds, confirm_seconds)
    print("Memory check", flush=True)
    checks = []
    largest = max(data["volumes"], key=lambda v: v["nbytes"])
    smallest = min(data["volumes"], key=lambda v: v["nbytes"])
    for volume in (smallest, largest):
        path = Path(data_dir) / f"{volume['id']}.nrrd"
        checks.append(dict(volume=volume["id"], shape=volume["shape"],
                           **check_memory(path, budget=1e9, **preset_source(path))))
    return dict(
        date=time.strftime("%Y-%m-%d"),
        machine=dict(cpu=_cpu_name(), cores=psutil.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                     system=f"{platform.system()} {platform.release()}", python=platform.python_version()),
        sla=dict(p95_ms=SLA_P95_MS, dropped=SLA_DROPPED),
        step_seconds=step_seconds, confirm_seconds=confirm_seconds,
        device=data["memory"]["device"], budget_bytes=data["memory"]["budget_bytes"],
        volumes=[{k: v[k] for k in ("id", "shape", "nbytes")} for v in data["volumes"]],
        memory_checks=checks, failed_renders=failed, sweeps=sweeps, arbitrary=arbitrary)


# ----------------------------------------------------------------------------- command line
def write_steps(results, path):
    columns = ["workload", "fps", "phase", "clients", "offered_per_s", "delivered_per_s", "p50", "p95", "p99", "dropped",
               "mean_payload_bytes", "cpu_thread_busy", "gpu_thread_busy", "server_cores", "machine_busy", "late_ticks",
               "errors", "timeouts", "failures"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore")
        writer.writeheader()
        for one in [*results["sweeps"], *([results["arbitrary"]] if "arbitrary" in results else [])]:
            suffix = ", arbitrary planes" if one is results.get("arbitrary") else ""
            for step in one["steps"]:
                writer.writerow(dict(step, workload=one["workload"] + suffix, fps=one["fps"], clients=step["spec"]["clients"],
                                     failures="; ".join(step["failures"])))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m server.capacity", description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=str(ROOT / "data"), help="folder with .nrrd and .csv files")
    parser.add_argument("--out", default=str(ROOT / "docs" / "capacity"))
    parser.add_argument("--quick", action="store_true", help="short steps: a rough answer")
    parser.add_argument("--arbitrary-only", action="store_true",
                        help="measure only planes placed in the 3D view and add them to results.json")
    parser.add_argument("--report-only", action="store_true", help="rewrite the report from results.json")
    args = parser.parse_args(argv)
    out = Path(args.out)
    seconds = (2, 3) if args.quick else (4, 12)
    if args.report_only or args.arbitrary_only:
        results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    if args.report_only:
        pass
    else:
        try:
            if args.arbitrary_only:
                results["arbitrary"] = check_arbitrary(args.data, *seconds)
            else:
                results = run_all(args.data, *seconds)
        except (ConnectionError, RuntimeError) as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        write_steps(results, out / "steps.csv")
    from .capacity_report import render_report
    (out / "CAPACITY.md").write_text(render_report(results), encoding="utf-8")
    print(f"Report: {out / 'CAPACITY.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
