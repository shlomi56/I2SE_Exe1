"""Tests for the load generator and the capacity report."""

import asyncio
import json
import multiprocessing
import os
import signal
import struct
import subprocess
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path

import nrrd
import numpy as np
import pytest

for _module in ("fastapi", "uvicorn", "websockets", "segno", "psutil"):
    pytest.importorskip(_module)

import websockets  # noqa: E402

from server import capacity, loadgen  # noqa: E402
from server.capacity_report import MIXED, render_report  # noqa: E402
from server.drags import DRAGS_PER_PRESET, MARGIN, Finger  # noqa: E402
from server.loadgen import Counts, LoadSpec, SimulatedPhone, client_profile, run_load, summarize  # noqa: E402
from server.planes import parse_points  # noqa: E402
from src.projection_gpu import select_device  # noqa: E402
from test_server import NAMES, live, store, volumes  # noqa: E402,F401  (fixtures: a real server on small volumes)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def plain_main_module(monkeypatch):
    """New processes import the parent's main module, and Streamlit's AppTest leaves app.py there."""
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))


# =========================================================================== setting up the load
@pytest.mark.parametrize("url", ["http://10.0.0.7:8000/", "10.0.0.7:8000", "http://10.0.0.7:8000/dashboard",
                                 "ws://10.0.0.7:8000/ws"])
def test_any_address_the_server_prints_is_accepted(url):
    assert loadgen.websocket_url(url) == "ws://10.0.0.7:8000/ws"


@pytest.mark.parametrize("ratio", [0, 0.2, 0.29, 0.5, 1])
def test_clients_are_spread_over_volumes_and_modes(ratio):
    for clients in (5, 37, 100):
        profiles = [client_profile(n, 5, ratio) for n in range(clients)]
        per_volume = Counter(volume for volume, _ in profiles)
        assert len(per_volume) == 5 and max(per_volume.values()) - min(per_volume.values()) <= 1
        assert abs(sum(mode == "trilinear" for _, mode in profiles) - ratio * clients) < 1
    if ratio:  # the slow mode must not hit a single volume only
        assert len({volume for volume, mode in profiles if mode == "trilinear"}) == 5


@pytest.mark.parametrize("arguments", [
    ["--clients", "0"], ["--fps", "0"], ["--fps", "nan"], ["--trilinear-ratio", "1.1"], ["--duration", "0"],
    ["--duration", "inf"], ["--ramp", "-1"], ["--url", "ftp://host/"], ["--url", ""], ["--mode", "random"],
])
def test_bad_arguments_are_rejected(arguments):
    with pytest.raises(SystemExit) as error:
        loadgen.parse_args(arguments)
    assert error.value.code == 2


def test_ramp_flag_works_with_and_without_a_number():
    assert [loadgen.parse_args(a).ramp for a in ([], ["--ramp"], ["--ramp", "7"])] == [0, 20, 7]


def test_preset_slices_are_the_default():
    assert loadgen.parse_args([]).mode == LoadSpec().mode == "preset"
    assert loadgen.parse_args(["--mode", "arbitrary"]).mode == "arbitrary"


# =========================================================================== dragging the 3D plane
@pytest.mark.parametrize("shape, orientation", [([256, 256, 130], "PIR"), ([500, 500, 500], "LPS"),
                                                ([900, 40, 12], "RAS")])
def test_every_simulated_drag_sends_a_valid_plane(shape, orientation):
    volume, counts, seen = dict(shape=shape, orientation=list(orientation)), Counter(), set()
    reach = max(shape) * (1 + MARGIN) * 2
    for seed in range(20):
        finger = Finger(volume, 10, 1024, True, seed)
        for _ in range(10 * DRAGS_PER_PRESET * 2):   # through at least one new preset
            finger.advance()
            points = finger.points()
            parse_points(points)   # raises ValueError unless the server accepts it
            assert all(abs(x) < reach for p in points for x in p)
            counts[len(points)] += 1
            seen.add(json.dumps(points))
    assert min(counts[3], counts[4]) > 0.2 * sum(counts.values()) and len(seen) > 0.8 * sum(counts.values())


def test_drags_are_smooth_repeatable_with_a_seed_and_different_without():
    volume = dict(shape=[256, 256, 130], orientation=["P", "I", "R"])

    def path(seed=None):
        finger, points = Finger(volume, 100, 1024, True, seed), []
        for _ in range(50):
            finger.advance()
            points.append(finger.points())
        return points

    assert path(1) == path(1) != path(2) and path() != path()


def test_unreachable_server_is_reported(capsys):
    assert loadgen.main(["--url", "127.0.0.1:9"]) == 1
    assert "no slice server at 127.0.0.1:9" in capsys.readouterr().err


# =========================================================================== counting
def test_summary():
    counts = Counts()
    counts.modes["nearest"].update(offered=100, dropped=10, latencies=[float(v) for v in range(1, 91)])
    counts.modes["trilinear"].update(offered=20, dropped=0, latencies=[200.0] * 20)
    counts.sizes["a", "nearest"], counts.sizes["a", "trilinear"] = [90, 900_000], [20, 100_000]
    summary = summarize(counts, 2)
    assert (summary["offered_per_s"], summary["delivered_per_s"], summary["dropped"]) == (60, 55, round(10 / 120, 4))
    assert summary["modes"]["nearest"]["p50"] == 45.5 and summary["modes"]["trilinear"]["p95"] == 200
    assert summary["mean_payload_bytes"] == round(1_000_000 / 110, 1)
    assert summarize(Counts(), 1)["p95"] is None

    merged = Counts()
    for _ in range(2):
        merged.merge(counts.export())
    twice = summarize(merged, 4)
    for key in ("offered_per_s", "delivered_per_s", "dropped", "mean_payload_bytes"):
        assert twice[key] == summary[key]
    assert [p["frames"] for p in twice["payloads"]] == [180, 40]


def _run_phone(answer, fps, seconds):
    """One simulated phone against a fake server; returns (counts, received requests)."""
    requests = []

    async def handler(ws):
        await ws.send(json.dumps(dict(volumes=[dict(id="v", planes=10)])))
        async for text in ws:
            requests.append(json.loads(text))
            await answer(ws, requests[-1])

    async def scenario():
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            buckets = defaultdict(Counts)
            phone = SimulatedPhone(0, LoadSpec(url=f"127.0.0.1:{port}", clients=1, fps=fps, trilinear_ratio=0),
                                   buckets, time.monotonic())
            task = asyncio.create_task(phone.run())
            await asyncio.sleep(seconds)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            total = Counts()
            for bucket in buckets.values():
                total.merge(bucket.export())
            return total

    return asyncio.run(scenario()), requests


def test_slow_server_means_dropped_positions_not_a_backlog():
    in_flight = []

    async def answer(ws, request):
        in_flight.append(request["seq"])
        await asyncio.sleep(0.1)
        await ws.send(struct.pack("<If", request["seq"], 100) + b"jpeg")

    counts, requests = _run_phone(answer, fps=50, seconds=1.5)
    nearest = counts.modes["nearest"]
    assert 8 <= len(nearest["latencies"]) <= 15 and min(nearest["latencies"]) >= 99
    assert 0.7 < nearest["dropped"] / nearest["offered"] < 0.9  # about 5 positions per answer, 1 shown
    assert counts.sizes["v", "nearest"][1] == 12 * len(nearest["latencies"])
    assert "rtt" not in requests[0] and all(r["rtt"] >= 99 for r in requests[1:])  # feeds the dashboard
    assert all(0 <= r["index"] < 10 for r in requests)
    assert not counts.errors and not counts.timeouts


def test_lost_answers_time_out(monkeypatch):
    monkeypatch.setattr(loadgen, "REPLY_TIMEOUT", 0.2)

    async def silence(ws, request):
        pass

    counts, requests = _run_phone(silence, fps=20, seconds=1.0)
    assert counts.timeouts >= 2 and len(requests) >= 3


def test_cut_connections_are_counted_and_reopened(monkeypatch):
    monkeypatch.setattr(loadgen, "RECONNECT_DELAY", 0.05)

    async def hang_up(ws, request):
        await ws.close()

    counts, requests = _run_phone(hang_up, fps=50, seconds=1.0)
    assert counts.errors >= 2 and len(requests) >= 2


# =========================================================================== against a real server
def test_load_run_matches_the_server(live):  # noqa: F811
    port, app = live
    before = app.state.scheduler.stats()["lanes"]
    connected, delivered = [], []

    def on_second(second, alive, counts):
        connected.append(alive)
        delivered.append(sum(len(m["latencies"]) for m in counts.modes.values()))

    start = time.monotonic()
    result = run_load(LoadSpec(url=f"http://127.0.0.1:{port}/", clients=20, fps=20, trilinear_ratio=0.25,
                               duration=2, ramp=2, processes=2), on_second)
    assert time.monotonic() - start < 9  # the workers' clocks agree on when to start
    assert 0 < connected[0] < connected[2] == 20 == result["connected"]  # they join one by one
    assert result["processes"] == 2 and result["errors"] == result["timeouts"] == 0
    assert 380 <= result["offered_per_s"] <= 420
    assert result["delivered_per_s"] >= 0.8 * result["offered_per_s"]
    assert {p["volume"] for p in result["payloads"]} == set(NAMES)
    share = result["modes"]["trilinear"]["offered_per_s"] / result["offered_per_s"]
    assert share == pytest.approx(0.25, abs=0.02)
    after = app.state.scheduler.stats()["lanes"]
    rendered = sum(after[lane]["completed"] - before[lane]["completed"] for lane in after)
    assert 0 <= rendered - sum(delivered) <= 60  # only the moments around the end are not counted
    assert not multiprocessing.active_children()


def test_arbitrary_planes_run_against_the_server(live):  # noqa: F811
    port, _ = live
    result = run_load(LoadSpec(url=f"http://127.0.0.1:{port}/", clients=10, fps=10, trilinear_ratio=0.5, duration=2,
                               processes=1, mode="arbitrary"))
    assert result["errors"] == result["timeouts"] == 0 and result["connected"] == 10
    assert result["modes"]["nearest"]["delivered_per_s"] > 0 and result["modes"]["trilinear"]["delivered_per_s"] > 0


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_ctrl_c_stops_all_processes_and_prints_the_summary(live, tmp_path):  # noqa: F811
    port, app = live
    process = subprocess.Popen(
        [sys.executable, "-u", "-m", "server.loadgen", "--url", f"127.0.0.1:{port}", "--clients", "6", "--fps", "10",
         "--duration", "60", "--processes", "2", "--json", str(tmp_path / "out.json")],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        lines = [process.stdout.readline() for _ in range(4)]
        os.killpg(process.pid, signal.SIGINT)  # like Ctrl+C in a terminal
        rest = process.communicate(timeout=15)[0]
    finally:
        process.kill()
    assert "clients    6" in lines[-1]
    assert process.returncode == 0 and "At full load:" in rest and "Traceback" not in rest
    assert json.loads((tmp_path / "out.json").read_text())["interrupted"] is True
    deadline = time.monotonic() + 10
    while app.state.clients:
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.mark.skipif(os.name == "nt", reason="POSIX limits")
def test_file_limit_is_raised_for_many_clients():
    code = ("import resource as r; r.setrlimit(r.RLIMIT_NOFILE, (256, r.getrlimit(r.RLIMIT_NOFILE)[1]));"
            "from server.network import raise_file_limit; raise_file_limit(1000);"
            "print(r.getrlimit(r.RLIMIT_NOFILE)[0])")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout == "1000\n"


# =========================================================================== capacity
def _step(clients, failures=(), workload=MIXED, p95=20.0, dropped=0.0):
    mode = dict(offered_per_s=100, delivered_per_s=100, dropped=dropped, p50=5.0, p95=p95, p99=30.0)
    return dict(mode, spec=dict(clients=clients), workload=workload, phase="search", failures=list(failures),
                modes=dict(nearest=mode, trilinear=dict(mode)), errors=0, timeouts=0, late_ticks=0.0, machine_busy=0.4,
                cpu_thread_busy=90.0, gpu_thread_busy=50.0, server_cores=2.0, mean_payload_bytes=10_000,
                payloads=[dict(volume=v, mode=m, frames=10, mean_bytes=size) for v, size in
                          (("small", 8_000), ("large", 32_000)) for m in ("nearest", "trilinear")])


def test_service_level_is_checked_per_mode():
    assert capacity.sla_failures(_step(10)) == []
    slow = _step(10)
    slow["modes"]["trilinear"]["p95"] = 101  # hidden in the overall percentile
    assert capacity.sla_failures(slow) == ["trilinear p95 101 ms"]
    dropping = _step(10)
    dropping["modes"]["nearest"]["dropped"] = 0.06
    assert capacity.sla_failures(dropping) == ["nearest dropped 6%"]
    assert capacity.sla_failures(dict(_step(10), timeouts=1)) == ["0 errors, 1 timeouts"]
    assert capacity.sla_failures(dict(_step(10), modes={})) == ["no slices"]


@pytest.mark.parametrize("start", [1, 20, 90])
def test_limit_search(start):
    for limit in (0, 1, 2, 7, 60, 181, 900):
        tried = []
        found = capacity.find_limit(lambda n: tried.append(n) or n <= limit, start)
        assert found <= limit and limit - found <= max(1, 0.04 * limit) and len(tried) <= 25


def _fake_measure(holds):
    """``capacity.measure`` with the outcome of each hold given by ``holds(clients, number of the hold)``."""
    seen = []

    def measure(server, workload, fps, clients, seconds, phase, mode):
        seen.append(clients)
        return dict(failures=[] if holds(clients, len(seen)) else ["late"])
    return measure


def test_repeats_step_down_until_a_load_always_holds(monkeypatch):
    monkeypatch.setattr(capacity, "measure", _fake_measure(lambda clients, n: clients <= 150 or n == 1))
    holds = capacity.repeat_holds(None, MIXED, 10, 168, 12)
    assert [h["clients"] for h in holds] == [168] * 3 + [151] * 3 + [135] * 3
    assert [bool(h["failures"]) for h in holds] == [False, True, True] + [True] * 3 + [False] * 3
    assert capacity.repeat_holds(None, MIXED, 10, 0, 12) == []


def test_link_capacity():
    # 10,000 bytes + 4 bytes WebSocket header = 7 packets with 90 bytes of framing each
    assert capacity.wire_bytes(10_000) == 10_004 + 7 * 90
    assert capacity.clients_per_link(1e9, 10_000, 10) == int(125e6 / 10_634 / 10)


def test_report_contains_the_measured_numbers(tmp_path):
    sweeps = [dict(workload=w, fps=fps, max_clients=n, held=_step(n) if n else None, peak_per_s=1900,
                   steps=[_step(n + 5, ["nearest p95 120 ms"]), _step(max(n, 1))])
              for w in capacity.WORKLOADS for fps, n in ((10, 150), (30, 0 if w == "trilinear only" else 50))]
    results = dict(
        date="2026-01-01", machine=dict(cpu="Test CPU", cores=8, ram_bytes=16 * 2**30, system="x", python="3"),
        sla=dict(p95_ms=100.0, dropped=0.05), step_seconds=4, confirm_seconds=12, device="mps", budget_bytes=8e9,
        volumes=[dict(id="small", shape=[10, 10, 10], nbytes=20e6), dict(id="large", shape=[50, 50, 50], nbytes=250e6)],
        memory_checks=[dict(resident=4, shape=[50, 50, 50], measured_bytes=1.01e9, accounted_bytes=1e9)],
        failed_renders=0, sweeps=sweeps)
    report = render_report(results)
    link = capacity.clients_per_link(1e9, 20_000, 10)  # mean of both volumes
    assert f"| Clients, nearest only, 10 slices/s each | **150** | {link:,} |" in report
    assert "| 10×10×10 | 20.0 MB | **400** |" in report and "| 50×50×50 | 250.0 MB | **32** |" in report
    assert "conservative lower bounds" in report and "**105 clients**" in report
    assert "nearest p95 120 ms" in report
    capacity.write_steps(results, tmp_path / "steps.csv")
    assert len((tmp_path / "steps.csv").read_text().splitlines()) == 1 + 2 * len(sweeps)

    assert "3D view:" not in report   # only if it was measured
    results["arbitrary"] = dict(workload=MIXED, fps=10, max_clients=77, held=_step(77), date="2026-01-02",
                                mean_pixels=dict(preset=100_000, arbitrary=50_000),
                                steps=[_step(80, ["trilinear p95 130 ms"]), _step(77)])
    report = render_report(results)
    assert "**77 clients**" in report and "mean JPEG 10.0 KB" in report and "trilinear p95 130 ms" in report
    assert f"| Clients, nearest only, 10 slices/s each | **150** | {link:,} |" in report   # the table is unchanged
    assert "This is the edge" not in report
    results["arbitrary"]["repeats"] = [dict(clients=n, failures=f) for n, f in
                                       ((77, []), (77, ["trilinear p95 105 ms"]), (70, []), (60, []))]
    assert "1 of 2 repeats at 77 clients held, and every one at up to **70** did" in render_report(results)
    capacity.write_steps(results, tmp_path / "steps.csv")
    rows = (tmp_path / "steps.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * len(sweeps) + 2 and sum("arbitrary planes" in row for row in rows) == 2


def test_memory_check_agrees_with_the_store(tmp_path):
    # A few MB each: PyTorch pools smaller buffers, which hides their real size.
    nrrd.write(str(tmp_path / "v.nrrd"), np.zeros((200, 200, 100), dtype=np.uint8))
    (tmp_path / "v.csv").write_text("2,2,5,2,150,5,150,2,5,150,150,5\n", encoding="utf-8")
    check = capacity.check_memory(tmp_path / "v.nrrd", tmp_path / "v.csv", 50_000_000)
    assert check["resident"] == 50_000_000 // check["bytes_per_volume"] >= 5
    if select_device("auto") == "mps":  # the evicted volume must really be gone
        assert check["measured_bytes"] == pytest.approx(check["accounted_bytes"], rel=0.02)
