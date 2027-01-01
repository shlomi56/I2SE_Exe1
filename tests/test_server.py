"""Tests for the multi-client server: scheduler, QR address and live WebSockets."""

import asyncio
import contextlib
import json
import struct
import threading
import time
import types
import urllib.error
import urllib.request
import webbrowser

import cv2
import nrrd
import numpy as np
import pytest

for _module in ("fastapi", "uvicorn", "websockets", "segno", "psutil"):
    pytest.importorskip(_module)

import uvicorn  # noqa: E402
import websockets  # noqa: E402

from server import __main__ as cli  # noqa: E402
from server import capacity, network  # noqa: E402
from server.app import create_app, parse_request, preload, register_samples  # noqa: E402
from server.metrics import LATENCY_SAMPLES, LoadMonitor  # noqa: E402
from server.planes import axial_planes  # noqa: E402
from server.scheduler import RenderScheduler, SliceRequest, encode_jpeg  # noqa: E402
from src.geometry import validate_plane_geometry  # noqa: E402
from src.volume_store import VolumeStore  # noqa: E402

NAMES = ["v0", "v1", "v2", "v3"]
PLANES = 6


def brightness(volume, index):
    """Every slice of the synthetic volumes has its own grey level."""
    return 20 + 50 * volume + 7 * index


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    for v, name in enumerate(NAMES):
        volume = np.zeros((40, 40, PLANES * 3), dtype=np.uint8)
        for i in range(PLANES):
            volume[:, :, 3 * i: 3 * i + 3] = brightness(v, i)
        nrrd.write(str(folder / f"{name}.nrrd"), volume)
        (folder / f"{name}.csv").write_text(
            "".join(f"2,2,{z},2,34,{z},34,2,{z},34,34,{z}\n" for z in range(1, PLANES * 3, 3)), encoding="utf-8")
    (folder / "broken.nrrd").write_bytes(b"not an nrrd file")
    (folder / "broken.csv").write_text("", encoding="utf-8")
    nrrd.write(str(folder / "no_planes.nrrd"), np.zeros((4, 4, 4), dtype=np.uint8))
    (folder / "no_planes.csv").write_text("1,2,3,4,5\n", encoding="utf-8")
    store = VolumeStore(10**8)
    register_samples(store, folder)
    return store


@pytest.fixture(scope="module")
def volumes(store):
    return preload(store)


# =========================================================================== start-up
def test_preload_loads_everything_usable_and_skips_the_rest(store, volumes):
    assert [v["id"] for v in volumes] == NAMES
    assert all(v["planes"] == PLANES and v["shape"] == [40, 40, 18] for v in volumes)
    assert set(NAMES) <= {v["id"] for v in store.stats()["volumes"]}


# Head-first: voxel axis 2 runs from inferior to superior.  Like MRHead: voxel axis 1 runs downwards.
@pytest.mark.parametrize("header, axis, size", [
    ({}, 2, (23, 29)),
    ({"space": "left-posterior-superior", "space directions": [[0, 1, 0], [0, 0, -1], [-1.3, 0, 0]]}, 1, (29, 17)),
])
def test_volume_without_csv_gets_an_axial_sweep(tmp_path, caplog, header, axis, size):
    shape = (30, 24, 18)
    layers = np.arange(shape[axis], dtype=np.uint8) * 8 + 20
    data = np.broadcast_to(layers.reshape([-1 if i == axis else 1 for i in range(3)]), shape).copy()
    data.flat[0], data.flat[-1] = 0, 255  # full range, so loading does not rescale the grey levels
    nrrd.write(str(tmp_path / "scan.nrrd"), data, header)
    nrrd.write(str(tmp_path / "colour.nrrd"), np.zeros((3, 8, 8, 8), dtype=np.uint8))
    nrrd.write(str(tmp_path / "flat.nrrd"), np.zeros((1, 8, 8), dtype=np.uint8))
    store = VolumeStore(10**8)
    register_samples(store, tmp_path)
    volumes = preload(store)
    assert [(v["id"], v["planes"], v["shape"]) for v in volumes] == [("scan", shape[axis], list(shape))]
    assert "scan.nrrd has no scan.csv" in caplog.text
    assert "colour.nrrd: not a 3D" in caplog.text and "flat.nrrd: too thin" in caplog.text

    with store.acquire("scan") as hot:
        assert all(validate_plane_geometry(*plane) for plane in hot.planes)
        for mode in ("nearest", "trilinear"):
            for layer, plane in enumerate(hot.planes):  # the whole layer, and nothing but this layer
                image = hot.projector(mode).project(*plane)
                assert image.shape == size
                assert abs(np.median(image) - layers[layer]) <= 1 and np.count_nonzero(image) >= image.size - 1

    async def client(port):
        async with _connect(port) as ws:
            hello = json.loads(await ws.recv())
            assert hello["volumes"][0]["planes"] == shape[axis]
            corner = [[2, 2, 9], [2, 20, 9], [20, 2, 9]]
            for seq, cut in enumerate([dict(index=shape[axis] - 1), dict(points=corner)]):
                await ws.send(json.dumps(dict(seq=seq, volume="scan", mode="nearest", **cut)))
                assert _decode(await ws.recv())[0] == seq

    with serve(store, volumes) as (port, _):
        asyncio.run(client(port))


def test_generated_sweep_matches_the_axial_view_of_the_page():
    header = {"sizes": [30, 24, 18]}  # left, posterior, superior
    for flip, columns in ((True, [29, 0]), (False, [0, 29])):  # b and c along the left axis
        a1, a2, b, c = axial_planes(header, flip)[5]
        assert [b[0], c[0]] == columns and [a1[0], a2[0]] == columns
        assert a1[1] == a2[1] == 0 and b[1] == c[1] == 23  # front of the patient at the top
        assert {p[2] for p in (a1, a2, b, c)} == {5}


def test_preload_without_volumes_fails_clearly():
    with pytest.raises(RuntimeError, match="No volume"):
        preload(VolumeStore(10**6))


def test_cli_reports_a_busy_port_and_an_empty_folder(tmp_path, capsys):
    with cli.open_socket("127.0.0.1", 0) as busy:
        busy.listen()
        assert cli.main(["--host", "127.0.0.1", "--port", str(busy.getsockname()[1]), "--no-browser"]) == 1
    assert "cannot listen" in capsys.readouterr().err
    assert cli.main(["--host", "127.0.0.1", "--port", "0", "--data", str(tmp_path), "--no-browser"]) == 1
    assert "No volume could be loaded" in capsys.readouterr().err


class _Stream:
    def __init__(self, tty):
        self.isatty = lambda: tty


@pytest.mark.parametrize(
    "flags, stdin, stdout, expected",
    [
        ([], _Stream(True), _Stream(True), True),
        (["--no-browser"], _Stream(True), _Stream(True), False),
        ([], _Stream(True), _Stream(False), False),  # output goes to a file or a pipe
        ([], _Stream(False), _Stream(True), False),
        ([], None, _Stream(True), False),            # started without standard input
    ],
)
def test_browser_only_opens_for_a_person_at_a_terminal(monkeypatch, flags, stdin, stdout, expected):
    args = cli.parse_args(flags)
    with monkeypatch.context() as m:
        m.setattr(cli.sys, "stdin", stdin)
        m.setattr(cli.sys, "stdout", stdout)
        wanted = cli.wants_browser(args)
    assert wanted is expected


@pytest.mark.parametrize("flags, terminal, opens", [([], True, True), (["--no-browser"], True, False),
                                                     ([], False, False)])
def test_dashboard_opens_once_the_server_answers(tmp_path, monkeypatch, capsys, flags, terminal, opens):
    nrrd.write(str(tmp_path / "small.nrrd"), np.zeros((8, 8, 8), dtype=np.uint8))
    opened, done = [], threading.Event()

    def fake_open(url):
        try:
            with urllib.request.urlopen(url, timeout=10) as reply:
                opened.append((url, reply.status))
        except OSError as err:
            opened.append((url, err))
        done.set()
        return True

    async def main_loop(self):
        """Run until the page was opened, or long enough to notice an unwanted tab."""
        deadline = time.monotonic() + (15 if opens else 0.5)
        while not done.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

    monkeypatch.setattr(webbrowser, "open", fake_open)
    monkeypatch.setattr(uvicorn.Server, "main_loop", main_loop)
    for stream in (cli.sys.stdin, cli.sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: terminal, raising=False)
    assert cli.main(["--host", "127.0.0.1", "--port", "0", "--data", str(tmp_path), *flags]) == 0
    printed = [line.split()[-1] for line in capsys.readouterr().out.splitlines() if line.startswith("Dashboard:")]
    assert len(printed) == 1 and printed[0].endswith("/dashboard")  # shown in every case
    assert opened == ([(printed[0], 200)] if opens else [])


@pytest.mark.parametrize("error", [None, webbrowser.Error("no browser")])
def test_a_missing_browser_is_only_reported(monkeypatch, capsys, error):
    def fail(url):
        if error:
            raise error
        return False

    monkeypatch.setattr(webbrowser, "open", fail)
    cli.open_browser("http://127.0.0.1:8000/dashboard")
    for thread in threading.enumerate():
        if thread.name == "open-browser":
            thread.join(timeout=10)
    assert "Open http://127.0.0.1:8000/dashboard yourself" in capsys.readouterr().err


def test_capacity_sweep_never_opens_a_browser(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(capacity.subprocess, "Popen", lambda command, **_: commands.append(command))
    capacity.ServerProcess(tmp_path)
    assert "--no-browser" in commands[0]


# =========================================================================== QR address
@pytest.mark.parametrize(
    "interfaces, route, expected",
    [
        ([("lo0", "127.0.0.1"), ("en0", "192.168.1.5")], "192.168.1.5", ["192.168.1.5"]),
        ([("lo0", "127.0.0.1")], None, []),
        ([("lo0", "127.0.0.1")], "127.0.0.1", []),
        ([("en0", "169.254.3.4"), ("en5", "10.0.0.7")], None, ["10.0.0.7"]),          # no DHCP on en0
        ([("utun4", "10.8.0.2"), ("en0", "192.168.8.20")], "10.8.0.2", ["192.168.8.20"]),  # VPN is up
        ([("en0", "132.70.1.9"), ("bridge100", "192.168.2.1")], None, ["192.168.2.1", "132.70.1.9"]),  # hotspot
        ([("en0", "192.168.1.5"), ("en5", "192.168.8.20")], "192.168.8.20", ["192.168.8.20", "192.168.1.5"]),
    ],
)
def test_lan_address_choice(interfaces, route, expected):
    assert network.lan_addresses(interfaces, route) == expected


def test_join_url_is_never_loopback(monkeypatch):
    monkeypatch.setattr(network, "lan_addresses", lambda: ["192.168.8.20"])
    assert network.join_url("0.0.0.0", 8000) == "http://192.168.8.20:8000/"
    assert network.join_url("10.0.0.7", 9000) == "http://10.0.0.7:9000/"
    assert network.join_url("127.0.0.1", 8000) is None
    assert network.join_url("localhost", 8000) is None
    monkeypatch.setattr(network, "lan_addresses", lambda: [])
    assert network.join_url("0.0.0.0", 8000) is None


# =========================================================================== scheduler
class _Blocker:
    """Holds up a scheduler's store so that requests pile up in the queue."""

    def __init__(self, store):
        self._store, self.entered, self.release = store, threading.Event(), threading.Event()
        self.order = []

    def acquire(self, volume_id):
        self.order.append(volume_id)
        self.entered.set()
        assert self.release.wait(10)
        return self._store.acquire(volume_id)


@pytest.fixture
def blocked(store, volumes):
    blocker = _Blocker(store)
    scheduler = RenderScheduler(blocker)
    scheduler.start()
    yield scheduler, blocker
    blocker.release.set()
    scheduler.stop()


def _wait_for(condition, seconds=10):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_newest_request_wins_and_keeps_its_place(blocked):
    scheduler, blocker = blocked
    results = []

    def submit(client, seq, volume, mode="nearest"):
        scheduler.submit(SliceRequest(client, seq, volume, 0, mode, results.append))

    submit(0, 0, "v0")
    assert blocker.entered.wait(10)  # client 0 occupies the CPU lane
    submit(1, 0, "v1")
    submit(2, 0, "v2")
    for seq in range(1, 50):
        submit(1, seq, "v3")  # client 1 scrubs fast
    assert scheduler.stats()["lanes"]["cpu"]["waiting"] == 2
    blocker.release.set()
    _wait_for(lambda: len(results) == 3)
    assert [(r.request.client_id, r.request.seq) for r in results] == [(0, 0), (1, 49), (2, 0)]
    assert scheduler.stats()["superseded"] == 49


def test_switching_mode_replaces_the_request_in_the_other_lane(blocked):
    scheduler, blocker = blocked
    results = []
    scheduler.submit(SliceRequest(0, 0, "v0", 0, "nearest", results.append))
    assert blocker.entered.wait(10)
    scheduler.submit(SliceRequest(1, 1, "v1", 0, "nearest", results.append))
    scheduler.submit(SliceRequest(1, 2, "v1", 0, "trilinear", results.append))
    assert scheduler.stats()["lanes"]["cpu"]["waiting"] == 0
    blocker.release.set()
    _wait_for(lambda: len(results) == 2)
    assert {r.request.seq for r in results} == {0, 2}


def test_cancelled_client_is_not_rendered(blocked):
    scheduler, blocker = blocked
    results = []
    for client in (0, 1, 2):
        scheduler.submit(SliceRequest(client, 0, "v0", 0, "nearest", results.append))
    assert blocker.entered.wait(10)
    scheduler.cancel(1)
    blocker.release.set()
    _wait_for(lambda: len(results) == 2)
    assert [r.request.client_id for r in results] == [0, 2]


@pytest.mark.parametrize("limit, batches", [(10**9, 3), (2 * 32 * 32, 5)])
def test_gpu_lane_batches_one_volume_up_to_the_limit(store, volumes, limit, batches):
    blocker = _Blocker(store)
    scheduler = RenderScheduler(blocker, max_batch_pixels=limit)
    scheduler.start()
    results = []
    scheduler.submit(SliceRequest(99, 0, "v3", 0, "trilinear", results.append))
    assert blocker.entered.wait(10)
    for client in range(6):  # v0 and v1 alternate; three clients each
        scheduler.submit(SliceRequest(client, 0, NAMES[client % 2], client, "trilinear", results.append))
    blocker.release.set()
    _wait_for(lambda: len(results) == 7)
    assert scheduler.stats()["lanes"]["gpu"]["batches"] == batches
    for r in results[1:]:
        image = cv2.imdecode(np.frombuffer(r.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert abs(float(image.mean()) - brightness(r.request.client_id % 2, r.request.index)) < 3
    scheduler.stop()


def test_failed_render_is_reported_and_the_lane_survives(store, volumes):
    scheduler = RenderScheduler(store)
    scheduler.start()
    results = []
    scheduler.submit(SliceRequest(0, 0, "v0", 999, "nearest", results.append))
    _wait_for(lambda: results)
    assert "render failed" in results[0].error
    scheduler.submit(SliceRequest(0, 1, "v0", 0, "nearest", results.append))
    _wait_for(lambda: len(results) == 2)
    assert results[1].jpeg and scheduler.stats()["lanes"]["cpu"]["failed"] == 1
    scheduler.stop()


def test_jpeg_is_mirrored_like_the_video_export():
    frame = np.zeros((32, 32), dtype=np.float32)
    frame[:, :16] = 255
    for flip in (True, False):
        image = cv2.imdecode(np.frombuffer(encode_jpeg(frame, flip=flip), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert bool(image[:, 0].mean() > 200) == (not flip)


# =========================================================================== messages
@pytest.mark.parametrize(
    "text",
    [
        "", "nope", "[]", "7", "{}", "[" * 900,
        '{"seq":1,"volume":"v0","index":6,"mode":"nearest"}',
        '{"seq":1,"volume":"v0","index":-1,"mode":"nearest"}',
        '{"seq":1,"volume":"v0","index":1.5,"mode":"nearest"}',
        '{"seq":1,"volume":"v0","index":true,"mode":"nearest"}',
        '{"seq":-1,"volume":"v0","index":0,"mode":"nearest"}',
        '{"seq":4294967296,"volume":"v0","index":0,"mode":"nearest"}',
        '{"seq":1,"volume":"../v0","index":0,"mode":"nearest"}',
        '{"seq":1,"volume":["v0"],"index":0,"mode":"nearest"}',
        '{"seq":1,"volume":"v0","index":0,"mode":"cubic"}',
        '{"seq":1,"volume":"v0","index":0,"mode":[]}',
        '{"seq":1,"volume":"v0","index":0,"mode":"nearest","rtt":-1}',
        '{"seq":1,"volume":"v0","index":0,"mode":"nearest","rtt":"5"}',
        '{"seq":1,"volume":"v0","index":0,"mode":"nearest","rtt":true}',
        '{"rtt":NaN}', '{"rtt":1e999}', '{"rtt":null}', '{"rtt":3,"seq":1}',
    ],
)
def test_invalid_messages_are_rejected(text):
    with pytest.raises(ValueError):
        parse_request(text, {"v0": PLANES})


def test_round_trip_reports_are_optional():
    request = (1, "v0", 0, "nearest")
    assert parse_request(_message(*request), {"v0": PLANES}) == (request, None)
    assert parse_request(json.dumps(dict(json.loads(_message(*request)), rtt=4.5)), {"v0": PLANES}) == (request, 4.5)
    assert parse_request('{"rtt": 7}', {"v0": PLANES}) == (None, 7)


# =========================================================================== load figures
class _FakeScheduler:
    def __init__(self):
        self.lanes = {n: dict(waiting=0, completed=0, failed=0, batches=0, busy_seconds=0.0) for n in ("cpu", "gpu")}
        self.volumes = {}

    def stats(self):
        return dict(superseded=0, lanes={n: dict(v) for n, v in self.lanes.items()},
                    volumes={n: dict(v) for n, v in self.volumes.items()})


def test_load_monitor_figures(store, volumes):
    clock, scheduler, clients = [0.0], _FakeScheduler(), {}
    monitor = LoadMonitor(scheduler, store, clients, volumes, lambda: "http://10.0.0.7:8000/", clock=lambda: clock[0])
    clients.update({i: types.SimpleNamespace(volume=v, last_request=t)
                    for i, (v, t) in enumerate([("v0", 1.5), ("v0", 1.9), ("v1", -5.0), (None, None)])})
    scheduler.lanes["cpu"].update(completed=300, busy_seconds=0.5)
    scheduler.lanes["gpu"].update(completed=50, busy_seconds=1.9, waiting=2)
    scheduler.volumes = {"v0": dict(cpu=300, gpu=0), "v1": dict(cpu=0, gpu=50)}
    for ms in range(1, 101):
        monitor.record_round_trip(ms)
    clock[0] = 2.0
    first = monitor.sample()
    assert first["clients"] == dict(connected=4, slicing=2)
    assert first["lanes"]["cpu"] == dict(rate=150.0, busy=25.0, waiting=0, failed=0)
    assert first["lanes"]["gpu"] == dict(rate=25.0, busy=95.0, waiting=2, failed=0)
    assert first["round_trip"] == dict(p50=50.5, p95=95.05, count=100)
    assert first["server_time"]["p50"] is None
    assert [(v["id"], v["clients"], v["cpu"], v["gpu"]) for v in first["volumes"]] == [
        ("v0", 2, 150.0, 0.0), ("v1", 1, 0.0, 25.0), ("v2", 0, 0.0, 0.0), ("v3", 0, 0.0, 0.0)]
    assert [v["nbytes"] for v in first["volumes"]] == [store.size_of(name) for name in NAMES]
    assert first["memory"]["used_bytes"] == store.stats()["used_bytes"]
    assert json.loads(monitor.payload) == first

    for _ in range(LATENCY_SAMPLES):  # idle: rates drop at once, latency after its window
        clock[0] += 1.0
        last = monitor.sample()
    assert last["lanes"]["cpu"]["rate"] == last["lanes"]["gpu"]["busy"] == 0
    assert last["round_trip"]["p50"] is None and len(last["history"]) == LATENCY_SAMPLES + 1


def test_history_is_bounded(store, volumes):
    monitor = LoadMonitor(_FakeScheduler(), store, {}, volumes, lambda: None)
    for _ in range(200):
        snapshot = monitor.sample()
    assert len(snapshot["history"]) == snapshot["history_length"] == 120
    assert len(monitor.payload) < 20_000


def test_busy_time_includes_the_batch_in_progress(blocked):
    scheduler, blocker = blocked
    scheduler.submit(SliceRequest(0, 0, "v0", 0, "nearest", lambda result: None))
    assert blocker.entered.wait(10)
    first = scheduler.stats()["lanes"]["cpu"]["busy_seconds"]
    time.sleep(0.05)
    assert scheduler.stats()["lanes"]["cpu"]["busy_seconds"] >= first + 0.05
    blocker.release.set()
    _wait_for(lambda: scheduler.stats()["volumes"] == {"v0": dict(cpu=1, gpu=0)})
    done = scheduler.stats()["lanes"]
    time.sleep(0.02)
    assert scheduler.stats()["lanes"] == done  # an idle thread is not busy


# =========================================================================== live server
@contextlib.contextmanager
def serve(store, volumes, **options):
    """A real uvicorn server on a free port."""
    sock = cli.open_socket("127.0.0.1", 0)
    port = sock.getsockname()[1]
    app = create_app(store, volumes, "0.0.0.0", port, **options)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", ws_max_size=1024, ws_per_message_deflate=False,
                                           timeout_graceful_shutdown=2))
    thread = threading.Thread(target=server.run, kwargs=dict(sockets=[sock]), daemon=True)
    thread.start()
    _wait_for(lambda: server.started)
    try:
        yield port, app
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()


@pytest.fixture(scope="module")
def live(store, volumes):
    with serve(store, volumes) as running:
        yield running


def _get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as reply:
        return reply.read().decode()


def _message(seq, volume, index, mode="nearest"):
    return json.dumps(dict(seq=seq, volume=volume, index=index, mode=mode))


def _decode(data):
    seq, server_ms = struct.unpack_from("<If", data)
    return seq, server_ms, cv2.imdecode(np.frombuffer(data[8:], np.uint8), cv2.IMREAD_GRAYSCALE)


def _connect(port):
    return websockets.connect(f"ws://127.0.0.1:{port}/ws")


def test_pages(live, monkeypatch):
    port, _ = live
    page = _get(port, "/")
    assert 'value="nearest" checked' in page and "http://" not in page and "https://" not in page  # works offline
    monkeypatch.setattr(network, "lan_addresses", lambda: ["192.168.8.20"])
    join = _get(port, "/join")
    assert f"http://192.168.8.20:{port}/" in join and "127.0.0.1" not in join
    assert "<svg" in join and "viewBox=" in join  # without a viewBox the page crops the code instead of scaling it


def test_dashboard_page_works_offline(live, monkeypatch):
    port, _ = live
    page = _get(port, "/dashboard")
    outside = page.replace("http:\\/\\/", "")  # a regular expression, not an address
    assert not any(token in outside for token in ("http://", "https://", "src=\"//", "@import", "<script src"))
    assert 'href="/join"' in page and "not GPU utilization" in page
    monkeypatch.setattr(network, "lan_addresses", lambda: ["192.168.8.20"])
    assert "viewBox=" in _get(port, "/qr.svg")
    monkeypatch.setattr(network, "lan_addresses", lambda: [])
    with pytest.raises(urllib.error.HTTPError, match="503"):
        _get(port, "/qr.svg")


def test_dashboard_data_follows_the_clients(live):
    port, _ = live

    async def scenario():
        async with _connect(port) as ws:
            await ws.recv()
            await ws.send(json.dumps(dict(json.loads(_message(0, "v2", 1)), rtt=12.5)))
            await asyncio.wait_for(ws.recv(), 10)
            await ws.send('{"rtt": 13.5}')
            for _ in range(60):
                data = json.loads(await asyncio.get_running_loop().run_in_executor(None, _get, port, "/dashboard/data"))
                if data.get("round_trip", {}).get("count") == 2 and data["server_time"]["count"]:
                    return data
                await asyncio.sleep(0.1)
            raise AssertionError(data)

    data = asyncio.run(scenario())
    assert data["round_trip"]["p50"] == 13.0 and data["clients"]["connected"] == 1
    assert {v["id"]: v["clients"] for v in data["volumes"]} == dict(v0=0, v1=0, v2=1, v3=0)
    assert max(row[0] for row in data["history"]) > 0


def test_many_clients_get_their_own_slices(live):
    """24 clients on 4 volumes, a third trilinear: every image must be the one asked for."""
    port, _ = live

    async def client(n):
        rng = np.random.default_rng(n)
        mode = "trilinear" if n % 3 == 0 else "nearest"
        async with _connect(port) as ws:
            hello = json.loads(await ws.recv())
            assert [v["id"] for v in hello["volumes"]] == NAMES
            for seq in range(25):
                volume, index = int(rng.integers(4)), int(rng.integers(PLANES))
                await ws.send(_message(seq, NAMES[volume], index, mode))
                got, server_ms, image = _decode(await asyncio.wait_for(ws.recv(), 20))
                assert got == seq and server_ms > 0 and image.shape == (32, 32)
                assert abs(float(image.mean()) - brightness(volume, index)) < 3
        return hello["start"]

    async def room():
        return await asyncio.gather(*(client(n) for n in range(24)))

    starts = asyncio.run(room())
    assert {starts.count(name) for name in NAMES} == {6}  # new clients are spread over the volumes


def test_flood_ends_with_the_newest_slice(live):
    port, _ = live

    async def flood():
        async with _connect(port) as ws:
            await ws.recv()
            for seq in range(300):
                await ws.send(_message(seq, "v1", seq % PLANES))
            seqs = []
            while not seqs or seqs[-1] != 299:
                seqs.append(_decode(await asyncio.wait_for(ws.recv(), 20))[0])
            return seqs

    seqs = asyncio.run(flood())
    assert seqs == sorted(seqs)


def test_bad_clients_do_not_disturb_the_server(live):
    port, app = live

    async def scenario():
        async with _connect(port) as ws:
            await ws.recv()
            await ws.send("garbage")
            assert json.loads(await asyncio.wait_for(ws.recv(), 10))["type"] == "error"
            await ws.send(_message(1, "v0", 0))  # same connection still works
            assert _decode(await asyncio.wait_for(ws.recv(), 10))[0] == 1
            for payload in (b"\x00\x01", "x" * 5000):  # binary, oversized
                async with _connect(port) as bad:
                    await bad.recv()
                    await bad.send(payload)
                    with pytest.raises(websockets.ConnectionClosed):
                        await asyncio.wait_for(bad.recv(), 10)
            gone = await _connect(port)
            await gone.recv()
            await gone.send(_message(1, "v2", 0, "trilinear"))
            gone.transport.abort()  # phone drops off the Wi-Fi
            await ws.send(_message(2, "v0", 0))
            assert _decode(await asyncio.wait_for(ws.recv(), 10))[0] == 2

    asyncio.run(scenario())
    _wait_for(lambda: not app.state.clients)
    assert json.loads(_get(port, "/healthz"))["clients"] == 0


def test_full_server_turns_clients_away(store, volumes):
    async def scenario(port):
        async with _connect(port) as first:
            await first.recv()
            async with _connect(port) as second:
                with pytest.raises(websockets.ConnectionClosed) as error:
                    await asyncio.wait_for(second.recv(), 10)
                assert error.value.rcvd.code == 1013

    with serve(store, volumes, max_clients=1) as (port, _):
        asyncio.run(scenario(port))
