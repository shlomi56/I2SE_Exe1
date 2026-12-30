"""Tests for planes that clients place themselves (the ``points`` field of a slice request)."""

import asyncio
import json
import math

import cv2
import numpy as np
import pytest

for _module in ("fastapi", "uvicorn", "websockets", "segno", "psutil"):
    pytest.importorskip(_module)

from server.app import parse_request  # noqa: E402
from server.planes import MAX_SIDE, image_size, parse_points, volume_orientation  # noqa: E402
from server.scheduler import RenderScheduler, SliceRequest, encode_jpeg  # noqa: E402
from test_server import (NAMES, PLANES, _Blocker, _connect, _decode, _get, _message, _wait_for,  # noqa: E402,F401
                         brightness, live, store, volumes)

SQUARE = [[2, 2, 1], [2, 34, 1], [34, 2, 1], [34, 34, 1]]   # the first plane of every test volume
TRAPEZOID = [[5, 12, 4], [5, 22, 4], [30, 5, 4], [30, 29, 4]]
TRIANGLE = [[5, 17, 7], [30, 5, 7], [30, 29, 7]]


def random_plane(rng, corners, low=5, high=60):
    """A valid plane at any angle: ``corners`` is 3 or 4, the sides are about low..high voxels."""
    v, u = rng.normal(size=(2, 3))
    v /= np.linalg.norm(v)
    u -= (u @ v) * v
    u /= np.linalg.norm(u)
    centre, height, base = rng.uniform(5, 35, 3), rng.uniform(low, high), rng.uniform(low, high) / 2
    top = base * rng.uniform(0.2, 1)
    above, below = centre + v * height / 2, centre - v * height / 2
    first = [above] if corners == 3 else [above - top * u, above + top * u]
    return [p.tolist() for p in (*first, below - base * u, below + base * u)]


def with_points(seq, volume, points, mode="nearest", **extra):
    return json.dumps(dict(seq=seq, volume=volume, points=points, mode=mode, **extra))


def expected_image(store, volume, points, mode):
    """The slice as the engine renders it on its own, sent through the same JPEG encoder."""
    with store.acquire(volume) as hot:
        frame = hot.projector(mode).project(*parse_points(points))
    return cv2.imdecode(np.frombuffer(encode_jpeg(frame), np.uint8), cv2.IMREAD_GRAYSCALE)


# =========================================================================== checking the points
def test_valid_planes_are_accepted():
    a1, a2, b, c = parse_points(TRIANGLE)
    assert a1.tolist() == a2.tolist() == TRIANGLE[0] and [b.tolist(), c.tolist()] == TRIANGLE[1:]
    assert [p.tolist() for p in parse_points(TRAPEZOID)] == TRAPEZOID
    assert [p.tolist() for p in parse_points(SQUARE)] == SQUARE      # top as long as the base
    assert len(parse_points([TRIANGLE[0], *TRIANGLE])) == 4          # a1 == a2 is a triangle


@pytest.mark.parametrize("corners", [3, 4])
def test_valid_planes_are_accepted_at_any_angle(corners):
    rng = np.random.default_rng(corners)
    for _ in range(300):
        points = random_plane(rng, corners, 5, 900)   # legs up to 1006
        height, width = image_size(parse_points(points))
        assert (height, width) == (round(math.dist(points[0], points[-2])), round(math.dist(*points[-2:])))


@pytest.mark.parametrize(
    "points, reason",
    [
        ([[5, 18, 7], [30, 5, 7], [30, 29, 7]], "."),                                  # legs differ
        ([[5, 5, 4], [5, 29, 4], [30, 12, 4], [30, 22, 4]], "."),                      # top longer than the base
        ([[5, 12, 4], [5, 23, 4], [30, 5, 4], [30, 29, 4]], "."),                      # legs differ
        ([[5, 12, 3], [5, 22, 5], [30, 5, 4], [30, 29, 4]], "not a flat trapezoid"),   # twisted, equal legs
        ([[5, 22, 4], [5, 12, 4], [30, 5, 4], [30, 29, 4]], "cross"),                  # a1 and a2 swapped
        ([[5, 12, 4], [5, 36, 4], [30, 5, 4], [30, 29, 4]], "not symmetric"),          # leaning parallelogram
        ([[5, 5, 5], [5, 5, 5], [5, 5, 5]], "."),                                      # a single point
        ([[5, 7, 7], [5, 7.2, 7], [5, 6.8, 7]], "too small"),
    ],
)
def test_invalid_geometry_is_rejected(points, reason):
    with pytest.raises(ValueError, match=reason):
        parse_points(points)


def test_tolerance_is_a_thousandth_of_a_voxel():
    for shift, valid in ((0.0009, True), (0.0015, False)):
        points = [[5, 17, 7], [30, 17, 7 - 12], [30, 17, 7 + 12 + shift * math.hypot(25, 12) / 12]]
        if valid:
            parse_points(points)
        else:
            with pytest.raises(ValueError):
                parse_points(points)


@pytest.mark.parametrize(
    "points",
    [
        [], {}, "abc", 7, True, [1, 2, 3], TRIANGLE[:2], [*TRAPEZOID, [0, 0, 0]], TRIANGLE + [None],
        [[5, 17], [30, 5], [30, 29]], [[5, 17, 7, 0], [30, 5, 7, 0], [30, 29, 7, 0]],
        [["5", 17, 7], *TRIANGLE[1:]], [[None, 17, 7], *TRIANGLE[1:]], [[True, 17, 7], *TRIANGLE[1:]],
        [[[5], 17, 7], *TRIANGLE[1:]], [[math.nan, 17, 7], *TRIANGLE[1:]], [[math.inf, 17, 7], *TRIANGLE[1:]],
        [[10**400, 17, 7], *TRIANGLE[1:]], [[-1e300, 17, 7], *TRIANGLE[1:]],
    ],
)
def test_malformed_points_are_rejected(points):
    with pytest.raises(ValueError):
        parse_points(points)


def test_oversized_planes_are_rejected():
    def rectangle(height, width):
        return [[0, 0, 0], [0, width, 0], [height, 0, 0], [height, width, 0]]

    assert image_size(parse_points(rectangle(MAX_SIDE, MAX_SIDE))) == (MAX_SIDE, MAX_SIDE)
    for size in ((MAX_SIDE + 1, 10), (10, MAX_SIDE + 1), (10_000, 10_000)):
        with pytest.raises(ValueError, match="too large"):
            parse_points(rectangle(*size))


# =========================================================================== messages
def test_requests_carry_an_index_or_points():
    planes_of = {"v0": PLANES}
    assert parse_request(_message(1, "v0", 3), planes_of) == ((1, "v0", 3, "nearest"), None)
    (seq, volume, plane, mode), rtt = parse_request(with_points(2, "v0", TRIANGLE, "trilinear", rtt=4.5), planes_of)
    assert (seq, volume, mode, rtt) == (2, "v0", "trilinear", 4.5) and len(plane) == 4
    assert len(parse_request(with_points(2, "v0", TRAPEZOID, index=999), planes_of)[0][2]) == 4  # points win
    assert parse_request(with_points(3, "v0", None, index=2), planes_of)[0] == (3, "v0", 2, "nearest")


@pytest.mark.parametrize("change", [dict(points=[]), dict(points=None), dict(volume="v9"), dict(seq=-1),
                                    dict(mode="cubic"), dict(rtt=-1)])
def test_invalid_requests_with_points_are_rejected(change):
    message = dict(json.loads(with_points(1, "v0", TRIANGLE)), **change)
    with pytest.raises(ValueError):
        parse_request(json.dumps(message), {"v0": PLANES})


# =========================================================================== orientation of a volume
@pytest.mark.parametrize(
    "header, expected",
    [
        ({"space": "left-posterior-superior", "space directions": [[0, 1, 0], [0, 0, -1], [-1.3, 0, 0]]}, "PIR"),
        ({"space": "right-anterior-superior", "space directions": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, "RAS"),
        ({"space": "LPS", "space directions": [[1, 0.2, 0], [-0.2, 1, 0], [0, 0, 3]]}, "LPS"),   # tilted scan
        ({}, "LPS"),
        ({"space": "left-posterior-superior"}, "LPS"),
        ({"space": "scanner-xyz", "space directions": np.eye(3)}, "LPS"),
        ({"space": "right-anterior-superior", "space directions": [[0, 0, 0], [0, 1, 0], [0, 0, 1]]}, "LPS"),
        ({"space": "right-anterior-superior", "space directions": np.full((3, 3), np.nan)}, "LPS"),
    ],
)
def test_orientation_is_read_from_the_header(header, expected):
    assert "".join(volume_orientation(header)) == expected


# =========================================================================== scheduler
def _batches(store, requests, **options):
    """Render trilinear ``requests`` that all wait at the same time; returns (results, batches, failed)."""
    blocker = _Blocker(store)
    scheduler = RenderScheduler(blocker, **options)
    scheduler.start()
    results = {}

    def done(result):
        results[result.request.client_id] = result

    try:
        scheduler.submit(SliceRequest(-1, 0, "v3", 0, "trilinear", done))
        assert blocker.entered.wait(10)
        for client, (volume, index, plane) in enumerate(requests):
            scheduler.submit(SliceRequest(client, 0, volume, index, "trilinear", done, plane=plane))
        blocker.release.set()
        _wait_for(lambda: len(results) == len(requests) + 1)
        stats = scheduler.stats()["lanes"]["gpu"]
    finally:
        blocker.release.set()
        scheduler.stop()
    return [results[client] for client in range(len(requests))], stats["batches"] - 1, stats["failed"]


def test_different_shapes_share_a_batch_and_keep_their_own_image(store, volumes):
    rng = np.random.default_rng(0)
    points = [random_plane(rng, 3 + n % 2) for n in range(12)]
    results, batches, failed = _batches(store, [("v0", None, parse_points(p)) for p in points] + [("v0", 2, None)])
    assert (batches, failed) == (1, 0)
    for p, result in zip(points, results):
        image = cv2.imdecode(np.frombuffer(result.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        expected = expected_image(store, "v0", p, "trilinear")
        assert image.shape == expected.shape == image_size(parse_points(p))
        assert np.abs(image.astype(int) - expected).max() <= 3
    preset = cv2.imdecode(np.frombuffer(results[-1].jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert abs(float(preset.mean()) - brightness(0, 2)) < 3


def test_shapes_that_do_not_fit_together_are_rendered_apart(store, volumes):
    """1000 x 10 and 10 x 1000 pixels are small, but as one grid they would take 1010 x 1000."""
    def rectangle(height, width):
        return parse_points([[0, 0, 5], [0, width, 5], [height, 0, 5], [height, width, 5]])

    tall, wide = rectangle(1000, 10), rectangle(10, 1000)
    results, batches, failed = _batches(store, [("v0", None, p) for p in (tall, wide, tall, wide)],
                                        max_batch_pixels=100_000)
    assert (batches, failed) == (2, 0)
    shapes = [cv2.imdecode(np.frombuffer(r.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE).shape for r in results]
    assert shapes == [(1000, 10), (10, 1000)] * 2


def test_one_failing_plane_does_not_cost_the_others_their_image(store, volumes):
    bad = tuple(np.array(p, dtype=float) for p in ([0, 0, 0, 0], [0, 0, 0, 0], [9, 0, 0, 0], [9, 9, 0, 0]))  # 4-D
    good = parse_points(TRAPEZOID)
    results, batches, failed = _batches(store, [("v0", None, good), ("v0", None, bad), ("v0", 1, None)])
    assert batches == 1 and failed == 1
    assert [r.error is None for r in results] == [True, False, True]


# =========================================================================== live server
def _ask(port, *messages):
    """Send messages one after the other on one connection; returns the hello and the replies."""
    async def scenario():
        async with _connect(port) as ws:
            hello, replies = json.loads(await ws.recv()), []
            for message in messages:
                await ws.send(message)
                replies.append(await asyncio.wait_for(ws.recv(), 20))
            return hello, replies

    return asyncio.run(scenario())


def test_hello_tells_the_client_what_it_needs_to_place_a_plane(live):
    hello, _ = _ask(live[0])
    assert hello["max_side"] == MAX_SIDE and hello["flip"] is True
    assert all(v["orientation"] == ["L", "P", "S"] and len(v["shape"]) == 3 for v in hello["volumes"])


@pytest.mark.parametrize("mode", ["nearest", "trilinear"])
@pytest.mark.parametrize("points, size", [(TRIANGLE, (28, 24)), (TRAPEZOID, (26, 24)), (SQUARE, (32, 32))])
def test_points_give_the_slice_through_them(live, store, points, size, mode):
    _, (reply,) = _ask(live[0], with_points(5, "v1", points, mode))
    seq, server_ms, image = _decode(reply)
    assert seq == 5 and server_ms > 0 and image.shape == size
    assert np.abs(image.astype(int) - expected_image(store, "v1", points, mode)).max() <= 1
    z = points[0][2]
    assert abs(int(image[-3, size[1] // 2]) - brightness(1, z // 3)) <= 4   # the grey level at that depth


@pytest.mark.parametrize("mode", ["nearest", "trilinear"])
def test_index_and_the_same_plane_as_points_give_the_same_image(live, mode):
    _, (by_index, by_points) = _ask(live[0], _message(1, "v2", 0, mode), with_points(2, "v2", SQUARE, mode))
    assert by_index[8:] == by_points[8:]


def test_rejected_planes_are_explained_and_the_connection_survives(live):
    huge = [[0, 0, 0], [0, 9000, 0], [9000, 0, 0], [9000, 9000, 0]]
    skewed = [[5, 18, 7], *TRIANGLE[1:]]
    _, replies = _ask(live[0], with_points(1, "v0", huge), with_points(2, "v0", skewed, "trilinear"),
                      with_points(3, "v0", [[1, 2]]), with_points(4, "v0", TRIANGLE), _message(5, "v0", 1))
    errors = [json.loads(r) for r in replies[:3]]
    assert all(e["type"] == "error" and e["message"] for e in errors) and "too large" in errors[0]["message"]
    assert [_decode(r)[0] for r in replies[3:]] == [4, 5]


def test_the_longest_plane_message_fits(live):
    """The server drops connections whose messages exceed 1024 bytes."""
    points = random_plane(np.random.default_rng(3), 4)   # full float precision; the page sends 8 decimals
    message = with_points(2**32 - 1, "v0", points, "trilinear", rtt=12345.6)
    assert len(message) < 512
    assert _decode(_ask(live[0], message)[1][0])[0] == 2**32 - 1


def test_many_clients_mix_planes_modes_and_shapes(live, store):
    """24 clients drag their own planes, half of them trilinear; a few use preset slices."""
    port, _ = live

    async def client(n):
        rng, checks = np.random.default_rng(n), []
        mode = "trilinear" if n % 2 else "nearest"
        async with _connect(port) as ws:
            await ws.recv()
            for seq in range(12):
                volume = NAMES[int(rng.integers(2))]   # two volumes, so that batches do form
                points = SQUARE if n % 6 == 0 else random_plane(rng, 3 + int(rng.integers(2)))
                await ws.send(_message(seq, volume, 0, mode) if n % 6 == 0 else with_points(seq, volume, points, mode))
                got, _, image = _decode(await asyncio.wait_for(ws.recv(), 20))
                assert got == seq
                checks.append((volume, points, mode, image))
        return checks

    async def room():
        return await asyncio.gather(*(client(n) for n in range(24)))

    for checks in asyncio.run(room()):
        for volume, points, mode, image in checks:
            expected = expected_image(store, volume, points, mode)
            assert image.shape == expected.shape and np.abs(image.astype(int) - expected).max() <= 3


def test_dragging_ends_with_the_newest_plane(live):
    async def flood():
        async with _connect(live[0]) as ws:
            await ws.recv()
            for seq in range(200):
                points = [[x, y, 1 + seq % 15] for x, y, _ in TRAPEZOID]
                await ws.send(with_points(seq, "v1", points, "trilinear" if seq % 2 else "nearest"))
            seqs = []
            while not seqs or seqs[-1] != 199:
                seqs.append(_decode(await asyncio.wait_for(ws.recv(), 20))[0])
            return seqs

    seqs = asyncio.run(flood())
    assert seqs == sorted(seqs)


def test_phone_page_has_the_plane_controls(live):
    page = _get(live[0], "/")
    assert '<canvas id="scene"' in page and 'id="readout"' in page and 'id="view"' in page
    assert all(f'data-preset="{name}"' in page for name in ("axial", "coronal", "sagittal", "oblique"))
    assert 'name="corners" value="3"' in page and 'name="corners" value="4" checked' in page
    assert 'id="index" type="range"' in page   # the slider is still there
    assert not any(token in page for token in ("http://", "https://", 'src="//', "@import", "<script src", "<link"))
