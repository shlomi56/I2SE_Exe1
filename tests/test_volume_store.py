"""Tests for the hot-volume cache: budget, LRU order, pinning and threads."""

import threading
import time

import nrrd
import numpy as np
import pytest

from src import volume_store
from src.projection_cpu import project_plane_kernel
from src.projection_gpu import available_gpu_devices
from src.volume_store import (
    HotVolume,
    UnknownVolumeError,
    VolumeBudgetError,
    VolumeStore,
    default_budget_bytes,
    hot_volume_nbytes,
)

SHAPE = (20, 20, 20)
SIZE = 20**3  # Numba-only store: one uint8 host copy


def _add(store, tmp_path, names, shape=SHAPE):
    for i, name in enumerate(names):
        nrrd_path, csv_path = tmp_path / f"{name}.nrrd", tmp_path / f"{name}.csv"
        nrrd.write(str(nrrd_path), np.full(shape, i + 1, dtype=np.uint8))
        csv_path.write_text("2,2,9,15,2,9,2,15,9\n1,1,5,12,1,5,1,12,5\n", encoding="utf-8")
        store.register(name, nrrd_path, csv_path)


def _store(tmp_path, capacity, names="abcd", device=None):
    store = VolumeStore(budget_bytes=capacity * hot_volume_nbytes(SHAPE, device), device=device)
    _add(store, tmp_path, names)
    return store


def _hot(store):
    return [v["id"] for v in store.stats()["volumes"]]


def _touch(store, name):
    with store.acquire(name) as hot:
        return int(hot.volume[0, 0, 0])


def test_register_loads_nothing_and_acquire_loads_the_right_volume(tmp_path):
    store = _store(tmp_path, 4)
    assert store.ids() == list("abcd") and store.size_of("a") == SIZE
    assert store.stats()["used_bytes"] == 0
    assert [_touch(store, n) for n in "abcd"] == [1, 2, 3, 4]
    assert _touch(store, "a") == 1
    stats = store.stats()
    assert (stats["hits"], stats["misses"], stats["evictions"]) == (1, 4, 0)
    assert stats["used_bytes"] == 4 * SIZE


def test_least_recently_used_volume_is_evicted(tmp_path):
    store = _store(tmp_path, 2)
    for name in "aba":  # b is now the least recently used
        _touch(store, name)
    _touch(store, "c")
    assert _hot(store) == ["a", "c"]
    assert store.stats()["evictions"] == 1
    assert _touch(store, "b") == 2  # reloaded correctly after eviction
    assert _hot(store) == ["c", "b"]


def test_large_volume_evicts_only_as_many_as_needed(tmp_path):
    store = _store(tmp_path, 3, "abc")
    _add(store, tmp_path, ["big"], shape=(40, 20, 20))  # as large as two
    store.preload("abc")
    _touch(store, "big")
    assert _hot(store) == ["c", "big"]


def test_pinned_volume_is_never_evicted(tmp_path):
    store = _store(tmp_path, 2)
    with store.acquire("a"):
        _touch(store, "b")
        _touch(store, "c")  # a is older, but b must go
        assert _hot(store) == ["a", "c"]


def test_full_of_pinned_volumes_times_out_without_evicting(tmp_path):
    store = _store(tmp_path, 2)
    _touch(store, "b")
    with store.acquire("a"), store.acquire("b"):
        with pytest.raises(VolumeBudgetError, match="timed out"):
            with store.acquire("c", timeout=0.05):
                pass
        assert sorted(_hot(store)) == ["a", "b"]


def test_waiting_load_proceeds_when_a_pin_is_released(tmp_path):
    store = _store(tmp_path, 1)
    got = []
    with store.acquire("a"):
        waiter = threading.Thread(target=lambda: got.append(_touch(store, "b")))
        waiter.start()
        time.sleep(0.1)
        assert got == []
    waiter.join(timeout=10)
    assert got == [2] and _hot(store) == ["b"]


def test_bad_requests(tmp_path):
    store = _store(tmp_path, 1)
    with pytest.raises(UnknownVolumeError):
        _touch(store, "nope")
    with pytest.raises(ValueError, match="already registered"):
        store.register("a", tmp_path / "a.nrrd", tmp_path / "a.csv")
    with pytest.raises(FileNotFoundError):
        store.register("x", tmp_path / "a.nrrd", tmp_path / "missing.csv")
    _add(store, tmp_path, ["huge"], shape=(60, 20, 20))
    with pytest.raises(VolumeBudgetError, match="budget"):
        _touch(store, "huge")
    with pytest.raises(ValueError):
        VolumeStore(budget_bytes=0)
    with store.acquire("a") as hot, pytest.raises(RuntimeError):
        hot.projector("trilinear")  # Numba-only store


def test_failed_load_releases_its_reservation(tmp_path, monkeypatch):
    store = _store(tmp_path, 1)

    def broken(*args):
        raise OSError("disk error")

    monkeypatch.setattr(volume_store, "HotVolume", broken)
    with pytest.raises(OSError):
        _touch(store, "a")
    assert store.stats()["used_bytes"] == 0
    monkeypatch.undo()
    assert _touch(store, "a") == 1


def test_error_while_rendering_unpins(tmp_path):
    store = _store(tmp_path, 1)
    with pytest.raises(ZeroDivisionError):
        with store.acquire("a"):
            1 / 0
    assert store.stats()["volumes"][0]["users"] == 0


def test_concurrent_requests_share_one_load_and_do_not_block_others(tmp_path, monkeypatch):
    store = _store(tmp_path, 2)
    _touch(store, "b")
    loads, loading, finish = [], threading.Event(), threading.Event()

    def slow(volume_id, *args):
        loads.append(volume_id)
        loading.set()
        assert finish.wait(10)
        return HotVolume(volume_id, *args)

    monkeypatch.setattr(volume_store, "HotVolume", slow)
    got = []
    threads = [threading.Thread(target=lambda: got.append(_touch(store, "a"))) for _ in range(6)]
    for t in threads:
        t.start()
    assert loading.wait(10)
    assert _touch(store, "b") == 2  # served while "a" is still loading
    finish.set()
    for t in threads:
        t.join(timeout=10)
    assert loads == ["a"] and got == [1] * 6


def test_many_threads_with_constant_eviction(tmp_path):
    """8 clients on 4 volumes, room for 2: right pixels, never over budget."""
    store = _store(tmp_path, 2)
    failures = []

    def client(seed):
        rng = np.random.default_rng(seed)
        try:
            for _ in range(40):
                i = int(rng.integers(4))
                with store.acquire("abcd"[i], timeout=30) as hot:
                    assert hot.projector().project(*hot.planes[0]).max() == i + 1
                assert store.stats()["used_bytes"] <= store.budget_bytes
        except BaseException as err:  # noqa: BLE001 - reported by the main thread
            failures.append(err)

    threads = [threading.Thread(target=client, args=(s,)) for s in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not failures and not any(t.is_alive() for t in threads)
    assert store.stats()["evictions"] > 0
    assert all(v["users"] == 0 for v in store.stats()["volumes"])


@pytest.mark.parametrize("device", ["cpu"] + available_gpu_devices())
def test_hot_volume_projectors_share_one_device_copy(tmp_path, device):
    store = _store(tmp_path, 1, device=device)
    with store.acquire("a") as hot:
        nearest = hot.projector("nearest", backend="torch")
        trilinear = hot.projector("trilinear")
        assert hot.projector("nearest").engine == "numba"
        assert nearest.device_volume is trilinear.device_volume
        reference = project_plane_kernel(hot.volume, *hot.planes[0])
        np.testing.assert_array_equal(nearest.project(*hot.planes[0]), reference)
        assert trilinear.project(*hot.planes[0]).shape == reference.shape
        assert hot.volume.nbytes + nearest.device_volume.nbytes == store.size_of("a")


def test_default_budget_is_sane():
    assert 0 < default_budget_bytes() <= 8 * 10**9
