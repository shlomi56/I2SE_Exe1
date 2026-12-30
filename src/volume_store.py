"""Keep several 3D volumes hot in memory, within a byte budget.

``VolumeStore`` holds a catalogue of volumes (NRRD + planes) and loads them
on demand.  A hot volume is one uint8 host copy (Numba) plus one uint8 device
copy shared by every PyTorch projector.  When a load would exceed the budget,
the least recently used volumes that nobody is rendering are evicted first.

    store = VolumeStore(budget_bytes=4 * 10**9)
    store.register("onion", "data/onion.nrrd", "data/onion.csv")
    with store.acquire("onion") as hot:
        frame = hot.projector("nearest").project(*hot.planes[0])

A volume is *pinned* inside ``acquire`` and cannot be evicted there.  Do not
keep references to it afterwards, or its memory cannot be freed.
"""

import math
import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass

import nrrd

from .io_utils import load_nrrd_volume
from .pipeline import PlaneReport, load_valid_planes
from .projection_gpu import (
    INTERPOLATION_MODES,
    TORCH_AVAILABLE,
    DeviceVolume,
    Projector,
    TorchProjector,
    device_volume_nbytes,
    release_device_cache,
    select_device,
)

MAX_DEFAULT_BUDGET = 8 * 10**9


class UnknownVolumeError(KeyError):
    """The volume id is not in the catalogue."""


class VolumeBudgetError(RuntimeError):
    """The volume cannot be made resident within the memory budget."""


def default_budget_bytes():
    """8 GB, or half of the physical memory if that is less."""
    try:
        physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):  # e.g. Windows
        return MAX_DEFAULT_BUDGET
    return min(MAX_DEFAULT_BUDGET, physical // 2)


def hot_volume_nbytes(shape, device_name=None):
    """Bytes a hot volume of ``shape`` occupies: host copy + device copy.

    ``device_name=None`` means no PyTorch copy (Numba only).
    """
    host = math.prod(int(s) for s in shape)
    return host + (device_volume_nbytes(shape, device_name) if device_name else 0)


class HotVolume:
    """A resident volume with its valid planes and ready-to-use projectors."""

    def __init__(self, volume_id, nrrd_path, csv_path, device_name, planes=None):
        self.id = volume_id
        self.volume, _, self.header = load_nrrd_volume(nrrd_path)
        self.report = load_valid_planes(csv_path) if planes is None else PlaneReport(planes=list(planes))
        self.planes = self.report.planes
        self.shape = self.volume.shape
        self._cpu = Projector(self.volume, backend="cpu", interpolation="nearest")
        self._torch = {}
        if device_name is not None:
            shared = DeviceVolume(self.volume, device_name)
            self._torch = {mode: TorchProjector(shared, interpolation=mode) for mode in INTERPOLATION_MODES}

    def projector(self, interpolation="nearest", backend="auto"):
        """Projector for a mode.  ``auto``: Numba for nearest, PyTorch for trilinear."""
        if interpolation not in INTERPOLATION_MODES:
            raise ValueError(f"interpolation must be one of {INTERPOLATION_MODES}")
        if backend not in ("auto", "cpu", "torch"):
            raise ValueError("backend must be auto, cpu or torch")
        if interpolation == "nearest" and backend != "torch":
            return self._cpu
        if backend == "cpu" or not self._torch:
            raise RuntimeError(f"{interpolation} on backend '{backend}' needs a store with PyTorch enabled.")
        return self._torch[interpolation]


@dataclass
class _Entry:
    nbytes: int
    pins: int = 1
    hot: HotVolume = None  # None while loading


class VolumeStore:
    """Thread-safe cache of hot volumes with a memory budget and LRU eviction.

    ``budget_bytes`` covers resident volumes only.  Loading briefly needs extra
    memory for the undecoded file, and the engines need working buffers.
    ``device`` is a preference for :func:`select_device`, or ``None`` for a
    Numba-only store.
    """

    def __init__(self, budget_bytes=None, device="auto"):
        self.budget_bytes = default_budget_bytes() if budget_bytes is None else int(budget_bytes)
        if self.budget_bytes <= 0:
            raise ValueError("budget_bytes must be positive")
        self.device_name = select_device(device) if device is not None and TORCH_AVAILABLE else None
        self._catalog = {}              # id -> (nrrd_path, csv_path, nbytes, planes)
        self._entries = OrderedDict()   # id -> _Entry, least recently used first
        self._cond = threading.Condition()
        self._hits = self._misses = self._evictions = 0

    # ------------------------------------------------------------------ catalogue
    def register(self, volume_id, nrrd_path, csv_path=None, planes=None):
        """Add a volume to the catalogue (reads only the header, loads nothing).

        Its planes come from ``csv_path``, or from ``planes``: a list of valid
        ``(a1, a2, b, c)``, for a volume without a CSV.
        """
        if (csv_path is None) == (planes is None):
            raise ValueError("give either csv_path or planes")
        shape = [int(s) for s in nrrd.read_header(str(nrrd_path))["sizes"]]
        if len(shape) != 3:
            raise ValueError(f"'{nrrd_path}' is not a 3D volume (sizes {shape})")
        if csv_path is not None and not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV file not found at '{csv_path}'")
        nbytes = hot_volume_nbytes(shape, self.device_name)
        with self._cond:
            if volume_id in self._catalog:
                raise ValueError(f"volume '{volume_id}' is already registered")
            self._catalog[volume_id] = (str(nrrd_path), csv_path and str(csv_path), nbytes, planes)

    def ids(self):
        with self._cond:
            return list(self._catalog)

    def size_of(self, volume_id):
        """Bytes the volume occupies when hot."""
        with self._cond:
            return self._lookup(volume_id)[2]

    def _lookup(self, volume_id):
        try:
            return self._catalog[volume_id]
        except KeyError:
            raise UnknownVolumeError(volume_id) from None

    # ------------------------------------------------------------------ access
    @contextmanager
    def acquire(self, volume_id, timeout=10.0):
        """Pin a volume, loading it first if needed, and yield its HotVolume.

        Concurrent callers share one load.  If the budget is taken up by pinned
        volumes, waits up to ``timeout`` seconds for one to be released, then
        raises :class:`VolumeBudgetError`.
        """
        entry = self._pin(volume_id, timeout)
        try:
            yield entry.hot
        finally:
            with self._cond:
                entry.pins -= 1
                self._cond.notify_all()

    def preload(self, volume_ids=None):
        """Load volumes ahead of time (all by default) and keep them if they fit."""
        for volume_id in (self.ids() if volume_ids is None else volume_ids):
            with self.acquire(volume_id):
                pass

    def _pin(self, volume_id, timeout):
        deadline = time.monotonic() + timeout
        with self._cond:
            nrrd_path, csv_path, nbytes, planes = self._lookup(volume_id)
            if nbytes > self.budget_bytes:
                raise VolumeBudgetError(f"volume '{volume_id}' needs {nbytes / 1e6:.1f} MB but the budget "
                                        f"is {self.budget_bytes / 1e6:.1f} MB")
            while True:
                entry = self._entries.get(volume_id)
                if entry is not None and entry.hot is not None:
                    entry.pins += 1
                    self._entries.move_to_end(volume_id)
                    self._hits += 1
                    return entry
                evicted = self._make_room(nbytes) if entry is None else None
                if evicted is not None:
                    break  # room reserved below: this thread loads the volume
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise VolumeBudgetError(f"timed out after {timeout:g} s waiting for volume '{volume_id}' "
                                            "(still loading, or no unpinned volume to evict)")
                self._cond.wait(remaining)
            entry = self._entries[volume_id] = _Entry(nbytes)
            self._misses += 1
        # Load outside the lock so hot volumes keep being served meanwhile.
        try:
            if evicted and self.device_name is not None:
                release_device_cache()
            hot = HotVolume(volume_id, nrrd_path, csv_path, self.device_name, planes)
        except BaseException:
            with self._cond:
                del self._entries[volume_id]
                self._cond.notify_all()
            raise
        with self._cond:
            entry.hot = hot
            self._cond.notify_all()
        return entry

    def _make_room(self, nbytes):
        """Evict LRU unpinned volumes until ``nbytes`` fit.

        Returns the number evicted, or ``None`` (evicting nothing) if pinned
        volumes make it impossible right now.  Call with the lock held.
        """
        excess = sum(e.nbytes for e in self._entries.values()) + nbytes - self.budget_bytes
        victims = []
        for volume_id, entry in self._entries.items():
            if excess <= 0:
                break
            if entry.pins == 0:
                victims.append(volume_id)
                excess -= entry.nbytes
        if excess > 0:
            return None
        for volume_id in victims:
            del self._entries[volume_id]
        self._evictions += len(victims)
        return len(victims)

    # ------------------------------------------------------------------ reporting
    def stats(self):
        """Consistent snapshot for the dashboard.  ``volumes`` is in LRU order."""
        with self._cond:
            return dict(
                budget_bytes=self.budget_bytes,
                used_bytes=sum(e.nbytes for e in self._entries.values()),
                device=self.device_name,
                hits=self._hits, misses=self._misses, evictions=self._evictions,
                volumes=[dict(id=i, nbytes=e.nbytes, users=e.pins, loading=e.hot is None)
                         for i, e in self._entries.items()],
            )
