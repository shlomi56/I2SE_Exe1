# CLAUDE.md — Project Rules & Phased Roadmap (`I2SE_Ex1`)

## Project Overview
This is a 3D medical volume slicing and projection pipeline built in Python (`numpy`, `pynrrd`, `opencv-python`, `numba`). It loads `.nrrd` 3D volumes, parses cutting-plane trajectories from `.csv`, projects 2D slices, and exports `.mp4` videos.

v2 (merged to `main`, developed on macOS Apple Silicon inside `.venv`) added modular architecture, cross-platform GPU acceleration (Apple Metal `mps` / NVIDIA `cuda` / Numba CPU fallback), trilinear interpolation, benchmarking, and an interactive Streamlit web UI.

v3 (merged to `main`, developed on branches `feature/v3-server` and `feature/v3-interactive-plane`) added a multi-client server with a QR-code phone client on which users drag the cutting plane in 3D, a live load dashboard, a measured capacity report and a cloud-scaling design (design only, no deployment). Background: `professor_expansion_guidelines.md`.

---

## Non-Negotiable Rules
1. **Backwards Compatibility:** `Ex0.py` MUST remain a working CLI entry point (`python3 Ex0.py <file.nrrd> <file.csv> <file.mp4>`) and re-export the original public functions (`project_plane_kernel`, `validate_plane_geometry`, `parse_csv_planes`, `normalize_volume_to_uint8`, `run_pipeline`, `main`) so existing scripts and imports never break.
2. **Preserve Mirroring Fix:** Video export MUST apply `cv2.flip(frame, 1)` by default (configurable via UI/CLI toggle) so output videos are not mirrored.
3. **Test Gate:** Always run `python3 -m pytest -v` inside `.venv` after making changes. Every phase must end with 100% passing tests.
4. **Git Hygiene:** Never stage or commit `.nrrd`, `.mp4`, `data/`, or `.venv/` files. (Note: the 8 sample volumes and their planes are the only exception. `nautilus`, `pomegranate` and `gyroid_bone` were added at the user's request; do not add new ones.)
5. **One Phase at a Time:** Only implement the phase explicitly requested by the user. Do not jump ahead to later phases.
6. **Thread Safety:** Never call `_project_plane_numba` directly; concurrent calls abort the process. Use `project_plane_kernel`, which holds the lock.
7. **4-Point Row Order:** `a1, a2, b, c`, as defined by the assignment PDF (Q&A #1). Do not change it.

---

## Target Folder Structure
```text
I2SE_Ex1/
├── Ex0.py                      # Backwards-compatible CLI wrapper (re-exports from src/)
├── app.py                      # Streamlit web UI (3D/2D synced views, controls, MP4 export)
├── benchmark.py                # CLI benchmark: Numba CPU vs. PyTorch GPU per-frame/batched (FPS & quality)
├── requirements.txt            # Project dependencies
├── requirements-server.txt     # Extra dependencies of server/ only
├── README.md                   # What it does, quick start, key numbers, links to the other documents
├── SRS.md                      # Software Requirements Specification
├── SDD.md                      # Software Design Document (engine, validation, batching, server, capacity model, cloud design)
├── PROJECT_SUMMARY.md          # Engineering retrospective
├── CLAUDE.md                   # This file
├── professor_expansion_guidelines.md  # background for v3; historical, do not edit
├── data/                       # 8 tracked sample volumes (1,082 MB when loaded) and planes; add no new files
├── benchmark_results/          # Committed nearest-vs-trilinear comparison PNGs (used by PROJECT_SUMMARY.md)
├── src/
│   ├── __init__.py
│   ├── io_utils.py             # parse_csv_planes(), parse_csv_planes_detailed() (records skipped rows), normalize_volume_to_uint8(), load_nrrd_volume()
│   ├── geometry.py             # validate_plane_geometry() (native bool), plane_geometry_error() (reason)
│   ├── projection_cpu.py       # Numba project_plane_kernel() (CPU reference, locked: safe from any thread)
│   ├── projection_gpu.py       # PyTorch engine (mps / cuda / cpu, nearest & trilinear, batched project_iter/project_batch), shared uint8 DeviceVolume
│   ├── volume_store.py         # VolumeStore: hot volumes with a memory budget and LRU eviction
│   ├── pipeline.py             # load_valid_planes() -> PlaneReport, run_pipeline(), filter_valid_planes()
│   ├── video.py                # StreamingVideoWriter (constant memory, gray or BGR frames, cv2.flip)
│   └── viewer.py               # Streamlit-independent UI helpers (window/level, colormaps, 3D scene, export_mp4)
├── components/plane_editor/    # Streamlit component of app.py: draggable 3D plane (index.html shares its geometry with server/static/index.html; keep both in step)
├── docs/
│   ├── presentation.html       # six slides, self-contained; prints to PDF
│   ├── DEMO_RUNBOOK.md         # demo commands, rehearsal checklist, backup video
│   ├── DATASETS.md             # pictures and details of the files in data/
│   ├── images/                 # dashboard screenshot used by README
│   └── capacity/               # CAPACITY.md (report), steps.csv and results.json (raw data)
├── server/                     # Multi-client server: python3 -m server [--host H] [--port P]
│   ├── __main__.py             # CLI: preload data/, print the QR code, run uvicorn
│   ├── app.py                  # FastAPI app: phone page, /join (QR), /dashboard, /healthz, /ws
│   ├── planes.py               # parse_points(): checks planes placed by clients; axial_planes(): presets for volumes without a CSV; volume_orientation()
│   ├── metrics.py              # LoadMonitor: one load sample per second, shared by all dashboards
│   ├── scheduler.py            # RenderScheduler: CPU nearest + GPU trilinear threads, newest request wins
│   ├── drags.py                # simulated drags of the 3D plane (port of the page's geometry; keep both in step)
│   ├── loadgen.py              # simulated phones: python3 -m server.loadgen
│   ├── capacity.py             # capacity sweep: python3 -m server.capacity
│   ├── capacity_report.py      # writes docs/capacity/CAPACITY.md from the results
│   ├── network.py              # LAN address detection and QR code
│   └── static/                 # index.html (phone client), join.html (QR page), dashboard.html
└── tests/
    ├── conftest.py             # puts the repo root on sys.path
    ├── test_ex0.py             # original v1 tests (self-contained copy of v1 code)
    ├── test_ex0_generalized.py
    ├── test_phase1_refactor.py
    ├── test_validation_reporting.py  # non-isosceles triangles rejected; 5-point/unreadable rows reported
    ├── test_gpu_parity.py      # CPU vs. GPU parity, trilinear accuracy, batching
    ├── test_size_buckets.py    # padded GPU working sizes: byte-identical output, new sizes not slower
    ├── test_concurrency.py     # many threads rendering at once, shared device volume
    ├── test_volume_store.py    # budget, LRU, pinning, concurrent loads
    ├── test_benchmark.py
    ├── test_viewer.py
    ├── test_plane_editor.py    # interactive 3D mode of app.py
    ├── test_loadgen.py         # load generator, capacity arithmetic and report
    ├── test_interactive_plane.py  # planes placed by clients: checks, mixed-shape batches, live WebSockets
    ├── test_server.py          # scheduler, LAN address, live WebSocket clients (skips without server deps)
    └── test_app.py             # headless Streamlit AppTest
```

---

## Phased Execution Plan

Status: Phases 1–9 (including 3.5) are complete. Phase 10: documents are written; the rehearsal on the demo network and the backup video are still open. Phase 11 is complete, tested on an iPhone and merged into `main`.

### Phase 1: Modular Refactor (Zero-Regression) — done
- Split `Ex0.py` into `src/io_utils.py`, `src/geometry.py`, `src/projection_cpu.py`, and `src/video.py`.
- Keep `Ex0.py` as a thin CLI wrapper re-exporting all original public functions.
- Move `test_ex0.py` and `test_ex0_generalized.py` into `tests/`.
- Fix `validate_plane_geometry` to return a native Python `bool(...)` and wire it into `run_pipeline` to warn and skip invalid planes.
- Refactor MP4 export in `src/video.py` to stream frames directly to `cv2.VideoWriter` instead of buffering all frames in a `frames = []` list.
- **Gate:** `python3 -m pytest -v` passes 100%.

### Phase 2: PyTorch GPU Engine & Parity Tests — done
- Add `torch` to `requirements.txt` and install it in `.venv`.
- Create `src/projection_gpu.py` using `torch.nn.functional.grid_sample` with automatic device selection (`mps` -> `cuda` -> Numba `cpu` fallback).
- Support both `nearest` and `trilinear` interpolation modes.
- Create `tests/test_gpu_parity.py` to verify CPU vs. GPU nearest-neighbor parity and trilinear interpolation accuracy.
- **Gate:** `python3 -m pytest -v` passes 100%.

### Phase 3: Multi-Backend Benchmark Script — done
- Create `benchmark.py` to run a given `.nrrd` and `.csv` across Numba CPU, GPU Nearest, and GPU Trilinear.
- Print a clean summary table (FPS, total render time, speedup multiplier) and save a side-by-side PNG comparing nearest-neighbor vs. trilinear quality.
- **Gate:** Script runs cleanly on sample data and outputs valid metrics.

### Phase 3.5: Batched GPU Engine — done
- Add `project_batch()` / `project_iter()` to `src/projection_gpu.py`: many planes per device pass, no syncs inside a chunk, one copy back per chunk (`max_samples` bounds memory).
- Benchmark per-frame vs. batched GPU rows.
- **Gate:** `python3 -m pytest -v` passes 100%.

### Phase 4: Interactive Streamlit Web UI (`app.py`) — done
- Add `streamlit` and `plotly` to `requirements.txt` and install them in `.venv`.
- Build `app.py` with:
  - `.nrrd` and `.csv` file uploaders cached with `st.cache_resource`.
  - Side-by-side 3D Plotly bounding box + active cutting plane synced with the 2D projected slice.
  - Sidebar controls: backend (`auto`/`gpu`/`cpu`), interpolation (`nearest`/`trilinear`), window/level contrast, colormaps, and horizontal flip toggle.
  - One-click streaming MP4 export and download.
  - Dedicated **Benchmarks** tab.
- **Gate:** `streamlit run app.py` launches cleanly and all controls/exports work.

### Phase 5: Documentation & Final Audit — done
- Update `README.md` with the new architecture, setup instructions, usage examples, and benchmark results.
- Run `python3 -m pytest -v` and verify `git status` is clean of data/video artifacts.

### Phase 6: Safe Shared Engine — done
- Process-wide lock inside `project_plane_kernel` (Numba's `workqueue` layer aborts on concurrent calls); per-chunk device lock in the PyTorch engine.
- `DeviceVolume`: one zero-padded uint8 device copy shared by nearest and trilinear projectors.
- `src/volume_store.py`: `VolumeStore` with catalogue, memory budget, pinning and LRU eviction.
- **Gate:** all earlier tests pass unchanged, plus a concurrency test that crashes on the v2 code.

### Phase 7: Multi-Client Server & Phone Client — done
- `server/`: one FastAPI process with WebSockets, separate from Streamlit. Extra dependencies go in `requirements-server.txt`; server tests skip if they are missing.
- Newest request wins: one pending slot per client. Two render threads: CPU (Numba nearest) and GPU (trilinear, small batches, max 4 for 500³ volumes).
- Phone page (static HTML): volume picker, slice slider, image, **nearest by default with a trilinear toggle**. Clients send only a volume id, a mode, and a slice index or (since Phase 11) the points of a plane; no uploads. JPEG quality 80.
- QR code with the LAN address.
- **Gate:** several clients view different volumes at the same time; full suite passes.

### Phase 8: Live Load Dashboard — done
- `/dashboard`: active clients, requests/s, p50/p95 latency, busy % per render thread, memory use, volumes in use. Label busy % as render-thread load, not GPU utilization.
- **Gate:** numbers agree with a load test.

### Phase 9: Load Generator & Capacity Report — done
- `python3 -m server.loadgen --clients N --fps M [--trilinear-ratio 0.2] [--ramp 20] [--mode arbitrary]`, easy to launch live next to real phones.
- `python3 -m server.capacity` repeats the sweep (about 10 minutes, on an otherwise idle computer) and rewrites `docs/capacity/`; `--arbitrary-only` repeats just the check with dragged 3D planes, including the repeats on a fresh server.
- Capacity report: maximum resident volumes and concurrent clients (compute vs. 1 and 10 Gbps), from measured server throughput.
- **Gate:** measured limits replace the calculated ones.

### Phase 10: Demo & Documentation
- Update `SDD.md` (server, capacity model, cloud design), `SRS.md`, `README.md` ("Run the live demo"); about six slides; backup video of the load test.
- **Gate:** full rehearsal on the demo network.

### Phase 11: Interactive Plane on the Phone — done
- Slice requests accept `points` (`[a, b, c]` or `[a1, a2, b, c]`) instead of `index`, which stays unchanged. `server/planes.py` checks geometry and limits images to 1024 × 1024 pixels.
- Phone page: 3D box on a plain canvas (no libraries), draggable points and centre, 3/4-point modes, anatomical presets, and the preset slider.
- Load tests with dragged planes (`--mode arbitrary`) showed that MPS compiles its operations again for every new tensor size, so `src/projection_gpu.py` pads its working sizes on MPS.
- **Gate:** full suite passes, and the page works on a real phone.
