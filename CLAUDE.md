# CLAUDE.md — Project Rules & Phased Roadmap (`I2SE_Ex1`)

## Project Overview
This is a 3D medical volume slicing and projection pipeline built in Python (`numpy`, `pynrrd`, `opencv-python`, `numba`). It loads `.nrrd` 3D volumes, parses cutting-plane trajectories from `.csv`, projects 2D slices, and exports `.mp4` videos.

We are upgrading this project on branch `feature/v2-gpu-ui` (developing on macOS Apple Silicon inside `.venv`) to add modular architecture, cross-platform GPU acceleration (Apple Metal `mps` / NVIDIA `cuda` / Numba CPU fallback), trilinear interpolation, benchmarking, and an interactive Streamlit web UI.

---

## Non-Negotiable Rules
1. **Backwards Compatibility:** `Ex0.py` MUST remain a working CLI entry point (`python3 Ex0.py <file.nrrd> <file.csv> <file.mp4>`) and re-export the original public functions (`project_plane_kernel`, `validate_plane_geometry`, `parse_csv_planes`, `normalize_volume_to_uint8`, `run_pipeline`, `main`) so existing scripts and imports never break.
2. **Preserve Mirroring Fix:** Video export MUST apply `cv2.flip(frame, 1)` by default (configurable via UI/CLI toggle) so output videos are not mirrored.
3. **Test Gate:** Always run `python3 -m pytest -v` inside `.venv` after making changes. Every phase must end with 100% passing tests.
4. **Git Hygiene:** Never stage or commit `.nrrd`, `.mp4`, `data/`, or `.venv/` files. (Note: the sample `data/` files predate this rule and are already tracked; do not add new ones.)
5. **One Phase at a Time:** Only implement the phase explicitly requested by the user. Do not jump ahead to later phases.

---

## Target Folder Structure
```text
I2SE_Ex1/
├── Ex0.py                      # Backwards-compatible CLI wrapper (re-exports from src/)
├── app.py                      # Streamlit web UI (3D/2D synced views, controls, MP4 export)
├── benchmark.py                # CLI benchmark: Numba CPU vs. PyTorch GPU per-frame/batched (FPS & quality)
├── requirements.txt            # Project dependencies
├── README.md                   # Documentation, setup, screenshots, benchmark results
├── SRS.md                      # Software Requirements Specification (v2)
├── SDD.md                      # Software Design Document (v2 architecture, validation pipeline, GPU batching)
├── PROJECT_SUMMARY.md          # Engineering retrospective
├── CLAUDE.md                   # This file
├── benchmark_results/          # Committed nearest-vs-trilinear comparison PNGs (used by README)
├── src/
│   ├── __init__.py
│   ├── io_utils.py             # parse_csv_planes(), parse_csv_planes_detailed() (records skipped rows), normalize_volume_to_uint8(), load_nrrd_volume()
│   ├── geometry.py             # validate_plane_geometry() (native bool), plane_geometry_error() (reason)
│   ├── projection_cpu.py       # Numba project_plane_kernel() (CPU reference)
│   ├── projection_gpu.py       # PyTorch engine (mps / cuda / cpu, nearest & trilinear, batched project_iter/project_batch)
│   ├── pipeline.py             # load_valid_planes() -> PlaneReport, run_pipeline(), filter_valid_planes()
│   ├── video.py                # StreamingVideoWriter (constant memory, gray or BGR frames, cv2.flip)
│   └── viewer.py               # Streamlit-independent UI helpers (window/level, colormaps, 3D scene, export_mp4)
└── tests/
    ├── conftest.py             # puts the repo root on sys.path
    ├── test_ex0.py             # original v1 tests (self-contained copy of v1 code)
    ├── test_ex0_generalized.py
    ├── test_phase1_refactor.py
    ├── test_validation_reporting.py  # non-isosceles triangles rejected; 5-point/unreadable rows reported
    ├── test_gpu_parity.py      # CPU vs. GPU parity, trilinear accuracy, batching
    ├── test_benchmark.py
    ├── test_viewer.py
    └── test_app.py             # headless Streamlit AppTest
```

---

## Phased Execution Plan

Status: Phases 1–5 (including 3.5) are complete.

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