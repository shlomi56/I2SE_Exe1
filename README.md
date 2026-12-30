# I2SE_Exe1
Algorithm: Implementing a plane projection of 3D volume

> 📘 **Engineering retrospective:** [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) walks through every phase of v2 and v3: what was built, what went wrong, and what was learned.

## Overview
This repository implements a 3D-to-2D projection algorithm. It reads a 3D raster matrix from an `.nrrd` file, processes a series of cutting planes defined in a `.csv` file, and outputs the sequence of 2D projections as an `.mp4` video.

Version 2 restructures the original single-file CLI into a modular package and adds:

* **A PyTorch projection engine** for Apple Metal (`mps`), NVIDIA (`cuda`) or the CPU, with **nearest-neighbour** and **trilinear** interpolation, and batched rendering of many planes per GPU pass.
* **A benchmark script** comparing Numba CPU against the GPU engine (per-frame and batched), with nearest-vs-trilinear comparison images.
* **An interactive Streamlit web UI** with a synced 3D/2D view, display controls, streaming MP4 export and a benchmarks tab.

Version 3 turns the engine into a **multi-client server**:

* **Phones as clients.** Visitors scan a QR code and slice one of several volumes at the same time as everyone else. No installation is needed.
* **A live load dashboard** and **a load generator** that adds simulated phones next to the real ones.
* **A measured capacity:** one Apple M4 with 16 GB serves **190 clients** at 10 slices per second each (80% nearest, 20% trilinear), and 8 GB holds 455 volumes of 256×256×130 or 31 of 500³. See the [capacity report](docs/capacity/CAPACITY.md).
* **A cloud-scaling design** (design only): [SDD section 15](SDD.md#15-cloud-scaling-design).

To try it, go to [Running the Live Multi-Client Demo](#running-the-live-multi-client-demo).

The original command `python3 Ex0.py <file.nrrd> <file.csv> <file.mp4>` still works unchanged.

> [!IMPORTANT]
> **Key engineering insight: Phase 3.5, batched GPU projection.**
> Putting the projection on the GPU did not make it faster by itself. The first benchmark (Phase 3) showed the PyTorch engine on Apple MPS running at **224 FPS against 7,009 FPS for Numba CPU, about 30× slower**. Profiling showed GPU compute was not the bottleneck. Each 255×255 slice launched about 40 small GPU operations and made the CPU wait on the GPU several times (~0.7 ms per wait). That raised the cost to ~4.5 ms per frame, against 0.14 ms for Numba.
>
> Phase 3.5 changed the engine to project **many planes per GPU pass** (`project_batch()` / `project_iter()`), with no syncs inside a pass and one copy back to the CPU. This gave a **6–10× speedup on MPS**. In the Phase 3.5 run, nearest rose from 224 to 2,233 FPS (10.0×) and trilinear from 165 to **1,048 FPS (6.3×)**. A later re-run, shown in [Effect of batching](#effect-of-batching-onion-mps), measured 8.8× and 5.7× (944 FPS trilinear). Trilinear interpolation, which the Numba kernel does not offer, now runs at about 1,000 FPS. Numba CPU is still the fastest for nearest-neighbour on this hardware. See [Benchmark Results](#benchmark-results) for all numbers and [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md#the-big-engineering-insight-phase-35-why-just-put-it-on-the-gpu-isnt-enough) for the full diagnosis.

## Problem Statement
Given a 3D raster data matrix (M), and a plane (p). Compute the 2D matrix (image) of the projection of p in V.

## Problem Definition
Given a 3D matrix (M) of size sx*sy*sz byte values (the entry M[x][y][z] is an unsigned integer value of 8, 16, 32 bits), where 1<=sx,sy,sz<2^10 and 0<=x<sx, 0<=y<sy, 0<=z<sz.

Out-of-bounds sampling: If a calculated point on the plane falls outside the boundaries of the 3D matrix, its value in the 2D projection is strictly defined as `0`.

## Implementation Requirements
* **Design First:** The implementation is secondary to the design. A well-structured, modular, and optimized approach is required.
* **Language Agnostic:** The code is implemented in Python
* **Stability:** The code must be correct and stable, properly handling file parsing, coordinate calculations, and out-of-bounds matrix indexing.
* **Performance / Runtime:** Code efficiency is highly prioritized due to the scale of the matrices.
  * Given a matrix of size 500^3 bytes, a runtime of **at least 30 FPS is a must**.
  * A runtime of **at least 100 FPS is expected**.
  (On an M2 Mac 2013).

## Architecture

For the reasoning behind this design and how it developed phase by phase, see [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md#complete-phase-by-phase-breakdown).

```text
I2SE_Ex1/
├── Ex0.py                 # CLI entry point; re-exports the original public functions
├── app.py                 # Streamlit web UI
├── benchmark.py           # Multi-backend benchmark (table + comparison PNG)
├── requirements.txt
├── requirements-server.txt  # extra packages for server/ only
├── src/
│   ├── io_utils.py        # parse_csv_planes(), normalize_volume_to_uint8(), load_nrrd_volume()
│   ├── geometry.py        # validate_plane_geometry() -> bool
│   ├── projection_cpu.py  # project_plane_kernel(): Numba parallel kernel (reference)
│   ├── projection_gpu.py  # PyTorch engine: device selection, nearest/trilinear, batching
│   ├── volume_store.py    # VolumeStore: many volumes in memory, with a budget and LRU eviction
│   ├── pipeline.py        # run_pipeline(): NRRD + CSV -> validated planes -> MP4
│   ├── video.py           # StreamingVideoWriter: frames go straight to disk, flipped by default
│   └── viewer.py          # UI helpers: window/level, colormaps, 3D scene, MP4 export
├── server/                # multi-client server (python3 -m server)
│   ├── app.py             # phone page, QR page, dashboard and WebSocket
│   ├── scheduler.py       # CPU and GPU render threads, newest request wins
│   ├── planes.py          # checks planes placed by phones
│   ├── metrics.py         # load figures for the dashboard
│   ├── network.py         # address detection and QR code
│   ├── drags.py           # simulated drags of the 3D plane, for loadgen
│   ├── loadgen.py         # simulated phones (python3 -m server.loadgen)
│   ├── capacity.py        # capacity sweep (python3 -m server.capacity)
│   └── static/            # phone page, QR page, dashboard
├── docs/                  # capacity report, presentation, demo runbook
├── tests/                 # pytest suite (459 tests)
├── benchmark_results/     # nearest-vs-trilinear comparison images
└── data/                  # sample volumes (.nrrd) and cutting planes (.csv)
```

| Module | Responsibility |
| :--- | :--- |
| `src/io_utils.py` | Reads 3- and 4-point CSV rows (with optional leading point count, `#` comments and headers). Rows it cannot read (for example 5 points, mismatched columns, non-numeric or `inf` values) are never dropped silently: each is warned about and recorded with its line number and reason. Loads NRRD files and scales any integer or float type to `uint8`. |
| `src/geometry.py` | Validates a plane: both legs equal (`\|a1-b\| = \|a2-c\|`, so a 3-point triangle must be isosceles) and top edge no longer than the base. Returns the reason when a plane is invalid. |
| `src/projection_cpu.py` | The original Numba kernel: nearest-neighbour sampling, parallel over output rows, 0 outside the volume. |
| `src/projection_gpu.py` | `Projector` / `TorchProjector`: one API for all backends. `auto` picks `mps` → `cuda` → `cpu`. `project_batch()` / `project_iter()` render many planes per device pass with one copy back to the CPU. |
| `src/pipeline.py` | `load_valid_planes()`: one loading step that returns the valid planes plus every skipped row (unreadable or invalid geometry), used by the CLI and the UI. CLI pipeline: load, project, stream to MP4. |
| `src/video.py` | `StreamingVideoWriter`: writes each frame as it is produced (memory does not grow with frame count). Accepts grayscale or colour frames and applies `cv2.flip(frame, 1)` by default so videos are not mirrored. |
| `src/viewer.py` | Streamlit-independent UI logic, so it can be unit tested. |
| `src/volume_store.py` | `VolumeStore`: keeps many volumes ready in main and GPU memory, within a budget. Evicts the least recently used one that is not in use. |
| `server/` | The multi-client server: see [SDD section 12](SDD.md#12-multi-client-server-phase-7). |

**Data flow:** `.nrrd` → `load_nrrd_volume` → uint8 volume · `.csv` → `parse_csv_planes` → `validate_plane_geometry` → planes → `Projector` (Numba or PyTorch) → float32 frames → `StreamingVideoWriter` → `.mp4`.

### Projection engines
| Backend | Interpolation | Notes |
| :--- | :--- | :--- |
| Numba CPU | nearest | The reference implementation, used by the CLI. |
| PyTorch `cuda` / `cpu` | nearest, trilinear | Nearest output is identical to Numba (float64 coordinates). Trilinear uses `torch.nn.functional.grid_sample`. |
| PyTorch `mps` (Apple Silicon) | nearest, trilinear | MPS has no float64, so coordinates are float32. Nearest matches Numba on ≥ 99.99% of pixels on the sample data. 3-D `grid_sample` is not available on MPS, so trilinear uses an equivalent 8-corner gather. A test checks it agrees with `grid_sample`. |

Trilinear samples within one voxel of the boundary fade smoothly to 0. Nearest uses the same rounding as Numba (round half to even), so the engines agree exactly on `.5` ties.

## Setup & Execution Guide

### 1. Prerequisites
* **Python 3.9+** (`python3 --version`)
* **Git** (`git --version`)
* System C/C++ compiler tools (required by Numba/LLVM depending on the OS).
* Optional GPU: Apple Silicon (Metal/MPS) or an NVIDIA GPU with CUDA. Without one, everything runs on the CPU.

### 2. Clone the Repository
```bash
git clone https://github.com/shlomi56/I2SE_Exe1.git
cd I2SE_Exe1
```

### 3. Create a Virtual Environment and Install Dependencies
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
`requirements.txt` installs `numpy`, `numba`, `pynrrd`, `opencv-python`, `torch`, `streamlit`, `plotly` and `pytest`. For CUDA, install the matching `torch` build from [pytorch.org](https://pytorch.org/get-started/locally/) if the default wheel is CPU-only on your platform.

For the multi-client server, also run `pip install -r requirements-server.txt` (`fastapi`, `uvicorn`, `websockets`, `segno`, `psutil`). The CLI, benchmark and Streamlit UI do not need it.

### 4. Run the Test Suite
```bash
python3 -m pytest -v
```

## Usage

### Command line (`Ex0.py`)
```bash
python3 Ex0.py <file.nrrd> <file.csv> <file.mp4> [--no-flip]

# example
python3 Ex0.py data/onion.nrrd data/onion.csv onion.mp4
```
Rows that cannot be rendered are never dropped silently. Each one prints a warning with its CSV line number and the reason, and the summary line counts them:
```text
Warning: CSV line 2 skipped: expected 3 or 4 points (9 or 12 coordinates), got 5 points (15 coordinates)
Warning: CSV line 3 skipped: invalid geometry: triangle is not isosceles: legs |a-b| = 108.167 and |a-c| = 94.868 differ
Loaded 2 cutting planes from 'planes.csv' (2 CSV row(s) skipped: 1 unreadable, 1 with invalid geometry).
```
The run exits with code 1 if no valid plane is left. The reported FPS covers projection only, not video encoding. `--no-flip` turns off the horizontal flip.

Existing imports keep working:
```python
from Ex0 import project_plane_kernel, validate_plane_geometry, parse_csv_planes, \
    normalize_volume_to_uint8, run_pipeline, main
```

### Streamlit web UI (`app.py`)
```bash
streamlit run app.py
```
Then open http://localhost:8501.

* **Data:** quick-load any sample from `data/` (the matching CSV is selected automatically), or upload your own `.nrrd` and `.csv`. Volumes, planes and projectors are cached with `st.cache_resource`.
* **Skipped-row banner:** if any CSV row is unreadable or geometrically invalid, a warning banner shows the count and a table of line numbers and reasons. Those rows are not rendered.
* **Viewer tab:** a 3D Plotly view of the volume bounding box, the plane trajectory and the active cutting plane (corners labelled), next to the projected 2D slice.
* **Sidebar controls:** slice scrubber, backend (`auto` / `cpu` / `gpu`), interpolation (`nearest` / `trilinear`), window/level contrast, colormap (Grayscale, Bone, Viridis, Inferno) and a horizontal-flip toggle.
* **Export tab:** renders every plane with the current settings, streaming frames from `Projector.project_iter()` into `StreamingVideoWriter`, then offers a download button. The video uses the `mp4v` codec (same as the CLI). VLC or QuickTime play it; some browsers cannot play it inline.
* **Benchmarks tab:** runs the backend comparison on the loaded dataset and shows FPS and speedup charts, the results table and the nearest-vs-trilinear comparison.

### Benchmark script (`benchmark.py`)
```bash
python3 benchmark.py <file.nrrd> <file.csv> [--repeats N] [--device auto|gpu|cpu|mps|cuda]
                     [--png out.png] [--frame K] [--no-flip] [--batch-samples N]

# example
python3 benchmark.py data/onion.nrrd data/onion.csv --repeats 5
```
Prints FPS, total render time, speedup over Numba and pixel agreement with the Numba output for each backend. It also saves a nearest-vs-trilinear PNG to `benchmark_results/<dataset>_nearest_vs_trilinear.png`.

## Running the Live Multi-Client Demo

The [demo runbook](docs/DEMO_RUNBOOK.md) has the full rehearsal checklist, the backup plan and the shot list for the backup video.

**1. Start the server** (terminal 1). It loads every sample volume in a few seconds, then prints a QR code and the addresses.
```bash
pip install -r requirements-server.txt      # once
python3 -m server
```
The computer and the phones must be on the same network. If macOS asks, allow incoming connections. If the QR code shows the address of the wrong network, restart with `--host <address>`; to use another port, add `--port 8080`.

**2. Open the dashboard** on the projector: <http://127.0.0.1:8000/dashboard>. Visitors scan its QR code, or the full-screen one at <http://127.0.0.1:8000/join>.

On the phone, drag the orange points to tilt and resize the cutting plane, drag the white centre to move it along its normal, and drag anywhere else to turn the box. "3 pts" and "4 pts" choose a triangle or a trapezoid. "Preset slices" switches to a slider through the planes of the CSV file.

**3. Add simulated phones** (terminal 2). They join one by one over 30 seconds, next to the real phones. Ctrl+C stops them.
```bash
python3 -m server.loadgen --clients 130 --fps 10 --ramp 30 --duration 60
```

![Load dashboard with 130 simulated phones](docs/images/dashboard.png)

*130 simulated phones on an Apple M4. The address is an example.*

"Thread busy %" is the share of time a render thread works on slices. It is not hardware GPU utilization.

| Option of `server.loadgen` | Meaning |
| :--- | :--- |
| `--url` | Server address (default `http://127.0.0.1:8000/`) |
| `--clients`, `--fps` | Number of simulated phones, and slider positions per second for each |
| `--trilinear-ratio` | Share of clients using trilinear (default 0.2) |
| `--ramp`, `--duration` | Seconds to add the clients, and seconds at full load |
| `--mode arbitrary` | Drag the 3D cutting plane with 3 or 4 points, instead of scrubbing through the preset slices |
| `--json FILE` | Save the summary |

### Measured capacity

| Load per client | This server (measured) | 1 Gbps link | 10 Gbps link |
| :--- | ---: | ---: | ---: |
| 80% nearest / 20% trilinear, 10 slices/s | **190 clients** | 972 | 9,721 |
| 80% nearest / 20% trilinear, 30 slices/s | **65 clients** | 324 | 3,240 |

With random planes dragged in the 3D view instead of preset slices, the 10 slices/s load held at **168 clients** (150 in every repeat), at 4.5 KB per slice. Those planes have about half the pixels of the preset slices.

> **Working sizes on Apple GPUs:** MPS compiles its operations again for every new tensor size, and a dragged plane changes size with almost every request. The engine therefore pads each GPU pass to a few fixed sizes. A trilinear slice of a new size now takes about 2 ms instead of 17 ms, and the images are byte-identical. See [SDD section 5.4](SDD.md#54-working-sizes-on-mps-phase-11).

Rendering is the limit, not the network. The [capacity report](docs/capacity/CAPACITY.md) has all workloads, the service level and the method. The simulated clients ran on the server machine, so the measured numbers are conservative lower bounds. `python3 -m server.capacity` repeats the measurement in about eight minutes; `--arbitrary-only` repeats just the check with dragged 3D planes, in about two.

## Benchmark Results

**Hardware:** Apple M4 (10-core CPU), 16 GB RAM, macOS 26.7 · Python 3.9.6, PyTorch 2.8.0 (MPS), Numba CPU.
**Method:** `python3 benchmark.py <nrrd> <csv> --repeats 5`. Median of 5 runs; warm-up (JIT compilation, GPU start-up) excluded. Timings include copying every frame back to the CPU, as video export requires.

### Frames per second by backend

| Dataset | Volume | Planes | Numba CPU | GPU nearest per-frame | GPU nearest batched | GPU trilinear per-frame | GPU trilinear batched |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Onion | 256×256×130 uint8 | 120 | **6,486** | 602 | 1,972 | 452 | 944 |
| Swiss Roll | 256×256×130 uint32 | 120 | **6,434** | 621 | 1,963 | 422 | 948 |
| Biscuit Cake | 256×256×130 uint16 | 120 | **7,019** | 611 | 2,060 | 456 | 895 |
| MR Head | 256×256×130 int16 | 280 | **7,138** | 632 | 2,119 | 444 | 907 |
| Croissant | 500×500×500 uint8 | 100 | **2,390** | 333 | 382 | 187 | 190 |

GPU nearest matches the Numba output on 100% of pixels for the 256×256×130 volumes in uint8/uint16/uint32, and ≥ 99.996% on MR Head and Croissant (MPS float32, see above). Trilinear is meant to differ: it interpolates instead of picking the nearest voxel.

### Effect of batching (Onion, MPS)

| GPU engine version | Nearest FPS | Trilinear FPS |
| :--- | ---: | ---: |
| v1: one plane per call, CPU–GPU sync inside each frame | 224 | 165 |
| v2 per-frame: one plane per call, no syncs inside the frame | 602 | 452 |
| v2 batched: `project_batch()`, many planes per GPU pass | **1,972** | **944** |
| Gain, v1 → v2 batched | **8.8×** | **5.7×** |

### Reading the results
* **Performance requirement met by every backend.** On the 500³ Croissant volume, Numba runs at 2,390 FPS (required: 30, expected: 100). The slowest GPU mode, trilinear at 190 FPS, also exceeds 100.
* **Numba CPU is the fastest backend on this machine.** A 256×256 frame takes about 0.15 ms in the parallel Numba kernel. PyTorch runs each step as a separate pass over millions of samples, and that overhead dominates at these frame sizes. The GPU engine is worth using mainly for **trilinear interpolation**, which the Numba kernel does not provide.
* **Batching** removes per-frame GPU sync and transfer costs: about 3.3× for nearest and 2× for trilinear on the 256×256×130 datasets. On Croissant the gain is small: frames are large, so each pass is already efficient, and the volume exceeds 2²⁴ voxels, which forces slower 64-bit indexing on MPS.

### Nearest neighbour vs. trilinear
Top: full slice with the zoom region outlined. Bottom: 8× zoom on the region with the strongest edges. Nearest neighbour shows stair-stepped edges; trilinear gives smooth gradients.

**Onion**

![Onion: nearest neighbour vs. trilinear](benchmark_results/onion_nearest_vs_trilinear.png)

**Swiss Roll**

![Swiss Roll: nearest neighbour vs. trilinear](benchmark_results/swiss_roll_nearest_vs_trilinear.png)

## Testing

```bash
python3 -m pytest -v      # 459 tests
```

| File | Tests | Covers |
| :--- | ---: | :--- |
| `tests/test_ex0.py` | 9 | Original v1 checks (geometry, normalisation, kernel). Self-contained: it carries its own copy of the v1 code. |
| `tests/test_ex0_generalized.py` | 124 | Regression tests through the `Ex0` public API: normalisation, CSV parsing, kernel edge cases, CLI arguments, missing files. |
| `tests/test_phase1_refactor.py` | 8 | `Ex0` re-exports, `bool` geometry results, streaming writer flip, skipping invalid planes. |
| `tests/test_validation_reporting.py` | 31 | Non-isosceles triangles rejected by the validator and never rendered by the pipeline or CLI; 5-point rows and other unreadable rows (mismatched columns, non-numeric, `inf`/`nan`) warned about with line number and reason and reported by the CLI and UI. |
| `tests/test_gpu_parity.py` | 69 | Device selection; nearest-neighbour parity with Numba (hand-made, random and real-data planes, `.5` ties); trilinear exactness on a linear volume; zeros outside the volume; `grid_sample` vs. 8-corner gather; batching order, chunking and fallbacks. |
| `tests/test_benchmark.py` | 4 | Benchmark table, PNG output, error handling, edge-crop selection. |
| `tests/test_viewer.py` | 17 | Window/level, colormaps, 3D scene, upload loading, MP4 export (decoded to check frame count, colour and flip). |
| `tests/test_app.py` | 7 | Headless Streamlit runs (`AppTest`): startup, every control, dataset switching, export, benchmark tab, upload mode, skipped-row banner. |
| `tests/test_concurrency.py` | 6 | Many threads rendering at once give the same images as one thread, on every engine. |
| `tests/test_volume_store.py` | 14 | Memory budget, LRU eviction, volumes in use are kept, one shared load for concurrent callers. |
| `tests/test_server.py` | 52 | Scheduler, address detection, message checking, dashboard figures, and a real server with 24 clients checking that each gets its own slice. |
| `tests/test_interactive_plane.py` | 64 | Planes placed by phones: valid, invalid and oversized points, mixed shapes and modes, same image as the preset slice. |
| `tests/test_size_buckets.py` | 13 | Padding GPU passes to a few working sizes: byte-identical images, few sizes, new image sizes as fast as known ones. |
| `tests/test_loadgen.py` | 41 | Simulated phones, simulated plane drags, dropped positions and timeouts, Ctrl+C, capacity search and report. |

GPU tests run on the PyTorch CPU device and on every GPU found (`mps` / `cuda`). Tests that need the sample data are skipped if `data/` is missing. Server tests are skipped if the packages in `requirements-server.txt` are missing.

## Dataset Overview

This repository contains various 3D volumetric datasets (stored in NRRD format). Below is an overview of the available volumes, demonstrating axial, coronal, sagittal, and oblique slices.

### 1. Biscuit Cake
<img width="1760" height="506" alt="biscuit_cake" src="https://github.com/user-attachments/assets/db6d4822-0951-46d1-9078-08ab6acaf1ab" />

* **File:** `biscuit_cake.nrrd` (planes: `biscuit_cake.csv`, 120)
* **Dimensions:** 256 x 256 x 130
* **Voxel Size:** 1 x 1 x 1.3 mm
* **Type:** uint16

---

### 2. Swiss Roll
<img width="1760" height="506" alt="swiss_roll" src="https://github.com/user-attachments/assets/4d779254-db09-4fae-aeb2-919ed991d8f8" />

* **File:** `swiss_roll.nrrd` (planes: `swiss_roll.csv`, 120)
* **Dimensions:** 256 x 256 x 130
* **Voxel Size:** 1.1 x 1.1 x 1.43 mm
* **Type:** uint32

---

### 3. Onion
<img width="1760" height="506" alt="onion" src="https://github.com/user-attachments/assets/c2422155-1c79-470f-aa42-7bc5d52cf850" />

* **File:** `onion.nrrd` (planes: `onion.csv`, 120)
* **Dimensions:** 256 x 256 x 130
* **Voxel Size:** 0.55 x 0.55 x 0.715 mm
* **Type:** uint8

---

### 4. Croissant
<img width="1760" height="506" alt="croissant" src="https://github.com/user-attachments/assets/08b385c4-4884-4404-aa80-3c9c6d57a0a0" />

* **File:** `croissant.nrrd` (planes: `croissant.csv`, 100)
* **Dimensions:** 500 x 500 x 500
* **Voxel Size:** 0.37 x 0.37 x 0.37 mm
* **Type:** uint8

---

### 5. MR Head
<img width="1760" height="506" alt="MRHead_1" src="https://github.com/user-attachments/assets/a55cd669-ba34-4523-826f-7156f7421127" />

* **File:** `MRHead_1.nrrd` (planes: `head.csv`, 280)
* **Dimensions:** 256 x 256 x 130
* **Voxel Size:** 1 x 1 x 1.3 mm
* **Type:** int16

Additional plane files: `edge_cases.csv` (14 planes, 7 deliberately invalid) and `lecturer_example.csv` (4 planes, 2 invalid).

## Original CLI Results (v1)
The first version (single-file `Ex0.py`) was benchmarked on an Apple Silicon M4 MacBook Pro across the 5 datasets. It exceeded the required 30 FPS minimum (NFR-01) and the 100 FPS target (NFR-02) for the 500x500x500 matrix.

| Scan Name | Dimensions | Frames Generated | Performance (FPS) | Output File |
| :--- | :--- | :--- | :--- | :--- |
| Croissant | 500 x 500 x 500 | 150 | 1967.35 FPS | https://github.com/user-attachments/assets/2ad93e57-3d53-4481-b7b1-e0db636fa8b2 |
| MR Head | 256 x 256 x 130 | 130 | 5691.36 FPS | https://github.com/user-attachments/assets/20653681-83bb-41d2-9af9-b12730b9d910 |
| Onion | 256 x 256 x 130 | 130 | 5541.21 FPS | https://github.com/user-attachments/assets/fba44435-9410-45bd-9a2b-74d3e5d25dec |
| Swiss Roll | 256 x 256 x 130 | 130 | 5511.77 FPS | https://github.com/user-attachments/assets/27b450ff-a889-49b1-89b6-ebdd24ced08f |
| Biscuit Cake | 256 x 256 x 130 | 130 | 5606.46 FPS | https://github.com/user-attachments/assets/335ec5ae-e305-4460-b2ee-729ffb46252f |

These v1 videos were not mirror-corrected. v2 flips frames horizontally by default (`--no-flip` restores the old orientation).

## Known Issues
See [ISSUES](ISSUES) for the full list. Status in v2:
* **ISU-2 (geometry validation):** planes are now validated; invalid ones (including non-isosceles triangles) are reported with line number and reason and never rendered. Degenerate (zero-area) and non-coplanar shapes are not checked yet.
* **ISU-6 (video writer init):** the writer is checked before any frame is written, and the run exits with an error if it cannot open.
* **Half-pixel gaps:** when a row's horizontal offset is exactly `.5`, the kernel rounds two neighbouring samples into the same column and leaves the next one black. This affects 60 of the 280 MR Head planes. The GPU engine reproduces it on purpose to stay identical to Numba.
* ISU-1, ISU-3, ISU-4 and ISU-5 are unchanged.

## Documentation
* [Project Summary & Engineering Retrospective](PROJECT_SUMMARY.md) - Phase-by-phase account of v2 and v3, including the Phase 3.5 GPU batching analysis.
* [Software Requirements Specification (SRS)](SRS.md) - What the system must do: functional and non-functional requirements (validation rules, GPU engine, streaming export, web UI, multi-client server), use cases and a traceability table.
* [Software Design Document (SDD)](SDD.md) - How it is built: modular architecture, validation pipeline, GPU batching (Phase 3.5), the multi-client server, the capacity model and the cloud-scaling design.
* [Capacity report](docs/capacity/CAPACITY.md) - Measured limits of the server, with the raw data.
* [Presentation](docs/presentation.html) - Six slides. Download it and open it in a browser; it works offline and prints to PDF.
* [Demo runbook](docs/DEMO_RUNBOOK.md) - Commands, rehearsal checklist and backup video.
* [CLAUDE.md](CLAUDE.md) - Project rules and the phased roadmap.
