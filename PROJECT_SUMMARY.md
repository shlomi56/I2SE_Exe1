# `I2SE_Ex1` v2 and v3 — Project Summary & Engineering Retrospective

## Executive Summary
Over five structured phases—plus a critical mid-project optimization (**Phase 3.5**)—we transformed a single-file medical image slicing script (`Ex0.py`) into version 2: a modular, cross-platform, GPU-accelerated 3D volume slicing platform with an interactive web UI and **269 passing automated tests**.

While every phase added major capabilities, the defining engineering lesson of this project came from **Phase 3.5**: proving through empirical benchmarking that naive GPU acceleration can be *slower* than an optimized CPU kernel, diagnosing the exact synchronization bottleneck, and engineering a batched GPU pipeline that delivered up to a **$10\times$ speedup**.

Version 3 (Phases 6–11) then turned this single-user platform into a **multi-client server**. Phones join by QR code, a dashboard shows the load live, and a measured capacity report states what one machine can serve: **about 190 clients** at 10 preset slices per second each, or 150 that drag their own plane. The suite has grown to **460 tests**. See [Version 3](#version-3-from-one-user-to-many-phases-611).

---

## The Big Engineering Insight: Phase 3.5 (Why "Just Put It on the GPU" Isn't Enough)

### 1. The Discovery (Phase 3 Benchmark)
After building the PyTorch GPU engine in Phase 2 and verifying bit-exact/near-exact parity with the original Numba CPU kernel, Phase 3 benchmarked all backends on Apple Silicon (MPS). The result was counterintuitive:
* **Numba CPU:** `7,008.9 FPS` ($0.0171\text{ s}$ for 120 planes on `onion`)
* **GPU Nearest (per-frame MPS):** `223.6 FPS` ($0.5367\text{ s}$) — **~$30\times$ slower than CPU**
* **GPU Trilinear (per-frame MPS):** `165.2 FPS` ($0.7262\text{ s}$)

### 2. Root Cause Diagnosis
The bottleneck was **not** raw GPU compute—it was **per-frame host–device overhead**:
* On small slices ($\approx 255 \times 255$ pixels), Numba's compiled CPU loop finishes a frame in **$0.14\text{ ms}$**.
* Running PyTorch one frame at a time launched ~40 small GPU operations per slice and triggered multiple CPU–GPU synchronization waits ($\approx 0.7\text{ ms}$ per wait on MPS), inflating per-frame cost to **~$4.5\text{ ms}$**.

### 3. The Phase 3.5 Solution: Chunked Batched Projection
Instead of accepting slow GPU performance or abandoning the GPU engine, we introduced **Phase 3.5** to redesign `src/projection_gpu.py`:
* Added `project_batch(planes)` and `project_iter(planes)` to group planes into chunks of $\approx 4\text{M}$ samples (configurable via `max_samples`).
* Each chunk executes in a **single batched GPU pass** with **zero per-frame synchronization waits** and **one copy back to CPU**.
* Kept the single-frame `project()` API intact for interactive UI scrubbing, routed through the same underlying engine so all parity tests cover both paths.
* `project_iter()` yields frames one at a time, keeping memory usage bounded for streaming MP4 export.

### 4. The Impact (Before vs. After on `onion`, 120 planes, Apple MPS)

| Backend | Phase 3 (Per-Frame) | Phase 3.5 (Batched) | Batching Gain | Parity vs. Numba |
| :--- | :--- | :--- | :--- | :--- |
| **GPU Nearest (MPS)** | $0.5367\text{ s}$ (`224 FPS`) | $0.0537\text{ s}$ (`2,233 FPS`) | **$10.0\times$** | $100\%$ |
| **GPU Trilinear (MPS)** | $0.7262\text{ s}$ (`165 FPS`) | $0.1145\text{ s}$ (`1,048 FPS`) | **$6.3\times$** | Smooth (anti-aliased) |
| **Numba CPU (Baseline)** | $0.0180\text{ s}$ (`6,667 FPS`) | — | — | Reference |

These are the numbers of the Phase 3.5 run. The README, the slides and the [appendix](#appendix-measurements) use a later run with 5 repeats: 1,972 FPS nearest, 944 FPS trilinear and 6,486 FPS for Numba.

### 5. The Takeaway
Phase 3.5 turned a simple feature upgrade into a genuine systems-engineering result:
* **Numba CPU** remains the fastest option for small nearest-neighbor slices because it runs as a single fused native loop with zero launch overhead.
* **Batched PyTorch GPU** eliminates host–device stalls, clears **$1,000+\text{ FPS}$** for **trilinear interpolation** (which Numba doesn't provide), scales cleanly to larger $500^3$ volumes and NVIDIA CUDA machines, and feeds the web UI's streaming video exporter without memory spikes.

---

## Complete Phase-by-Phase Breakdown

### Phase 0: Engineering Guardrails (`CLAUDE.md`)
* Established non-negotiable project rules: strict backwards compatibility for `Ex0.py`, default horizontal-flip orientation fix, $100\%$ pytest gate after every phase, and a phased roadmap on branch `feature/v2-gpu-ui`.

### Phase 1: Modular Refactor & Streaming Pipeline (`141 tests`)
* Split the monolithic `Ex0.py` into a clean `src/` package: `io_utils.py`, `geometry.py`, `projection_cpu.py`, `video.py`, and `pipeline.py`.
* Kept `Ex0.py` as a thin, backwards-compatible CLI wrapper re-exporting all original public functions (plus `--no-flip`).
* Replaced in-memory frame buffering (`frames = []`) with `StreamingVideoWriter` for constant $O(1)$ memory during MP4 export.
* Fixed `validate_plane_geometry` to return a native Python `bool` and wired it into `run_pipeline` to warn and skip invalid planes.
* Moved tests into `tests/` and added regression tests covering re-exports, flip toggling, and invalid-plane handling.

### Phase 2: Cross-Platform PyTorch GPU Engine & Parity (`189 tests`)
* Built `src/projection_gpu.py` with automatic device selection (`mps` $\rightarrow$ `cuda` $\rightarrow$ Numba `cpu` fallback) and a unified `Projector` interface.
* Implemented both **nearest-neighbor** and **trilinear** interpolation.
* **Solved real-world Apple MPS limitations:**
  * PyTorch 2.8 lacks 3D `grid_sample` on MPS; implemented an equivalent manual trilinear path for MPS and verified it against `grid_sample` via automated tests.
  * Resolved `float32` vs. `float64` rounding discrepancies on MPS to achieve **$100\%$ pixel parity** on `onion` and `swiss_roll`, and **$99.996\%$** on `MRHead`.
  * Documented a pre-existing half-pixel rounding edge case in the original Numba kernel and preserved its behavior for strict backwards compatibility.

### Phase 3: Multi-Backend Benchmarking & Visual Quality (`193 tests`)
* Built `benchmark.py` with warmup runs, median timing over $N$ repeats, FPS, speedup multipliers, and Numba pixel-parity metrics.
* Generated 2×2 visual comparison PNGs (`benchmark_results/`) with $8\times$ edge zooms clearly illustrating nearest-neighbor stair-stepping versus trilinear smoothing.

### Phase 3.5: Batched GPU Optimization (`214 tests`)
* Diagnosed the per-frame MPS synchronization bottleneck discovered in Phase 3.
* Implemented chunked batching (`project_batch` / `project_iter`) for a **$6\text{–}10\times$ GPU speedup** and added 21 new parity tests covering batching, chunk boundaries, degenerate planes, and large-volume fallbacks.

### Phase 4: Interactive Streamlit Web UI (`237 tests`)
* Built `app.py` and a testable `src/viewer.py` module using **Streamlit** and **Plotly**.
* **Viewer Tab:** Synchronized 3D Plotly volume bounding box + active cutting plane alongside the 2D projected slice, with sidebar controls for slice scrubbing, backend (`auto`/`cpu`/`gpu`), interpolation (`nearest`/`trilinear`), window/level contrast, colormaps (`Grayscale`, `Bone`, `Viridis`, `Inferno`), and horizontal flip.
* **Export Tab:** Streams frames directly from `Projector.project_iter()` into `StreamingVideoWriter` (now supporting color frames) with a progress bar and one-click MP4 download.
* **Benchmarks Tab:** Runs live multi-backend benchmarks with interactive FPS/speedup bar charts and nearest-vs-trilinear edge previews.
* Added 23 unit and headless Streamlit `AppTest` tests (`tests/test_viewer.py`, `tests/test_app.py`).

### Phase 5: Documentation, Cleanup & Merge (`237 tests`)
* Rewrote `README.md` with the v2 architecture, setup/usage instructions, 5-dataset benchmark tables, and embedded comparison images.
* Updated `CLAUDE.md` and `.gitignore` (`*.mp4`, `*.nrrd`), deleted the obsolete v1 `build_project.py` script, and merged `feature/v2-gpu-ui` cleanly into `main`.

### Post-Phase 5: Closing the v1 Grading Remarks (`269 tests`)
* **Non-isosceles triangles:** confirmed that a 3-point triangle with unequal legs is rejected by `src/geometry.py` and never rendered. Added `plane_geometry_error()` so the warning states the reason and the CSV line number.
* **Unsupported rows (e.g. 5 points):** `src/io_utils.py` no longer drops any row silently. Rows with an unsupported point count, mismatched columns, a non-numeric value or `inf`/`nan` are warned about and recorded with line number and reason. The CLI prints each one plus a summary count, and the Streamlit UI shows a banner with a table of skipped rows.
* **Documentation:** rewrote `SRS.md` for the v2 requirements and added `SDD.md` (Software Design Document) covering the modular architecture, data flow, validation pipeline and the Phase 3.5 GPU batching design. Both are linked from `README.md`.
* Added 32 tests (`tests/test_validation_reporting.py` and a UI banner test), bringing the suite from 237 to 269.

---

## Version 3: From One User to Many (Phases 6–11)

### Phase 6: Safe Shared Engine (`289 tests`)
* **Found a crash that v2 never showed.** Eight threads calling the Numba kernel at once abort the whole Python process, because Numba's default threading layer does not allow concurrent parallel calls. A process-wide lock inside `project_plane_kernel` fixes it for every caller, and the new concurrency test does crash on the v2 code.
* **Cut GPU memory for the 500³ volume from about 2,018 MB to 128 MB** for both interpolation modes. All projectors share one `uint8` copy instead of keeping float32 copies of their own. The output is unchanged.
* Added `VolumeStore`, which keeps many volumes ready within a memory budget and evicts the least recently used one.

### Phase 7: Multi-Client Server and Phone Client (`328 tests`)
* One FastAPI process with WebSockets and two render threads: Numba for nearest, PyTorch for batched trilinear.
* **Newest request wins.** Each client has one waiting request, so fast scrubbing never builds a backlog.
* A phone page that works offline, and a QR code with an automatically detected address. A browser check caught that the QR code was cropped and could not be scanned.

### Phase 8: Live Load Dashboard (`341 tests`)
* Clients, slices per second, round trip, thread busy %, memory and load per volume. Phones measure the round trip themselves, so it includes the network.
* The figures agreed with the clients' own counts, and five viewers caused no measurable slowdown.

### Phase 9: Load Generator and Capacity Report (`375 tests`)
* `server.loadgen` simulates phones, and `server.capacity` searches for the largest number that still meets the service level (p95 of at most 100 ms, at most 5% dropped).
* **Result:** about 190 clients in the mixed load, on preset slices. A 1 Gbps link would carry 972, so rendering is the limit. Details are in the [capacity report](docs/capacity/CAPACITY.md).
* **Found before the demo:** macOS terminals allow only 256 open files per process, which would have stopped the server near its limit of 250 clients. It now raises that limit when it starts.
* **Two measurement errors caught by checking odd results.** Worker processes started later and later because `time.monotonic()` starts at zero in each process on this Python version. A memory check was too high by exactly one volume because the check itself still held a reference to it.

### Phase 10: Documentation and Demo
* Updated the [SRS](SRS.md), [SDD](SDD.md) and [README](README.md), including a [cloud-scaling design](SDD.md#15-cloud-scaling-design) (design only).
* Added a six-slide [presentation](docs/presentation.html) and a [demo runbook](docs/DEMO_RUNBOOK.md).

### Phase 11: Interactive Plane on the Phone (`439 tests`)
* Phones show the volume's bounding box in 3D, and users drag the points of the cutting plane. The page stores the plane as a centre, directions and lengths, so every drag gives a valid triangle or trapezoid.
* The server accepts 3 or 4 points next to the slice index, checks them, and limits images to 1024 × 1024 pixels.
* **Found while testing:** the sample volumes do not store their axes in the usual order, so a plane of constant z in the MRHead volume is sagittal. The presets now use the orientation in the file header.
* **Found later, by load-testing dragged planes (`459 tests`):** Apple GPUs compile their operations again for every new image size, so a single phone dragging in trilinear could fill the GPU thread. The engine now pads each pass to a few fixed sizes: about 2 ms instead of 17 ms for a new size, with byte-identical images. The mixed load with dragged planes then held at 168 clients (150 in every repeat).

### After Phase 11: Audit and Cleanup (`460 tests`)
* Compared every document with the code, shortened the README and moved its older details into this file, the [SDD](SDD.md) and [docs/DATASETS.md](docs/DATASETS.md).
* Rewrote `data/edge_cases.csv`, which came with another point order and referred to files that are not in this repository.
* `server.capacity` now repeats the dragged-plane check by itself. The repeats behind the "150 in every repeat" figure had been run by hand.
* Afterwards (`463 tests`): the server no longer skips volumes without a planes CSV. It generates axial preset slices for them.
* Three synthetic 500³ volumes (nautilus, pomegranate, gyroid bone) joined the sample data: eight volumes, 1,082 MB when loaded (`466 tests`). The capacity figures in this document were measured with the original five.
* The local web UI got an interactive 3D mode (`498 tests`): its plane is dragged as on the phone, without a CSV.

### What v3 taught us
* **The fastest engine depends on the job.** The Phase 3.5 result decided the server design: Numba for nearest, the GPU for trilinear, each on its own thread.
* **A limit is only useful with its conditions.** "190 clients" means little without the workload, the service level and the fact that the clients ran on the same computer.
* **Look at the running product.** The cropped QR code passed every automated test at that time.

---

## Final Project Snapshot
* **Branch:** `main` (v2 and v3 merged)
* **Test Suite:** **509 passed, 0 failed** (`python3 -m pytest -v`)
* **Entry Points:**
  * CLI: `python3 Ex0.py <file.nrrd> <file.csv> <file.mp4>`
  * Web UI: `streamlit run app.py`
  * Benchmarks: `python3 benchmark.py <file.nrrd> <file.csv>`
  * Multi-client server: `python3 -m server`
  * Load generator: `python3 -m server.loadgen --clients 100 --fps 10 --ramp 30`, or `--mode arbitrary` for planes dragged in 3D
  * Capacity sweep: `python3 -m server.capacity`, or `--arbitrary-only` for dragged planes only

---

## Appendix: Measurements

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

GPU nearest matches the Numba output on 100% of pixels for the 256×256×130 volumes in uint8/uint16/uint32, and ≥ 99.996% on MR Head and Croissant (MPS has only float32, see [SDD section 4](SDD.md#4-projection)). Trilinear is meant to differ: it interpolates instead of picking the nearest voxel.

### Effect of batching (Onion, MPS)

| GPU engine version | Nearest FPS | Trilinear FPS |
| :--- | ---: | ---: |
| First version (Phase 3): one plane per call, CPU–GPU sync inside each frame | 224 | 165 |
| Per-frame today: one plane per call, no syncs inside the frame | 602 | 452 |
| Batched today: `project_batch()`, many planes per GPU pass | **1,972** | **944** |
| Gain, first version → batched | **8.8×** | **5.7×** |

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

### Original CLI Results (v1)
The first version (single-file `Ex0.py`) was benchmarked on an Apple Silicon M4 MacBook Pro across the 5 datasets, with earlier plane files than today's (150 and 130 planes). It exceeded the required 30 FPS minimum (NFR-01) and the 100 FPS target (NFR-02) for the 500x500x500 matrix.

| Scan Name | Dimensions | Frames Generated | Performance (FPS) | Output File |
| :--- | :--- | :--- | :--- | :--- |
| Croissant | 500 x 500 x 500 | 150 | 1967.35 FPS | https://github.com/user-attachments/assets/2ad93e57-3d53-4481-b7b1-e0db636fa8b2 |
| MR Head | 256 x 256 x 130 | 130 | 5691.36 FPS | https://github.com/user-attachments/assets/20653681-83bb-41d2-9af9-b12730b9d910 |
| Onion | 256 x 256 x 130 | 130 | 5541.21 FPS | https://github.com/user-attachments/assets/fba44435-9410-45bd-9a2b-74d3e5d25dec |
| Swiss Roll | 256 x 256 x 130 | 130 | 5511.77 FPS | https://github.com/user-attachments/assets/27b450ff-a889-49b1-89b6-ebdd24ced08f |
| Biscuit Cake | 256 x 256 x 130 | 130 | 5606.46 FPS | https://github.com/user-attachments/assets/335ec5ae-e305-4460-b2ee-729ffb46252f |

These v1 videos were not mirror-corrected. v2 flips frames horizontally by default (`--no-flip` restores the old orientation).
