# Software Requirements Specification (SRS)

**Product:** 3D-to-2D Volume Plane Projection (`I2SE_Ex1`) · **Version:** 3.0

Companion documents: [Software Design Document (SDD)](SDD.md) · [README](README.md) · [Project Summary](PROJECT_SUMMARY.md) · [Capacity report](docs/capacity/CAPACITY.md)

## 1. Introduction
* **Purpose:** To define the functional and non-functional requirements of the 3D-to-2D medical scan projection application, version 3.
* **Scope:** The system ingests a 3D scan in NRRD format, reads cutting planes from a CSV file, projects each plane to a 2D image, and outputs the sequence as an MP4 video. Version 2 keeps the original command-line tool and adds input validation with reporting, a GPU projection engine with trilinear interpolation, a benchmark tool and an interactive web UI. Version 3 adds a server that lets many phones and computers slice several volumes at the same time and place their own cutting plane in a 3D view, a live load dashboard, a load generator and a measured capacity report. Running the system in the cloud is designed ([SDD section 15](SDD.md#15-cloud-scaling-design)) but not implemented.
* **Definitions:**
  * **NRRD:** Nearly Raw Raster Data, a format for n-dimensional medical image volumes.
  * **FPS:** Frames Per Second, the unit of processing speed and video playback.
  * **Plane:** A cutting surface given by 3 points `a, b, c` (isosceles triangle) or 4 points `a1, a2, b, c` (isosceles trapezoid), in voxel coordinates.
  * **Legs:** The sides `a1–b` and `a2–c` (for a triangle, `a–b` and `a–c`). **Base:** `b–c`. **Top edge:** `a1–a2`.
  * **Nearest / trilinear:** Sampling the single closest voxel, or blending the 8 surrounding voxels.
  * **MPS / CUDA:** The GPU backends of PyTorch on Apple Silicon and on NVIDIA hardware.
  * **Client:** A phone, browser or simulated phone connected to the slice server.
  * **Round trip:** Time from a client's request to the received image, measured by the client.
  * **Dropped position:** A slider position that a newer one overtook while the client waited, so it was never shown.
  * **Resident (hot) volume:** A volume held in memory, ready to be sliced without loading.
  * **Parity:** Agreement of a backend's output with the reference CPU kernel, pixel by pixel.
* **References:** Software Engineering Ex1 assignment prompt; the v1 grading remarks (non-isosceles triangles, unsupported point counts, documentation); the [expansion guidelines](professor_expansion_guidelines.md) for version 3.

## 2. Overall Description
* **Product Perspective:** One code base (`src/`) with four entry points: the CLI (`Ex0.py`), a benchmark script (`benchmark.py`), a Streamlit web UI (`app.py`) for one local user, and a server (`python3 -m server`) for many clients on a local network.
* **User Classes:** Software engineering students, developers, and medical imaging researchers testing 3D projection algorithms. For the server: an operator who starts it and watches the load, and visitors who join with a phone and need no installation or instructions.
* **Operating Environment:** Python 3.9+ on macOS, Linux or Windows with `numpy`, `numba`, `pynrrd`, `opencv-python`, `torch`, `streamlit` and `plotly`. The server also needs the packages in `requirements-server.txt`. A GPU (Apple Silicon or NVIDIA) is optional.
* **Constraints:**
  * The v1 command-line format and the v1 public Python functions must keep working unchanged.
  * Generated videos, the virtual environment and new data files are not added to version control. The eight sample volumes and the plane files are part of the repository; three of the volumes have no plane file.
* **Assumptions:**
  * Plane coordinates are voxel indices of the volume, not physical (millimetre) positions.
  * A 4-point row lists its points in the order `a1, a2, b, c`.
  * The CSV file is **not** assumed to be valid. Rows may be malformed and planes may be geometrically invalid; the system must detect and report both (REQ-07 to REQ-09).

## 3. Specific Requirements

### 3.1 External Interfaces
* **REQ-01 (CLI Execution):** The system shall accept three positional arguments: `python Ex0.py file.nrrd file.csv file.mp4`. An optional `--no-flip` flag may follow. Any other argument count shall print a usage message and exit with code 1.
* **REQ-02 (Backwards Compatibility):** `Ex0.py` shall re-export `project_plane_kernel`, `validate_plane_geometry`, `parse_csv_planes`, `normalize_volume_to_uint8`, `run_pipeline` and `main` with their v1 signatures.
* **REQ-03 (Web UI Entry Point):** The system shall start an interactive UI with `streamlit run app.py`.
* **REQ-04 (Benchmark Entry Point):** The system shall run `python benchmark.py file.nrrd file.csv` and print a results table.

### 3.2 Functional Requirements: Input
* **REQ-05 (Data Ingestion):** The system shall load a 3D matrix from an `.nrrd` file. Integer and floating-point volumes of any bit depth shall be scaled linearly to 8-bit (0–255); a constant volume becomes all zeros.
* **REQ-06 (Coordinate Parsing):** The system shall read each CSV row as one plane. It shall accept 9 coordinates (3 points) or 12 coordinates (4 points), optionally preceded by the point count (`3` or `4`). Blank lines, lines starting with `#`, text-only header rows, surrounding spaces and empty trailing cells shall be ignored.
* **REQ-07 (Unreadable Rows Are Reported):** A row that is not a 3-point or 4-point plane shall never be dropped silently. This covers an unsupported point count (for example 5 points), a column count that does not match the declared point count, a non-numeric value, and a non-finite value (`inf`, `nan`). For each such row the system shall emit a warning stating the CSV line number and the reason (for example "expected 3 or 4 points, got 5"), and shall record it so every front end can show it.
* **REQ-08 (Geometry Validation):** Before rendering, every plane shall be validated. A plane is valid only if (a) all coordinates are finite, (b) its legs are equal within 0.001 voxels, and (c) its top edge is not longer than its base. In particular, **a 3-point triangle that is not isosceles shall be rejected**.
* **REQ-09 (Invalid Planes Are Never Rendered):** A plane that fails REQ-08 shall not be projected or written to the video. The system shall warn with the CSV line number and the reason (for example "triangle is not isosceles: legs |a-b| = 108.167 and |a-c| = 94.868 differ").
* **REQ-10 (Skipped-Row Reporting):** The CLI shall print one warning per skipped row (REQ-07, REQ-09) on standard error and a summary count with the number of planes loaded. The web UI shall show a warning banner with the count and a table of line numbers and reasons. If no valid plane remains, the CLI shall exit with code 1 and the UI shall show an error.

### 3.3 Functional Requirements: Projection
* **REQ-11 (Slice Projection):** For each valid plane the system shall compute the normalised leg vectors and edge lengths and sample the volume along the plane into a 2D matrix whose height is the leg length and whose width is the base length, rounded to whole pixels.
* **REQ-12 (Out-of-Bounds Handling):** Any sample outside the volume shall have the value `0` (black).
* **REQ-13 (Projection Backends):** The system shall provide a CPU backend (Numba) and a PyTorch backend that runs on Apple MPS, NVIDIA CUDA or the CPU. Selection `auto` shall prefer `mps`, then `cuda`, then `cpu`. Requesting a GPU that is not present shall fall back to the CPU with a notice (UI) or raise a clear error (API).
* **REQ-14 (Interpolation Modes):** The PyTorch backend shall support `nearest` and `trilinear` interpolation. Trilinear samples within one voxel of the volume boundary shall blend towards 0.
* **REQ-15 (Batched Projection):** The PyTorch backend shall be able to project many planes in one device pass and return frames in input order, with a configurable bound on the number of samples per pass.

### 3.4 Functional Requirements: Output
* **REQ-16 (Video Encoding):** The system shall encode the projections into an `.mp4` file in CSV order: the *i*-th valid plane is frame *i*. Frames whose size differs from the first frame shall be resized to it.
* **REQ-17 (Streaming Export):** Frames shall be written to the video file as they are produced. The system shall not hold all frames in memory.
* **REQ-18 (Orientation):** Frames shall be flipped horizontally by default so the video is not mirrored. The flip shall be switchable (`--no-flip` in the CLI, a toggle in the UI).
* **REQ-19 (Benchmark Report):** The benchmark shall report, per backend, total render time, FPS, speedup relative to the CPU backend and pixel agreement with the CPU output, for per-frame and batched GPU rendering. It shall save an image comparing nearest and trilinear output.

### 3.5 Functional Requirements: Web UI
* **REQ-20 (Data Selection):** The UI shall load sample datasets from `data/` and user-uploaded `.nrrd` and `.csv` files, caching loaded data between interactions.
* **REQ-21 (Synchronised Views):** The UI shall show a 3D view of the volume bounds with the active cutting plane, next to the 2D projection of that plane, both following a slice selector.
* **REQ-22 (Rendering and Display Controls):** The UI shall offer backend (`auto`/`cpu`/`gpu`), interpolation (`nearest`/`trilinear`), window/level contrast, colormap (Grayscale, Bone, Viridis, Inferno) and horizontal flip.
* **REQ-23 (UI Export):** The UI shall export all valid planes to MP4 with the current settings (REQ-17) and offer the file for download.
* **REQ-24 (UI Benchmarks):** The UI shall run the benchmark of REQ-19 on the loaded dataset and show the results as a table and charts.
* **REQ-37 (Interactive 3D Mode):** As an alternative to CSV planes, which stay the default, the UI shall let users place the cutting plane in the 3D view as in REQ-35 (axial, coronal and sagittal presets), with only an `.nrrd` file. The slice shall follow while a point is dragged, with at most one plane per 100 ms and one being processed at a time, and shall always end on the final plane. Planes shall be checked as in REQ-36.

### 3.6 Functional Requirements: Server
* **REQ-25 (Server Entry Point):** The system shall start the server with `python3 -m server`, with options for the listening address, port, data folder, memory budget, number of clients and flip. The server shall offer every 3D volume in the data folder; for a volume without a planes CSV it shall generate axial preset slices. A busy port or a folder without usable volumes shall give a clear error and exit code 1.
* **REQ-26 (Multiple Clients and Volumes):** The server shall serve many clients at the same time, each with its own volume, slice and interpolation mode. New clients shall be spread over the volumes.
* **REQ-27 (Newest Request Wins):** At most one request per client shall wait. A newer request shall replace the waiting one and keep its place in the queue.
* **REQ-28 (Input Checking):** Clients shall send only a volume id, a mode, and a slice index or the points of a plane, plus their last round trip. The server shall reject anything else with an error message and keep serving the other clients. Clients cannot upload files.
* **REQ-29 (Phone Client):** The server shall provide a single web page for phones with a volume picker, an interactive 3D plane (REQ-35), a slider for the preset slices, a nearest/trilinear choice (nearest by default) and the current latency. It shall reconnect by itself and keep the volume, mode and plane.
* **REQ-30 (Joining by QR Code):** The server shall show a QR code in the terminal, on the dashboard and full screen at `/join`. The code shall contain an address other devices can reach, never `127.0.0.1`. If there is none, the server shall say so.
* **REQ-31 (Load Dashboard):** `/dashboard` shall show, updated every second: clients, slices per second for each render thread, p50 and p95 round trip measured by the clients, busy share of each render thread, volume memory against the budget, and the load per volume. Thread busy time shall not be labelled as GPU utilization.
* **REQ-32 (Volume Memory):** Resident volumes shall stay within a configurable budget (default: 8 GB, or half of the main memory if that is less). When it is full, the least recently used volume that is not in use shall be evicted.
* **REQ-33 (Load Generator):** The system shall simulate a chosen number of phones, which scrub through preset slices or drag 3D planes, with a chosen speed, trilinear share and ramp, against a local or remote server, and report throughput, latency, dropped positions and slice size.
* **REQ-34 (Capacity Report):** The system shall measure the largest number of clients that meets NFR-10 and write a report comparing it with the memory budget and with 1 and 10 Gbps links. It shall also measure this limit for planes dragged in the 3D view.
* **REQ-35 (Interactive Plane):** The phone page shall show the volume's bounding box and the cutting plane in 3D. Users shall be able to turn the view, drag each point of the plane (3 or 4 points), move the plane along its normal, and reset it to an axial, coronal, sagittal or oblique plane. Every plane the page sends shall be a valid isosceles triangle or flat isosceles trapezoid.
* **REQ-36 (Plane Checking):** The server shall check every plane it receives with the geometry rules of this document, and shall reject planes that are not flat and symmetric or whose image would be larger than 1024 × 1024 pixels.

### 3.7 Non-Functional Requirements
* **NFR-01 (Minimum Performance):** Projection shall run at no less than 30 FPS on a 500 × 500 × 500 volume.
* **NFR-02 (Target Performance):** Projection should exceed 100 FPS on a 500 × 500 × 500 volume.
* **NFR-03 (Backend Parity):** PyTorch nearest-neighbour output shall be identical to the CPU kernel on devices with 64-bit floats (CPU, CUDA), and shall agree on at least 99.5% of pixels of every plane on MPS, which has 32-bit floats only (measured: 99.996% or better on the sample datasets).
* **NFR-04 (Bounded Memory):** Memory use during export shall not grow with the number of frames; GPU memory per pass shall be bounded by the batch limit of REQ-15 (on MPS, padding can raise it to about 1.6 times that limit).
* **NFR-05 (Robustness):** A missing input file, an unreadable row, an invalid plane or a video file that cannot be opened shall produce a clear message, never an unhandled exception.
* **NFR-06 (Portability):** The system shall run without a GPU, using the CPU for every feature.
* **NFR-07 (Testability):** All requirements above shall be covered by an automated `pytest` suite that passes in full (`python3 -m pytest -v`).
* **NFR-08 (Modularity):** Input, validation, projection, video output and UI logic shall live in separate modules with no dependency from the core modules on the UI.
* **NFR-09 (Concurrency Safety):** Projection functions may be called from any number of threads without crashing or changing the result.
* **NFR-10 (Service Level):** A load counts as served when, separately for nearest and trilinear clients, the p95 round trip on the server machine is at most 100 ms, at most 5% of slider positions are dropped, and there are no errors or timeouts.
* **NFR-11 (Classroom Capacity):** The server shall meet NFR-10 with at least 100 clients at 10 slices per second, 20% of them trilinear (measured: about 190 with preset slices; with planes dragged in 3D, 150 in every repeat and 168 at the edge).
* **NFR-12 (Offline Operation):** The server and its pages shall work on a local network without internet access.
* **NFR-13 (Dashboard Overhead):** Watching the dashboard shall not noticeably reduce throughput.
* **NFR-14 (Separate Dependencies):** The CLI, benchmark and Streamlit UI shall not need the server packages.

Measured results for NFR-01 to NFR-03 are in the [project summary](PROJECT_SUMMARY.md#appendix-measurements), and for NFR-10 and NFR-11 in the [capacity report](docs/capacity/CAPACITY.md).

## 4. Appendices

### 4.1 Use Cases

#### UC-01: Generate Projection Video (CLI)
* **Actor:** Command-line user.
* **Precondition:** An `.nrrd` scan and a `.csv` plane file exist at the given paths.
* **Main success flow:**
  1. User runs `python Ex0.py file.nrrd file.csv file.mp4`.
  2. System checks the file paths and loads the volume.
  3. System parses the CSV and validates every plane.
  4. System projects each valid plane and writes it to the MP4 as it is produced.
  5. System prints the number of frames, the projection FPS and the output path, and exits with code 0.
* **Alternative flows:**
  * **2a. Missing input file:** System prints an error and exits with code 1.
  * **3a. Unreadable row (e.g. 5 points):** System warns with the line number and reason, skips the row and continues.
  * **3b. Invalid plane (e.g. non-isosceles triangle):** System warns with the line number and reason, does not render the plane and continues.
  * **3c. No valid plane left:** System prints an error and exits with code 1; no video is written.
  * **4a. Samples outside the volume:** System writes `0` for those pixels and continues.
  * **4b. Video file cannot be opened:** System prints an error and exits with code 1.
* **Postcondition:** The MP4 contains exactly one frame per valid plane, in CSV order.

#### UC-02: Explore a Volume Interactively (Web UI)
* **Actor:** UI user.
* **Main success flow:**
  1. User starts `streamlit run app.py` and picks a sample dataset or uploads files.
  2. System loads the data; if rows were skipped it shows a banner with the count and the reasons.
  3. User moves the slice selector and changes backend, interpolation or display settings.
  4. System updates the 3D view and the 2D slice.
* **Alternative flows:**
  * **1a. No plane file:** User chooses "Interactive 3D" and drags the points of the plane instead of moving the slice selector (REQ-37).
  * **2a. File cannot be read:** System shows an error message instead of the views.
  * **3a. GPU requested but not available:** System shows a notice and uses the CPU.

#### UC-03: Export a Video from the UI
* **Main success flow:** User opens the Export tab and starts rendering; system streams all valid planes into an MP4 with the current settings, shows progress, and offers the file for download.

#### UC-04: Compare Backends
* **Main success flow:** User runs `benchmark.py` or the Benchmarks tab; system times every backend on the same planes, reports the results (REQ-19) and shows the nearest-vs-trilinear comparison.

#### UC-05: Join from a Phone
* **Actor:** Visitor.
* **Precondition:** The phone is on the same network as the server.
* **Main success flow:**
  1. Visitor scans the QR code and the page opens with a volume and an axial plane through its centre, in the 3D view.
  2. Visitor drags the points or the centre of the plane in the 3D view; the image follows, always showing the newest plane.
  3. Visitor switches volume or interpolation.
* **Alternative flows:**
  * **1a. Server is full:** The page says so and keeps trying.
  * **2a. Connection lost:** The page shows "reconnecting" and returns to the same volume and plane.
  * **2b. Preset slices:** Visitor switches to the slider and scrubs through the planes of the CSV file.

#### UC-06: Run and Watch a Load Test
* **Actor:** Operator.
* **Main success flow:** Operator starts the server, opens the dashboard and starts the load generator with a ramp; the dashboard shows simulated and real clients together, and the generator prints a summary at the end or on Ctrl+C.
* **Alternative flow:** The generator cannot reach the server: it prints an error and exits with code 1.

### 4.2 Requirement Traceability

| Requirement | Implemented in | Verified by |
| :--- | :--- | :--- |
| REQ-01, REQ-02 | `Ex0.py` | `tests/test_ex0_generalized.py`, `tests/test_phase1_refactor.py` |
| REQ-05, REQ-06 | `src/io_utils.py` | `tests/test_ex0_generalized.py` |
| REQ-07, REQ-10 | `src/io_utils.py`, `src/pipeline.py`, `app.py` | `tests/test_validation_reporting.py`, `tests/test_app.py` |
| REQ-08, REQ-09 | `src/geometry.py`, `src/pipeline.py` | `tests/test_validation_reporting.py`, `tests/test_phase1_refactor.py` |
| REQ-11, REQ-12 | `src/projection_cpu.py` | `tests/test_ex0_generalized.py` |
| REQ-13 to REQ-15, NFR-03 | `src/projection_gpu.py` | `tests/test_gpu_parity.py`, `tests/test_size_buckets.py` |
| REQ-16 to REQ-18, NFR-04 | `src/video.py`, `src/pipeline.py`, `src/viewer.py` | `tests/test_phase1_refactor.py`, `tests/test_viewer.py` |
| REQ-04, REQ-19 | `benchmark.py` | `tests/test_benchmark.py` |
| REQ-03, REQ-20 to REQ-24 | `app.py`, `src/viewer.py` | `tests/test_app.py`, `tests/test_viewer.py` |
| REQ-37 | `components/plane_editor/`, `app.py` | `tests/test_plane_editor.py`; dragging and update rate checked in a headless browser |
| REQ-25, REQ-26, REQ-28, NFR-14 | `server/__main__.py`, `server/app.py`, `requirements-server.txt` | `tests/test_server.py` |
| REQ-27 | `server/scheduler.py`, `server/app.py` | `tests/test_server.py` |
| REQ-29, REQ-30, NFR-12 | `server/static/`, `server/network.py` | `tests/test_server.py`; page behaviour checked by hand in a simulated phone browser and on an iPhone |
| REQ-31, NFR-13 | `server/metrics.py`, `server/static/dashboard.html` | `tests/test_server.py`; overhead measured by hand |
| REQ-32 | `src/volume_store.py` | `tests/test_volume_store.py`, `tests/test_loadgen.py` |
| REQ-33 | `server/loadgen.py`, `server/drags.py` | `tests/test_loadgen.py` |
| REQ-34, NFR-10, NFR-11 | `server/capacity.py`, `server/capacity_report.py` | `tests/test_loadgen.py`; results in the [capacity report](docs/capacity/CAPACITY.md) |
| REQ-35 | `server/static/index.html` | `tests/test_interactive_plane.py` (controls present); behaviour checked in a simulated phone browser and on an iPhone |
| REQ-36 | `server/planes.py` | `tests/test_interactive_plane.py` |
| NFR-01, NFR-02 | `src/projection_cpu.py`, `src/projection_gpu.py` | `benchmark.py` (results in the [project summary](PROJECT_SUMMARY.md#appendix-measurements)) |
| NFR-05 | `src/io_utils.py`, `src/pipeline.py`, `app.py`, `server/app.py` | `tests/test_ex0_generalized.py`, `tests/test_validation_reporting.py`, `tests/test_app.py`, `tests/test_server.py` |
| NFR-06 | `src/projection_gpu.py` | `tests/test_gpu_parity.py`, which always runs on the CPU device too |
| NFR-07 | `tests/` | `python3 -m pytest -v` |
| NFR-08 | `src/` | By design ([SDD section 2](SDD.md#2-architecture)); `src/viewer.py` is tested without Streamlit in `tests/test_viewer.py` |
| NFR-09 | `src/projection_cpu.py`, `src/projection_gpu.py` | `tests/test_concurrency.py` |
