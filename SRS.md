# Software Requirements Specification (SRS)

**Product:** 3D-to-2D Volume Plane Projection (`I2SE_Ex1`) · **Version:** 2.0

Companion documents: [Software Design Document (SDD)](SDD.md) · [README](README.md) · [Project Summary](PROJECT_SUMMARY.md)

## 1. Introduction
* **Purpose:** To define the functional and non-functional requirements of the 3D-to-2D medical scan projection application, version 2.
* **Scope:** The system ingests a 3D scan in NRRD format, reads cutting planes from a CSV file, projects each plane to a 2D image, and outputs the sequence as an MP4 video. Version 2 keeps the original command-line tool and adds input validation with reporting, a GPU projection engine with trilinear interpolation, a benchmark tool and an interactive web UI.
* **Definitions:**
  * **NRRD:** Nearly Raw Raster Data, a format for n-dimensional medical image volumes.
  * **FPS:** Frames Per Second, the unit of processing speed and video playback.
  * **Plane:** A cutting surface given by 3 points `a, b, c` (isosceles triangle) or 4 points `a1, a2, b, c` (isosceles trapezoid), in voxel coordinates.
  * **Legs:** The sides `a1–b` and `a2–c` (for a triangle, `a–b` and `a–c`). **Base:** `b–c`. **Top edge:** `a1–a2`.
  * **Nearest / trilinear:** Sampling the single closest voxel, or blending the 8 surrounding voxels.
  * **MPS / CUDA:** The GPU backends of PyTorch on Apple Silicon and on NVIDIA hardware.
  * **Parity:** Agreement of a backend's output with the reference CPU kernel, pixel by pixel.
* **References:** Software Engineering Ex1 assignment prompt; the v1 grading remarks (non-isosceles triangles, unsupported point counts, documentation).

## 2. Overall Description
* **Product Perspective:** A local application with three entry points sharing one code base (`src/`): the CLI (`Ex0.py`), a benchmark script (`benchmark.py`) and a Streamlit web UI (`app.py`).
* **User Classes:** Software engineering students, developers, and medical imaging researchers testing 3D projection algorithms.
* **Operating Environment:** Python 3.9+ on macOS, Linux or Windows with `numpy`, `numba`, `pynrrd`, `opencv-python`, `torch`, `streamlit` and `plotly`. A GPU (Apple Silicon or NVIDIA) is optional.
* **Constraints:**
  * The v1 command-line format and the v1 public Python functions must keep working unchanged.
  * Sample data, generated videos and the virtual environment are not added to version control.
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

### 3.6 Non-Functional Requirements
* **NFR-01 (Minimum Performance):** Projection shall run at no less than 30 FPS on a 500 × 500 × 500 volume.
* **NFR-02 (Target Performance):** Projection should exceed 100 FPS on a 500 × 500 × 500 volume.
* **NFR-03 (Backend Parity):** PyTorch nearest-neighbour output shall be identical to the CPU kernel on devices with 64-bit floats (CPU, CUDA), and shall agree on at least 99.5% of pixels of every plane on MPS, which has 32-bit floats only (measured: 99.996% or better on the sample datasets).
* **NFR-04 (Bounded Memory):** Memory use during export shall not grow with the number of frames; GPU memory per pass shall be bounded by the batch limit of REQ-15.
* **NFR-05 (Robustness):** A missing input file, an unreadable row, an invalid plane or a video file that cannot be opened shall produce a clear message, never an unhandled exception.
* **NFR-06 (Portability):** The system shall run without a GPU, using the CPU for every feature.
* **NFR-07 (Testability):** All requirements above shall be covered by an automated `pytest` suite that passes in full (`python3 -m pytest -v`).
* **NFR-08 (Modularity):** Input, validation, projection, video output and UI logic shall live in separate modules with no dependency from the core modules on the UI.

Measured results for NFR-01 to NFR-03 are in the [README](README.md#benchmark-results).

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
  * **2a. File cannot be read:** System shows an error message instead of the views.
  * **3a. GPU requested but not available:** System shows a notice and uses the CPU.

#### UC-03: Export a Video from the UI
* **Main success flow:** User opens the Export tab and starts rendering; system streams all valid planes into an MP4 with the current settings, shows progress, and offers the file for download.

#### UC-04: Compare Backends
* **Main success flow:** User runs `benchmark.py` or the Benchmarks tab; system times every backend on the same planes, reports the results (REQ-19) and shows the nearest-vs-trilinear comparison.

### 4.2 Requirement Traceability

| Requirement | Implemented in | Verified by |
| :--- | :--- | :--- |
| REQ-01, REQ-02 | `Ex0.py` | `tests/test_ex0_generalized.py`, `tests/test_phase1_refactor.py` |
| REQ-05, REQ-06 | `src/io_utils.py` | `tests/test_ex0_generalized.py` |
| REQ-07, REQ-10 | `src/io_utils.py`, `src/pipeline.py`, `app.py` | `tests/test_validation_reporting.py`, `tests/test_app.py` |
| REQ-08, REQ-09 | `src/geometry.py`, `src/pipeline.py` | `tests/test_validation_reporting.py`, `tests/test_phase1_refactor.py` |
| REQ-11, REQ-12 | `src/projection_cpu.py` | `tests/test_ex0_generalized.py` |
| REQ-13 to REQ-15, NFR-03 | `src/projection_gpu.py` | `tests/test_gpu_parity.py` |
| REQ-16 to REQ-18, NFR-04 | `src/video.py`, `src/pipeline.py`, `src/viewer.py` | `tests/test_phase1_refactor.py`, `tests/test_viewer.py` |
| REQ-04, REQ-19 | `benchmark.py` | `tests/test_benchmark.py` |
| REQ-03, REQ-20 to REQ-24 | `app.py`, `src/viewer.py` | `tests/test_app.py`, `tests/test_viewer.py` |
| NFR-01, NFR-02 | `src/projection_cpu.py`, `src/projection_gpu.py` | `benchmark.py` (results in README) |
