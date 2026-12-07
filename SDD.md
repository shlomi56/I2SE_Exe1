# Software Design Document (SDD)

**Product:** 3D-to-2D Volume Plane Projection (`I2SE_Ex1`) · **Version:** 2.0

This document describes how version 2 is built. What it must do is defined in the [Software Requirements Specification (SRS)](SRS.md); requirement IDs below (REQ-xx, NFR-xx) refer to it. Setup, usage and measured results are in the [README](README.md).

## 1. Design Goals

| Goal | How the design meets it |
| :--- | :--- |
| Keep v1 working (REQ-01, REQ-02) | `Ex0.py` is a thin wrapper that re-exports the v1 functions from `src/`. |
| Never render bad input, never drop it silently (REQ-07 to REQ-10) | One loading step returns the valid planes **and** a list of every skipped row with its line number and reason. All front ends use it. |
| One projection API for every backend (REQ-13 to REQ-15) | `Projector` hides whether Numba or PyTorch does the work. |
| Fast GPU rendering (NFR-01, NFR-02) | Planes are projected in batches, with one transfer back per batch (section 5). |
| Bounded memory (NFR-04) | Frames are generated lazily and written to the video one by one. |
| Testable UI (NFR-07, NFR-08) | UI logic that does not need Streamlit lives in `src/viewer.py`. |

## 2. Architecture

### 2.1 Layers

```text
Entry points      Ex0.py (CLI)        benchmark.py        app.py (Streamlit UI)
                      │                    │                    │
Orchestration     src/pipeline.py ─────────┤              src/viewer.py
                      │                    │                    │
Core              src/io_utils.py   src/geometry.py   src/projection_cpu.py
                  src/projection_gpu.py               src/video.py
```

Dependencies point downwards only. Core modules do not import the orchestration or entry-point layers, and nothing in `src/` except `viewer.py` knows about the UI. `viewer.py` itself does not import Streamlit.

### 2.2 Modules

| Module | Responsibility | Main interface |
| :--- | :--- | :--- |
| `Ex0.py` | CLI argument handling; v1 re-exports | `main()` |
| `src/io_utils.py` | Read NRRD, scale to 8-bit, parse the plane CSV and record unreadable rows | `load_nrrd_volume()`, `normalize_volume_to_uint8()`, `parse_csv_planes()`, `parse_csv_planes_detailed()` → `ParsedPlanes`, `SkippedRow` |
| `src/geometry.py` | Decide whether a plane is valid and say why not | `plane_geometry_error()` → reason or `None`, `validate_plane_geometry()` → `bool` |
| `src/projection_cpu.py` | Reference projection kernel (Numba, parallel, nearest) | `project_plane_kernel(volume, a1, a2, b, c)` |
| `src/projection_gpu.py` | Device selection, PyTorch engine, batching | `select_device()`, `Projector`, `TorchProjector` with `project()`, `project_iter()`, `project_batch()` |
| `src/pipeline.py` | Load-and-validate step; CLI pipeline | `load_valid_planes()` → `PlaneReport`, `filter_valid_planes()`, `run_pipeline()` |
| `src/video.py` | Write frames to MP4 as they arrive | `StreamingVideoWriter` |
| `src/viewer.py` | Display styling, 3D scene, upload loading, UI export | `style_frame()`, `build_scene_figure()`, `load_plane_report()`, `skipped_rows_table()`, `export_mp4()` |
| `benchmark.py` | Time the backends, compare outputs, build the comparison image | `run_benchmarks()`, `build_comparison()` |
| `app.py` | Streamlit page: sidebar, tabs, caching | `streamlit run app.py` |

### 2.3 Data Flow

```mermaid
flowchart LR
    N[".nrrd file"] --> L["load_nrrd_volume<br/>(scale to uint8)"]
    C[".csv file"] --> P["parse_csv_planes_detailed"]
    P -- "unreadable rows" --> R["PlaneReport.skipped<br/>(line + reason)"]
    P -- "planes + line numbers" --> G["plane_geometry_error"]
    G -- "invalid planes" --> R
    G -- "valid planes" --> J["Projector<br/>(Numba or PyTorch)"]
    L --> J
    J -- "float32 frames" --> S["style / flip"]
    S --> V["StreamingVideoWriter → .mp4"]
    S --> U["2D slice in the UI"]
    R --> W["CLI warnings / UI banner"]
```

A plane is a tuple `(a1, a2, b, c)` of four float64 points in voxel coordinates. A 3-point row is stored with `a1 == a2`, so one code path handles triangles and trapezoids. A frame is a float32 matrix with values 0–255.

## 3. Input and Validation Pipeline

Validation happens in two stages. Both feed the same report, so the CLI and the UI cannot disagree about what was skipped.

### 3.1 Stage 1: Row parsing (`parse_csv_planes_detailed`)

For each CSV line:

1. Strip spaces and drop empty cells (3-point rows may end in `,,,`).
2. Ignore blank lines, lines starting with `#`, and rows with no numeric cell (headers).
3. Otherwise the row must be a plane. It is **skipped and recorded** as a `SkippedRow(line, reason, kind="format")` when:

| Condition | Example reason |
| :--- | :--- |
| A cell is not a number | `non-numeric value 'abc'` |
| A value is `inf` or `nan` | `non-finite value (inf or nan)` |
| Point count is not 3 or 4 | `expected 3 or 4 points (9 or 12 coordinates), got 5 points (15 coordinates)` |
| Leading count is not 3 or 4 | `expected 3 or 4 points, got 5 points (15 coordinates)` |
| Leading count disagrees with the columns | `row declares 4 points (12 coordinates) but has 9 coordinates` |
| Column count is not a whole number of points | `expected 3 or 4 points (9 or 12 coordinates), got 10 values` |

4. Accepted layouts are 9 or 12 coordinates, or the same with a leading `3` or `4`.

The line number comes from the CSV reader, so it matches what a text editor shows. `parse_csv_planes()` keeps its v1 signature (it returns only the planes) and logs each skipped row with `logging.warning`.

### 3.2 Stage 2: Geometry (`plane_geometry_error`)

Let `dab = |a1−b|`, `dac = |a2−c|` (the legs), `top = |a1−a2|`, `base = |b−c|`, `eps = 0.001`. Checks run in this order and the first failure gives the reason:

1. Every coordinate is finite.
2. `|dab − dac| < eps`: the legs are equal. For a 3-point row this is exactly "the triangle is isosceles", so **a non-isosceles triangle is rejected here**.
3. `top ≤ base + eps`: the top edge is not longer than the base.

`validate_plane_geometry()` returns `plane_geometry_error(...) is None` as a Python `bool`.

### 3.3 The report (`load_valid_planes` → `PlaneReport`)

`load_valid_planes(csv_path)` runs both stages and returns:

* `planes`: the planes to render, in CSV order;
* `lines`: the CSV line of each of them;
* `skipped`: every row that will not be rendered, sorted by line, each marked `format` or `geometry`;
* `summary()`: for example `2 CSV row(s) skipped: 1 unreadable, 1 with invalid geometry`.

It prints nothing. Each front end decides how to show the report:

| Front end | Presentation |
| :--- | :--- |
| CLI (`run_pipeline`) | One `Warning: CSV line N skipped: <reason>` per row on stderr, and the summary appended to the "Loaded N cutting planes" line. Exits with code 1 if no plane is left. |
| Web UI (`app.py`) | A warning banner with the summary, an expandable table (line, problem, reason), and the count in the caption. Shows an error if no plane is left. |
| Library (`parse_csv_planes`, `filter_valid_planes`) | `logging.warning` for unreadable rows; a stderr warning with the reason for invalid planes. |

Only planes in `PlaneReport.planes` reach a projector, so an invalid plane cannot be rendered by the CLI or the UI.

## 4. Projection

### 4.1 Reference algorithm (`project_plane_kernel`)

The output image has `height = round(dab)` rows and `width = round(base)` columns. For output row `y`:

1. Move `y + 1` steps along each leg from `a1` and `a2`, giving the row's two end points.
2. Sample along the segment between them, one voxel step at a time.
3. Round each sample position to the nearest voxel; positions outside the volume give 0 (REQ-12).
4. Centre the row horizontally in the image: `column = round(base/2 − row_length/2 + step)`.

Rows are independent, so the Numba kernel runs them in parallel (`prange`). A plane with zero height or width returns a 10 × 10 zero image.

### 4.2 Backend selection

`select_device(preference)` maps `auto` to the first available of `mps`, `cuda`, `cpu`. `Projector(volume, backend, interpolation)` then chooses the engine:

| Device | `nearest` | `trilinear` |
| :--- | :--- | :--- |
| `cpu` | Numba kernel | PyTorch on the CPU |
| `mps`, `cuda` | PyTorch | PyTorch |

### 4.3 PyTorch engine (`TorchProjector`)

The engine reproduces the reference geometry in vectorised form.

* **Host side (float64, NumPy):** `_plane_rows()` computes, for every output row, its start point, direction, length and column offset. This is a few hundred numbers per plane.
* **Device side:** sample positions for all rows are generated as one grid, sampled, and scattered into the output image.

Design decisions that keep the result equal to the Numba kernel (NFR-03):

| Issue | Decision |
| :--- | :--- |
| `torch.round` rounds `.5` away from zero on MPS; Numba rounds to even | The engine uses its own round-half-to-even on MPS. |
| MPS has no float64 | Coordinates are float64 on CPU and CUDA (identical output) and float32 on MPS. The column of each sample is decided on the host in float64, so only the sampled voxel can differ, on rare ties. |
| Two samples of a row can round to the same column; the Numba loop keeps the last | The engine drops the earlier sample explicitly, because writing duplicates in one scatter is undefined. |
| Out-of-volume samples | The volume is stored with a zero border and indices are clamped into it, instead of masking each sample. |
| 3-D `grid_sample` is not implemented on MPS | Trilinear uses `grid_sample` on CPU and CUDA and an equivalent 8-corner gather on MPS. A test checks that both agree. |

## 5. GPU Batching Design (Phase 3.5)

### 5.1 Problem

The first GPU engine projected one plane per call. On Apple MPS it ran at 224 FPS against about 7,000 FPS for Numba. Profiling showed that GPU compute was not the cost: each 255 × 255 frame issued about 40 small device operations and several CPU–GPU synchronisations of about 0.7 ms each, for about 4.5 ms per frame, while the Numba kernel needs about 0.14 ms.

### 5.2 Solution

`TorchProjector.project_iter(planes)` projects many planes per device pass:

1. **Chunking (`_chunks`).** Planes are taken in order and grouped until `rows × longest_row` would exceed `max_samples` (default 2²² ≈ 4.2 million). A plane larger than the limit forms its own chunk. This bounds device memory (NFR-04).
2. **Upload.** The per-row parameters of the whole chunk go to the device as two arrays (one float, one integer).
3. **One pass (`_project_chunk`).** All sample positions of the chunk are computed, sampled and written into a single flat output buffer. Each plane owns a slice of that buffer.
4. **No synchronisation inside the pass.** Boolean indexing would force the device to report a result size to the CPU, so it is avoided: invalid samples are written to one spare "dump" element at the end of the buffer, which is discarded.
5. **One download.** The buffer is copied to the host once and cut into frames.

`project_iter` is a generator: it yields the frames of a chunk, then computes the next chunk. `project_batch` collects them into a list. `project()` for a single plane is `project_iter` with one plane, so every parity test also exercises the batched code. Degenerate planes (zero height or width) are returned as 10 × 10 zero frames in their original position.

### 5.3 Result and limits

On Apple M4 (Onion, 120 planes) batching raised nearest from 224 to about 2,000 FPS and trilinear from 165 to about 1,000 FPS. Numba is still faster for nearest on this hardware, because PyTorch executes each step as a separate pass over the samples. The gain is small on the 500³ volume: frames are large, and the volume exceeds 2²⁴ voxels, which forces 64-bit index arithmetic on MPS. Full numbers are in the [README](README.md#benchmark-results).

## 6. Video Output

`StreamingVideoWriter(path, frame_size, fps, flip)` wraps `cv2.VideoWriter` (codec `mp4v`):

* accepts grayscale `(H, W)` or colour `(H, W, 3)` frames of any numeric type;
* resizes a frame that differs from the video size (nearest neighbour);
* flips horizontally when `flip` is true, the default (REQ-18);
* writes immediately; it holds no frame after `write()` returns (REQ-17).

The CLI opens the writer with the size of the first valid plane and writes each projection as it is computed. The UI export (`viewer.export_mp4`) does the same from `Projector.project_iter()`, applying window/level and the colormap to each frame first. Peak memory is one chunk of frames, independent of video length.

## 7. Web UI Design

* **State and caching.** Volumes, plane reports and projectors are cached with `st.cache_resource`, keyed by file identity (path and modification time, or upload id) plus backend and interpolation. Moving the slice selector therefore only projects one plane.
* **Layout.** Sidebar: data source, slice, rendering and display controls. Main area: skipped-row banner, then three tabs (Viewer, Export, Benchmarks).
* **Viewer.** `build_scene_figure()` draws the bounding box, the path of plane centres and the active plane; the camera is kept when the slice changes. `style_frame()` applies window/level, colormap and flip to the projected slice.
* **Failure handling.** A file that cannot be loaded shows an error. A GPU request on a machine without one falls back to the CPU with a notice.
* **Separation.** `app.py` contains only widgets and layout; everything else is in `src/viewer.py` and is unit tested without a browser.

## 8. Error Handling

| Situation | Behaviour |
| :--- | :--- |
| Wrong number of CLI arguments | Usage message, exit code 1 |
| Input file missing | Error message, exit code 1 |
| Unreadable CSV row | Skipped, reported with line and reason (section 3.1) |
| Invalid plane | Not rendered, reported with line and reason (section 3.2) |
| No valid plane | CLI: error, exit code 1, no video. UI: error message |
| Sample outside the volume | Pixel value 0 |
| Video file cannot be opened | CLI: error, exit code 1. UI export: error raised before any frame is written |
| Unknown backend, interpolation or colormap | `ValueError` naming the allowed values |
| Requested GPU not available | `RuntimeError` in the API; CPU fallback with a notice in the UI |

## 9. Testing Strategy

The suite has 269 tests (`python3 -m pytest -v`).

| Area | File | Approach |
| :--- | :--- | :--- |
| v1 behaviour | `test_ex0.py`, `test_ex0_generalized.py` | Regression tests through the `Ex0` public API |
| Refactor | `test_phase1_refactor.py` | Re-exports, `bool` results, flip in a decoded video |
| Validation and reporting | `test_validation_reporting.py` | Non-isosceles triangles through validator, pipeline and CLI (including a spy proving the kernel is never called for them); 5-point and other unreadable rows through parser, logging, CLI and UI report |
| Backend parity | `test_gpu_parity.py` | Numba vs. PyTorch on hand-made, random and real planes, on every available device; trilinear exactness on a linear volume; batching order and chunk boundaries |
| Benchmark | `test_benchmark.py` | Smoke run on a small synthetic dataset |
| UI logic | `test_viewer.py` | Styling, scene, export checked by decoding the MP4 |
| UI flows | `test_app.py` | Headless Streamlit runs: controls, dataset switching, export, benchmark, skipped-row banner |

## 10. Known Limitations

* **Point order of 4-point rows.** Rows are read as `a1, a2, b, c`. A file that lists the points in another order (for example `a1, b, a2, c`) is read differently and may be rejected as non-isosceles.
* **Coordinates are voxel indices.** Voxel spacing in the NRRD header is not applied.
* **Geometry checks are limited** to finite coordinates, equal legs and top ≤ base. Zero-area and non-coplanar shapes are not rejected; zero-size planes render as a 10 × 10 black frame.
* **Half-pixel gaps.** When a row's horizontal offset is exactly `.5`, two neighbouring samples round into the same column and the next column stays black. The GPU engine reproduces this to stay identical to the reference kernel.
* **Sampling step.** Samples are taken one voxel apart along each row and the first row is one step from the top edge, as in v1.
* **Video codec.** `mp4v` plays in desktop players; some browsers cannot play it inline.
* **MPS precision.** MPS output can differ from the reference on a small fraction of pixels (section 4.3).
