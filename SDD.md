# Software Design Document (SDD)

**Product:** 3D-to-2D Volume Plane Projection (`I2SE_Ex1`) · **Version:** 3.0

This document describes how the system is built. Sections 2 to 7 cover the slicing engine and the single-user tools (version 2, except section 5.4, which was added in version 3). Sections 11 to 15 cover the multi-client server, its capacity and the cloud design (version 3). What the system must do is defined in the [Software Requirements Specification (SRS)](SRS.md); requirement IDs below (REQ-xx, NFR-xx) refer to it. Setup and usage are in the [README](README.md), and all benchmark results are in the [project summary](PROJECT_SUMMARY.md#appendix-measurements).

## 1. Design Goals

| Goal | How the design meets it |
| :--- | :--- |
| Keep v1 working (REQ-01, REQ-02) | `Ex0.py` is a thin wrapper that re-exports the v1 functions from `src/`. |
| Never render bad input, never drop it silently (REQ-07 to REQ-10) | One loading step returns the valid planes **and** a list of every skipped row with its line number and reason. All front ends use it. |
| One projection API for every backend (REQ-13 to REQ-15) | `Projector` hides whether Numba or PyTorch does the work. |
| Fast GPU rendering (NFR-01, NFR-02) | Planes are projected in batches, with one transfer back per batch (section 5). |
| Bounded memory (NFR-04) | Frames are generated lazily and written to the video one by one. |
| Many clients at once (REQ-26, NFR-09) | One server process with two render threads, locked engines and shared volumes (sections 11 and 12). |
| Testable UI (NFR-07, NFR-08) | UI logic that does not need Streamlit lives in `src/viewer.py`. |

## 2. Architecture

### 2.1 Layers

```text
Entry points      Ex0.py (CLI)        benchmark.py        app.py (Streamlit UI)   server/ (many clients)
                      │                    │                    │                       │
Orchestration     src/pipeline.py ─────────┤              src/viewer.py         src/volume_store.py
                      │                    │                    │                       │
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
| `src/volume_store.py` | Keep many volumes in memory within a budget (section 11.3) | `VolumeStore`, `HotVolume` |
| `server/` | Multi-client server, dashboard, load generator, capacity sweep (sections 12 to 14) | `python3 -m server`, `python3 -m server.loadgen`, `python3 -m server.capacity` |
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

On Apple M4 (Onion, 120 planes) batching raised nearest from 224 to about 2,000 FPS and trilinear from 165 to about 1,000 FPS. Numba is still faster for nearest on this hardware, because PyTorch executes each step as a separate pass over the samples. The gain is small on the 500³ volume: frames are large, and the volume exceeds 2²⁴ voxels, which forces 64-bit index arithmetic on MPS. Full numbers are in the [project summary](PROJECT_SUMMARY.md#appendix-measurements).

### 5.4 Working sizes on MPS (Phase 11)

MPS compiles every operation again for each new tensor size. The planes of a CSV file share a few sizes, so this never showed. A plane dragged on a phone changes size with almost every request: one trilinear slice then took about 17 ms instead of 2, and a single phone could fill the GPU thread.

On MPS, `_project_chunk_locked` therefore pads the number of rows, the row length and the output buffer with `_padded()`, which allows four sizes per power of two (…, 64, 80, 96, 112, 128, …). Padding rows have a row limit of −1, so none of their samples is valid, and all of them land in the dump element. The images are byte-identical. Each dimension grows by less than 25%, so a pass can use up to about 1.6 times `max_samples`. Each combination of working sizes is still compiled once, so the first drags after a server start are a little slower.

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
* **Interactive 3D mode.** `components/plane_editor/` is a static `components.v1` component (one HTML file, no build step) in which the points of the plane are dragged. `CSV planes` stays the default mode.
  * *Shared code.* The dragging geometry is an unchanged copy of the phone page's (section 12.5), and a test fails if the two differ. Python imports the orientation, presets and `parse_points()` from `server/planes.py` and `server/drags.py`, which need no server packages.
  * *Reruns.* The view is an `st.fragment`, so a drag reruns only the slice. While dragging, the browser sends at most one plane per 100 ms, and none before the previous slice is drawn: the slice comes first in the script, then the component receives the number of the plane as `ack`. Letting go always sends the final plane. "Live update" off sends only that one.
  * *Measured* in headless Chromium on the Apple M4: 10 slices/s while dragging. From sending a plane to its image on the page took about 57 ms (p95 60–69 ms) for the onion and 64–67 ms (p95 69–88 ms) for a 500³ volume. Most of that is Streamlit's rerun, not the projection.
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
| Server port in use, or no usable volume | Error message, exit code 1 |
| Invalid client message | Error reply to that client only; its connection stays open |
| A slice fails to render | Error reply; the render thread continues |
| Client disconnects | Its waiting request is removed |
| Server full | The client is refused with WebSocket close code 1013; the phone page shows "server full" and retries |
| Requested GPU not available | `RuntimeError` in the API; CPU fallback with a notice in the UI |

## 9. Testing Strategy

The suite has 509 tests (`python3 -m pytest -v`).

| Area | File | Tests | Approach |
| :--- | :--- | ---: | :--- |
| v1 behaviour | `test_ex0.py`, `test_ex0_generalized.py` | 9 + 124 | Regression tests through the `Ex0` public API |
| Refactor | `test_phase1_refactor.py` | 8 | Re-exports, `bool` results, flip in a decoded video |
| Validation and reporting | `test_validation_reporting.py` | 31 | Non-isosceles triangles through validator, pipeline and CLI (including a spy proving the kernel is never called for them); 5-point and other unreadable rows through parser, logging, CLI and UI report |
| Backend parity | `test_gpu_parity.py` | 69 | Numba vs. PyTorch on hand-made, random and real planes, on every available device; trilinear exactness on a linear volume; batching order and chunk boundaries |
| Working sizes | `test_size_buckets.py` | 13 | Padded and unpadded passes compared byte by byte, on every device, for planes of unaligned size, alone and in batches; number of working sizes; on MPS, new sizes timed against known ones |
| Benchmark | `test_benchmark.py` | 4 | Smoke run on a small synthetic dataset |
| UI logic | `test_viewer.py` | 17 | Styling, scene, export checked by decoding the MP4 |
| UI flows | `test_app.py` | 10 | Headless Streamlit runs: controls, dataset switching, export, benchmark, skipped-row banner |
| Interactive 3D mode | `test_plane_editor.py` | 32 | Geometry identical to the phone page; presets for three axis orders; invalid points; headless runs with planes sent in place of the browser. Dragging and throttling were checked by hand-run scripts in a real browser |
| Concurrency | `test_concurrency.py` | 6 | Many threads render at once and every image is compared with the single-threaded result |
| Volume memory | `test_volume_store.py` | 14 | Budget, eviction order, pinning, one shared load for concurrent callers |
| Server and dashboard | `test_server.py` | 66 | Scheduler with a blocked render thread; a real server on a free port with 24 WebSocket clients, each checking that it gets the slice it asked for |
| Planes placed by clients | `test_interactive_plane.py` | 64 | Valid, invalid, malformed and oversized points; mixed shapes in one batch; 24 WebSocket clients with their own planes, each image compared with a single render of that plane |
| Load generator and capacity | `test_loadgen.py` | 42 | Simulated phones against slow, silent and disconnecting servers; counts compared with a real server; simulated drags; limit search, repeats and report arithmetic |

The server tests are skipped if the packages in `requirements-server.txt` are missing, and tests that need the sample data if `data/` is missing. GPU tests run on the PyTorch CPU device and on every GPU found.

## 10. Known Limitations

* **Point order of 4-point rows.** Rows are read as `a1, a2, b, c`. A file that lists the points in another order (for example `a1, b, a2, c`) is read differently and may be rejected as non-isosceles.
* **Coordinates are voxel indices.** Voxel spacing in the NRRD header is not applied.
* **Geometry checks of CSV planes are limited** to finite coordinates, equal legs and top ≤ base. Zero-area and non-coplanar shapes are not rejected; zero-size planes render as a 10 × 10 black frame. Planes placed by clients are checked more strictly (section 12.2).
* **Half-pixel gaps.** When a row's horizontal offset is exactly `.5`, two neighbouring samples round into the same column and the next column stays black. The GPU engine reproduces this to stay identical to the reference kernel.
* **Sampling step.** Samples are taken one voxel apart along each row and the first row is one step from the top edge, as in v1.
* **Video codec.** `mp4v` plays in desktop players; some browsers cannot play it inline.
* **MPS precision.** MPS output can differ from the reference on a small fraction of pixels (section 4.3).
* **One server process.** All clients share one machine, one CPU render thread and one GPU render thread. Section 15 describes how to go beyond that.
* **No access control.** Anyone on the network who knows the address can view the loaded volumes, and the traffic is not encrypted. The server is meant for a trusted local network.
* **Capacity was measured on one computer.** See the limits of the measurement in section 14.

## 11. Shared Engine for Many Clients (Phase 6)

Version 2 had one user at a time. Three things had to change before several clients could share the engine.

### 11.1 Locks

| Engine | Problem | Decision |
| :--- | :--- | :--- |
| Numba kernel | Its default threading layer (`workqueue`) does not allow two parallel calls at once. Eight threads calling the version 2 kernel aborted the whole Python process. | `project_plane_kernel()` takes one process-wide lock around the compiled function. Slices still use all cores internally, one slice after the other. |
| PyTorch engine | Two threads would interleave their work on one device and compete for its memory. | One device lock, held for one chunk of planes (section 5.2). Other threads can take their turn between chunks. |

The locks are inside the engine functions, so every caller is safe without knowing about them. The two locks are independent: Numba and the GPU work at the same time.

### 11.2 One GPU copy per volume

In version 2, each GPU projector kept its own float32 copies of the volume, about 8 bytes per voxel for each interpolation mode. `DeviceVolume` now holds one `uint8` copy with a zero border, and the nearest and trilinear projectors share it. Samples are converted to float after they are read.

| GPU memory of the 500³ volume on MPS | Version 2 | Version 3 |
| :--- | ---: | ---: |
| One mode | 1,006 MB | 128 MB |
| Both modes | about 2,018 MB | 128 MB |

The output is unchanged and the speed is the same or slightly better. Devices that use `grid_sample` (CUDA and CPU) need an extra float32 copy for trilinear, which the store counts.

### 11.3 `VolumeStore`

`VolumeStore` keeps loaded volumes ready ("hot") within a memory budget:

* **Catalogue.** `register()` reads only the NRRD header, so the size in memory is known before loading.
* **Planes.** A volume is registered with a planes CSV or with a list of planes. For a volume without a CSV, the server generates an axial sweep (`axial_planes()` in `server/planes.py`): one plane per voxel layer along the body axis given by the file header, in the position of the phone page's "Axial" preset. A CSV that exists but has no valid plane is still an error, and the volume is skipped.
* **Budget.** Each volume counts with its copy in main memory and its copy for the GPU. The default is 8 GB, or half of the main memory if that is less. The eight sample volumes take 1,082 MB on MPS: 17.6 MB for each of the four 256×256×130 volumes and 253 MB for each of the four 500³ volumes.
* **Use.** `with store.acquire(id) as volume:` pins the volume, so it cannot be evicted while it is being sliced. Callers that need the same missing volume wait for one shared load. Loading happens outside the lock, so other volumes stay available.
* **Eviction.** When a new volume does not fit, the least recently used volumes that are not pinned are evicted. If pinned volumes fill the budget, the caller waits, and gets `VolumeBudgetError` after a timeout.

## 12. Multi-Client Server (Phase 7)

### 12.1 Overview

```mermaid
flowchart LR
    P1["Phone"] & P2["Phone"] & P3["Simulated phone"] <-- "WebSocket: small JSON request,<br/>JPEG reply" --> A
    subgraph S["One server process"]
        A["FastAPI event loop<br/>checks messages, sends images"]
        A --> Q["RenderScheduler<br/>one waiting request per client"]
        Q --> C["CPU thread<br/>nearest, Numba"]
        Q --> G["GPU thread<br/>trilinear, PyTorch, batches"]
        C & G --> V["VolumeStore<br/>hot volumes, LRU"]
        C & G -- "JPEG" --> A
        A --> M["LoadMonitor<br/>1 sample per second"]
    end
    M --> D["/dashboard"]
```

| Module | Responsibility |
| :--- | :--- |
| `server/__main__.py` | Command line: bind the port, load and warm up all volumes, print the QR code, run uvicorn, open the dashboard once it accepts connections (interactive terminals only, `--no-browser` turns it off) |
| `server/app.py` | Pages, message checking, one `ClientConnection` per WebSocket |
| `server/scheduler.py` | `RenderScheduler`: the two render threads and their queues |
| `server/planes.py` | Checks planes placed by clients; reads the patient orientation from the NRRD header |
| `server/network.py` | Address detection, QR code, open-file limit |
| `server/metrics.py` | `LoadMonitor`: the figures behind the dashboard |
| `server/loadgen.py` | Simulated phones (section 14) |
| `server/drags.py` | Simulated drags of the 3D plane, a port of the page's geometry |
| `server/capacity.py`, `server/capacity_report.py` | Capacity measurement, and the report written from its results |
| `server/static/` | Phone page, QR page and dashboard: plain HTML with no external files, so they work offline |

### 12.2 Protocol

The client sends `{"seq": 7, "volume": "onion", "index": 60, "mode": "nearest"}`, optionally with `"rtt"`, its last measured round trip. The reply is binary: `seq` (uint32), server time in ms (float32), then the JPEG (quality 80). Requests are at most 1 KB, and every field is checked against the loaded volumes.

**Planes placed by the client (Phase 11).** Instead of `index`, a request may carry `points`: `[a, b, c]` or `[a1, a2, b, c]`, each point `[x, y, z]` in voxels. If both are present, `points` counts. `parse_points()` rejects the plane with an error message unless:

* there are 3 or 4 points of 3 finite numbers, each within ±10,000;
* it passes `plane_geometry_error()`, the rule used for CSV files, with a tolerance of 0.001 voxels;
* both image sides are from 1 to 1,024 pixels. The diagonal of a 500³ volume is 866, so useful planes fit, and a request can never ask for more than about one million pixels;
* a 4-point plane is flat and symmetric, and its legs do not cross. Edge lengths alone cannot show this. These extra checks apply only to clients; the CSV rules are unchanged.

When a client connects, the server's first message contains the size limit, whether images are mirrored, and the shape and patient orientation of each volume. The phone page needs these for its presets. For example, the voxel axes of the MRHead sample run to the back, down and to the right, so a plane of constant z is sagittal, not axial.

### 12.3 Scheduling

* **A render thread per engine.** Numba is the fastest engine for nearest, and only the PyTorch engine offers trilinear (section 5.3). Because each engine has its own lock, two threads keep both busy, and slow trilinear slices do not hold up nearest ones.
* **Newest request wins.** Each client has one waiting slot. While a finger moves over the slider, a new position replaces the waiting one but keeps its place in the queue. The queue is therefore never longer than the number of clients, and no client starves.
* **Batches on the GPU.** The GPU thread takes all waiting requests for the same volume, up to 1.2 million output pixels: about 18 slices of 255 × 255, or 4 of the 500³ volume. The limit keeps one batch at roughly 20 ms, so clients on other volumes do not wait long. The engine samples a batch as one grid that is as wide as its widest plane, so the limit applies to that grid. A plane whose shape would make the grid too large waits for the next batch. If a batch fails, its slices are rendered one by one, so one bad plane cannot cost other clients their image.
* **Sending.** Each connection also keeps only its newest unsent image. A phone on a slow connection skips images instead of falling behind.

### 12.4 Joining

`lan_addresses()` lists the computer's addresses, leaves out loopback, unconfigured (169.254.x.x), VPN and container addresses, and prefers the one used by the default route. It is evaluated again for each page view, so the QR code follows a change of network. macOS terminals allow only 256 open files per process, which about 250 connections would use up, so the server raises this limit when it starts.

### 12.5 Phone Page (Phase 11)

The page draws the volume's bounding box and the cutting plane on an HTML canvas, without any library. All geometry runs on the phone; the server only sees the resulting points.

* **The plane is always valid.** The page does not store points. It stores a centre, two perpendicular directions, the height and the two half widths, and calculates the points from them. No drag can therefore produce anything but an isosceles triangle or a flat isosceles trapezoid.
* **Dragging a point** tilts and stretches the plane around its centre so that the point stays under the finger; its mirror point follows. Movement stops at the smallest plane size and at a margin of 15% around the box. The white centre handle moves the plane along its normal. Dragging anywhere else turns the view and sends nothing.
* **Requests** work as with the slider: one at a time, always with the newest plane. After a reconnect the page keeps the volume, mode and plane.
* **The preset slider** is still available with the "Preset slices" button and sends `index` as before.

## 13. Load Dashboard (Phase 8)

`LoadMonitor` takes one sample per second on the event loop and stores the result as ready-made JSON. Dashboards fetch that JSON, so ten viewers cost no more sampling than one.

| Figure | Source |
| :--- | :--- |
| Slices per second, thread busy % | Differences between counters that the render threads keep |
| Round trip p50 / p95 | Measured by each client and sent with its next request; last 5 seconds |
| Server part of the round trip | From receiving the request to the finished JPEG. The rest is network and client time |
| Volume memory | `VolumeStore.stats()` |

**Thread busy %** is the share of time a render thread works on slices, including the time it waits for the GPU. It shows how close the server is to its limit. It is not hardware GPU utilization, which macOS reports only to administrators.

In a test with 60 clients, the dashboard and the clients' own counts agreed (480.5 and 480.2 nearest slices per second, the same p50 and p95). Five viewers did not change the throughput of about 1,900 slices per second.

## 14. Capacity Model (Phase 9)

Three independent limits decide how many clients one machine can serve. The [capacity report](docs/capacity/CAPACITY.md) has the full results and the method.

| Limit | Model | Result on Apple M4, 16 GB |
| :--- | :--- | :--- |
| Memory | budget ÷ bytes per volume | 455 volumes of 256×256×130 or 31 of 500³ in 8 GB |
| Rendering | measured with simulated phones until NFR-10 is missed | about 190 clients (preset slices, 80% nearest, 20% trilinear, 10 slices/s each) |
| Network | link speed ÷ (bytes per slice on the wire × slices/s) | 972 clients at 1 Gbps, 9,721 at 10 Gbps |

**Rendering is the limit**, by a factor of five over a 1 Gbps link. Memory limits how many different volumes are ready, not how many clients can share them.

`server.loadgen` simulates the phone page: one request on its way at a time, always for the newest position. `server.capacity` raises the number of clients until the service level is missed, narrows the limit to about 4% and confirms it for 12 seconds. The limit of 190 is right at the edge of the service level: a later check gave a p95 of about 105 ms.

Limits of the measurement:

* The simulated clients ran on the server machine, so the server numbers are conservative lower bounds. The gain from moving them elsewhere is not known and may be modest, because a render thread was the bottleneck while the computer was at most half busy.
* Round trips contain no network delay, and the network limits are calculated, not measured. They do not apply to Wi-Fi.
* These limits are for preset slices. With random planes dragged in the 3D view (`server.capacity --arbitrary-only`, drags simulated by `server/drags.py`), the mixed load at 10 slices/s held at 168 clients, at 4.5 KB per slice. That is the edge; 150 clients held in every repeat. The check now makes such repeats by itself, on a freshly started server. Other programs matter: two later runs reached 182 clients on an idle computer (3 of 3 repeats), but only 117, with repeats failing down to 75, while other work ran on it. These planes have about half the pixels of the preset slices, and larger ones cost more.
* The measurements above used the original five sample volumes, one of them 500³. Since then `data/` has eight, four of them 500³, and new clients are spread evenly over them, so slices are larger on average. In short checks (about 10 seconds per step, mixed load at 10 slices/s) with all eight, preset slices met the service level at 130 clients (trilinear p95 88 ms) but not at 150, and dragged planes at 50 clients (65 ms) but not at 70. Running `server.capacity` with the default folder now measures this heavier load.

For planning, 70% of the limit is used: 133 clients for the mixed load.

## 15. Cloud Scaling Design

This section is a design. Nothing in it has been built or measured in the cloud.

### 15.1 Architecture

```mermaid
flowchart LR
    C["Phones and browsers"] -- "wss://…/ws?volume=onion" --> LB["Load balancer<br/>TLS, sign-in,<br/>routes by volume id"]
    LB --> N1["GPU node 1<br/>render server<br/>hot: onion, croissant"]
    LB --> N2["GPU node 2<br/>render server<br/>hot: MR head"]
    LB -.-> N3["GPU node 3<br/>started on demand"]
    N1 & N2 -.-> |"load on first use"| O[("Object storage<br/>all volumes")]
    N1 & N2 --> |"queue delay"| AS["Auto-scaler"]
    AS -.-> |"adds and removes nodes"| N3
```

| Part | Role | Example services |
| :--- | :--- | :--- |
| Load balancer | Ends TLS, checks the user, sends all clients of a volume to the same node | Envoy, or a managed load balancer with a small routing service |
| GPU nodes | Run today's `server/` in a container. `VolumeStore` becomes a cache of the object storage | AWS EC2 G-series, Google Cloud or Azure GPU instances |
| Auto-scaler | Adds and removes nodes according to queue delay | EC2 Auto Scaling, or Kubernetes with a custom metric |
| Object storage | Holds every volume and its planes; the only permanent copy | Amazon S3, Google Cloud Storage, Azure Blob Storage |

### 15.2 Routing by volume

If clients were spread at random, every node would soon need every volume in memory. The balancer instead hashes the volume id to pick the node (consistent hashing), which has two benefits: each volume is loaded once, and requests for the same volume meet on one GPU, where they form batches.

* **Popular volumes.** One node cannot serve every client of a very popular volume. When the chosen node is above its limit, the balancer uses the next node on the hash ring, which loads its own copy (consistent hashing with bounded loads). Nodes only read volumes, so copies need no synchronisation.
* **Changing the volume.** A WebSocket stays on the node it was opened to. The volume therefore becomes part of the address, and the client reconnects when the user picks another one.

### 15.3 Scaling on queue delay

Queue delay is the time a request waits before its render thread starts on it. It is a better signal than CPU or GPU utilization: a thread can be 95% busy and still answer in time, but as soon as requests wait, users notice. In our sweep, the p95 round trip of nearest clients was 16 ms with 182 clients and 103 ms with 190.

| Rule | Starting value |
| :--- | :--- |
| Add nodes | p95 queue delay above 30 ms for 30 seconds |
| Remove a node | p95 queue delay below 5 ms and thread busy below 40%, for 10 minutes |
| Always running | At least 2 nodes, so one can fail |
| Removing safely | The node accepts no new clients; the remaining ones are closed and reconnect elsewhere by themselves |

The delay rises suddenly near the limit, and a new GPU node needs minutes to start. Each node should therefore be planned at 70% of its limit, which leaves time to react. These values are starting points and must be tuned under real load.

### 15.4 Example: 1,000 clients

With the mixed load at 10 slices/s and nodes as fast as the measured Mac:

* **Nodes:** 1,000 ÷ 133 = 8 nodes, plus 1 spare.
* **Traffic:** 1,000 × 10 × 12.9 KB = 129 MB/s, about 1.03 Gbps in total, or 0.13 Gbps per node.

Cloud GPUs will give a different number per node. Running `python3 -m server.capacity` on the chosen instance type replaces the 133.

### 15.5 What has to change in the code

| Today | Needed for the cloud |
| :--- | :--- |
| Volumes are read from a local folder | A loader for object storage behind `VolumeStore.register()` |
| All volumes are loaded at start | Load on first use, which `VolumeStore` already supports |
| Volume chosen in each message | Volume in the address, so the balancer can route |
| The dashboard shows one server | Queue delay exported per node to a monitoring system |
| No access control, no encryption | Sign-in, a check of who may see which volume, and TLS |
| Tested on Apple `mps` | Capacity measured on NVIDIA `cuda` |

### 15.6 Why the computation stays on the server

Clients receive only rendered images. The volume and the algorithm never leave the server, which makes the software harder to copy, keeps the data in one controlled place and lets any phone act as a workstation. In return, every user needs a connection, the operator pays for GPUs and traffic, and a client could still save the images it is shown.
