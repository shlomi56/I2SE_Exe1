# I2SE_Ex1: 3D Volume Slicing, from CLI to Multi-Client Server

This project cuts 2D slices out of 3D scans. It loads an `.nrrd` volume, places a cutting plane in it (a triangle or a trapezoid) and projects the voxels on that plane to an image. There are three ways to use it:

* **Command line:** a volume and a CSV file of planes in, an `.mp4` video out.
* **Local web UI:** a Streamlit page with a 3D view, display controls, video export and benchmarks.
* **Live server:** phones join by QR code and drag their own cutting plane in 3D, all at the same time, while a dashboard shows the load.

![Load dashboard with 130 simulated phones](docs/images/dashboard.png)

*The dashboard with 130 simulated phones on an Apple M4. The address is an example.*

## Key Numbers

Measured on one Apple M4 with 16 GB of memory:

| What | Result |
| :--- | :--- |
| Clients, preset slices (10 slices/s each, 80% nearest, 20% trilinear) | **about 190** |
| Clients, planes dragged in 3D (same load) | **150** in every repeat, 168 at the edge |
| Volumes ready in 8 GB of memory | **455** of 256×256×130, or **31** of 500³ |
| Local speed on a 500³ volume, CPU nearest | **2,390 FPS** (required: 30, target: 100) |
| Local speed on a 256×256×130 volume, GPU trilinear | **944 FPS** |

The client limits were measured with the original five sample volumes. Three larger ones were added since, so the default server now reaches its limit earlier ([details](SDD.md#14-capacity-model-phase-9)). The [capacity report](docs/capacity/CAPACITY.md) explains the workloads, the service level and the method.

## Quick Start

You need Python 3.9 or newer and Git. A GPU (Apple Silicon or NVIDIA) is optional: without one, everything runs on the CPU.

```bash
git clone https://github.com/shlomi56/I2SE_Exe1.git
cd I2SE_Exe1
python3 -m venv .venv
source .venv/bin/activate                   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-server.txt      # only for the live server
```

For CUDA, install the matching `torch` build from [pytorch.org](https://pytorch.org/get-started/locally/) if the default one is CPU-only on your platform.

### Command line

```bash
python3 Ex0.py data/onion.nrrd data/onion.csv onion.mp4     # <file.nrrd> <file.csv> <file.mp4> [--no-flip]
```

Frames are flipped horizontally so that the video is not mirrored; `--no-flip` turns this off. The original public functions can still be imported from `Ex0`: `project_plane_kernel`, `validate_plane_geometry`, `parse_csv_planes`, `normalize_volume_to_uint8`, `run_pipeline` and `main`.

### Local web UI

```bash
streamlit run app.py                                        # then open http://localhost:8501
```

Choose a sample or upload your own `.nrrd` and `.csv`. The page shows the plane in 3D next to its slice. You can set the backend, interpolation, window/level and colormap, export the video, and run the benchmark.

To place the plane by hand instead, choose **Interactive 3D** at the top of the sidebar. Drag the 3 or 4 points of the plane, or start from an axial, coronal or sagittal one, and the slice follows. This mode needs only a `.nrrd` file.

### Benchmark and live server

```bash
python3 benchmark.py data/onion.nrrd data/onion.csv --repeats 5     # compares the engines; --help lists all options
python3 -m server                                                   # prints a QR code for phones on the same network
```

## Running the Live Demo

The [demo runbook](docs/DEMO_RUNBOOK.md) has the rehearsal checklist, the running order and the backup plan.

1. **Start the server** with `python3 -m server`. If macOS asks, allow incoming connections. If the QR code shows the address of the wrong network, restart with `--host <address>`.
2. **Show the dashboard.** It opens in your web browser once the server is ready; `--no-browser` turns this off. Its address is <http://127.0.0.1:8000/dashboard>. Visitors scan its QR code, or the full-screen one at <http://127.0.0.1:8000/join>.
3. **Slice on the phone.** Drag the orange points to tilt and resize the plane, the white centre to move it along its normal, and anywhere else to turn the box. "3 pts" and "4 pts" choose a triangle or a trapezoid. "Preset slices" switches to a slider through the planes of the CSV file, or through generated axial slices if the volume has none.
4. **Add simulated phones** from a second terminal. Ctrl+C stops them.

```bash
python3 -m server.loadgen --clients 100 --fps 10 --ramp 30 --duration 60    # preset slices
python3 -m server.loadgen --mode arbitrary --clients 50 --duration 30       # planes dragged in 3D
```

On an Apple GPU, run the second command once before visitors join. The GPU compiles its operations for each new image size, and this gets most of that done in advance.

| Command | Options |
| :--- | :--- |
| `python3 -m server` | `--host`, `--port`, `--data` (folder; every 3D `.nrrd` in it is served, and a volume without `<name>.csv` gets axial slices), `--budget-gb` (memory for volumes, default 8 or half of the RAM), `--max-clients` (default 250), `--no-flip`, `--no-browser` (do not open the dashboard; it also stays closed when the server is not started from an interactive terminal) |
| `python3 -m server.loadgen` | `--clients`, `--fps` (positions per second), `--mode preset\|arbitrary`, `--trilinear-ratio` (default 0.2), `--ramp` and `--duration` (seconds), `--url`, `--processes`, `--json FILE` |
| `python3 -m server.capacity` | Repeats the capacity measurement (about ten minutes). `--arbitrary-only`: only dragged planes (two to six minutes); `--quick`, `--report-only` |

## Architecture

```mermaid
flowchart LR
    CLI["Ex0.py<br/>benchmark.py"] --> E
    UI["app.py<br/>Streamlit"] --> E
    Phones["Phones"] <-- "WebSocket" --> S["server/<br/>newest request wins"] --> E
    subgraph E["src/"]
        C["CPU engine<br/>Numba, nearest"]
        G["GPU engine<br/>PyTorch, nearest and trilinear, batched"]
    end
```

```text
├── Ex0.py, app.py, benchmark.py   # entry points: CLI, web UI, benchmark
├── src/                           # reading files, plane checks, projection engines, volume memory, video
├── components/plane_editor/       # draggable 3D plane of the web UI
├── server/                        # live server, phone page, dashboard, load generator, capacity test
├── tests/                         # pytest suite
├── data/                          # sample volumes and planes
├── docs/                          # capacity report, datasets, demo runbook, slides
└── benchmark_results/             # nearest-vs-trilinear images
```

On this hardware the server renders nearest slices on the CPU and trilinear slices on the GPU, because each engine is the fastest for that job. Each phone has at most one waiting request, so fast fingers never build up a queue. The [SDD](SDD.md) describes every module, the design decisions and a [cloud-scaling design](SDD.md#15-cloud-scaling-design) (design only).

## Input Format and Known Limits

Each CSV row is one plane, in voxel coordinates: three points `a, b, c` (an isosceles triangle) or four points **in the order `a1, a2, b, c`** (an isosceles trapezoid with top `a1a2` and base `bc`). A leading point count, `#` comments and a header row are allowed. Samples outside the volume are 0 (black).

Rows that cannot be used are never dropped silently. The CLI prints the line number and the reason, and the web UI shows a table:

```text
Warning: CSV line 27 skipped: invalid geometry: triangle is not isosceles: legs |a-b| = 188.788 and |a-c| = 226.632 differ
Warning: CSV line 39 skipped: expected 3 or 4 points, got 5 points (15 coordinates)
```

Known limits:

* **Voxel size is ignored.** Points are voxel indices, not millimetres, even if the NRRD header has a voxel size.
* **Planes in CSV files are checked only for finite numbers, equal legs and a top no longer than the base.** Zero-area and non-flat shapes pass. The server is stricter with planes placed on phones.
* **Sampling:** samples are one voxel apart, and the first row lies one step below the top edge, not on it.
* **Half-pixel gaps:** if a row's horizontal offset is exactly `.5`, some columns stay black. This affects 60 of the 280 MR Head planes. The GPU engine does the same, so that both engines agree.
* **The reported FPS** covers the projection only, not video encoding.

## Performance

Frames per second, median of 5 runs on an Apple M4 (macOS 26.7, Python 3.9.6, PyTorch 2.8.0 on MPS):

| Dataset | Volume | CPU nearest | GPU nearest, batched | GPU trilinear, batched |
| :--- | :--- | ---: | ---: | ---: |
| Onion | 256×256×130 | **6,486** | 1,972 | 944 |
| Swiss Roll | 256×256×130 | **6,434** | 1,963 | 948 |
| Biscuit Cake | 256×256×130 | **7,019** | 2,060 | 895 |
| MR Head | 256×256×130 | **7,138** | 2,119 | 907 |
| Croissant | 500×500×500 | **2,390** | 382 | 190 |

**The main lesson:** the first GPU version was about 30 times slower than the CPU, because each slice made the CPU wait for the GPU several times. Sending many slices in one pass made the GPU 6 to 10 times faster. The CPU is still the fastest for nearest, and the GPU adds trilinear, which the CPU kernel does not have. The [project summary](PROJECT_SUMMARY.md#the-big-engineering-insight-phase-35-why-just-put-it-on-the-gpu-isnt-enough) tells the whole story, with [all measurements and comparison images](PROJECT_SUMMARY.md#appendix-measurements).

## Sample Data

| Volume in `data/` | Planes | Size | Type |
| :--- | :--- | :--- | :--- |
| `onion.nrrd` | `onion.csv` (120) | 256×256×130 | uint8 |
| `swiss_roll.nrrd` | `swiss_roll.csv` (120) | 256×256×130 | uint32 |
| `biscuit_cake.nrrd` | `biscuit_cake.csv` (120) | 256×256×130 | uint16 |
| `MRHead_1.nrrd` | `head.csv` (280) | 256×256×130 | int16 |
| `croissant.nrrd` | `croissant.csv` (100) | 500×500×500 | uint8 |
| `nautilus.nrrd` | none | 500×500×500 | uint8 |
| `pomegranate.nrrd` | none | 500×500×500 | uint8 |
| `gyroid_bone.nrrd` | none | 500×500×500 | uint8 |

The server loads all eight at start, using 1,082 MB of its memory budget (Apple GPU), and generates 500 axial slices for each volume without a CSV. The web UI uses `croissant.csv` for those three, which was made for the same size. Use it in the CLI too.

`edge_cases.csv` and `lecturer_example.csv` show how invalid rows are handled. [docs/DATASETS.md](docs/DATASETS.md) has pictures, voxel sizes and details.

## Evolution

| | Version 1 | Version 2 | Version 3 |
| :--- | :--- | :--- | :--- |
| What it is | A command-line script | A modular engine with GPU support, benchmarks and a web UI | A server for many phones at once |
| Users | One, offline | One, interactive | Many, live, on different volumes |
| Key result | 1,967 FPS on a 500³ volume | 944 FPS trilinear on the GPU | About 190 clients on preset slices |
| Automated tests | 133 | 269 | 509 |

The version 1 command still works unchanged. The [project summary](PROJECT_SUMMARY.md) covers every phase: what was built, what went wrong and what was learned.

## Tests

```bash
python3 -m pytest -v      # 509 tests
```

Tests are skipped if they need a GPU, sample data or server packages that are missing. [SDD section 9](SDD.md#9-testing-strategy) lists what each file covers.

## Documentation

* [Requirements (SRS)](SRS.md): what the system must do, with a traceability table
* [Design (SDD)](SDD.md): how it is built, the capacity model and the cloud design
* [Capacity report](docs/capacity/CAPACITY.md): measured limits, with the raw data
* [Demo runbook](docs/DEMO_RUNBOOK.md): commands, rehearsal checklist and backup video
* [Presentation](docs/presentation.html): six slides; download the file and open it in a browser
* [Project summary](PROJECT_SUMMARY.md): the history, phase by phase
* [CLAUDE.md](CLAUDE.md): project rules and roadmap
