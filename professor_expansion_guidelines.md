# I2SE Ex1 — Professor's Expansion Guidelines (v3 Planning)

## Core Direction
Evolve the 3D Volume Slicing Engine from a local single-user tool into a **multi-client server architecture** backed by a **quantitative hardware capacity analysis** and framed around **cloud scaling and thin-client industry practices**.

---

## 1. Live Demo Structure (Local → Multi-Client)
* **Start with local speed:** Connect the laptop up front and first show **CPU vs. GPU** performance locally to establish baseline engine speed.
* **Interactive multi-client stress test (QR code):** Expose a lightweight web client via a **QR code** so classmates in the room can scan it and connect simultaneously.
* **Concurrent multi-volume slicing:** Have multiple clients request different slices from different 3D volumes at the same time (e.g., Client A slicing Volume 3, Client B slicing Volume 5, Client C slicing Volume 2).
* **Live server-load visualization:** Display a real-time dashboard/visualization showing how the server handles incoming load across active clients (active connections, requests/sec, latency, memory/GPU utilization).

## 2. Backup Video Recording
* Live multi-client demos are prone to network/Wi-Fi glitches.
* Running live is ideal, but we should also **record a backup video of the multi-client load test in advance** so we can reliably show the behavior if classroom Wi-Fi acts up.

## 3. Quantitative Capacity Conclusion
Calculate and present **concrete numbers** for what this specific machine can support in production:
* **GPU Memory (VRAM / Unified Memory):** Based on the exact hardware (e.g., Apple Silicon unified memory / NVIDIA / AMD), state how many 3D volumes can be held hot in memory simultaneously.
* **Compute (FPS) + Network Bandwidth:** Combine measured engine FPS with a network assumption (e.g., **1 Gbps** or **10 Gbps Ethernet**) and average 2D slice payload size to calculate the exact maximum number of concurrent live clients this machine can serve (e.g., *"this setup supports N live clients simultaneously"*).

## 4. Cloud Scaling & Industry Framing (Design Only — No Deployment Required)
* **No actual cloud deployment needed:** Present a clean architectural design explaining *"how to take this to the cloud"* rather than deploying and benchmarking on cloud infrastructure.
* **Cloud GPU + Elastic Scaling:** Outline how to scale beyond a single machine's client limit using load-balanced, auto-scaling cloud GPU instances (e.g., AWS Elastic / cloud GPU services).
* **Business Motivation (Thin-Client Model):** Highlight the industry shift away from standalone desktop software (which is easy to clone) toward server-side compute where the core algorithm and heavy 3D data stay on the server and only rendered 2D images are streamed to thin clients.

---

## Initial Mapping to Existing v2 Codebase
What already exists in `I2SE_Ex1`:
* Modular `src/` package (`io_utils.py`, `geometry.py`, `projection_cpu.py`, `projection_gpu.py`, `pipeline.py`, `video.py`, `viewer.py`)
* Numba CPU + batched PyTorch GPU (MPS/CUDA) engines with nearest-neighbor and trilinear interpolation
* Interactive Streamlit dashboard (`app.py`) and multi-dataset benchmarking (`benchmark.py`)
* Full docs (`README.md`, `SRS.md`, `SDD.md`, `PROJECT_SUMMARY.md`) and 269 passing tests

What needs architectural design for v3:
1. Multi-client server + lightweight client + QR code + live load dashboard
2. Hardware capacity model (resident volumes in memory + FPS/bandwidth concurrent-client math)
3. Cloud scaling architecture diagram/section for `SDD.md` / presentation