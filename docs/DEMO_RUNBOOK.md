# Demo Runbook

Commands, rehearsal checklist and backup video for the live demo. Run everything from the repository folder with the virtual environment active (`source .venv/bin/activate`).

## Commands

| Step | Terminal | Command |
| :--- | :--- | :--- |
| 1. Local speed, CPU vs. GPU | 1 | `python3 benchmark.py data/onion.nrrd data/onion.csv --png /tmp/onion.png` |
| 2. Server | 1 | `caffeinate -dims python3 -m server` |
| 3. Dashboard | browser | Opens by itself once the server is ready. Otherwise <http://127.0.0.1:8000/dashboard> |
| 4. Full-screen QR code | browser | <http://127.0.0.1:8000/join> |
| 5. GPU warm-up | 2 | `python3 -m server.loadgen --mode arbitrary --clients 50 --fps 10 --duration 30` |
| 6. Load ramp, preset slices | 2 | `python3 -m server.loadgen --clients 100 --fps 10 --ramp 30 --duration 60` |
| 7. Load ramp, dragged planes (optional) | 2 | `python3 -m server.loadgen --mode arbitrary --clients 50 --fps 10 --ramp 30 --duration 60` |

`caffeinate` keeps the Mac awake. Add `--no-browser` to step 2 if the dashboard should not open by itself, for example when restarting the server while its tab is still open. Run step 1 before starting the server: both use the same cores and would slow each other down.

**Do the warm-up after every server start, before visitors join.** Apple GPUs compile their operations for each new image size, and dragged planes come in many sizes. Thirty seconds of simulated drags get most of this done, so the first real phones do not wait for it. Round trips can be high during the warm-up itself.

Steps 6 and 7 are different loads. Preset slices were measured up to about 190 clients. Dragged planes held at 150 clients in every repeat and at 168 only sometimes.

**Those limits belong to the original five sample volumes.** With the default eight, slices are larger on average. In short checks, preset slices held at 130 clients but not at 150, and dragged planes at 50 but not at 70. Step 6 uses 100 clients to leave headroom for real phones (p95 round trip about 15–25 ms). Do not go above the numbers in steps 6 and 7. To show the published limits, copy the original five volumes and their CSV files into a folder outside the repository and start the server with `--data <folder>`.

Close all other programs first: in a test with other work running on the laptop, dragged planes missed the service level at 75 clients.

## Before the day

- [ ] `pip install -r requirements.txt -r requirements-server.txt`
- [ ] `python3 -m pytest -v` passes
- [ ] Bring your own router or hotspot. Many campus networks stop devices from reaching each other. Some phone hotspots allow only a few devices, so test with as many phones as you can.
- [ ] Use 5 GHz Wi-Fi if you can. Thirty phones being dragged at 30 slices per second need roughly 90 Mbps in total.
- [ ] Record the backup video (below) and copy it to the laptop and a USB stick
- [ ] Export the slides to PDF: open [presentation.html](presentation.html) and print with "Save as PDF"

## Rehearsal on the demo network

- [ ] Connect the laptop to power and to the demo network. Turn off VPNs.
- [ ] Start the server. If macOS asks about incoming connections, choose **Allow**.
- [ ] The address under the QR code belongs to the demo network. If not, restart with `--host <address>`.
- [ ] Run the 30-second GPU warm-up (step 5) and wait until its clients have left the dashboard.
- [ ] Scan the code with an iPhone and an Android phone. Turn off mobile data if a phone does not open the page.
- [ ] On each phone: drag a point and the centre of the plane, turn the box, try 3 and 4 points and a preset, change the volume, switch to Trilinear, turn the phone sideways, lock and unlock the screen. The page must reconnect by itself with the same plane.
- [ ] Scan the dashboard's QR code from the last row of the room. If that fails, show `/join` while people connect.
- [ ] Run the load ramp with the phones connected. Expect about 1,000 slices per second from the simulated phones, 0% dropped, and a p95 round trip on the laptop of about 15–25 ms.
- [ ] Optional: run the ramp with dragged planes (step 7). Expect about 500 slices per second and at most 1% dropped.
- [ ] Stop the load with Ctrl+C. The simulated clients disappear from the dashboard and the real phones stay.
- [ ] Time the whole demo.

## Running order (about 10 minutes)

| Minutes | Show | Point to make |
| ---: | :--- | :--- |
| 0–2 | Slides 1 and 2, then the benchmark | CPU for nearest, GPU for trilinear |
| 2–3 | Slide 3, then start the server and the 30-second warm-up | Two render threads, newest request wins |
| 3–6 | Dashboard. The class scans, picks different volumes and drags the plane | Clients and the load per volume change live |
| 6–8 | Load ramp to 100 clients (preset slices) | Latency stays low while the threads get busier |
| 8–10 | Slides 4 to 6 | About 190 clients on preset slices, 150 dragging in 3D; how to grow, why the computation stays on the server |

Two questions to expect:

**"Why 8.8× on the slide?"** The live benchmark shows that batching makes nearest about 3× faster, but slide 2 says 8.8×. The live run compares with today's per-plane mode. Slide 2 compares with the first GPU version, which also waited for the GPU inside every slice. The project summary has [both steps](../PROJECT_SUMMARY.md#effect-of-batching-onion-mps).

**"Is it still 190 when everyone drags?"** No. For planes dragged in 3D, the dependable figure is 150 clients at the same load, with the original five sample volumes. Their sizes vary, so batches fill less evenly and the GPU thread is the limit.

**"The GPU thread is already above 90% with 100 clients. How can 190 work?"** When more requests wait, the GPU thread puts more of them into one batch, so each slice costs less. Thread busy % shows how rarely the thread is idle, not how close it is to its limit. The limit shows up in the round trip.

## Backup video

Record the whole screen with `Cmd+Shift+5`, or run `screencapture -v ~/Desktop/demo_backup.mov` and stop it with Ctrl+C. Keep the recording out of the repository.

Show the dashboard and terminal 2 side by side, about two minutes in total:

- [ ] The server starting: volumes loaded, QR code and addresses in the terminal
- [ ] The idle dashboard with 0 clients
- [ ] Two or three real phones joining and slicing different volumes. Film the phones with a second camera.
- [ ] The full load ramp: clients rise from 0 to 100, slices per second, thread busy % and the round trip
- [ ] At least 15 seconds at full load with the per-volume table visible
- [ ] The summary line of the load generator
- [ ] The dashboard falling back to the real phones when the load stops

Watch the video once from start to end, on the projector if possible. The numbers must be readable.

## If something goes wrong

| Problem | What to do |
| :--- | :--- |
| Phones cannot open the page | Check that they use the demo Wi-Fi. Then switch the laptop and phones to the hotspot and reload `/dashboard`: the QR code changes with the network |
| No network at all | The dashboard and the load generator still work on the laptop. Run the ramp without phones |
| `cannot listen on 0.0.0.0:8000` | Another program uses the port. Add `--port 8080`, and use that port in the browser and in `--url http://127.0.0.1:8080/` |
| Slices stop on many phones | Press Ctrl+C in terminal 2 to remove the simulated clients |
| The server stops | Start it again. The phones reconnect by themselves |
| Everything else | Play the backup video and continue with slide 4 |
