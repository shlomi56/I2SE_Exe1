# Capacity report

Measured on 2026-12-29 with `python3 -m server.capacity` on one Apple M4 (10 cores, 16 GB memory, trilinear on `mps`), with the 5 sample volumes loaded.

## Capacity

The server column is measured. The link columns are calculated from the measured slice size.
The smallest number in a row is the limit. The search narrows a limit down to about 4%, so the numbers are approximate.

| Load | This server (measured) | 1 Gbps link | 10 Gbps link |
|---|---|---|---|
| Clients, nearest only, 10 slices/s each | **182** | 929 | 9,298 |
| Clients, nearest only, 30 slices/s each | **65** | 309 | 3,099 |
| Clients, 80% nearest / 20% trilinear, 10 slices/s each | **190** | 972 | 9,721 |
| Clients, 80% nearest / 20% trilinear, 30 slices/s each | **65** | 324 | 3,240 |
| Clients, trilinear only, 10 slices/s each | **48** | 1,208 | 12,089 |
| Clients, trilinear only, 30 slices/s each | **15** | 402 | 4,029 |

For planning, use about 70% of a limit: **133 clients** for the mixed load at 10 slices/s.

**Planes placed in the 3D view:** the rows above use the preset slices of the CSV files. With random valid 3- and 4-point planes instead, the 80% nearest / 20% trilinear load at 10 slices/s held at **168 clients** (p95 58 ms, 0.0% dropped, mean JPEG 4.5 KB; just above: trilinear p95 103 ms). This is the edge: on a freshly started server, 2 of 4 repeats at 168 clients held, and every one at up to **150** did. These planes had 53,701 pixels on average, the preset slices 106,522. The number therefore holds for this mix of sizes; clients that all keep planes as large as the volume cost more. Measured on 2026-12-30 with `python3 -m server.capacity --arbitrary-only`.

| Volumes in memory at once (8 GB budget) | Memory each | Number that fit |
|---|---|---|
| 256×256×130 | 17.6 MB | **455** |
| 500×500×500 | 253.0 MB | **31** |

**The server numbers are conservative lower bounds.** The simulated clients ran on the same computer and competed with the server for its cores and memory bandwidth. With the clients on other machines, the server should reach at least these numbers. How much more is not measured. It may be modest: at the limits a render thread was the bottleneck, while the whole computer, clients included, was at most 50% busy. The latencies contain no network delay: Wi-Fi adds its own.

## When does a load count as served?

Checked separately for nearest and trilinear clients, over 12 seconds:

- p95 round trip, from request to received image, of at most 100 ms
- at most 5% of the slider positions dropped, meaning a newer position overtook them while the client waited
- no errors or timeouts

## Measured limits

| Workload | Slices/s per client | Clients | Slices/s in total | Round trip p50 / p95 | Dropped | Thread busy, CPU / GPU | Missed just above the limit |
|---|---|---|---|---|---|---|---|
| nearest only | 10 | 182 | 1,820 | 2.3 / 15.7 ms | 0.0% | 96% / 0% | nearest p95 103 ms |
| nearest only | 30 | 65 | 1,897 | 34.3 / 34.9 ms | 2.5% | 99% / 0% | nearest dropped 6% |
| 80% nearest / 20% trilinear | 10 | 190 | 1,895 | 32.0 / 54.7 ms | 0.0% | 97% / 99% | nearest p95 104 ms |
| 80% nearest / 20% trilinear | 30 | 65 | 1,914 | 33.7 / 35.3 ms | 1.4% | 98% / 100% | nearest dropped 6% |
| trilinear only | 10 | 48 | 480 | 56.1 / 91.7 ms | 0.0% | 0% / 100% | trilinear p95 119 ms; trilinear dropped 8% |
| trilinear only | 30 | 15 | 440 | 33.7 / 35.5 ms | 2.0% | 0% / 100% | trilinear dropped 6% |

"Thread busy" is the share of time a render thread worked on slices. It is not hardware GPU utilization. The highest throughput in any step, with the service level missed or not, was 1,944 slices/s.

## Size of a slice

Mean of 331,215 slices received (JPEG quality 80, plus an 8-byte header):

| Volume | Size | Nearest | Trilinear |
|---|---|---|---|
| MRHead_1 | 256×256×130 | 7.3 KB | 6.8 KB |
| biscuit_cake | 256×256×130 | 7.1 KB | 5.4 KB |
| croissant | 500×500×500 | 32.7 KB | 24.8 KB |
| onion | 256×256×130 | 9.1 KB | 6.6 KB |
| swiss_roll | 256×256×130 | 6.9 KB | 5.0 KB |

| Workload | Mean payload | On Ethernet |
|---|---|---|
| nearest only | 12.6 KB | 13.4 KB |
| 80% nearest / 20% trilinear | 12.0 KB | 12.9 KB |
| trilinear only | 9.7 KB | 10.3 KB |

"On Ethernet" adds the WebSocket header and 90 bytes of TCP/IP and Ethernet framing per packet. The link limits assume a link used fully in one direction. They are not measured, because the test ran inside one computer. They do not apply to Wi-Fi, which is slower and shared by all phones.

## How it was measured

- A real `python3 -m server` process and separate processes of `server.loadgen`. Each client behaves like the phone page: one request on its way at a time, always for the newest slider position.
- Clients are spread evenly over the volumes. In the mixed load, 20% of the clients use trilinear, also spread over the volumes.
- The number of clients rises until the service level is missed, then the limit is narrowed down to about 4% in 4-second steps and held for 12 seconds. 50 steps in total.
- At the limits, at most 0.1% of the simulated slider moves came more than 20 ms late.
- Memory: a volume counts with its copy in main memory and its copy for the GPU. Filling a 1 GB store for real confirmed the calculated sizes (56 volumes of 256×256×130 took 984 MB, calculated 984 MB; 3 volumes of 500×500×500 took 759 MB, calculated 759 MB). The number for the full budget is calculated from these sizes. It does not include the memory of Python and the engines.
- Failed renders: 0.
- The 3D-view check uses the same steps. Each client starts from a random preset (axial, coronal, sagittal or oblique, 3 or 4 points) and drags a random point or the centre to a random place the page allows, one second per drag. The plane geometry is the page's own, but where real people drag is not known.
- Trilinear on `mps` pads its working sizes to a few fixed ones, because every new size has to be compiled first. Before this change, a single client dragging a trilinear plane could miss the service level. The rows for preset slices were measured before it. A later check at 190 clients gave a p95 of about 105 ms with and without the padding: the change makes no difference there, and 190 is the edge.

Raw data: [steps.csv](steps.csv) has one row per step, [results.json](results.json) has everything.
