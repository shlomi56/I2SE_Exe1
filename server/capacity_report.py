"""Turn the results of ``server.capacity`` into ``CAPACITY.md``."""

import math
from collections import defaultdict

from .capacity import LINKS, MIXED, clients_per_link, wire_bytes

PLANNING_MARGIN = 0.7


def payload_by_volume(results):
    """Mean payload bytes per volume and mode, from every slice delivered in the sweep."""
    sums = defaultdict(lambda: [0, 0.0])
    for one in results["sweeps"]:
        for step in one["steps"]:
            for p in step["payloads"]:
                entry = sums[p["volume"], p["mode"]]
                entry[0] += p["frames"]
                entry[1] += p["frames"] * p["mean_bytes"]
    return {key: (frames, size / frames) for key, (frames, size) in sums.items()}


def mean_payload(results, workload):
    """Mean payload when the clients are spread evenly over the volumes."""
    share = {"nearest only": 0.0, MIXED: 0.2, "trilinear only": 1.0}[workload]
    per_volume = payload_by_volume(results)
    volumes = [v["id"] for v in results["volumes"]]

    def mode_mean(mode):
        return sum(per_volume[v, mode][1] for v in volumes) / len(volumes)

    return (mode_mean("nearest") * (1 - share) if share < 1 else 0) + (mode_mean("trilinear") * share if share else 0)


def resident_volumes(results):
    """``(shape, bytes, count that fits in the budget)`` for each distinct volume size."""
    sizes = {tuple(v["shape"]): v["nbytes"] for v in results["volumes"]}
    return [(shape, size, int(results["budget_bytes"] // size)) for shape, size in sorted(sizes.items())]


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def _shape(shape):
    return "×".join(str(s) for s in shape)


def _limiting(one):
    """What went wrong just above the limit."""
    limit = one["max_clients"]
    above = [s for s in one["steps"] if s["failures"] and s["spec"]["clients"] > limit]
    if not above:
        return "-"
    return "; ".join(min(above, key=lambda s: s["spec"]["clients"])["failures"])


def _arbitrary_note(results):
    """The check with planes placed in the 3D view, as a footnote to the capacity table."""
    one = results.get("arbitrary")
    if not one or not one["held"]:
        return ""
    held, pixels = one["held"], one["mean_pixels"]
    repeats = ""
    if one.get("repeats"):  # the load held again, see capacity.repeat_holds()
        tries = [r for r in one["repeats"] if r["clients"] == one["max_clients"]]
        steady = max((r["clients"] for r in one["repeats"] if not any(
            other["failures"] for other in one["repeats"] if other["clients"] <= r["clients"])), default=0)
        edge = "This is the edge: on" if any(r["failures"] for r in tries) else "On"
        repeats = (f" {edge} a freshly started server, {sum(not r['failures'] for r in tries)} of {len(tries)} "
                   f"repeats at {one['max_clients']} clients held, and every one at up to **{steady}** did.")
    return f"""
**Planes placed in the 3D view:** the rows above use the preset slices of the CSV files. With random valid 3- and \
4-point planes instead, the {one['workload']} load at {one['fps']} slices/s held at **{one['max_clients']:,} clients** \
(p95 {held['p95']:.0f} ms, {held['dropped']:.1%} dropped, mean JPEG {held['mean_payload_bytes'] / 1e3:.1f} KB; just above: \
{_limiting(one)}).{repeats} These planes had {pixels['arbitrary']:,} pixels on average, the preset slices \
{pixels['preset']:,}. The number therefore holds for this mix of sizes; clients that all keep planes as large as the \
volume cost more. Measured on {one['date']} with `python3 -m server.capacity --arbitrary-only`.
"""


def render_report(results):
    machine, sweeps = results["machine"], results["sweeps"]
    by_key = {(s["workload"], s["fps"]): s for s in sweeps}
    workloads = list(dict.fromkeys(s["workload"] for s in sweeps))
    speeds = sorted({s["fps"] for s in sweeps})
    payload = {w: mean_payload(results, w) for w in workloads}

    capacity = [[f"Clients, {w}, {fps} slices/s each", f"**{by_key[w, fps]['max_clients']:,}**",
                 *(f"{clients_per_link(bps, payload[w], fps):,}" for bps in LINKS.values())]
                for w in workloads for fps in speeds]
    small, *_, large = resident_volumes(results) * 2
    held = [[s["workload"], s["fps"], s["max_clients"],
             *([f"{s['held']['delivered_per_s']:,.0f}", f"{s['held']['p50']:.1f} / {s['held']['p95']:.1f} ms",
                f"{s['held']['dropped']:.1%}", f"{s['held']['cpu_thread_busy']:.0f}% / {s['held']['gpu_thread_busy']:.0f}%"]
               if s["held"] else ["-"] * 4), _limiting(s)] for s in sweeps]
    volumes = payload_by_volume(results)
    sizes = [[v["id"], _shape(v["shape"]),
              *(f"{volumes[v['id'], m][1] / 1e3:.1f} KB" if (v["id"], m) in volumes else "-"
                for m in ("nearest", "trilinear"))] for v in results["volumes"]]
    frames = sum(n for n, _ in volumes.values())
    peak = max(s["peak_per_s"] for s in sweeps)
    mixed = by_key.get((MIXED, speeds[0]))
    all_steps = [step for s in sweeps for step in s["steps"]]
    late = max((s["held"]["late_ticks"] for s in sweeps if s["held"]), default=0)
    busiest = max((s["held"]["machine_busy"] for s in sweeps if s["held"]), default=0)
    checks = "; ".join(f"{c['resident']} volumes of {_shape(c['shape'])} took {c['measured_bytes'] / 1e6:.0f} MB, "
                       f"calculated {c['accounted_bytes'] / 1e6:.0f} MB" for c in results["memory_checks"])
    planning = ("" if not mixed else
                f"\nFor planning, use about {PLANNING_MARGIN:.0%} of a limit: "
                f"**{math.floor(mixed['max_clients'] * PLANNING_MARGIN):,} clients** for the mixed load at "
                f"{speeds[0]} slices/s.\n")

    # Set by hand in results.json for the sweep of 2026-12-29; a new sweep does not have it.
    predates = (" The rows for preset slices were measured before it. A later check at 190 clients gave a p95 of about "
                "105 ms with and without the padding: the change makes no difference there, and 190 is the edge."
                if results.get("presets_predate_padding") else "")

    return f"""# Capacity report

Measured on {results['date']} with `python3 -m server.capacity` on one {machine['cpu']} \
({machine['cores']} cores, {machine['ram_bytes'] / 2**30:.0f} GB memory, trilinear on `{results['device']}`), \
with the {len(results['volumes'])} sample volumes loaded.

## Capacity

The server column is measured. The link columns are calculated from the measured slice size.
The smallest number in a row is the limit. The search narrows a limit down to about 4%, so the numbers are \
approximate.

{_table(["Load", "This server (measured)", *(f"{name} link" for name in LINKS)], capacity)}
{planning}{_arbitrary_note(results)}
| Volumes in memory at once ({results['budget_bytes'] / 1e9:.0f} GB budget) | Memory each | Number that fit |
|---|---|---|
""" + "\n".join(f"| {_shape(s)} | {size / 1e6:.1f} MB | **{count}** |" for s, size, count in
                ([small, large] if small != large else [small])) + f"""

**The server numbers are conservative lower bounds.** The simulated clients ran on the same computer and competed \
with the server for its cores and memory bandwidth. With the clients on other machines, the server should reach at \
least these numbers. How much more is not measured. It may be modest: at the limits a render thread was the \
bottleneck, while the whole computer, clients included, was at most {busiest:.0%} busy. The latencies contain no network delay: Wi-Fi adds its own.

## When does a load count as served?

Checked separately for nearest and trilinear clients, over {results['confirm_seconds']} seconds:

- p95 round trip, from request to received image, of at most {results['sla']['p95_ms']:.0f} ms
- at most {results['sla']['dropped']:.0%} of the slider positions dropped, meaning a newer position overtook them \
while the client waited
- no errors or timeouts

## Measured limits

{_table(["Workload", "Slices/s per client", "Clients", "Slices/s in total", "Round trip p50 / p95", "Dropped",
         "Thread busy, CPU / GPU", "Missed just above the limit"], held)}

"Thread busy" is the share of time a render thread worked on slices. It is not hardware GPU utilization. The highest \
throughput in any step, with the service level missed or not, was {peak:,.0f} slices/s.

## Size of a slice

Mean of {frames:,} slices received (JPEG quality 80, plus an 8-byte header):

{_table(["Volume", "Size", "Nearest", "Trilinear"], sizes)}

{_table(["Workload", "Mean payload", "On Ethernet"],
        [[w, f"{payload[w] / 1e3:.1f} KB", f"{wire_bytes(payload[w]) / 1e3:.1f} KB"] for w in workloads])}

"On Ethernet" adds the WebSocket header and {wire_bytes(1448 - 4) - 1448} bytes of TCP/IP and Ethernet framing per \
packet. The link limits assume a link used fully in one direction. They are not measured, because the test ran inside \
one computer. They do not apply to Wi-Fi, which is slower and shared by all phones.

## How it was measured

- A real `python3 -m server` process and separate processes of `server.loadgen`. Each client behaves like the phone \
page: one request on its way at a time, always for the newest slider position.
- Clients are spread evenly over the volumes. In the mixed load, 20% of the clients use trilinear, also spread over \
the volumes.
- The number of clients rises until the service level is missed, then the limit is narrowed down to about 4% in \
{results['step_seconds']}-second steps and held for {results['confirm_seconds']} seconds. {len(all_steps)} steps in total.
- At the limits, at most {late:.1%} of the simulated slider \
moves came more than 20 ms late.
- Memory: a volume counts with its copy in main memory and its copy for the GPU. Filling a 1 GB store for real \
confirmed the calculated sizes ({checks}). The number for the full budget is calculated from these sizes. It does not \
include the memory of Python and the engines.
- Failed renders: {results['failed_renders']}.
- The 3D-view check uses the same steps. Each client starts from a random preset (axial, coronal, sagittal or \
oblique, 3 or 4 points) and drags a random point or the centre to a random place the page allows, one second per drag. \
The plane geometry is the page's own, but where real people drag is not known.
- Trilinear on `mps` pads its working sizes to a few fixed ones, because every new size has to be compiled first. Before \
this change, a single client dragging a trilinear plane could miss the service level.{predates}

Raw data: [steps.csv](steps.csv) has one row per step, [results.json](results.json) has everything.
"""
