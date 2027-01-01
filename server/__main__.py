"""Start the multi-client slice server.

    python3 -m server [--host 0.0.0.0] [--port 8000] [--data data] [--budget-gb N]
                       [--max-clients N] [--no-flip] [--no-browser]

Phones scan the QR code printed here, or shown full screen at /join.
In an interactive terminal the dashboard opens in the default web browser.
"""

import argparse
import logging
import os
import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from src.volume_store import VolumeStore

from .app import MAX_CLIENTS, create_app, preload, register_samples
from .network import join_url, lan_addresses, print_qr, raise_file_limit

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m server", description="Multi-client 3D volume slice server.")
    parser.add_argument("--host", default="0.0.0.0",
                        help="address to listen on; a specific LAN address is also used for the QR code "
                             "(default: all networks, address detected automatically)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data", default=os.path.join(ROOT, "data"),
                        help="folder with .nrrd files; <name>.csv holds the preset planes of <name>.nrrd, "
                             "and without it axial ones are generated (default: data)")
    parser.add_argument("--budget-gb", type=float, help="memory for volumes (default: 8, or half of the RAM)")
    parser.add_argument("--max-clients", type=int, default=MAX_CLIENTS, help="default: %(default)s")
    parser.add_argument("--no-flip", action="store_true", help="do not mirror slices like the video export")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the dashboard in the web browser (only done in an interactive terminal)")
    args = parser.parse_args(argv)
    if args.budget_gb is not None and args.budget_gb <= 0:
        parser.error("--budget-gb must be positive")
    if args.max_clients < 1:
        parser.error("--max-clients must be at least 1")
    return args


def open_socket(host, port):
    """Bind before loading anything, so a busy port or wrong address fails at once."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if os.name != "nt":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
    except (OSError, OverflowError):
        sock.close()
        raise
    return sock


def wants_browser(args):
    """Open a browser only for a person at a terminal, never for scripts, pipes or tests."""
    return not args.no_browser and all(s is not None and s.isatty() for s in (sys.stdin, sys.stdout))


def open_browser(url):
    """Open ``url`` from a separate thread: starting a browser can take seconds."""
    def run():
        try:
            opened = webbrowser.open(url)
        except Exception:  # the server must keep running whatever the browser does
            opened = False
        if not opened:
            print(f"Could not open a web browser. Open {url} yourself.", file=sys.stderr)

    threading.Thread(target=run, name="open-browser", daemon=True).start()


class ReadyServer(uvicorn.Server):
    """uvicorn server that calls ``on_ready`` once it accepts connections."""

    def __init__(self, config, on_ready=None):
        super().__init__(config)
        self._on_ready = on_ready

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started and self._on_ready is not None:
            self._on_ready()


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        sock = open_socket(args.host, args.port)
    except (OSError, OverflowError) as err:
        print(f"Error: cannot listen on {args.host}:{args.port} ({err}). Try another --port or --host.",
              file=sys.stderr)
        return 1
    port = sock.getsockname()[1]
    raise_file_limit(max(4096, args.max_clients + 256))

    store = VolumeStore(None if args.budget_gb is None else int(args.budget_gb * 1e9))
    start = time.perf_counter()
    register_samples(store, args.data, flip=not args.no_flip)
    try:
        volumes = preload(store)
    except RuntimeError as err:
        print(f"Error: {err} Looked in '{args.data}'.", file=sys.stderr)
        return 1
    print(f"{len(volumes)} volumes ready in {time.perf_counter() - start:.1f} s "
          f"({store.stats()['used_bytes'] / 1e6:.0f} MB, trilinear on {store.device_name}): "
          + ", ".join(v["id"] for v in volumes))

    url = join_url(args.host, port)
    if url is None:
        print("Warning: no address that phones can reach, so there is no QR code. "
              "Connect to the demo network, or use --host with this computer's LAN address.", file=sys.stderr)
    else:
        print_qr(url)
        print(f"Phones:    {url}")
        others = [a for a in lan_addresses() if a not in url]
        if others and args.host in ("0.0.0.0", ""):
            print(f"           wrong network? Restart with --host {' or '.join(others)}")
    local = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    dashboard = f"http://{local}:{port}/dashboard"
    print(f"QR page:   http://{local}:{port}/join\nDashboard: {dashboard}\nStop with Ctrl+C.", flush=True)

    # JPEGs do not compress further, so per-message deflate would only cost CPU.
    config = uvicorn.Config(create_app(store, volumes, args.host, port, flip=not args.no_flip,
                                       max_clients=args.max_clients),
                            log_level="warning", ws_max_size=1024, ws_per_message_deflate=False,
                            timeout_graceful_shutdown=2)
    ReadyServer(config, (lambda: open_browser(dashboard)) if wants_browser(args) else None).run(sockets=[sock])
    return 0


if __name__ == "__main__":
    sys.exit(main())
