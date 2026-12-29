"""Find the address phones can reach, draw it as a QR code, and allow enough connections."""

import io
import ipaddress
import socket

import psutil
import segno

# VPN tunnels, containers and Apple peer-to-peer links: not reachable by phones.
_VIRTUAL_PREFIXES = ("utun", "tun", "tap", "ppp", "ipsec", "wg", "docker", "veth", "br-", "vmnet", "vboxnet",
                     "awdl", "llw", "tailscale")


def _interfaces():
    """``(name, IPv4 address)`` of every interface that is up."""
    stats = psutil.net_if_stats()
    return [(name, a.address) for name, addresses in psutil.net_if_addrs().items() for a in addresses
            if a.family == socket.AF_INET and name in stats and stats[name].isup]


def _route_address():
    """Source address of the default route, or None.  Sends no packets."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:  # no default route, e.g. a router without internet
            return None


def lan_addresses(interfaces=None, route_address=None):
    """Addresses other devices can reach, best first; never loopback.

    Prefers the default route's address, then private (home/hotspot) ranges.
    """
    if interfaces is None:
        interfaces, route_address = _interfaces(), _route_address()
    usable = []
    for name, address in interfaces:
        ip = ipaddress.ip_address(address)
        if ip.is_loopback or ip.is_link_local or ip.is_unspecified or name.lower().startswith(_VIRTUAL_PREFIXES):
            continue
        usable.append(address)
    return sorted(dict.fromkeys(usable), key=lambda a: (a != route_address, not ipaddress.ip_address(a).is_private))


def join_url(bind_host, port):
    """URL for phones, or None if no other device can reach the server.

    Looked up on every call, so it follows a change of Wi-Fi network.
    """
    if bind_host in ("0.0.0.0", "", "::"):
        addresses = lan_addresses()
        return f"http://{addresses[0]}:{port}/" if addresses else None
    if bind_host == "localhost" or ipaddress.ip_address(bind_host).is_loopback:
        return None
    return f"http://{bind_host}:{port}/"


def qr_svg(url):
    out = io.BytesIO()
    segno.make(url, error="m").save(out, kind="svg", scale=10, border=4, dark="#000", light="#fff", xmldecl=False,
                                     omitsize=True)  # viewBox instead of a fixed size, so that the page can scale it
    return out.getvalue().decode()


def raise_file_limit(wanted=4096):
    """Allow more open connections: macOS terminals start with only 256 files per process."""
    try:
        import resource
    except ImportError:  # Windows has no such limit
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY:
        wanted = min(wanted, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def print_qr(url):
    segno.make(url, error="m").terminal(compact=True)
