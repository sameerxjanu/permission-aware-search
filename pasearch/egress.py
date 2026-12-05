"""Egress check: try to reach the internet two ways and record the exact errors.

Run inside the container started with `--network none`. Blocked only if both probes are blocked.
"""
from __future__ import annotations

import datetime as dt
import errno
import socket
import ssl
import urllib.error
import urllib.request

EGRESS_TARGET = "https://api.openai.com"
EGRESS_IP = ("1.1.1.1", 443)  # raw TCP probe that needs no DNS
EGRESS_TIMEOUT_S = 10
_NO_ROUTE = {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.EADDRNOTAVAIL}


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _is_blocked(err: BaseException) -> bool:
    """Only a DNS failure, a refused connection or 'network unreachable' proves a block.
    A TLS error means a server answered; a timeout proves nothing. Neither counts as blocked."""
    reason = getattr(err, "reason", err)
    if isinstance(reason, ssl.SSLError):
        return False
    if isinstance(reason, (socket.gaierror, ConnectionRefusedError)):
        return True
    return isinstance(reason, OSError) and reason.errno in _NO_ROUTE


def _probe(name: str, target: str, attempt) -> dict:
    try:
        attempt()
    except urllib.error.HTTPError as err:
        return {"probe": name, "target": target, "blocked": False, "error": f"reached the server: HTTP {err.code}"}
    except OSError as err:
        reason = getattr(err, "reason", err)
        return {"probe": name, "target": target, "blocked": _is_blocked(err),
                "error": f"{type(reason).__name__}: {reason}"}
    return {"probe": name, "target": target, "blocked": False, "error": "reached the server"}


def egress_test(target: str = EGRESS_TARGET, opener=urllib.request.urlopen,
                connector=socket.create_connection) -> dict:
    """Two probes from inside the container: an HTTPS request to a cloud AI API (needs DNS)
    and a raw TCP connection to a public IP (needs no DNS). Blocked only if both are blocked."""
    def https():
        with opener(target, timeout=EGRESS_TIMEOUT_S):
            pass

    def tcp():
        connector(EGRESS_IP, timeout=EGRESS_TIMEOUT_S).close()

    probes = [
        _probe("https", target, https),
        _probe("tcp", f"{EGRESS_IP[0]}:{EGRESS_IP[1]}", tcp),
    ]
    return {"target": target, "blocked": all(p["blocked"] for p in probes),
            "error": probes[0]["error"], "at": now_iso(), "probes": probes}
