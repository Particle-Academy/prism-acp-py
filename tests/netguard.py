"""Refuse every network connection that is not loopback. Imported FIRST by conftest.py and by every fake CLI.

The tests need loopback (the Claude permission channel is a 127.0.0.1 socket) and nothing else. Anything that would
reach another host raises instead, so a test or fake that drifted toward a real provider fails loudly.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any

_original_connect = socket.socket.connect
_original_connect_ex = socket.socket.connect_ex
_original_getaddrinfo = socket.getaddrinfo


def _loopback(address: Any) -> bool:
    if isinstance(address, tuple) and address:
        host = address[0]
        if host in ("localhost",):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False
    return isinstance(address, (str, bytes))  # an AF_UNIX path is local


def _guarded_connect(self: socket.socket, address: Any) -> None:
    if not _loopback(address):
        raise PermissionError("network access is blocked in tests (non-loopback connect)")
    _original_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> int:
    if not _loopback(address):
        raise PermissionError("network access is blocked in tests (non-loopback connect)")
    return _original_connect_ex(self, address)


def _guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
    if host not in (None, "localhost", "127.0.0.1", "::1", b"localhost", b"127.0.0.1"):
        raise PermissionError("network access is blocked in tests (name lookup)")
    return _original_getaddrinfo(host, *args, **kwargs)


socket.socket.connect = _guarded_connect  # type: ignore[method-assign, assignment]
socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign, assignment]
socket.getaddrinfo = _guarded_getaddrinfo
