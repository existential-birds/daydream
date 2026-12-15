"""Fail any test that tries to reach the network beyond this host (#2164).

Tests must stub HTTP transports: a live endpoint is slow when the network is open, flaky when
it isn't, and can spend money with a real key. Loopback and Unix sockets stay allowed for
local fakes; proxy variables are dropped so a client cannot tunnel out through a local proxy.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pytest

_LOCAL_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", ""})
_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "ws_proxy", "wss_proxy")


class ExternalNetworkError(RuntimeError):
    """Raised when a test opens a connection or resolves a name beyond loopback."""


def _is_local(host: object) -> bool:
    if isinstance(host, bytes):
        host = host.decode()
    if not isinstance(host, str):
        return False
    if host.lower() in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _check(address: tuple[object, ...] | str | bytes) -> None:
    if isinstance(address, (str, bytes)):  # AF_UNIX path
        return
    host = address[0] if address else None
    if not _is_local(host):
        raise ExternalNetworkError(f"test tried to reach {host!r}; stub the transport instead (#2164)")


def install_network_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block non-loopback name resolution and connections for the rest of the test."""
    for name in _PROXY_VARS:
        for key in (name, name.upper()):
            if key in os.environ:
                monkeypatch.delenv(key)
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def getaddrinfo(host: bytes | str | None, port: bytes | str | int | None,
                    family: int = 0, type: int = 0, proto: int = 0, flags: int = 0) -> list[Any]:
        if host is not None:
            _check((host,))
        return real_getaddrinfo(host, port, family, type, proto, flags)

    def connect(self: socket.socket, address: tuple[object, ...] | str | bytes) -> None:
        _check(address)
        real_connect(self, address)

    def connect_ex(self: socket.socket, address: tuple[object, ...] | str | bytes) -> int:
        _check(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
