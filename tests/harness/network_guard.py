"""Fail any test that tries to reach the network beyond this host (#2164).

Tests must stub HTTP transports: a live endpoint is slow when the network is open, flaky when
it isn't, and can spend money with a real key. Pytest's ``addopts`` loads this module as a plugin
(``-p``), so the guard is installed once per pytest process before any test module loads. It
covers every testpath (``tests`` and each package), and no fixture or ``monkeypatch.undo()`` can
lift it. Loopback and Unix sockets stay allowed for local fakes; proxy variables are dropped so
neither the suite nor its subprocesses can tunnel out through a local proxy.
"""

from __future__ import annotations

import functools
import ipaddress
import os
import socket
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest

_LOCAL_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", ""})
_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "ws_proxy", "wss_proxy")
type _Address = tuple[object, ...] | str | bytes


class ExternalNetworkError(RuntimeError):
    """Raised when a test opens a connection, sends a datagram or resolves a name beyond loopback."""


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


def _check(address: _Address | None) -> None:
    if address is None or isinstance(address, (str, bytes)):  # unconnected send or AF_UNIX path
        return
    host = address[0] if address else None
    if not _is_local(host):
        raise ExternalNetworkError(f"test tried to reach {host!r}; stub the transport instead (#2164)")


def _guarded_resolver(real: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(real)
    def resolve(host: bytes | str | tuple[object, ...] | None, *args: object, **kwargs: object) -> object:
        if isinstance(host, tuple):  # getnameinfo((host, port, ...), flags)
            _check(host)
        elif host is not None:
            _check((host,))
        return real(host, *args, **kwargs)

    return resolve


def _guarded_method(real: Callable[..., Any], address: Callable[[tuple[object, ...]], object]) -> Callable[..., Any]:
    @functools.wraps(real)
    def send(self: socket.socket, *args: object) -> object:
        target = address(args)
        _check(target if isinstance(target, (tuple, str, bytes)) else None)
        return real(self, *args)

    return send


def install_network_guard() -> None:
    """Block non-loopback resolution, connections and datagrams for the rest of this process."""
    if getattr(socket.getaddrinfo, "network_guard", False):
        return
    for name in _PROXY_VARS:
        os.environ.pop(name, None)
        os.environ.pop(name.upper(), None)
    # Forward and reverse lookups; getfqdn() resolves through the guarded gethostbyaddr.
    for resolver in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        setattr(socket, resolver, _guarded_resolver(getattr(socket, resolver)))
    socket.getnameinfo = _guarded_resolver(socket.getnameinfo)
    # connect(address), connect_ex(address), sendto(data, [flags,] address), sendmsg(buffers, ancdata, flags, address)
    for method, address in (("connect", lambda a: a[0]), ("connect_ex", lambda a: a[0]),
                            ("sendto", lambda a: a[-1]), ("sendmsg", lambda a: a[3] if len(a) > 3 else None)):
        setattr(socket.socket, method, _guarded_method(getattr(socket.socket, method), address))
    socket.getaddrinfo.network_guard = True  # type: ignore[attr-defined]


def pytest_configure(config: pytest.Config) -> None:  # noqa: ARG001 - pytest hook signature
    install_network_guard()
