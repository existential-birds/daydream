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
class ExternalNetworkError(RuntimeError):
    pass
def _is_local(host: object) -> bool:
    host = host.decode() if isinstance(host, bytes) else host
    if not isinstance(host, str):
        return False
    try:
        return host.lower() in _LOCAL_NAMES or ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False
def _check(address: tuple[object, ...] | str | bytes | None) -> None:
    if address is None or isinstance(address, (str, bytes)):
        return
    host = address[0] if address else None
    if not _is_local(host):
        raise ExternalNetworkError(f"test tried to reach {host!r}; stub the transport instead (#2164)")
def _guarded_resolver(real: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(real)
    def resolve(host: bytes | str | tuple[object, ...] | None, *args: object, **kwargs: object) -> object:
        _check(host if isinstance(host, tuple) else (host,) if host is not None else None)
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
    if getattr(socket.getaddrinfo, "network_guard", False):
        return
    for name in _PROXY_VARS:
        os.environ.pop(name, None)
        os.environ.pop(name.upper(), None)
    for resolver in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        setattr(socket, resolver, _guarded_resolver(getattr(socket, resolver)))
    socket.getnameinfo = _guarded_resolver(socket.getnameinfo)
    for method, address in (("connect", lambda a: a[0]), ("connect_ex", lambda a: a[0]), ("sendto", lambda a: a[-1]),
                            ("sendmsg", lambda a: a[3] if len(a) > 3 else None)):
        setattr(socket.socket, method, _guarded_method(getattr(socket.socket, method), address))
    socket.getaddrinfo.network_guard = True  # type: ignore[attr-defined]
def pytest_configure(config: pytest.Config) -> None: install_network_guard()  # noqa: ARG001 - pytest hook signature
