"""The process-wide guard fails off-host network use and leaves loopback fakes working (#2164)."""

from __future__ import annotations

import os
import re
import socket

import pytest

from tests.harness.network_guard import ExternalNetworkError


def test_off_host_resolution_connections_and_datagrams_fail_while_loopback_works() -> None:
    assert not any(os.environ.get(name) for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"))
    host = "openrouter.ai"
    for resolve in (lambda: socket.getaddrinfo(host, 443), lambda: socket.gethostbyname(host),
                    lambda: socket.gethostbyaddr(host), lambda: socket.getnameinfo((host, 443), 0)):
        with pytest.raises(ExternalNetworkError, match=re.escape("openrouter.ai")):
            resolve()
    assert socket.getnameinfo(("127.0.0.1", 80), socket.NI_NUMERICHOST | socket.NI_NUMERICSERV) == ("127.0.0.1", "80")
    off_host = ((("192.0.2.1", 443), socket.socket.connect), (("203.0.113.9", 443), socket.socket.connect_ex))
    for address, attempt in off_host:
        with socket.socket() as client, pytest.raises(ExternalNetworkError, match=re.escape(address[0])):
            attempt(client, address)
    with socket.socket(type=socket.SOCK_DGRAM) as udp, pytest.raises(ExternalNetworkError, match=r"198\.51\.100\.7"):
        udp.sendto(b"q", ("198.51.100.7", 53))
    with socket.create_server(("127.0.0.1", 0)) as server, socket.create_connection(server.getsockname()) as client:
        assert client.getpeername() == server.getsockname()
