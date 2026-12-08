"""One authenticated loopback host-tool endpoint shared by every adapter.

Codex, Claude and plugin adapters register its ``/mcp`` route as an MCP server; Pi's
extension posts JSON to ``/ready``, ``/admit`` and ``/call``. Each attempt serves one
binding. It is not an adapter: ``uvicorn`` and ``mcp`` load only inside ``start()``,
for an invocation that carries host tools.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import socket
from contextlib import suppress
from typing import Any

from daydream.host_tools import (
    MAX_FRAME_BYTES,
    NATIVE_SUBMIT,
    HostToolBinding,
    HostToolCallBudgetExceeded,
    HostToolEndpoint,
    HostToolFatal,
    HostToolRejected,
)

HOST_SERVER = "daydream"
type Scope = dict[str, Any]
type Receive = Any
type Send = Any


def exempt_loopback_from_proxy(environment: dict[str, str]) -> None:
    """Keep the loopback callback and its secret away from any proxy, in place.

    Each name keeps the user's exemptions, from whichever name carries them: clients read either first.
    """
    exemptions = environment.get("NO_PROXY"), environment.get("no_proxy")
    for name, own, other in zip(("NO_PROXY", "no_proxy"), exemptions, reversed(exemptions), strict=True):
        environment[name] = ",".join(filter(None, (own or other, "127.0.0.1")))


def _error(error: HostToolRejected | HostToolFatal) -> dict[str, Any]:
    outcome = error.outcome if isinstance(error, HostToolFatal) else "correctable"
    return {"outcome": outcome, "code": error.code, "error": str(error)}


async def _reply(send: Send, status: int, value: dict[str, Any] | None = None) -> None:
    body = b"" if value is None else json.dumps(value, separators=(",", ":")).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-length", str(len(body)).encode()), (b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})


async def _body(receive: Receive) -> bytes | None:
    """The request body, or None past the whole-frame limit."""
    chunks, size, more = [], 0, True
    while more:
        message = await receive()
        chunk = message.get("body", b"")
        size += len(chunk)
        if size > MAX_FRAME_BYTES:
            return None
        chunks.append(chunk)
        more = message.get("more_body", False)
    return b"".join(chunks)


class McpHostEndpoint(HostToolEndpoint):
    """One attempt's loopback server for a binding, served on the host event loop.

    A host call is admitted and served by the same handler: it charges the start under
    the native identity (or a host-assigned one for MCP), then serves it without an
    await. Rejections and host failures become tool errors the model reads. ``ready``
    means this exact server answered ``tools/list`` or Pi confirmed its schemas.
    """

    def __init__(self, binding: HostToolBinding, *, native_owner: str,
                 tool_meta: dict[str, Any] | None = None) -> None:
        super().__init__(binding)
        self._tool_meta = tool_meta
        self.token = secrets.token_urlsafe(32)
        self.url = ""
        self._native_owner = native_owner
        self._calls = 0
        self._stop = asyncio.Event()
        self._serving: asyncio.Task[None] | None = None

    @property
    def mcp_url(self) -> str:
        return self.url + "/mcp"

    def _mcp_manager(self) -> Any:
        from mcp import types
        from mcp.server.lowlevel import Server
        from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

        tools = [types.Tool(name=name, description=self.description(name), input_schema=schema,
                            _meta=self._tool_meta) for name, schema in self.schemas().items()]

        async def list_tools(_ctx: object, _params: object) -> types.ListToolsResult:
            self.ready = True
            return types.ListToolsResult(tools=tools)

        async def call_tool(_ctx: object, params: types.CallToolRequestParams) -> types.CallToolResult:
            self._calls += 1
            call_id = f"{self._native_owner.lower()}-mcp-{self._calls}"
            failed, blocks = await self.admitted(params.name, lambda: self.call(
                call_id, params.name, params.arguments or {}, terminal=params.name == NATIVE_SUBMIT))
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=text) for text in blocks], is_error=failed)

        server: Server[Any] = Server(HOST_SERVER, on_list_tools=list_tools, on_call_tool=call_tool)
        # Opt out of MCP's default global-provider OTel middleware; Daydream owns per-run tracing.
        server.middleware.clear()
        # Disable MCP's idle timeout; the binding deadline and manager.run() own session lifetime.
        return StreamableHTTPSessionManager(app=server, json_response=True, session_idle_timeout=None)

    async def _json(self, path: str, value: object) -> dict[str, Any]:
        """Pi's JSON routes; a rejection is a correctable or terminal outcome the extension relays."""
        if not isinstance(value, dict):
            raise self.fatal("Invalid bounded native host request", code="invalid_frame")
        if path == "/ready":
            self.binding.ensure_open()
            if value.get("schemas") != self.schemas():
                raise self.fatal("Native terminal or host tool schemas differ from the bound schemas",
                                 code="native_readiness")
            # Refuse a model that cannot hold this invocation before any provider work.
            self.binding.check_native_limits(value.get("native_limits"))
            self.ready = True
            return {"ready": True}
        if not self.ready:
            raise self.fatal("Native tool readiness was not established before admission", code="native_readiness")
        call_id, name, arguments = value.get("id"), value.get("name"), value.get("arguments")
        if path == "/admit":
            if self.binding.accepted:  # acceptance ended the assignment: deny without charging or failing
                raise HostToolRejected("structured_output was accepted and this assignment has ended; "
                                       "the call was not served", code="authority_closed")
            self.binding.admit(call_id, name, None)
            return {"allowed": True}
        failed, blocks = await self.admitted(name, lambda: self.call(
            call_id, name, arguments, terminal=value.get("terminal") is True))
        fatal = self.binding.fatal_error
        # A terminal host outcome stops the native turn rather than inviting a correction.
        return _error(fatal) if failed and fatal is not None else {"is_error": failed, "content": blocks}

    async def _serve_json(self, scope: Scope, receive: Receive, send: Send) -> None:
        body = await _body(receive)
        try:
            if body is None:
                raise self.fatal(f"Host request exceeds the {MAX_FRAME_BYTES} whole-frame byte limit",
                                 code="invalid_frame")
            await _reply(send, 200, await self._json(scope["path"], json.loads(body or b"{}")))
        except (HostToolRejected, HostToolFatal) as exc:
            await _reply(send, 200, _error(exc))
        except (ValueError, RecursionError):
            await _reply(send, 200, _error(self.fatal("Invalid bounded native host request", code="invalid_frame")))

    async def start(self) -> None:
        # Loaded only by an invocation that carries host tools.
        import uvicorn

        manager = self._mcp_manager()
        authorization = b"Bearer " + self.token.encode()

        async def app(scope: Scope, receive: Receive, send: Send) -> None:
            authorized = secrets.compare_digest(dict(scope["headers"]).get(b"authorization", b""), authorization)
            if not authorized or scope["method"] != "POST":
                # Only this attempt's requests are served; the server never opens a stream of its own.
                await _reply(send, 405 if authorized else 403)
            elif scope["path"] == "/mcp":
                await manager.handle_request(scope, receive, send)
            elif scope["path"] in {"/ready", "/admit", "/call"} and self.current():
                await self._serve_json(scope, receive, send)
            else:
                await _reply(send, 404)

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        # No logging configuration is installed; startup()/shutdown() rather than serve(),
        # which replaces the process signal handlers.
        config = uvicorn.Config(app, lifespan="off", ws="none", log_config=None)
        config.load()
        http = uvicorn.Server(config)
        http.lifespan = config.lifespan_class(config)
        started: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        async def serve() -> None:
            # The session manager's task group lives in this task, never in a suspended event generator.
            async with manager.run():
                await http.startup(sockets=[listener])
                started.set_result(None)
                await self._stop.wait()
            await http.shutdown(sockets=[listener])

        self._serving = asyncio.create_task(serve())
        await asyncio.wait({self._serving, started}, return_when=asyncio.FIRST_COMPLETED)
        if not started.done():
            await self._serving  # raises the startup failure

    def call(self, call_id: object, name: object, arguments: object, *, terminal: bool) -> tuple[bool, list[str]]:
        """Admit and serve one host call synchronously, returning its error flag and text blocks."""
        binding = self.binding
        try:
            if not self.current():
                raise HostToolRejected("This attempt's host-tool authority is closed; the call was not served",
                                       code="authority_closed")
            if binding.accepted:
                # Acceptance ended the assignment: deny the start without charging or failing it.
                raise HostToolRejected("structured_output was accepted and this assignment has ended; "
                                       "the call was not served", code="authority_closed")
            # A client may forward a name this server never listed: a charged, correctable rejection.
            unknown = name not in self.schemas() and (
                f"Unknown host tool {name!r}; call one of these by its exact name: {', '.join(self.schemas())}")
            binding.admit(call_id, name, arguments, terminal=terminal, malformed=unknown)
            if name != NATIVE_SUBMIT:
                return False, self.result_blocks(binding.call(call_id, name, arguments))
            result = binding.submit(call_id, arguments)
            # Acceptance closes authority at once: later starts are denied, never charged.
            binding.close_authority()
            return False, self.result_blocks(dict(result))
        except (HostToolRejected, HostToolFatal) as exc:
            return True, [str(exc)]

    def observe_native_start(self, item_id: str, name: str) -> None:
        """Count once a start the native CLI ran itself; it cannot be denied here before it runs.

        Acceptance closes host authority, not the CLI's own tools, so the ledger keeps
        charging them: one past the allowance fails the binding, accepted or not.
        """
        binding = self.binding
        if not binding.accepted:
            with suppress(HostToolFatal):  # retained; the event loop stops the invocation
                binding.observe_start(item_id, name)
        elif not binding.budget.charge():
            binding.fail(HostToolCallBudgetExceeded(
                f"Tool-call allocation exhausted by {self._native_owner}-owned tools after acceptance",
                preacceptance=False))

    async def close(self) -> None:
        await super().close()
        self._stop.set()
        if self._serving is not None:
            self.closed = False
            with suppress(Exception):  # a server that failed to start already failed start()
                await self._serving
                self.closed = True
