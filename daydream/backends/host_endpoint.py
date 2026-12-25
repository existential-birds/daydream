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
from collections.abc import Awaitable, Callable, MutableMapping
from contextlib import nullcontext, suppress
from typing import TYPE_CHECKING

from daydream.backends.driver import current_lifecycle
from daydream.host_tools import (
    MAX_FRAME_BYTES,
    NATIVE_SUBMIT,
    HostToolBinding,
    HostToolCallBudgetExceeded,
    HostToolEndpoint,
    HostToolFatal,
    HostToolRejected,
)

if TYPE_CHECKING:
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from pydantic import JsonValue

    from daydream.backends.driver import LifecycleCollector
    from daydream.host_tool_state import JsonObject

HOST_SERVER = "daydream"
type Message = MutableMapping[str, object]
type Receive = Callable[[], Awaitable[Message]]
type Send = Callable[[Message], Awaitable[None]]


def exempt_loopback_from_proxy(environment: dict[str, str]) -> None:
    """Keep the loopback callback and its secret away from any proxy, in place.

    Each name keeps the user's exemptions, from whichever name carries them: clients read either first.
    """
    exemptions = environment.get("NO_PROXY"), environment.get("no_proxy")
    for name, own, other in zip(("NO_PROXY", "no_proxy"), exemptions, reversed(exemptions), strict=True):
        environment[name] = ",".join(filter(None, (own or other, "127.0.0.1")))


def _error(error: HostToolRejected | HostToolFatal) -> JsonObject:
    outcome = error.outcome if isinstance(error, HostToolFatal) else "correctable"
    return {"outcome": outcome, "code": error.code, "error": str(error)}


async def _reply(send: Send, status: int, value: JsonObject | None = None) -> None:
    body = b"" if value is None else json.dumps(value, separators=(",", ":")).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-length", str(len(body)).encode()), (b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})


async def _body(receive: Receive) -> bytes | None:
    """The request body, or None past the whole-frame limit."""
    chunks, more = bytearray(), True
    while more and len(chunks) <= MAX_FRAME_BYTES:
        message = await receive()
        body = message.get("body", b"")
        chunks += body if isinstance(body, bytes) else b""
        more = message.get("more_body", False) is True
    return None if len(chunks) > MAX_FRAME_BYTES else bytes(chunks)


class McpHostEndpoint(HostToolEndpoint):
    """One attempt's loopback server for a binding, served on the host event loop.

    A host call is admitted and served by the same handler: it charges the start under
    the native identity (or a host-assigned one for MCP), then serves it without an
    await. Rejections and host failures become tool errors the model reads. ``ready``
    means this exact server answered ``tools/list`` or Pi confirmed its schemas.
    """

    def __init__(self, binding: HostToolBinding, *, native_owner: str,
                 tool_meta: dict[str, JsonValue] | None = None) -> None:
        super().__init__(binding)
        self._tool_meta = tool_meta
        self.token = secrets.token_urlsafe(32)
        self.url = ""
        self._native_owner = native_owner
        self._calls = 0
        self._stop = asyncio.Event()
        self._serving: asyncio.Task[None] | None = None
        self._lifecycle: LifecycleCollector | None = current_lifecycle()

    def _mark_ready(self) -> None:
        self.ready = True
        if (lifecycle := self._lifecycle or current_lifecycle()) is not None:
            lifecycle.ready()

    @property
    def mcp_url(self) -> str:
        return self.url + "/mcp"

    async def admitted[T](self, name: object, callback: Callable[[], T]) -> T:
        """Serve one call synchronously on the loop, after the binding's slow check for a mutating one.

        The check runs on a worker thread, so the loop serves other requests meanwhile. Any failure
        is captured on ``binding.validation_error`` and failed closed by ``_serve`` before any callback runs.
        """
        tool = self.binding.host_tools.get(name) if isinstance(name, str) else None
        is_submit = name == NATIVE_SUBMIT
        if (validate := self.binding.validate) is not None and (is_submit or (tool is not None and tool.mutating)):
            with self.binding.submitting() if is_submit else nullcontext():
                try:
                    await asyncio.to_thread(validate)
                except Exception as exc:  # noqa: BLE001 -- consumed synchronously by the callback on the loop
                    self.binding.validation_error = exc
                else:
                    self.binding.validated = True
        try:
            return callback()
        finally:
            self.binding.validated = False
            self.binding.validation_error = None

    def description(self, name: str) -> str:
        """Model-facing summary of one served tool; the instructions carry its contract."""
        tool = self.binding.host_tools.get(name)
        if tool is None:
            return "Submit the final result. Call this tool alone as your final action."
        if tool.mutating:
            return ("Charged host admission of one bounded batch without ending the assignment; "
                    "see the system instructions.")
        return "Charged read-only host lookup; see the system instructions for its arguments and paging."

    @staticmethod
    def result_blocks(value: JsonObject) -> list[str]:
        """Host metadata as JSON; frozen captured bytes stay their own unescaped text block."""
        content = value.pop("content", None)
        return [json.dumps(value, ensure_ascii=False, separators=(",", ":")),
                *([content] if isinstance(content, str) else [])]

    def closed_assignment(self) -> HostToolRejected:
        """Acceptance ended the assignment: a later start is denied without charging or failing it."""
        return HostToolRejected(f"{NATIVE_SUBMIT} was accepted and this assignment has ended; the call was not served",
                                code="authority_closed")

    def _mcp_manager(self) -> StreamableHTTPSessionManager:
        # Loaded only by an invocation that carries host tools (the lazy-adapter contract).
        from mcp import types  # noqa: PLC0415
        from mcp.server.lowlevel import Server  # noqa: PLC0415
        from mcp.server.streamable_http_manager import StreamableHTTPSessionManager  # noqa: PLC0415
        tools = [types.Tool.model_validate({"name": name, "description": self.description(name), "inputSchema": schema,
                                            "_meta": self._tool_meta}) for name, schema in self.schemas().items()]

        async def list_tools(_ctx: object, _params: object) -> types.ListToolsResult:
            self._mark_ready()
            return types.ListToolsResult(tools=tools)

        async def call_tool(_ctx: object, params: types.CallToolRequestParams) -> types.CallToolResult:
            self._calls += 1
            call_id = f"{self._native_owner.lower()}-mcp-{self._calls}"
            failed, blocks = await self.admitted(params.name, lambda: self.call(
                call_id, params.name, params.arguments or {}, terminal=params.name == NATIVE_SUBMIT))
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=text) for text in blocks], is_error=failed)
        server = Server(HOST_SERVER, on_list_tools=list_tools, on_call_tool=call_tool)
        # Opt out of MCP's default global-provider OTel middleware; Daydream owns per-run tracing.
        server.middleware.clear()
        # Disable MCP's idle timeout; the binding deadline and manager.run() own session lifetime.
        return StreamableHTTPSessionManager(app=server, json_response=True, session_idle_timeout=None)

    def _ready(self, value: dict[str, object]) -> JsonObject:
        self.binding.ensure_open()
        if value.get("schemas") != self.schemas():
            raise self.fatal("Native terminal or host tool schemas differ from the bound schemas",
                             code="native_readiness")
        # Refuse a model that cannot hold this invocation before any provider work.
        self.binding.check_native_limits(value.get("native_limits"))
        self._mark_ready()
        return {"ready": True}

    async def _json(self, path: object, value: object) -> JsonObject:
        """Pi's JSON routes; a rejection is a correctable or terminal outcome the extension relays."""
        if not isinstance(value, dict):
            raise self.fatal("Invalid bounded native host request", code="invalid_frame")
        if path == "/ready":
            return self._ready(value)
        if not self.ready:
            raise self.fatal("Native tool readiness was not established before admission", code="native_readiness")
        call_id, name, arguments = value.get("id"), value.get("name"), value.get("arguments")
        if path == "/admit":
            if self.binding.accepted:
                raise self.closed_assignment()
            self.binding.admit(call_id, name, None)
            return {"allowed": True}
        failed, blocks = await self.admitted(name, lambda: self.call(
            call_id, name, arguments, terminal=value.get("terminal") is True))
        fatal = self.binding.fatal_error
        # A terminal host outcome stops the native turn rather than inviting a correction.
        return _error(fatal) if failed and fatal is not None else {"is_error": failed, "content": list(blocks)}

    async def _serve_json(self, path: object, receive: Receive, send: Send) -> None:
        body = await _body(receive)
        try:
            if body is None:
                raise self.fatal(f"Host request exceeds the {MAX_FRAME_BYTES} whole-frame byte limit",
                                 code="invalid_frame")
            reply = await self._json(path, json.loads(body or b"{}"))
        except (HostToolRejected, HostToolFatal) as exc:
            reply = _error(exc)
        except (ValueError, RecursionError):
            reply = _error(self.fatal("Invalid bounded native host request", code="invalid_frame"))
        await _reply(send, 200, reply)

    async def _route(self, manager: StreamableHTTPSessionManager, scope: Message, receive: Receive,
                     send: Send) -> None:
        headers = scope["headers"]
        presented = dict(headers).get(b"authorization", b"") if isinstance(headers, list) else b""
        authorized = secrets.compare_digest(presented, b"Bearer " + self.token.encode())
        path = scope["path"]
        if not authorized or scope["method"] != "POST":
            # Only this attempt's requests are served; the server never opens a stream of its own.
            await _reply(send, 405 if authorized else 403)
        elif path == "/mcp":
            await manager.handle_request(scope, receive, send)
        elif path in {"/ready", "/admit", "/call"} and self.current():
            await self._serve_json(path, receive, send)
        else:
            await _reply(send, 404)

    async def start(self) -> None:
        import uvicorn  # noqa: PLC0415 - loaded only by an invocation that carries host tools
        self._lifecycle = current_lifecycle()
        manager = self._mcp_manager()

        async def app(scope: Message, receive: Receive, send: Send) -> None:
            await self._route(manager, scope, receive, send)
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
        try:
            return False, self.result_blocks(self._serve(call_id, name, arguments, terminal=terminal))
        except (HostToolRejected, HostToolFatal) as exc:
            return True, [str(exc)]

    def _check_validation_error(self) -> None:
        if (err := self.binding.validation_error) is None:
            return
        if isinstance(err, HostToolFatal):
            raise self.binding.fail(err) from err.__cause__
        raise self.binding.fail(HostToolFatal(
            "Host validation failed unexpectedly", code="callback_failed",
            preacceptance=not self.binding.possibly_accepted)) from err

    def _serve(self, call_id: object, name: object, arguments: object, *, terminal: bool) -> JsonObject:
        binding = self.binding
        if not self.current():
            raise HostToolRejected("This attempt's host-tool authority is closed; the call was not served",
                                   code="authority_closed")
        if binding.accepted:
            raise self.closed_assignment()
        # A client may forward a name this server never listed: a charged, correctable rejection.
        unknown = None if name in self.schemas() else (
            f"Unknown host tool {name!r}; call one of these by its exact name: {', '.join(self.schemas())}")
        binding.admit(call_id, name, arguments, terminal=terminal, malformed=unknown)
        self._check_validation_error()
        if name != NATIVE_SUBMIT:
            return binding.call(call_id, name, arguments)
        result = dict(binding.submit(call_id, arguments))
        # Acceptance closes authority at once: later starts are denied, never charged.
        binding.close_authority()
        return result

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
