import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import httpx

from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.host_tools import NATIVE_SUBMIT

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic import JsonValue

    from daydream.host_tools import HostToolBinding
type Json = dict[str, JsonValue]
def http_client(server: McpHostEndpoint, *, timeout: float = 30.0) -> httpx.AsyncClient:
    return authorized_client(server.url, "Bearer " + server.token, timeout=timeout)
def authorized_client(url: str, authorization: str, *, timeout: float = 30.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=url, trust_env=False, timeout=timeout, headers={"Authorization": authorization})
async def post(client: httpx.AsyncClient, path: str, body: object) -> Json:
    response: Json = (await client.post(path, content=json.dumps(body).encode())).json()
    return response
async def ready(client: httpx.AsyncClient, schemas: Json, *, native_limits: Json | None = None) -> Json:
    return await post(client, "/ready", {"schemas": schemas} | (
        {} if native_limits is None else {"native_limits": native_limits}))
async def submit(client: httpx.AsyncClient, call_id: str, arguments: JsonValue) -> Json:
    body: Json = {"id": call_id, "name": NATIVE_SUBMIT, "arguments": arguments, "terminal": True}
    return await post(client, "/call", body)
@asynccontextmanager
async def serving(binding: HostToolBinding, schema: Json) -> AsyncIterator[httpx.AsyncClient]:
    binding.configure_schema(schema)
    async with binding.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")) as server, \
            http_client(server) as client:
        yield client
