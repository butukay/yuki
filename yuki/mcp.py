"""Manage isolated MCP sessions, OAuth 2.1 tokens, and MCP 2026-07-28 event streams."""

from contextlib import AsyncExitStack, asynccontextmanager
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import webbrowser
import tempfile
import asyncio
import logging
import base64
import json
import os
import re

from aiohttp import web

from httpx_sse import EventSource

from pydantic import AnyUrl

import httpx

from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from mcp.client.streamable_http import streamablehttp_client
from mcp import ClientSession, StdioServerParameters
from mcp.client.auth import OAuthClientProvider
from mcp.client.stdio import stdio_client

from yuki.models import IncomingEvent, Mode, ToolSpec
from yuki.config import MCPConfig, MCPServerConfig
from yuki.storage import Storage
from yuki import __version__


logger = logging.getLogger(__name__)

FORBIDDEN_TOP_KEYS = ("oneOf", "anyOf", "allOf", "enum", "const", "not")
MCP_EVENTS_PROTOCOL = "2026-07-28"
MCP_EVENTS_EXTENSION = "io.modelcontextprotocol/events"
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def sanitize_tool_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize MCP tool inputSchema for strict OpenAI/Anthropic top-level object requirements."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    cleaned = dict(schema)
    properties = dict(cleaned.get("properties") or {})

    for key in ("anyOf", "oneOf", "allOf"):
        branches = cleaned.get(key)
        if isinstance(branches, list):
            for branch in branches:
                if isinstance(branch, dict) and isinstance(branch.get("properties"), dict):
                    for prop_name, prop_schema in branch["properties"].items():
                        properties.setdefault(prop_name, prop_schema)

    for key in FORBIDDEN_TOP_KEYS:
        cleaned.pop(key, None)

    cleaned["type"] = "object"
    cleaned["properties"] = properties
    return cleaned


class FileTokenStorage:
    """File-backed MCP OAuth token and dynamic client registration store."""

    def __init__(self, path: Path, *, endpoint: str | None = None) -> None:
        self.path = path
        self.endpoint = endpoint

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or (self.endpoint and data.get("endpoint") != self.endpoint):
                return {}
            return data
        except (OSError, ValueError):
            return {}

    def _write(self, data: dict[str, Any]) -> None:
        if self.endpoint:
            data["endpoint"] = self.endpoint
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # mkstemp creates a private file before any credentials are written.
        fd, tmp = tempfile.mkstemp(dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, indent=2)
            os.replace(tmp, self.path)
        finally:
            Path(tmp).unlink(missing_ok=True)

    async def get_tokens(self) -> OAuthToken | None:
        raw = self._read().get("tokens")
        return OAuthToken.model_validate(raw) if raw else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        data = self._read()
        data["tokens"] = tokens.model_dump(mode="json", exclude_none=True)
        self._write(data)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        raw = self._read().get("client_info")
        return OAuthClientInformationFull.model_validate(raw) if raw else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        data = self._read()
        data["client_info"] = client_info.model_dump(mode="json", exclude_none=True)
        self._write(data)

    def save(
        self,
        *,
        tokens: OAuthToken | None,
        client_info: OAuthClientInformationFull | None,
    ) -> None:
        data: dict[str, Any] = {}
        if tokens is not None:
            data["tokens"] = tokens.model_dump(mode="json", exclude_none=True)
        if client_info is not None:
            data["client_info"] = client_info.model_dump(mode="json", exclude_none=True)
        self._write(data)


class _MemoryTokenStorage:
    """In-memory staging store so interactive login always starts fresh without clobbering on cancel."""

    def __init__(self) -> None:
        self.tokens: OAuthToken | None = None
        self.client_info: OAuthClientInformationFull | None = None

    async def get_tokens(self) -> OAuthToken | None:
        return self.tokens

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.tokens = tokens

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self.client_info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self.client_info = client_info


def _auth_file(auth_dir: Path, name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    return auth_dir / f"{safe}.json"


def _validated_event_url(server: MCPServerConfig) -> str | None:
    if not server.url:
        return None
    url = httpx.URL(server.url)
    if not url.host or url.userinfo or url.query or url.fragment:
        return None
    has_auth = server.oauth or bool(httpx.Headers(server.headers).get("Authorization", ""))
    if has_auth and not (url.scheme == "https" or (url.scheme == "http" and url.host in LOOPBACK_HOSTS)):
        return None
    if url.scheme not in ("http", "https"):
        return None
    return str(url)


def _canonical_args(arguments: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    clean = dict(arguments) if isinstance(arguments, dict) else {}
    return clean, json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _build_oauth(
    name: str,
    server: MCPServerConfig,
    storage: Any,
    *,
    redirect_uri: str = "http://127.0.0.1:0/callback",
    redirect_handler: Any = None,
    callback_handler: Any = None,
) -> OAuthClientProvider:
    async def _require_login(_url: str) -> None:
        raise RuntimeError(f"OAuth login required: run 'yuki mcp-login {name}'")

    async def _no_callback() -> tuple[str, str | None]:
        raise RuntimeError(f"OAuth login required: run 'yuki mcp-login {name}'")

    metadata = OAuthClientMetadata(
        client_name="Yuki",
        redirect_uris=[redirect_uri],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
        scope=server.oauth_scope,
    )
    return OAuthClientProvider(
        server_url=server.url or "",
        client_metadata=metadata,
        storage=storage,
        redirect_handler=redirect_handler or _require_login,
        callback_handler=callback_handler or _no_callback,
    )


async def oauth_login(
    name: str,
    server: MCPServerConfig,
    auth_dir: Path,
    *,
    open_browser: bool = True,
    on_url: Callable[[str], None] | None = None,
    timeout_seconds: float = 300.0,
) -> int:
    """Run a fresh interactive OAuth 2.1 PKCE login for a streamable-http MCP server."""
    if not server.url:
        raise ValueError(f"MCP server '{name}' has no url configured")

    loop = asyncio.get_running_loop()
    callback_future: asyncio.Future[tuple[str, str | None]] = loop.create_future()

    async def _handle_callback(request: web.Request) -> web.Response:
        error = request.query.get("error")
        if error:
            desc = request.query.get("error_description") or error
            if not callback_future.done():
                callback_future.set_exception(RuntimeError(f"OAuth error: {desc}"))
            return web.Response(text=f"Authorization failed: {desc}", status=400)

        code = request.query.get("code")
        state = request.query.get("state")
        if not code:
            return web.Response(text="Missing authorization code.", status=400)

        if not callback_future.done():
            callback_future.set_result((code, state))
        return web.Response(
            text="<html><body><h3>Yuki authorized!</h3><p>You can close this tab.</p></body></html>",
            content_type="text/html",
        )

    app = web.Application()
    app.router.add_get("/callback", _handle_callback)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()

    try:
        sockets = site._server.sockets  # type: ignore[union-attr]
        port = sockets[0].getsockname()[1]
        redirect_uri = f"http://127.0.0.1:{port}/callback"
        staging = _MemoryTokenStorage()

        async def _redirect(url: str) -> None:
            if on_url is not None:
                on_url(url)
            if open_browser:
                webbrowser.open(url)

        async def _wait_callback() -> tuple[str, str | None]:
            return await asyncio.wait_for(callback_future, timeout=timeout_seconds)

        auth = _build_oauth(
            name,
            server,
            staging,
            redirect_uri=redirect_uri,
            redirect_handler=_redirect,
            callback_handler=_wait_callback,
        )

        async with AsyncExitStack() as stack:
            streams = await stack.enter_async_context(
                streamablehttp_client(server.url, headers=server.headers, auth=auth)
            )
            session = await stack.enter_async_context(ClientSession(*streams[:2]))
            await session.initialize()
            page = await session.list_tools()
            tools = list(page.tools)
            while page.nextCursor:
                page = await session.list_tools(cursor=page.nextCursor)
                tools.extend(page.tools)
            FileTokenStorage(_auth_file(auth_dir, name), endpoint=server.url).save(
                tokens=staging.tokens,
                client_info=staging.client_info,
            )
            return len(tools)
    finally:
        await runner.cleanup()


def _transport(name: str, server: MCPServerConfig, auth_dir: Path | None = None):
    if server.command:
        env = {**os.environ, **server.env} if server.env else None
        params = StdioServerParameters(command=server.command, args=server.args, env=env)
        return stdio_client(params)

    if server.url:
        if server.oauth:
            if auth_dir is None:
                raise ValueError(f"MCP server '{name}' requires auth_dir for OAuth")
            storage = FileTokenStorage(_auth_file(auth_dir, name), endpoint=server.url)
            auth = _build_oauth(name, server, storage)
            return streamablehttp_client(server.url, headers=server.headers, auth=auth)
        return streamablehttp_client(server.url, headers=server.headers)

    raise ValueError("MCP server requires a command or URL")


async def _read_rpc_result(response: httpx.Response) -> dict[str, Any]:
    packet: Any = None
    if "text/event-stream" in response.headers.get("content-type", ""):
        async for frame in EventSource(response).aiter_sse():
            if not frame.data.strip():
                continue
            candidate = frame.json()
            if isinstance(candidate, dict) and ("result" in candidate or "error" in candidate):
                packet = candidate
                break
        if packet is None:
            raise ValueError("MCP SSE stream ended without a JSON-RPC result")
    else:
        await response.aread()
        packet = response.json()

    if not isinstance(packet, dict):
        raise ValueError("Unexpected JSON-RPC response")
    if packet.get("error"):
        err = packet["error"]
        message = err.get("message") if isinstance(err, dict) else str(err)
        raise RuntimeError(message or "MCP RPC error")

    result = packet.get("result")
    return result if isinstance(result, dict) else {}


class MCPManager:
    def __init__(
        self,
        config: MCPConfig,
        timeout_seconds: float = 30.0,
        auth_dir: Path | None = None,
        storage: Storage | None = None,
        on_event: Callable[[IncomingEvent], Awaitable[None]] | None = None,
    ) -> None:
        self.config = config
        self.timeout_seconds = timeout_seconds
        self.auth_dir = auth_dir
        self.storage = storage
        self.on_event = on_event

        self._tasks: list[asyncio.Task] = []
        self._stop = asyncio.Event()
        self._reconnect_events: dict[str, asyncio.Event] = {}
        self._sessions: dict[str, ClientSession] = {}
        self._tools: dict[str, tuple[ToolSpec, str, str]] = {}
        self._release_tools: set[str] = set()
        self._events: dict[str, dict[str, dict[str, Any]]] = {}
        self._errors: dict[str, str] = {}

        self._watch_lock = asyncio.Lock()
        self._watch_tasks: dict[int, asyncio.Task] = {}
        self._watch_connected: set[int] = set()
        self._watch_errors: dict[int, str] = {}
        self._event_client: httpx.AsyncClient | None = None

    def _http_client(self) -> httpx.AsyncClient:
        if self._event_client is None:
            self._event_client = httpx.AsyncClient(timeout=60.0, trust_env=False)
        return self._event_client

    async def start(self) -> None:
        if self._tasks:
            return

        self._stop.clear()
        self._errors.clear()
        self._events.clear()
        ready = []
        for name, server in self.config.servers.items():
            if server.enabled:
                event = asyncio.Event()
                ready.append(event)
                self._tasks.append(asyncio.create_task(self._run(name, server, event)))

        try:
            await asyncio.gather(*(event.wait() for event in ready))
            await self._resume_watches()
        except asyncio.CancelledError:
            await self.stop()
            raise

    async def stop(self) -> None:
        self._stop.set()
        for reconnect in self._reconnect_events.values():
            reconnect.set()
        async with self._watch_lock:
            watch_tasks = list(self._watch_tasks.values())
            for task in watch_tasks:
                task.cancel()
            if watch_tasks:
                await asyncio.gather(*watch_tasks, return_exceptions=True)
            self._watch_tasks.clear()
            self._watch_connected.clear()
            self._watch_errors.clear()

        if self._tasks:
            await asyncio.gather(*self._tasks)
            self._tasks.clear()
        self._reconnect_events.clear()

        if self._event_client is not None:
            await self._event_client.aclose()
            self._event_client = None

    async def _run(self, name: str, server: MCPServerConfig, ready: asyncio.Event) -> None:
        # The SDK's AnyIO cancel scopes must open and close in the same task.
        reconnect = asyncio.Event()
        self._reconnect_events[name] = reconnect
        delay = 2.0
        while not self._stop.is_set():
            reconnect.clear()
            try:
                if server.oauth and self.auth_dir is not None:
                    tokens = await FileTokenStorage(_auth_file(self.auth_dir, name), endpoint=server.url).get_tokens()
                    if tokens is None:
                        raise RuntimeError(f"OAuth login required: run 'yuki mcp-login {name}'")

                async with AsyncExitStack() as stack:
                    async with asyncio.timeout(self.timeout_seconds):
                        streams = await stack.enter_async_context(_transport(name, server, self.auth_dir))
                        session = await stack.enter_async_context(ClientSession(*streams[:2]))
                        await session.initialize()
                        page = await session.list_tools()
                        tools = list(page.tools)
                        while page.nextCursor:
                            page = await session.list_tools(cursor=page.nextCursor)
                            tools.extend(page.tools)

                    for tool in tools:
                        if tool.name == "release_media":
                            self._release_tools.add(name)
                            continue
                        spec = ToolSpec(
                            name=self._tool_name(name, tool.name),
                            description=tool.description or tool.name,
                            parameters=sanitize_tool_schema(tool.inputSchema),
                            modes=server.modes,
                            background_allowed=server.background_allowed,
                            source=f"mcp:{name}",
                        )
                        self._tools[spec.name] = (spec, name, tool.name)

                    self._errors.pop(name, None)
                    self._sessions[name] = session
                    await self._discover_events(name, server)
                    if ready.is_set():
                        await self._resume_watches()
                    ready.set()
                    delay = 2.0

                    stop_wait = asyncio.create_task(self._stop.wait())
                    reconnect_wait = asyncio.create_task(reconnect.wait())
                    done, pending = await asyncio.wait(
                        {stop_wait, reconnect_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                while isinstance(exc, ExceptionGroup):
                    exc = exc.exceptions[0]

                self._errors[name] = str(exc) or type(exc).__name__
                logger.warning("MCP server %s unavailable: %s", name, self._errors[name])
                ready.set()
            finally:
                self._sessions.pop(name, None)
                self._events.pop(name, None)
                self._release_tools.discard(name)
                self._tools = {key: entry for key, entry in self._tools.items() if entry[1] != name}

            if self._stop.is_set():
                break

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
            except TimeoutError:
                pass
            delay = min(60.0, delay * 2.0)

        self._reconnect_events.pop(name, None)
        ready.set()

    def _tool_name(self, server: str, tool: str) -> str:
        prefix = re.sub(r"[^A-Za-z0-9_-]", "_", server)[:48]
        base = prefix + "__" + re.sub(r"[^A-Za-z0-9_-]", "_", tool)
        name = base[:64]
        index = 2
        while name in self._tools:
            suffix = f"_{index}"
            name = base[:64 - len(suffix)] + suffix
            index += 1

        return name

    def list_tools(
        self,
        *,
        mode: Mode | None = None,
        background: bool = False,
        active_deferred: set[str] | None = None,
    ) -> list[ToolSpec]:
        loaded = active_deferred or set()
        return [
            spec for spec, server_name, _ in self._tools.values()
            if (mode is None or mode in spec.modes)
            and (not background or spec.background_allowed)
            and (not self.config.servers[server_name].defer or server_name in loaded)
        ]

    def deferred_servers(
        self,
        *,
        mode: Mode | None = None,
        background: bool = False,
        loaded: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        active = loaded or set()
        result: list[dict[str, Any]] = []
        for name, cfg in self.config.servers.items():
            if not cfg.defer or name not in self._sessions or name in active:
                continue
            if mode is not None and mode not in cfg.modes:
                continue
            if background and not cfg.background_allowed:
                continue
            count = sum(server == name for _, server, _ in self._tools.values())
            if count:
                result.append({"name": name, "tools": count})
        return result

    def event_servers(self) -> list[dict[str, Any]]:
        return [
            {"name": name, "events": len(events)}
            for name, events in self._events.items()
            if events
        ]

    def server_tool_names(self, server_name: str) -> list[str]:
        return [spec.name for spec, srv, _ in self._tools.values() if srv == server_name]

    def server_for_tool(self, name: str) -> str | None:
        entry = self._tools.get(name)
        return entry[1] if entry is not None else None

    def _server_timeout(self, server: str) -> float:
        cfg = self.config.servers.get(server)
        return cfg.timeout_seconds if cfg is not None and cfg.timeout_seconds is not None else self.timeout_seconds

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self._tools:
            raise ValueError(f"Unknown MCP tool: {name}")

        _, server, remote_name = self._tools[name]
        effective_args = dict(arguments)
        defaults = self.config.servers[server].tool_defaults.get(remote_name)
        if defaults:
            for key, value in defaults.items():
                if key not in effective_args or effective_args[key] is None:
                    effective_args[key] = value

        timeout = self._server_timeout(server)
        try:
            async with asyncio.timeout(timeout):
                session = self._sessions[server]
                result = await session.call_tool(remote_name, effective_args)
        except TimeoutError as exc:
            raise TimeoutError(f"MCP tool {name} timed out after {timeout:g}s") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403) and server in self._reconnect_events:
                self._reconnect_events[server].set()
            raise

        structured = getattr(result, "structuredContent", None)
        if structured is not None:
            output = json.dumps(structured, ensure_ascii=False)
        else:
            output = "\n".join(
                item.text if item.type == "text" else item.model_dump_json(exclude_none=True)
                for item in result.content
            )

        return f"Error: {output}" if result.isError else output

    async def read_media_resource(
        self,
        server: str,
        uri: str,
        *,
        size: int | None = None,
        chunk_size: int | None = None,
        max_bytes: int = 55 * 1024 * 1024,
    ) -> tuple[bytes, str]:
        if not uri.startswith("media://"):
            raise ValueError(f"Unsupported media URI: {uri}")
        if server not in self._sessions:
            raise RuntimeError(f"MCP server '{server}' is not connected")

        session = self._sessions[server]
        timeout = self._server_timeout(server)

        async def _read_blob(target_uri: str) -> tuple[bytes, str]:
            try:
                async with asyncio.timeout(timeout):
                    result = await session.read_resource(AnyUrl(target_uri))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (401, 403) and server in self._reconnect_events:
                    self._reconnect_events[server].set()
                raise

            for item in getattr(result, "contents", None) or []:
                blob = getattr(item, "blob", None)
                if blob is not None:
                    raw = base64.b64decode(blob) if blob else b""
                    return raw, str(getattr(item, "mimeType", "") or "")

            return b"", ""

        try:
            if chunk_size and chunk_size > 0 and (size is None or size > chunk_size):
                buf = bytearray()
                mime_type = ""
                offset = 0
                while True:
                    chunk, chunk_mime = await _read_blob(f"{uri}/{offset}")
                    if chunk_mime and not mime_type:
                        mime_type = chunk_mime
                    if not chunk:
                        break
                    if len(buf) + len(chunk) > max_bytes:
                        raise ValueError(f"MCP media resource exceeds {max_bytes} bytes limit")
                    buf.extend(chunk)
                    offset += len(chunk)
                    if size is not None and offset >= size:
                        break
                return bytes(buf), mime_type

            data, mime_type = await _read_blob(uri)
            if len(data) > max_bytes:
                raise ValueError(f"MCP media resource exceeds {max_bytes} bytes limit")
            return data, mime_type
        finally:
            if server in self._release_tools and server in self._sessions:
                try:
                    async with asyncio.timeout(10.0):
                        await session.call_tool("release_media", {"uri": uri})
                except Exception:
                    logger.debug("MCP release_media failed for %s (%s)", server, uri)

    def status(self) -> list[dict[str, Any]]:
        rows = []
        for name in self.config.servers:
            error = self._errors.get(name, "")
            if not error:
                watch_err = next(
                    (
                        err
                        for wid, err in self._watch_errors.items()
                        if err and self._watch_tasks.get(wid) is not None
                        and self._watch_tasks[wid].get_name() == f"mcp-watch:{name}:{wid}"
                    ),
                    "",
                )
                error = watch_err
            rows.append({
                "name": name,
                "connected": name in self._sessions,
                "tools": sum(server == name for _, server, _ in self._tools.values()),
                "events": len(self._events.get(name, {})),
                "deferred": self.config.servers[name].defer,
                "error": error,
            })
        return rows

    # ------------------------------------------------------------------
    # Universal MCP 2026-07-28 Events (io.modelcontextprotocol/events)
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def _event_request(
        self,
        server_name: str,
        server: MCPServerConfig,
        method: str,
        *,
        event_name: str = "",
        **params: Any,
    ):
        endpoint = _validated_event_url(server)
        if endpoint is None:
            raise ValueError(f"MCP server '{server_name}' requires an HTTPS or loopback HTTP URL for events")

        headers = {
            **server.headers,
            "Accept": "application/json, text/event-stream",
            "Mcp-Protocol-Version": MCP_EVENTS_PROTOCOL,
            "Mcp-Method": method,
        }
        if event_name:
            headers["Mcp-Name"] = event_name

        if server.oauth:
            if httpx.Headers(server.headers).get("Authorization", ""):
                raise ValueError(f"MCP server '{server_name}' cannot combine oauth with a static Authorization header")
            if self.auth_dir is None:
                raise ValueError(f"MCP server '{server_name}' requires auth_dir for OAuth")
            token = await FileTokenStorage(_auth_file(self.auth_dir, server_name), endpoint=server.url).get_tokens()
            if token is None:
                raise RuntimeError(f"OAuth login required: run 'yuki mcp-login {server_name}'")
            headers["Authorization"] = f"Bearer {token.access_token}"

        payload_params: dict[str, Any] = {
            **params,
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": MCP_EVENTS_PROTOCOL,
                "io.modelcontextprotocol/clientCapabilities": {
                    "extensions": {MCP_EVENTS_EXTENSION: {}},
                },
                "io.modelcontextprotocol/clientInfo": {"name": "Yuki", "version": __version__},
            },
        }
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": payload_params}
        async with self._http_client().stream("POST", endpoint, headers=headers, json=body) as response:
            yield response

    async def _discover_events(self, name: str, server: MCPServerConfig) -> None:
        if _validated_event_url(server) is None:
            return

        discovered: dict[str, dict[str, Any]] = {}
        cursor: str | None = None
        try:
            async with asyncio.timeout(min(self.timeout_seconds, 10.0)):
                for _ in range(10):
                    params = {"cursor": cursor} if cursor else {}
                    async with self._event_request(name, server, "events/list", **params) as response:
                        if response.status_code != 200:
                            return
                        result = await _read_rpc_result(response)
                    items = result.get("events")
                    if not isinstance(items, list):
                        return
                    for item in items:
                        if (
                            isinstance(item, dict)
                            and isinstance(item.get("name"), str)
                            and "push" in (item.get("delivery") or ())
                        ):
                            discovered[item["name"]] = item
                    cursor = result.get("nextCursor")
                    if not isinstance(cursor, str) or not cursor:
                        break
        except Exception as exc:
            logger.debug("MCP server %s does not expose event streams: %s", name, exc)
            return

        if discovered:
            self._events[name] = discovered
            logger.info("MCP server %s supports %d event stream(s)", name, len(discovered))

    async def _ensure_configured_watches(self) -> None:
        if self.storage is None or self.storage._conn is None or self.on_event is None:
            return

        db = self.storage.conn
        candidates: list[tuple[str, MCPServerConfig, str, str]] = []
        async with self._watch_lock:
            rows = await db.execute_fetchall(
                "SELECT server, endpoint, event, arguments_json FROM mcp_watches"
            )
            existing = {
                (row["server"], row["endpoint"], row["event"], row["arguments_json"])
                for row in rows
            }
            remaining = max(0, self.config.max_watches - len(rows))

            for server_name, server in self.config.servers.items():
                if not server.enabled or not server.watches or server_name not in self._events:
                    continue

                endpoint = _validated_event_url(server)
                if endpoint is None:
                    continue

                wanted: list[str] = []
                for raw_event in server.watches:
                    spec = raw_event.strip()
                    if not spec:
                        continue
                    names = list(self._events[server_name]) if spec == "*" else [spec]
                    for event_name in names:
                        if event_name in self._events[server_name] and event_name not in wanted:
                            wanted.append(event_name)

                for event_name in wanted:
                    if remaining <= 0:
                        break
                    if (server_name, endpoint, event_name, "{}") in existing:
                        continue
                    candidates.append((server_name, server, endpoint, event_name))
                    existing.add((server_name, endpoint, event_name, "{}"))
                    remaining -= 1

        for server_name, server, endpoint, event_name in candidates:
            try:
                async with asyncio.timeout(15.0):
                    async with self._event_request(
                        server_name, server, "events/poll", event_name=event_name, name=event_name
                    ) as response:
                        response.raise_for_status()
                        result = await _read_rpc_result(response)
            except Exception as exc:
                logger.warning("Failed to auto-subscribe MCP watch %s/%s: %s", server_name, event_name, exc)
                continue

            raw_cursor = result.get("cursor")
            cursor = raw_cursor if isinstance(raw_cursor, str) else ""
            async with self._watch_lock:
                already = await (await db.execute(
                    "SELECT id FROM mcp_watches WHERE server = ? AND endpoint = ? AND event = ? AND arguments_json = '{}'",
                    (server_name, endpoint, event_name),
                )).fetchone()
                if already is not None:
                    continue

                count_row = await (await db.execute("SELECT COUNT(*) FROM mcp_watches")).fetchone()
                if count_row is not None and int(count_row[0]) >= self.config.max_watches:
                    break

                await db.execute(
                    "INSERT INTO mcp_watches (server, endpoint, event, arguments_json, cursor) VALUES (?, ?, ?, '{}', ?)",
                    (server_name, endpoint, event_name, cursor),
                )
                await db.commit()
                logger.info("Auto-subscribed MCP watch %s/%s", server_name, event_name)

    async def _resume_watches(self, *, sync_configured: bool = True) -> None:
        if self.storage is None or self.storage._conn is None or self.on_event is None:
            return

        if sync_configured:
            await self._ensure_configured_watches()

        async with self._watch_lock:
            rows = await self.storage.conn.execute_fetchall(
                "SELECT id, server, endpoint, event, arguments_json FROM mcp_watches ORDER BY id ASC"
            )
            for row in rows:
                watch_id = int(row["id"])
                if watch_id in self._watch_tasks:
                    continue
                if len(self._watch_tasks) >= self.config.max_watches:
                    break
                server_name = row["server"]
                server = self.config.servers.get(server_name)
                if (
                    server is None
                    or server_name not in self._events
                    or row["event"] not in self._events[server_name]
                    or _validated_event_url(server) != row["endpoint"]
                ):
                    continue
                arguments = json.loads(row["arguments_json"] or "{}")
                self._watch_tasks[watch_id] = asyncio.create_task(
                    self._follow_watch(watch_id, server_name, row["endpoint"], row["event"], arguments),
                    name=f"mcp-watch:{server_name}:{watch_id}",
                )

    def _resolve_event_server(self, server_name: str) -> str:
        name = server_name.strip()
        if name:
            if name not in self._events:
                available = ", ".join(sorted(self._events)) or "none"
                raise ValueError(f"MCP server '{name}' does not support event streams (available: {available})")
            return name
        if len(self._events) == 1:
            return next(iter(self._events))
        available = ", ".join(sorted(self._events)) or "none"
        raise ValueError(f"Specify an MCP server name (available: {available})")

    async def manage_watches(
        self,
        action: str,
        *,
        server: str = "",
        event: str = "",
        arguments: dict[str, Any] | None = None,
        watch_id: int | None = None,
    ) -> dict[str, Any]:
        if action == "events":
            target = server.strip()
            if target and target not in self._events:
                available = ", ".join(sorted(self._events)) or "none"
                raise ValueError(f"MCP server '{target}' does not support event streams (available: {available})")
            return {
                srv: [
                    {
                        "name": desc["name"],
                        "description": desc.get("description", ""),
                        "inputSchema": sanitize_tool_schema(desc.get("inputSchema")),
                    }
                    for desc in events.values()
                ]
                for srv, events in self._events.items()
                if not target or srv == target
            }

        if self.storage is None or self.storage._conn is None or self.on_event is None:
            raise RuntimeError("MCP event watches are not configured")

        db = self.storage.conn
        if action == "list":
            target = server.strip()
            rows = await db.execute_fetchall(
                "SELECT id, server, endpoint, event, arguments_json FROM mcp_watches ORDER BY id ASC"
            )
            watches = []
            for row in rows:
                if target and row["server"] != target:
                    continue
                wid = int(row["id"])
                srv_name = row["server"]
                srv_cfg = self.config.servers.get(srv_name)
                eligible = (
                    srv_cfg is not None
                    and srv_name in self._events
                    and row["event"] in self._events[srv_name]
                    and _validated_event_url(srv_cfg) == row["endpoint"]
                )
                entry: dict[str, Any] = {
                    "id": wid,
                    "server": srv_name,
                    "event": row["event"],
                    "arguments": json.loads(row["arguments_json"] or "{}"),
                    "connected": wid in self._watch_connected,
                    "paused_by_limit": eligible and wid not in self._watch_tasks,
                    "stale": not eligible,
                }
                if self._watch_errors.get(wid):
                    entry["error"] = self._watch_errors[wid]
                watches.append(entry)
            return {"watches": watches, "available_servers": sorted(self._events)}

        if action == "unsubscribe":
            async with self._watch_lock:
                if watch_id is not None:
                    rows = await db.execute_fetchall("SELECT id FROM mcp_watches WHERE id = ?", (watch_id,))
                else:
                    srv = server.strip() or self._resolve_event_server(server)
                    if not event.strip():
                        raise ValueError("Provide watch_id or event name to unsubscribe")
                    if arguments is not None:
                        _, args_json = _canonical_args(arguments)
                        rows = await db.execute_fetchall(
                            "SELECT id FROM mcp_watches WHERE server = ? AND event = ? AND arguments_json = ?",
                            (srv, event.strip(), args_json),
                        )
                    else:
                        rows = await db.execute_fetchall(
                            "SELECT id FROM mcp_watches WHERE server = ? AND event = ?",
                            (srv, event.strip()),
                        )

                ids = [int(row["id"]) for row in rows]
                tasks = [self._watch_tasks.pop(wid) for wid in ids if wid in self._watch_tasks]
                for wid in ids:
                    self._watch_connected.discard(wid)
                    self._watch_errors.pop(wid, None)
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

                if ids:
                    placeholders = ",".join("?" for _ in ids)
                    await db.execute(f"DELETE FROM mcp_watches WHERE id IN ({placeholders})", ids)
                    await db.commit()

            await self._resume_watches(sync_configured=False)
            return {"watching": False, "removed": len(ids)}

        if action != "subscribe":
            raise ValueError("Invalid watch action: use events, list, subscribe, or unsubscribe")

        srv = self._resolve_event_server(server)
        event_name = event.strip()
        if event_name not in self._events[srv]:
            available = ", ".join(sorted(self._events[srv]))
            raise ValueError(f"Unknown event '{event_name}' on '{srv}' (available: {available})")

        cfg = self.config.servers[srv]
        endpoint = _validated_event_url(cfg)
        if endpoint is None:
            raise ValueError(f"MCP server '{srv}' requires an HTTPS or loopback HTTP URL for events")

        args, args_json = _canonical_args(arguments)
        async with self._watch_lock:
            existing = await (await db.execute(
                "SELECT id FROM mcp_watches WHERE server = ? AND endpoint = ? AND event = ? AND arguments_json = ?",
                (srv, endpoint, event_name, args_json),
            )).fetchone()
            if existing is not None:
                return {
                    "watching": True,
                    "id": int(existing["id"]),
                    "server": srv,
                    "event": event_name,
                    "arguments": args,
                }

            count_row = await (await db.execute("SELECT COUNT(*) FROM mcp_watches")).fetchone()
            if count_row is not None and int(count_row[0]) >= self.config.max_watches:
                raise ValueError("MCP watch limit reached")

        poll_params: dict[str, Any] = {"name": event_name}
        if args:
            poll_params["arguments"] = args
        try:
            async with asyncio.timeout(15.0):
                async with self._event_request(
                    srv, cfg, "events/poll", event_name=event_name, **poll_params
                ) as response:
                    response.raise_for_status()
                    result = await _read_rpc_result(response)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403):
                raise RuntimeError(
                    f"MCP access denied on '{srv}'. Check permissions and run 'yuki mcp-login {srv}'"
                ) from None
            raise RuntimeError(f"MCP events/poll returned HTTP {exc.response.status_code}") from None
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"MCP events/poll failed ({type(exc).__name__})") from None

        raw_cursor = result.get("cursor")
        cursor = raw_cursor if isinstance(raw_cursor, str) else ""
        async with self._watch_lock:
            existing = await (await db.execute(
                "SELECT id FROM mcp_watches WHERE server = ? AND endpoint = ? AND event = ? AND arguments_json = ?",
                (srv, endpoint, event_name, args_json),
            )).fetchone()
            if existing is not None:
                return {
                    "watching": True,
                    "id": int(existing["id"]),
                    "server": srv,
                    "event": event_name,
                    "arguments": args,
                }

            count_row = await (await db.execute("SELECT COUNT(*) FROM mcp_watches")).fetchone()
            if count_row is not None and int(count_row[0]) >= self.config.max_watches:
                raise ValueError("MCP watch limit reached")

            cur = await db.execute(
                "INSERT INTO mcp_watches (server, endpoint, event, arguments_json, cursor) VALUES (?, ?, ?, ?, ?)",
                (srv, endpoint, event_name, args_json, cursor),
            )
            await db.commit()
            new_id = int(cur.lastrowid or 0)

        await self._resume_watches(sync_configured=False)
        return {
            "watching": True,
            "id": new_id,
            "server": srv,
            "event": event_name,
            "arguments": args,
        }

    async def _follow_watch(
        self,
        watch_id: int,
        server_name: str,
        endpoint: str,
        event_name: str,
        arguments: dict[str, Any],
    ) -> None:
        delay = 1
        try:
            while not self._stop.is_set():
                try:
                    if self.storage is None or self.storage._conn is None:
                        return
                    row = await (await self.storage.conn.execute(
                        "SELECT cursor FROM mcp_watches WHERE id = ?", (watch_id,)
                    )).fetchone()
                    if row is None:
                        return

                    cursor = str(row["cursor"] or "")
                    cfg = self.config.servers.get(server_name)
                    if cfg is None:
                        return

                    stream_params: dict[str, Any] = {"name": event_name, "heartbeatMs": 20000}
                    if arguments:
                        stream_params["arguments"] = arguments
                    if cursor:
                        stream_params["cursor"] = cursor

                    async with self._event_request(
                        server_name, cfg, "events/stream", event_name=event_name, **stream_params
                    ) as response:
                        response.raise_for_status()
                        async for frame in EventSource(response).aiter_sse():
                            if not frame.data.strip():
                                continue
                            packet = frame.json()
                            method = packet.get("method")
                            params = packet.get("params") or {}
                            position = params.get("cursor")

                            if method == "notifications/events/active":
                                self._watch_connected.add(watch_id)
                                self._watch_errors.pop(watch_id, None)
                                if params.get("truncated"):
                                    await self._emit_event(
                                        server_name,
                                        endpoint,
                                        "gap",
                                        f"gap:{event_name}:{position or ''}",
                                        {"event": event_name, "arguments": arguments, "cursor": position},
                                        f"History incomplete for {event_name}",
                                    )
                            elif method == "notifications/events/event":
                                if params.get("name") != event_name:
                                    raise ValueError("Unexpected MCP event name")
                                data = params.get("data")
                                if not isinstance(data, dict):
                                    raise ValueError("MCP event data must be an object")
                                event_id = str(params.get("eventId") or position or "")
                                if not event_id:
                                    event_id = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                                summary = f"{event_name}: {json.dumps(data, ensure_ascii=False)[:1200]}"
                                await self._emit_event(server_name, endpoint, event_name, event_id, data, summary)
                            elif method == "notifications/events/terminated":
                                err = str(params.get("error") or "stream terminated")
                                self._watch_errors[watch_id] = err
                                logger.warning("MCP %s/%s stream terminated: %s", server_name, event_name, err)
                                break
                            elif method == "notifications/events/error":
                                err = str(params.get("error") or "stream error")
                                self._watch_errors[watch_id] = err
                                logger.warning("MCP %s/%s stream error: %s", server_name, event_name, err)
                            elif method != "notifications/events/heartbeat":
                                raise ValueError(f"Unexpected MCP event frame: {method}")

                            if isinstance(position, str) and position and position != cursor:
                                await self.storage.conn.execute(
                                    "UPDATE mcp_watches SET cursor = ? WHERE id = ?",
                                    (position, watch_id),
                                )
                                await self.storage.conn.commit()
                                cursor = position
                            delay = 1
                        raise EOFError
                except asyncio.CancelledError:
                    raise
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    if status in (401, 403):
                        self._watch_errors[watch_id] = (
                            f"HTTP {status} (unauthorized; run 'yuki mcp-login {server_name}')"
                        )
                    else:
                        self._watch_errors[watch_id] = f"HTTP {status}"
                    logger.warning(
                        "MCP %s/%s stream unavailable (HTTP %s), retrying in %ds",
                        server_name,
                        event_name,
                        status,
                        delay,
                    )
                except Exception as exc:
                    self._watch_errors[watch_id] = str(exc) or type(exc).__name__
                    logger.warning(
                        "MCP %s/%s stream unavailable (%s), retrying in %ds",
                        server_name,
                        event_name,
                        type(exc).__name__,
                        delay,
                    )
                finally:
                    self._watch_connected.discard(watch_id)

                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=delay)
                except TimeoutError:
                    pass
                delay = min(60, delay * 2)
        finally:
            self._watch_connected.discard(watch_id)
            if self._watch_tasks.get(watch_id) is asyncio.current_task():
                self._watch_tasks.pop(watch_id, None)
            self._watch_errors.pop(watch_id, None)

    async def _emit_event(
        self,
        server_name: str,
        endpoint: str,
        event_name: str,
        event_id: str,
        data: dict[str, Any],
        text: str,
    ) -> None:
        if self.on_event is None:
            return
        await self.on_event(IncomingEvent(
            kind="push",
            connector="mcp",
            chat_id=server_name,
            message_id=json.dumps([endpoint, event_name, event_id], ensure_ascii=False),
            text=text,
            metadata={
                "source": f"mcp:{server_name}",
                "server": server_name,
                "event": event_name,
                "data": data,
            },
        ))
