"""Provider wire formats, MCP sessions, and built-in tool dispatch."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock
from types import SimpleNamespace
from functools import partial

import asyncio
import json

from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from pydantic import ValidationError

import pytest

import httpx

from yuki.config import LLMConfig, MCPConfig, STTConfig
from yuki.models import Activity, ToolCall, ToolSpec
from yuki.tools import BuiltinTools
from yuki.mcp import MCPManager
from yuki.llm import LLMClient


SEARCH = ToolSpec(name="search", description="Find text.", parameters={
    "type": "object", "properties": {"q": {"type": "string"}},
})
CALL = ToolCall(id="c1", name="search", arguments={"q": "stars"})
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
USER = {"role": "user", "content": [{"type": "text", "text": "Look"}, IMAGE]}
ASSISTANT = {"role": "assistant", "content": "", "tool_calls": [CALL.model_dump()]}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "Orion"}


@pytest.fixture
async def mock_llm(monkeypatch):
    clients = []
    client_class = httpx.AsyncClient

    def make(handler, config, stt=None):
        factory = partial(client_class, transport=httpx.MockTransport(handler))
        monkeypatch.setattr(httpx, "AsyncClient", factory)
        client = LLMClient(config, stt)
        clients.append(client)
        return client

    yield make

    for client in clients:
        await client.close()


@pytest.mark.parametrize("provider", ["openai", "openrouter", "ollama", "custom"])
async def test_chat_completions(mock_llm, monkeypatch, provider):
    monkeypatch.setenv("TEST_KEY", "chat-secret")
    function = {"name": "search", "arguments": json.dumps(CALL.arguments)}
    wire_call = {"id": "c1", "type": "function", "function": function}
    reasoning_key = "reasoning" if provider == "openrouter" else "reasoning_content"
    assistant = {"role": "assistant", "content": None, reasoning_key: "checking", "tool_calls": [wire_call]}

    def respond(request):
        assert request.method == "POST"
        assert request.url == "https://chat.test/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer chat-secret"
        body = json.loads(request.content)
        limit_key = "max_completion_tokens" if provider == "openai" else "max_tokens"
        assert body["model"] == "test" and body["temperature"] == 0 and body[limit_key] == 45
        assert body["messages"] == [
            {"role": "system", "content": "Guide"}, USER, {**ASSISTANT, "tool_calls": [wire_call]}, RESULT,
        ]
        assert body["tools"] == [{"type": "function", "function": {
            "name": SEARCH.name, "description": SEARCH.description, "parameters": SEARCH.parameters,
        }}]
        assert body.get("reasoning_effort") == ("low" if provider == "openai" else None)
        assert body.get("reasoning") == ({"effort": "low"} if provider == "openrouter" else None)
        return httpx.Response(200, json={
            "choices": [{"message": assistant}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 11},
        })

    config = LLMConfig(
        provider=provider, model="test", api_key_env="TEST_KEY", base_url="https://chat.test/v1/", reasoning="low",
    )
    client = mock_llm(respond, config)
    answer = await client.complete([USER, ASSISTANT, RESULT], tools=[SEARCH], system="Guide", temperature=0, max_tokens=45)

    assert answer.text == "" and answer.reasoning == "checking"
    assert answer.tool_calls == [CALL]
    assert (answer.input_tokens, answer.output_tokens) == (20, 11)
    assert ASSISTANT["tool_calls"] == [CALL.model_dump()]


async def test_anthropic_messages(mock_llm, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    second = {"id": "c2", "type": "function", "function": {"name": "search", "arguments": '{"q":"sky"}'}}
    assistant = {**ASSISTANT, "tool_calls": [CALL.model_dump(), second]}
    use = {"type": "tool_use", "id": "c1", "name": "search", "input": CALL.arguments}
    blocks = [
        {"type": "thinking", "thinking": "checking", "signature": "signed"},
        {"type": "text", "text": "Found it."},
        use,
    ]

    def respond(request):
        assert request.url == "https://api.anthropic.com/v1/messages"
        assert request.headers["x-api-key"] == "secret"
        assert request.headers["anthropic-version"] == "2023-06-01"
        body = json.loads(request.content)
        assert body["system"] == "Guide\n\nContext"
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
        assert "temperature" not in body
        assert body["tools"] == [{
            "name": SEARCH.name, "description": SEARCH.description, "input_schema": SEARCH.parameters,
        }]
        assert body["messages"] == [
            {"role": "user", "content": [
                {"type": "text", "text": "Look"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
            ]},
            {"role": "assistant", "content": [use, {**use, "id": "c2", "input": {"q": "sky"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "Orion"},
                {"type": "tool_result", "tool_use_id": "c2", "content": "Blue"},
            ]},
        ]
        return httpx.Response(200, json={"content": blocks, "usage": {"input_tokens": 40, "output_tokens": 12}})

    client = mock_llm(respond, LLMConfig(provider="anthropic", reasoning="medium"))
    messages = [{"role": "system", "content": "Context"}, USER, assistant, RESULT, {**RESULT, "tool_call_id": "c2", "content": "Blue"}]
    answer = await client.complete(messages, tools=[SEARCH], system="Guide")

    assert answer.text == "Found it." and answer.reasoning == "checking"
    assert answer.tool_calls == [CALL]
    assert (answer.input_tokens, answer.output_tokens) == (40, 12)


async def test_anthropic_replays_signed_thinking_with_stored_tool_calls(mock_llm):
    blocks = [
        {"type": "thinking", "thinking": "checking", "signature": "signed"},
        {"type": "tool_use", "id": CALL.id, "name": CALL.name, "input": CALL.arguments},
    ]
    handler = Mock(side_effect=[
        httpx.Response(200, json={"content": blocks}),
        httpx.Response(200, json={"content": [{"type": "text", "text": "Done"}]}),
    ])
    client = mock_llm(handler, LLMConfig(provider="anthropic", reasoning="low"))
    await client.complete([USER], tools=[SEARCH])
    answer = await client.complete([USER, ASSISTANT, RESULT], tools=[SEARCH])

    assert answer.text == "Done"
    payload = json.loads(handler.call_args.args[0].content)
    assert payload["messages"][1] == {"role": "assistant", "content": blocks}


async def test_transcription_and_retry_limits(mock_llm, monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "voice-secret")
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    attempts = Mock(side_effect=[httpx.ConnectError("offline"), httpx.Response(429), httpx.Response(200, json={"text": "Hi"})])

    def respond(request):
        assert request.url == "https://voice.test/audio/transcriptions"
        assert request.headers["authorization"] == "Bearer voice-secret"
        assert request.headers["content-type"].startswith("multipart/form-data")
        assert b'filename="voice.ogg"' in request.content and b"test-bytes" in request.content
        assert b"whisper-1" in request.content
        return attempts()

    stt = STTConfig(enabled=True, base_url="https://voice.test/")
    client = mock_llm(respond, LLMConfig(), stt)
    assert await client.transcribe(b"test-bytes") == "Hi"
    assert sleep.await_count == 2

    disabled_client = mock_llm(Mock(), LLMConfig())
    with pytest.raises(RuntimeError, match="disabled"):
        await disabled_client.transcribe(b"test")

    for status, count in [(400, 1), (503, 3)]:
        handler = Mock(side_effect=lambda request, code=status: httpx.Response(code))
        client = mock_llm(handler, LLMConfig())
        with pytest.raises(httpx.HTTPStatusError):
            await client.complete([USER])
        assert handler.call_count == count


async def test_mcp_sessions(monkeypatch):
    servers = {
        "local.dev": {"command": "local", "args": ["run"], "modes": ["dialog"]},
        "local dev": {"url": "https://example.test/mcp", "headers": {"X-Test": "yes"}, "background_allowed": True},
        "offline": {"command": "missing"},
        "disabled": {"enabled": False, "command": "ignored"},
    }
    closed = []

    @asynccontextmanager
    async def transport(target, headers=None):
        if isinstance(target, str):
            assert target == servers["local dev"]["url"] and headers == {"X-Test": "yes"}
        elif target.command == "missing":
            raise OSError("offline")
        else:
            assert target.command == "local" and target.args == ["run"]

        try:
            yield target, None, None
        finally:
            closed.append(target)

    tool = Tool(name="find.text", inputSchema=SEARCH.parameters)
    session = SimpleNamespace(
        initialize=AsyncMock(),
        list_tools=AsyncMock(return_value=ListToolsResult(tools=[tool])),
        call_tool=AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="found")])),
    )

    @asynccontextmanager
    async def open_session(reader, writer):
        yield session

    monkeypatch.setattr("yuki.mcp.stdio_client", transport)
    monkeypatch.setattr("yuki.mcp.streamablehttp_client", transport)
    monkeypatch.setattr("yuki.mcp.ClientSession", open_session)
    monkeypatch.setattr(MCPManager, "_discover_events", AsyncMock())
    manager = MCPManager(MCPConfig(servers=servers))
    await manager.start()

    try:
        statuses = {row["name"]: row for row in manager.status()}
        assert statuses["offline"]["error"] == "offline"
        assert statuses["local.dev"]["connected"] and statuses["local.dev"]["tools"] == 1
        assert session.initialize.await_count == 2
        assert {tool.name for tool in manager.list_tools()} == {"local_dev__find_text", "local_dev__find_text_2"}
        assert len(manager.list_tools(mode="dialog")) == 2
        [remote] = manager.list_tools(mode="activity")
        assert manager.list_tools(background=True) == [remote]
        assert remote.parameters == SEARCH.parameters
        assert await manager.call_tool(remote.name, {"q": "hi"}) == "found"
        session.call_tool.assert_awaited_once_with("find.text", {"q": "hi"})

        session.call_tool.return_value = CallToolResult(content=[], structuredContent={"result": "да"})
        assert json.loads(await manager.call_tool(remote.name, {})) == {"result": "да"}

        async def wait_for_timeout(name, arguments):
            await asyncio.Event().wait()

        manager.timeout_seconds = 0.01
        session.call_tool.side_effect = wait_for_timeout
        with pytest.raises(TimeoutError):
            await manager.call_tool(remote.name, {})
    finally:
        await manager.stop()

    assert len(closed) == 2 and not manager.list_tools()
    assert not any(row["connected"] for row in manager.status())


async def test_builtin_modes_defaults_and_dispatch():
    tools = BuiltinTools()
    dialog = {tool.name for tool in tools.list_tools(mode="dialog")}
    activity = {tool.name for tool in tools.list_tools(mode="activity")}
    assert len(dialog | activity) == 13
    assert dialog - activity == {"no_reply", "react"}
    assert activity - dialog == {"send_message", "meditate"}
    assert {tool.name for tool in tools.list_tools(mode="dialog", background=True)} == {
        "history", "load_mcp",
    }

    engine = SimpleNamespace(
        request_no_reply=AsyncMock(return_value="quiet"),
        switch_mode=AsyncMock(return_value="switched"),
        update_memory=AsyncMock(return_value="saved"),
        start_background=AsyncMock(return_value="started"),
        storage=SimpleNamespace(
            search_history=AsyncMock(return_value=[{"ref": "summary:2"}]),
            read_history_ref=AsyncMock(return_value={"id": 2, "text": "hello"}),
        ),
    )
    assert await tools.execute(engine, "no_reply", {}) == "quiet"
    engine.request_no_reply.assert_awaited_once_with(switch_to_activity=False, activity_id=None)
    await tools.execute(engine, "switch_mode", {"mode": "activity", "activity_id": 7})
    engine.switch_mode.assert_awaited_once_with(mode="activity", connector="", chat_id="", activity_id=7)
    with pytest.raises(ValidationError):
        await tools.execute(engine, "switch_mode", {"mode": "monologue"})
    await tools.execute(engine, "memory", {"action": "remember", "statement": "abc"})
    engine.update_memory.assert_awaited_once_with(action="remember", statement="abc")
    await tools.execute(engine, "background", {"action": "start", "prompt": "find"})
    engine.start_background.assert_awaited_once_with(prompt="find", research=True)
    assert json.loads(await tools.execute(engine, "history", {})) == [{"ref": "summary:2"}]
    engine.storage.search_history.assert_awaited_once_with(
        query="", limit=10, mode=None, since="", until="", include_tools=False,
    )
    assert json.loads(await tools.execute(engine, "history", {"ref": "summary:2"})) == {"id": 2, "text": "hello"}
    engine.storage.read_history_ref.assert_awaited_once_with(ref="summary:2")
    with pytest.raises(ValueError):
        await tools.execute(engine, "unknown", {})


async def test_builtin_activity_notes():
    tools = BuiltinTools()
    activity = Activity(id=3, title="Project", description="Keep me")
    engine = SimpleNamespace(
        storage=SimpleNamespace(update_activity=AsyncMock(return_value=activity), list_activities=AsyncMock(return_value=[activity])),
        update_activity_notes=AsyncMock(return_value="Ready"),
        read_activity_notes=Mock(return_value="Ready"),
    )
    assert json.loads(await tools.execute(engine, "activity", {"action": "list"})) == [activity.model_dump()]
    result = await tools.execute(engine, "activity", {"action": "update", "activity_id": 3, "notes_edit": "Mark ready"})
    assert json.loads(result) == {**activity.model_dump(), "notes": "Ready"}
    engine.storage.update_activity.assert_awaited_once_with(3, title=None, description=None)
    engine.update_activity_notes.assert_awaited_once_with(3, "Mark ready")


async def test_generate_image_openai_and_mcp(mock_llm, monkeypatch, tmp_path):
    import base64
    from yuki.config import ImageConfig

    monkeypatch.setenv("OPENAI_API_KEY", "img-key")
    ref = tmp_path / "yuki.jpg"
    ref.write_bytes(b"\xff\xd8\xff\xe0fakejpg")
    png_bytes = b"\x89PNG\r\n\x1a\nfake"
    png_b64 = base64.b64encode(png_bytes).decode()

    seen = []

    def respond_openai(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"data": [{"b64_json": png_b64}]})

    client = mock_llm(
        respond_openai,
        LLMConfig(provider="openai", model="gpt-6.1-terra"),
    )
    client.image_config = ImageConfig(enabled=True, provider="openai", model="gpt-image-2.6-sunburst")

    assert await client.generate_image("a snowy street") == png_bytes
    assert seen[-1].endswith("/images/generations")
    assert await client.generate_image("same woman in cafe", references=[ref]) == png_bytes
    assert seen[-1].endswith("/images/edits")

    mcp_methods = []

    def respond_mcp(request):
        body = json.loads(request.content)
        mcp_methods.append(body["method"])
        if body["method"] == "tools/call" and body["params"]["name"] == "generate_image":
            assert body["params"]["arguments"]["references"] == [str(ref)]
            return httpx.Response(200, json={"result": {"structuredContent": {"uri": "media://image/abc"}}})
        if body["method"] == "resources/read":
            return httpx.Response(200, json={"result": {"contents": [{"blob": png_b64}]}})
        return httpx.Response(200, json={"result": {"released": True}})

    mcp_client = mock_llm(respond_mcp, LLMConfig(provider="openai", model="gpt-6.1-terra"))
    mcp_client.image_config = ImageConfig(enabled=True, provider="mcp", mcp_url="http://127.0.0.1:5006/mcp")
    assert await mcp_client.generate_image("portrait", references=[ref]) == png_bytes
    assert mcp_methods == ["tools/call", "resources/read", "tools/call"]

    local_requests = []

    def respond_local(request):
        local_requests.append((str(request.url), dict(request.headers), json.loads(request.content)))
        return httpx.Response(200, json={"data": [{"b64_json": png_b64}]})

    local_client = mock_llm(respond_local, LLMConfig(provider="custom", model="muse-glimmer-1.5-30b"))
    local_client.image_config = ImageConfig(
        enabled=True,
        provider="openai",
        base_url="http://127.0.0.1:8410/v1",
        model="image/klein-4b",
        api_key_env="",
        references_dir="",
        size="1024x1024",
        quality="",
    )
    assert await local_client.generate_image("local snowy street") == png_bytes
    url, headers, body = local_requests[-1]
    assert url == "http://127.0.0.1:8410/v1/images/generations"
    assert "authorization" not in {k.lower() for k in headers}
    assert body == {"model": "image/klein-4b", "prompt": "local snowy street", "size": "1024x1024"}


def test_sanitize_tool_schema_removes_top_level_combinators():
    from yuki.mcp import sanitize_tool_schema

    raw = {
        "type": "object",
        "properties": {"limit": {"type": "integer"}},
        "anyOf": [
            {"required": ["sku"], "properties": {"sku": {"type": "string"}}},
            {"required": ["url"], "properties": {"url": {"type": "string"}}},
        ],
    }
    clean = sanitize_tool_schema(raw)
    assert clean["type"] == "object"
    assert "anyOf" not in clean
    assert set(clean["properties"]) == {"limit", "sku", "url"}


async def test_mcp_oauth_storage_and_unauthenticated_hint(tmp_path):
    from mcp.shared.auth import OAuthToken

    from yuki.config import MCPServerConfig
    from yuki.mcp import FileTokenStorage

    store = FileTokenStorage(tmp_path / "t3code.json")
    assert await store.get_tokens() is None
    await store.set_tokens(OAuthToken(access_token="tok-123", token_type="Bearer", refresh_token="ref-456"))
    assert store.path.stat().st_mode & 0o777 == 0o600
    loaded = await store.get_tokens()
    assert loaded is not None and loaded.access_token == "tok-123" and loaded.refresh_token == "ref-456"

    empty_dir = tmp_path / "empty_auth"
    config = MCPConfig(servers={
        "demo": MCPServerConfig(url="http://127.0.0.1:3773/mcp", oauth=True, defer=True, modes=["dialog"]),
    })
    manager = MCPManager(config, auth_dir=empty_dir)
    await manager.start()
    try:
        [row] = manager.status()
        assert row["name"] == "demo"
        assert row["connected"] is False
        assert row["deferred"] is True
        assert row["events"] == 0
        assert "yuki mcp-login demo" in row["error"]
    finally:
        await manager.stop()
