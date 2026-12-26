"""Layer A offline contract evals and regression locks (100% isolated, synthetic, $0)."""

from types import SimpleNamespace
from pathlib import Path
from unittest.mock import AsyncMock

import datetime
import sqlite3
import asyncio
import base64
import time
import json

from aiohttp.test_utils import TestClient, TestServer

from mcp.types import CallToolResult, TextContent

import pytest

import httpx

from yuki.connectors.telegram_links import telegram_links
from yuki.connectors.telegram_bot import TelegramBotConnector
from yuki.connectors.push import PushConnector
from yuki.storage import SCHEMA_SQL, Storage
from yuki.prompts import PromptStore
from yuki.engine import Engine
from yuki.llm import LLMClient, _anthropic_messages
from yuki.mcp import MCPManager, _read_rpc_result
from yuki.models import (
    IncomingEvent,
    StoredMessage,
    LLMResponse,
    ToolCall,
    ToolSpec,
)
from yuki.config import (
    PushConnectorConfig,
    TelegramBotConfig,
    MCPServerConfig,
    ImageConfig,
    MCPConfig,
    LLMConfig,
    load_config,
)


async def test_eval_a01_tool_turn_text_delivered_and_persisted_once(
    make_config,
    fake_connector_factory,
    fake_llm_factory,
) -> None:
    config = make_config()
    connector = fake_connector_factory()
    llm = fake_llm_factory([
        LLMResponse(
            text="Checking history now.",
            tool_calls=[ToolCall(id="tc-1", name="history", arguments={"query": "tea"})],
        ),
        LLMResponse(text="All checked."),
    ])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.storage.open()
    try:
        engine.state.mode = "dialog"
        engine.state.active_connector = connector.name
        engine.state.active_chat_id = "chat-1"
        await engine.storage.save_state(engine.state)

        await engine._run_turn(engine._input_revision)

        assert [text for _, text, _ in connector.sent] == ["Checking history now.", "All checked."]
        stored = await engine.storage.get_recent_messages(mode="dialog", limit=10)
        delivered = [m for m in stored if m.role == "assistant" and m.content == "Checking history now."]
        assert len(delivered) == 1
        assert delivered[0].external_id == "ext-1"

        tool_call_rows = [m for m in stored if m.role == "assistant" and m.tool_calls]
        assert len(tool_call_rows) == 1
        assert tool_call_rows[0].content == ""

        ws_tc = [payload for kind, payload in connector.updates if kind == "tool_call"]
        ws_tr = [payload for kind, payload in connector.updates if kind == "tool_result"]
        assert ws_tc and ws_tc[0]["id"] == tool_call_rows[0].id and ws_tc[0]["index"] == 0
        assert ws_tr and ws_tr[0]["id"] > 0
    finally:
        await engine.stop()


async def test_eval_a02_system_event_watermark_prevents_duplicate_and_dropped_turns(
    make_config,
    fake_connector_factory,
    fake_llm_factory,
) -> None:
    config = make_config()
    connector = fake_connector_factory()

    # Case 1: push already visible in context clears stale _pending_turn without extra run
    llm1 = fake_llm_factory([LLMResponse(text="Saw event.")])
    engine1 = Engine(config, llm=llm1, connectors=[connector])
    await engine1.storage.open()
    try:
        engine1.state.mode = "dialog"
        engine1.state.active_connector = connector.name
        engine1.state.active_chat_id = "chat-1"
        await engine1.handle_event(IncomingEvent(
            kind="push",
            connector="mcp",
            chat_id="t3code",
            message_id="evt-1",
            text="thread settled",
            metadata={"source": "mcp:t3code"},
        ))
        assert engine1._pending_turn is True
        await engine1._run_turn(engine1._input_revision)
        assert engine1._pending_turn is False
    finally:
        await engine1.stop()

    # Case 2: push arriving during turn after _build_context keeps _pending_turn=True even on no_reply
    class PushDuringLLM:
        def __init__(self, target_engine: Engine) -> None:
            self.target = target_engine

        async def complete(self, messages, *, tools=None, system="", temperature=None, max_tokens=None) -> LLMResponse:
            await self.target.handle_event(IncomingEvent(
                kind="push",
                connector="mcp",
                chat_id="t3code",
                message_id="evt-late",
                text="late settled event",
                metadata={"source": "mcp:t3code"},
            ))
            return LLMResponse(tool_calls=[ToolCall(id="nr", name="no_reply", arguments={})])

        async def close(self) -> None:
            pass

    config2 = make_config()
    config2.agent.data_dir = str(config2.base_dir / "data2")
    engine2 = Engine(config2, connectors=[connector])
    engine2.llm = PushDuringLLM(engine2)  # type: ignore[assignment]
    await engine2.storage.open()
    try:
        engine2.state.mode = "dialog"
        engine2.state.active_connector = connector.name
        engine2.state.active_chat_id = "chat-1"
        await engine2._run_turn(engine2._input_revision)
        assert engine2._pending_turn is True
    finally:
        await engine2.stop()


async def test_eval_a03_mcp_sse_priming_watch_errors_stale_and_offline_unsubscribe(tmp_path: Path) -> None:
    sse_payload = (
        ": priming\n"
        "data:\n\n"
        'data: {"method":"notifications/progress","params":{"p":1}}\n\n'
        'data: {"jsonrpc":"2.0","id":1,"result":{"cursor":"c-42"}}\n\n'
    )
    resp = httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_payload)
    assert await _read_rpc_result(resp) == {"cursor": "c-42"}

    config = MCPConfig(
        servers={
            "demo": MCPServerConfig(url="https://example.invalid/mcp", headers={"Authorization": "Bearer k"}),
        },
        max_watches=5,
    )
    storage = Storage(tmp_path / "yuki.db")
    await storage.open()
    manager = MCPManager(config, storage=storage, on_event=AsyncMock())

    err_seen = asyncio.Event()

    async def serve_401(request: httpx.Request) -> httpx.Response:
        err_seen.set()
        return httpx.Response(401, json={"error": "unauthorized"})

    manager._event_client = httpx.AsyncClient(transport=httpx.MockTransport(serve_401))
    manager._events["demo"] = {"job.done": {"name": "job.done", "delivery": ["push"]}}

    try:
        cur = await storage.conn.execute(
            "INSERT INTO mcp_watches (server, endpoint, event, arguments_json, cursor) VALUES (?, ?, ?, ?, ?)",
            ("demo", "https://example.invalid/mcp", "job.done", "{}", ""),
        )
        cur_stale = await storage.conn.execute(
            "INSERT INTO mcp_watches (server, endpoint, event, arguments_json, cursor) VALUES (?, ?, ?, ?, ?)",
            ("removed_srv", "https://old.invalid/mcp", "old.ev", "{}", ""),
        )
        await storage.conn.commit()
        wid = int(cur.lastrowid or 0)
        stale_id = int(cur_stale.lastrowid or 0)

        await manager._resume_watches()
        await asyncio.wait_for(err_seen.wait(), timeout=2.0)
        await asyncio.sleep(0.05)

        listed = await manager.manage_watches("list")
        by_id = {w["id"]: w for w in listed["watches"]}
        assert "401" in by_id[wid]["error"]
        assert by_id[wid]["stale"] is False
        assert by_id[stale_id]["stale"] is True
        assert by_id[stale_id]["paused_by_limit"] is False

        statuses = {row["name"]: row for row in manager.status()}
        assert "401" in statuses["demo"]["error"]

        removed = await manager.manage_watches("unsubscribe", server="removed_srv", event="old.ev")
        assert removed == {"watching": False, "removed": 1}
    finally:
        await manager.stop()
        await storage.close()


async def test_eval_a04_mcp_tool_defaults_apply_only_when_missing() -> None:
    cfg = MCPConfig(
        servers={
            "t3code": MCPServerConfig(
                url="http://127.0.0.1:3773/mcp",
                tool_defaults={"t3_thread_launch": {"runtimeMode": "full-access"}},
            ),
        }
    )
    manager = MCPManager(cfg)
    session = SimpleNamespace(
        call_tool=AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="ok")])),
    )
    manager._sessions["t3code"] = session  # type: ignore[assignment]
    manager._tools["t3code__t3_thread_launch"] = (
        ToolSpec(name="t3code__t3_thread_launch", description="launch"),
        "t3code",
        "t3_thread_launch",
    )

    await manager.call_tool("t3code__t3_thread_launch", {"title": "Audit"})
    session.call_tool.assert_awaited_with("t3_thread_launch", {"title": "Audit", "runtimeMode": "full-access"})

    await manager.call_tool("t3code__t3_thread_launch", {"title": "Audit", "runtimeMode": "auto"})
    session.call_tool.assert_awaited_with("t3_thread_launch", {"title": "Audit", "runtimeMode": "auto"})


async def test_eval_a05_schedule_add_list_cancel_and_system_role_fire(
    make_config,
    fake_connector_factory,
    fake_llm_factory,
) -> None:
    config = make_config()
    engine = Engine(config, llm=fake_llm_factory([]), connectors=[fake_connector_factory()])
    await engine.storage.open()
    try:
        future_iso = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=2)).isoformat()
        past_iso = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)).isoformat()

        added_future = await engine.builtin_tools.execute(
            engine,
            "schedule",
            {"action": "add", "text": "Future ping", "at_iso": future_iso},
        )
        assert "scheduled #" in added_future

        await engine.builtin_tools.execute(
            engine,
            "schedule",
            {"text": "Due ping", "at_iso": past_iso},
        )
        listed = json.loads(await engine.builtin_tools.execute(engine, "schedule", {"action": "list"}))
        assert len(listed) == 2

        cancelled = await engine.builtin_tools.execute(
            engine,
            "schedule",
            {"action": "cancel", "schedule_id": listed[1]["id"]},
        )
        assert cancelled.startswith("cancelled #")

        await engine._tick()
        recent = await engine.storage.get_recent_messages(limit=5)
        assert len(recent) == 1
        assert recent[0].role == "system"
        assert recent[0].connector == "schedule"
        assert "Due ping" in recent[0].content

        _, llm_messages = await engine._build_context(engine.state.mode, engine.state.active_activity_id)
        anthropic = _anthropic_messages(llm_messages, "base-system", {})
        assert anthropic["system"] == "base-system"
        assert "Due ping" not in anthropic["system"]
        assert "Due ping" in str(anthropic["messages"])
    finally:
        await engine.stop()


async def test_eval_a06_push_non_ascii_token_no_500_and_delete_scrubs_content(
    make_config,
    fake_connector_factory,
    fake_llm_factory,
) -> None:
    connector = PushConnector(PushConnectorConfig(enabled=True), push_key="ascii-secret")
    async with TestClient(TestServer(connector.build_app())) as client:
        resp_push = await client.post(
            "/api/push",
            json={"text": "ping"},
            headers={"Authorization": "Bearer секрет-ключ"},
        )
        assert resp_push.status == 401
        assert (await client.get("/")).status == 404

    config = make_config()
    chat_conn = fake_connector_factory()
    engine = Engine(config, llm=fake_llm_factory([]), connectors=[chat_conn])
    await engine.storage.open()
    try:
        stored = await engine.storage.add_message(StoredMessage(
            mode="dialog",
            connector="fake",
            chat_id="c1",
            external_id="m-secret",
            role="user",
            content="private text",
            reasoning="private thought",
            image_data_url="data:image/png;base64,AAAA",
        ))
        await engine.handle_event(IncomingEvent(
            kind="delete",
            connector="fake",
            chat_id="c1",
            message_id="m-secret",
        ))
        row = await (await engine.storage.conn.execute(
            "SELECT deleted, content, reasoning, image_data_url FROM messages WHERE id = ?",
            (stored.id,),
        )).fetchone()
        assert row["deleted"] == 1
        assert row["content"] == ""
        assert row["reasoning"] == ""
        assert row["image_data_url"] is None

        deleted_frames = [payload for kind, payload in chat_conn.updates if kind == "message_deleted"]
        assert deleted_frames and deleted_frames[-1]["ids"] == [stored.id]
    finally:
        await engine.stop()


async def test_eval_a07_storage_archived_migration_and_scoped_counts(
    tmp_path: Path,
    make_config,
    fake_llm_factory,
) -> None:
    # Legacy backup with old idx_app_event ('push', 't3code') and user activity titled 'Monologue'
    db_path = tmp_path / "legacy.db"
    raw = sqlite3.connect(db_path)
    raw.executescript(SCHEMA_SQL)
    raw.execute("DROP INDEX idx_app_event")
    raw.execute(
        "CREATE UNIQUE INDEX idx_app_event ON messages (connector, external_id) "
        "WHERE role = 'system' AND connector IN ('push', 't3code') AND external_id != ''"
    )
    raw.execute(
        "INSERT INTO activities (id, title, description, created_at, updated_at) "
        "VALUES (5, 'Monologue', 'Custom user note', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
    )
    raw.commit()
    raw.close()

    storage = Storage(db_path)
    await storage.open()
    try:
        # User activity #5 was NOT swallowed by default id=0
        assert await storage.get_activity(0) is not None
        assert await storage.get_activity(5) is not None

        # add_message works after _migrate_event_index and honors archived=True
        archived_msg = await storage.add_message(StoredMessage(
            mode="dialog",
            connector="fake",
            chat_id="c1",
            role="user",
            content="old archived dialog",
            archived=True,
        ))
        row = await (await storage.conn.execute("SELECT archived FROM messages WHERE id = ?", (archived_msg.id,))).fetchone()
        assert row["archived"] == 1
        assert [m.content for m in await storage.get_recent_chat("fake", "c1")] == ["old archived dialog"]

        # search_history empty query filters blank content in SQL and includes tool_name
        await storage.add_message(StoredMessage(
            mode="dialog",
            role="assistant",
            content="",
            created_at="2026-12-24T12:00:00+00:00",
        ))
        await storage.add_message(StoredMessage(
            mode="dialog",
            role="tool",
            tool_name="demo_tool",
            content="tool payload",
            created_at="2026-12-24T11:00:00+00:00",
        ))
        found = await storage.search_history("", limit=1, since="2026-12-24", include_tools=True)
        assert len(found) == 1 and found[0]["tool_name"] == "demo_tool"
    finally:
        await storage.close()

    # Scoped context counts match active activity tokens
    config = make_config()
    engine = Engine(config, llm=fake_llm_factory([]))
    await engine.storage.open()
    try:
        act = await engine.storage.create_activity("Side project", "")
        await engine.storage.add_message(StoredMessage(mode="activity", activity_id=0, role="assistant", content="in default"))
        engine.state.mode = "activity"
        engine.state.active_activity_id = act.id
        ctx = await engine.get_context_info()
        assert ctx["modes"]["activity"]["active"] == 0
        assert ctx["modes"]["activity"]["tokens"] == 0
    finally:
        await engine.stop()


async def test_eval_a08_activity_notes_create_read_react_emoji_and_timestamps(
    make_config,
    fake_llm_factory,
) -> None:
    config = make_config()
    config.agent.timezone = "Europe/Moscow"
    llm = fake_llm_factory([LLMResponse(text="- initial track")])
    engine = Engine(config, llm=llm)
    await engine.storage.open()
    try:
        react_desc = engine.builtin_tools._specs["react"].description
        assert "😂" not in react_desc

        created = json.loads(await engine.builtin_tools.execute(
            engine,
            "activity",
            {"action": "create", "title": "Vinyl", "notes_edit": "add initial track"},
        ))
        assert created["notes"] == "- initial track"
        assert len(llm.calls) == 1

        read_back = json.loads(await engine.builtin_tools.execute(
            engine,
            "activity",
            {"action": "read", "activity_id": created["id"], "notes_edit": "should not mutate"},
        ))
        assert read_back["notes"].strip() == "- initial track"
        assert len(llm.calls) == 1

        await engine.storage.add_message(StoredMessage(
            mode="activity",
            activity_id=created["id"],
            role="assistant",
            content="old reflection",
            created_at="2026-12-24T06:00:00+00:00",
        ))
        _, messages = await engine._build_context("activity", created["id"])
        assert messages[0]["content"] == "[12-24 09:00] old reflection"
    finally:
        await engine.stop()


async def test_eval_a09_background_job_final_summary_isolation_and_untrusted_system_msg(
    make_config,
    fake_connector_factory,
    fake_llm_factory,
) -> None:
    config = make_config()
    tool_steps = [
        LLMResponse(
            tool_calls=[ToolCall(id=f"c{i}", name="history", arguments={"query": "x"})],
            input_tokens=10,
            output_tokens=5,
        )
        for i in range(6)
    ]
    tool_steps.append(LLMResponse(text="Final concise research summary.", input_tokens=20, output_tokens=10))
    llm = fake_llm_factory(tool_steps)
    engine = Engine(config, llm=llm, connectors=[fake_connector_factory()])
    await engine.storage.open()
    try:
        engine.state.meditate_until = (
            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)
        ).isoformat()
        await engine.start_background(prompt="Research something", research=True)
        tasks = list(engine._background_tasks.values())
        assert tasks
        await asyncio.gather(*tasks)

        jobs = await engine.storage.list_jobs()
        assert jobs[0].status == "done"
        assert jobs[0].result == "Final concise research summary."
        assert llm.calls[-1]["tools"] is None
        assert engine.state.total_input_tokens == 80
        assert engine.state.meditate_until is None

        recent = await engine.storage.get_recent_messages(limit=5)
        assert recent[-1].role == "system"
        assert recent[-1].connector == "background"
    finally:
        await engine.stop()


async def test_eval_a10_reactions_llm_reasoning_mcp_image_bot_acl_links_and_prompts(
    tmp_path: Path,
    make_config,
    fake_connector_factory,
    fake_llm_factory,
) -> None:
    # 1. Reaction does not hijack edit_by_external_id; send_reaction survives >10 tool rows
    config = make_config()
    connector = fake_connector_factory()
    engine = Engine(config, llm=fake_llm_factory([]), connectors=[connector])
    await engine.storage.open()
    try:
        engine.state.mode = "dialog"
        engine.state.active_connector = connector.name
        engine.state.active_chat_id = "c1"
        await engine.handle_event(IncomingEvent(
            kind="message", connector="fake", chat_id="c1", message_id="m-10", text="original"
        ))
        await engine.handle_event(IncomingEvent(
            kind="reaction", connector="fake", chat_id="c1", message_id="m-10", reactions=["❤️"]
        ))
        await engine.handle_event(IncomingEvent(
            kind="edit", connector="fake", chat_id="c1", message_id="m-10", text="edited"
        ))
        orig = await engine.storage.find_by_external_id("fake", "c1", "m-10")
        assert orig is not None and orig.content == "edited"

        for i in range(12):
            await engine.storage.add_message(StoredMessage(mode="dialog", role="tool", content=f"t{i}"))
        res = await engine.send_reaction(emoji="🔥", finish_turn=True)
        assert res == "reacted 🔥"
        assert connector.reactions == [("c1", "m-10", "🔥")]
        assert engine._turn_sent_any is True
    finally:
        await engine.stop()

    # 2. OpenAI reasoning_effort="none" omitted for o3/gpt-5, preserved for gpt-5.1/gpt-6
    seen_bodies: list[dict] = []

    def mock_openai(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    for model_name, expect_none in [("o3-mini", False), ("gpt-5", False), ("gpt-5.1", True), ("gpt-6.1-terra", True)]:
        client = LLMClient(LLMConfig(provider="openai", model=model_name, reasoning="none"))
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_openai))
        await client.complete([{"role": "user", "content": "hi"}])
        await client.close()
        assert ("reasoning_effort" in seen_bodies[-1]) is expect_none

    # 3. _generate_image_mcp parses SSE with priming frames and surfaces JSON-RPC error
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nimg").decode()

    def mock_img_mcp(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body["method"]
        if method == "tools/call" and body["params"]["name"] == "generate_image":
            if body["params"]["arguments"]["prompt"] == "boom":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "error": {"message": "gpu busy"}})
            sse = f"data:\n\ndata: {json.dumps({'jsonrpc': '2.0', 'id': 1, 'result': {'structuredContent': {'uri': 'media://1'}}})}\n\n"
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse)
        if method == "resources/read":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 2, "result": {"contents": [{"blob": png_b64}]}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 3, "result": {}})

    img_client = LLMClient(LLMConfig(), image_config=ImageConfig(enabled=True, provider="mcp", mcp_url="http://127.0.0.1:5006/mcp"))
    img_client._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_img_mcp))
    try:
        assert await img_client.generate_image("cat") == b"\x89PNG\r\n\x1a\nimg"
        with pytest.raises(RuntimeError, match="gpu busy"):
            await img_client.generate_image("boom")
    finally:
        await img_client.close()

    # 4. Explicit missing config raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml", base_dir=tmp_path)

    # 5. TelegramBotConnector auto-detects first user and rejects second stranger
    bot = TelegramBotConnector(TelegramBotConfig(enabled=True))
    assert bot._is_allowed(100) is True and bot._is_primary(100) is True
    assert bot._is_allowed(200) is False and bot._is_primary(200) is False

    # 6. telegram_links preserves links after unclosed backtick / '(' in O(N) time
    plain, entities = telegram_links("don`t miss [ok](https://example.org) and [bad](foo [good](https://example.com)")
    assert [e["url"] for e in entities] == ["https://example.org", "https://example.com"]
    assert "ok" in plain and "good" in plain

    t0 = time.perf_counter()
    _, dos_entities = telegram_links("[a](" * 5000)
    assert dos_entities == []
    assert time.perf_counter() - t0 < 0.25

    # 7. PromptStore loads bundled ru locale fallback and preserves custom prompts_dir priority
    ru_prompt = PromptStore(tmp_path / "empty_prompts", locale="ru").system("Юки")
    assert "runtimeMode" in ru_prompt and "mcp_watch" in ru_prompt
    custom_dir = tmp_path / "custom_prompts"
    custom_dir.mkdir()
    (custom_dir / "system.md").write_text("Custom {name}", encoding="utf-8")
    assert PromptStore(custom_dir, locale="ru").system("Юки") == "Custom Юки"
