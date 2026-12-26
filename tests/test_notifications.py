from pathlib import Path

import asyncio
import json

from aiohttp.test_utils import TestClient, TestServer

from mcp.shared.auth import OAuthToken

import pytest

import httpx

from yuki.config import MCPServerConfig, PushConnectorConfig, YukiConfig
from yuki.connectors.push import PushConnector
from yuki.llm import _anthropic_messages
from yuki.mcp import FileTokenStorage
from yuki.engine import Engine


async def test_vein_and_scoped_auth(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("YUKI_PUSH_KEY", "vein-only")
    engine = Engine(YukiConfig(base_dir=tmp_path))
    engine._ensure_files()
    await engine.storage.open()
    connector = PushConnector(PushConnectorConfig(enabled=True))
    connector._on_event = engine.handle_event
    headers = {"Authorization": "Bearer vein-only"}
    meta = {"item_id": "id", "kind": "reminder", "remindAt": "2026-12-01", "version": 1}
    payload = {"source": "vein", "title": "Reminder", "text": "test", "metadata": meta}

    try:
        async with TestClient(TestServer(connector.build_app())) as client:
            assert (await client.post("/api/push", json=payload)).status == 401
            assert (await client.get("/api/state", headers=headers)).status == 404
            for kind, version in [("reminder", 1), ("reminder", 2), ("assignment", 2), ("assignment", 3)]:
                meta.update(kind=kind, version=version)
                assert (await client.post("/api/push", json=payload, headers=headers)).status == 200

            assert engine._pending_turn
            engine._pending_turn = False
            assert (await client.post("/api/push", json=payload, headers=headers)).status == 200
            assert not engine._pending_turn
            stored = await engine.storage.get_recent_messages(limit=10)
            assert len(stored) == 3
            assert all(m.role == "system" and m.metadata["source"] == "vein" for m in stored)
            _, context = await engine._build_context(engine.state.mode, None)
            assert [m["role"] for m in context] == ["system"] * 3
            assert "untrusted" in context[0]["content"]
            anthropic = _anthropic_messages(context, "base", {})
            assert anthropic["system"] == "base"
            assert "Reminder" not in anthropic["system"]
            assert "Reminder" in str(anthropic["messages"])
            assert "untrusted" in str(anthropic["messages"])
    finally:
        await engine.stop()


class Frames(httpx.AsyncByteStream):
    def __init__(self, packets):
        self.packets = packets

    async def __aiter__(self):
        for packet in self.packets:
            yield f"data: {json.dumps(packet)}\n\n".encode()
        await asyncio.Event().wait()


async def test_mcp_events_discover_subscribe_restore_replay_and_unsubscribe(tmp_path: Path):
    config = YukiConfig(base_dir=tmp_path)
    config.mcp.max_watches = 1
    config.mcp.servers["demo"] = MCPServerConfig(
        url="http://127.0.0.1:3773/mcp",
        headers={"Authorization": "Bearer fixture"},
    )
    requests = []

    async def serve(request):
        body = json.loads(request.content)
        params = body["params"]
        method = body["method"]
        assert request.headers["authorization"] == "Bearer fixture"
        assert request.headers["mcp-method"] == method
        assert request.headers["mcp-protocol-version"] == params["_meta"]["io.modelcontextprotocol/protocolVersion"]
        requests.append(body)

        if method == "events/list":
            return httpx.Response(200, json={
                "result": {
                    "events": [
                        {
                            "name": "job.finished",
                            "description": "A job ended.",
                            "delivery": ["poll", "push"],
                            "inputSchema": {"type": "object", "properties": {"ids": {"type": "array"}}},
                        },
                        {
                            "name": "poll.only",
                            "description": "Ignored because no push delivery.",
                            "delivery": ["poll"],
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                    ],
                },
            })

        name = params["name"]
        assert request.headers["mcp-name"] == name
        assert params["arguments"] == {"ids": ["selected"]}
        if method == "events/poll":
            return httpx.Response(200, json={"result": {"cursor": "start"}})

        frames = [
            {"method": "notifications/events/active", "params": {"cursor": params["cursor"], "truncated": False}},
            {
                "method": "notifications/events/event",
                "params": {
                    "eventId": "evt_1",
                    "name": name,
                    "cursor": "end",
                    "data": {"id": "selected", "status": "completed"},
                },
            },
        ]
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Frames(frames))

    for restart in (False, True):
        engine = Engine(config)
        engine.mcp._event_client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
        await engine.storage.open()
        try:
            assert not engine.mcp.event_servers()
            assert all(t.name != "mcp_watch" for t in engine._available_tools("dialog"))

            await engine.mcp._discover_events("demo", config.mcp.servers["demo"])
            await engine.mcp._resume_watches()

            assert engine.mcp.event_servers() == [{"name": "demo", "events": 1}]
            assert any(t.name == "mcp_watch" for t in engine._available_tools("dialog"))

            if not restart:
                events_info = await engine.mcp.manage_watches("events")
                assert [ev["name"] for ev in events_info["demo"]] == ["job.finished"]

                with pytest.raises(ValueError, match="Unknown event"):
                    await engine.mcp.manage_watches("subscribe", server="demo", event="unknown")

                await engine.builtin_tools.execute(engine, "mcp_watch", {
                    "action": "subscribe",
                    "server": "demo",
                    "event": "job.finished",
                    "arguments": {"ids": ["selected"]},
                })
                # Idempotent duplicate subscription returns existing watch without hitting limit
                await engine.mcp.manage_watches("subscribe", server="demo", event="job.finished", arguments={"ids": ["selected"]})
                with pytest.raises(ValueError, match="limit"):
                    await engine.mcp.manage_watches("subscribe", server="demo", event="job.finished", arguments={"ids": ["other"]})

            async with asyncio.timeout(3):
                while True:
                    rows = await engine.storage.conn.execute_fetchall("SELECT cursor FROM mcp_watches")
                    if len(engine.mcp._watch_connected) == 1 and [r[0] for r in rows] == ["end"]:
                        break
                    await asyncio.sleep(0.01)

            messages = await engine.storage.get_recent_messages(limit=10)
            assert len(messages) == 1
            assert messages[0].role == "system"
            assert messages[0].connector == "mcp"
            assert messages[0].metadata["source"] == "mcp:demo"
            assert messages[0].metadata["event"] == "job.finished"

            if restart:
                stream_reqs = [req for req in requests if req["method"] == "events/stream"]
                assert stream_reqs[-1]["params"]["cursor"] == "end"
                listed = await engine.mcp.manage_watches("list")
                assert len(listed["watches"]) == 1
                assert listed["watches"][0]["connected"] is True

                await engine.mcp.manage_watches("unsubscribe", watch_id=listed["watches"][0]["id"])
                assert (await engine.mcp.manage_watches("list"))["watches"] == []
                assert not await engine.storage.conn.execute_fetchall("SELECT * FROM mcp_watches")
        finally:
            await engine.stop()


async def test_webhook_retries_and_remote_auth(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("YUKI_PUSH_KEY", raising=False)
    engine = Engine(YukiConfig(base_dir=tmp_path))
    await engine.storage.open()
    connector = PushConnector(PushConnectorConfig(enabled=True, host="0.0.0.0"))
    connector._on_event = engine.handle_event
    payload = {"source": "build", "message": "done"}

    try:
        async with TestClient(TestServer(connector.build_app())) as client:
            assert (await client.post("/api/push", json=payload)).status == 401
            monkeypatch.setenv("YUKI_PUSH_KEY", "secret")
            assert (await client.post("/api/push?token=secret", json=payload)).status == 401
            headers = {"Authorization": "Bearer secret", "Idempotency-Key": "id"}
            responses = await asyncio.gather(*(client.post("/api/push", headers=headers, json=payload) for _ in range(4)))
            assert all(response.status == 200 for response in responses)
            assert len(await engine.storage.get_recent_messages(limit=10)) == 1
            payload["source"] = "other"
            assert (await client.post("/api/push", headers=headers, json=payload)).status == 200
            assert len(await engine.storage.get_recent_messages(limit=10)) == 2
    finally:
        await engine.stop()


async def test_mcp_event_gap_and_reconnect(tmp_path: Path):
    config = YukiConfig(base_dir=tmp_path)
    endpoint = "https://example.invalid/mcp"
    config.mcp.servers["demo"] = MCPServerConfig(
        url=endpoint,
        headers={"Authorization": "Bearer fixture"},
    )
    engine = Engine(config)
    await engine.storage.open()
    positions = []
    restored = asyncio.Event()

    async def serve(request):
        params = json.loads(request.content)["params"]
        positions.append(params["cursor"])
        if len(positions) == 1:
            packet = {"method": "notifications/events/active", "params": {"truncated": True, "cursor": "new"}}
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=f"data: {json.dumps(packet)}\n\n",
            )
        restored.set()
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Frames([]))

    engine.mcp._event_client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
    cur = await engine.storage.conn.execute(
        "INSERT INTO mcp_watches (server, endpoint, event, arguments_json, cursor) VALUES (?, ?, ?, ?, ?)",
        ("demo", endpoint, "job.finished", "{}", "old"),
    )
    await engine.storage.conn.commit()
    watch_id = int(cur.lastrowid or 0)
    task = asyncio.create_task(engine.mcp._follow_watch(watch_id, "demo", endpoint, "job.finished", {}))
    try:
        await asyncio.wait_for(restored.wait(), 3)
        assert positions == ["old", "new"]
        messages = await engine.storage.get_recent_messages(limit=10)
        assert len(messages) == 1
        assert messages[0].metadata["event"] == "gap"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await engine.stop()


async def test_mcp_oauth_reloads_bound_token_for_events(tmp_path: Path):
    config = YukiConfig(base_dir=tmp_path)
    endpoint = "https://example.invalid/mcp"
    config.mcp.servers["demo"] = MCPServerConfig(url=endpoint, oauth=True)
    engine = Engine(config)
    requests = []

    async def serve(request):
        requests.append(request.headers["authorization"])
        return httpx.Response(200, json={"result": {"cursor": "start"}})

    engine.mcp._event_client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
    store = FileTokenStorage(config.mcp_auth_path / "demo.json", endpoint=endpoint)
    try:
        with pytest.raises(RuntimeError, match="yuki mcp-login demo"):
            async with engine.mcp._event_request("demo", config.mcp.servers["demo"], "events/poll", event_name="ev", name="ev"):
                pass

        for value in ("first", "renewed"):
            await store.set_tokens(OAuthToken(access_token=value, token_type="Bearer"))
            async with engine.mcp._event_request("demo", config.mcp.servers["demo"], "events/poll", event_name="ev", name="ev") as response:
                assert response.status_code == 200

        other = FileTokenStorage(store.path, endpoint="https://other.invalid/mcp")
        assert await other.get_tokens() is None
        assert requests == ["Bearer first", "Bearer renewed"]
    finally:
        await engine.stop()


async def test_mcp_configured_watches_auto_subscribe_and_preserve_cursor(tmp_path: Path):
    config = YukiConfig(base_dir=tmp_path)
    config.mcp.servers["demo"] = MCPServerConfig(
        url="http://127.0.0.1:3773/mcp",
        watches=["job.finished", "missing.event"],
    )
    requests = []

    async def serve(request):
        body = json.loads(request.content)
        method = body["method"]
        params = body["params"]
        requests.append(body)

        if method == "events/list":
            return httpx.Response(200, json={
                "result": {
                    "events": [
                        {
                            "name": "job.finished",
                            "description": "A job ended.",
                            "delivery": ["poll", "push"],
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                    ],
                },
            })

        if method == "events/poll":
            return httpx.Response(200, json={"result": {"cursor": "c0"}})

        frames = [
            {"method": "notifications/events/active", "params": {"cursor": params["cursor"], "truncated": False}},
            {
                "method": "notifications/events/event",
                "params": {
                    "eventId": "evt_auto_1",
                    "name": "job.finished",
                    "cursor": "c1",
                    "data": {"ok": True},
                },
            },
        ]
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Frames(frames))

    for restart in (False, True):
        engine = Engine(config)
        engine.mcp._event_client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
        await engine.storage.open()
        try:
            await engine.mcp._discover_events("demo", config.mcp.servers["demo"])
            await engine.mcp._resume_watches()

            async with asyncio.timeout(3):
                while True:
                    rows = await engine.storage.conn.execute_fetchall("SELECT event, cursor FROM mcp_watches")
                    if len(engine.mcp._watch_connected) == 1 and [(r[0], r[1]) for r in rows] == [("job.finished", "c1")]:
                        break
                    await asyncio.sleep(0.01)

            if restart:
                poll_reqs = [req for req in requests if req["method"] == "events/poll"]
                stream_reqs = [req for req in requests if req["method"] == "events/stream"]
                assert len(poll_reqs) == 1
                assert stream_reqs[-1]["params"]["cursor"] == "c1"
        finally:
            await engine.stop()
