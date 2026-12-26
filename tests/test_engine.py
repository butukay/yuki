"""Core tests for Yuki v2 Engine, Storage, splitting, presence, typing hold and modes."""

from pathlib import Path

import datetime
import asyncio

from yuki.models import ConnectorCapabilities, IncomingEvent, StoredMessage, LLMResponse, ToolCall
from yuki.engine import Engine, split_messages
from yuki.connectors.base import Connector
from yuki.config import YukiConfig


class FakeConnector(Connector):
    name = "fake"
    capabilities = ConnectorCapabilities(
        typing=True, presence=True, read_receipts=True, reactions=True, edits=True, deletes=True,
    )

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str | None]] = []
        self.typing_events: list[tuple[str, bool]] = []
        self.online_events: list[bool] = []
        self.read_events: list[str] = []
        self.timeline: list[str] = []
        self.reactions: list[tuple[str, str, str]] = []
        self.updates: list[tuple[str, dict]] = []
        self.on_event = None
        self._counter = 0

    async def start(self, on_event) -> None:
        self.on_event = on_event

    async def send_text(self, chat_id: str, text: str, *, reply_to: str | None = None) -> str | None:
        self._counter += 1
        self.sent.append((chat_id, text, reply_to))
        self.timeline.append(f"send:{text}")
        return f"ext-{self._counter}"

    async def set_typing(self, chat_id: str, active: bool, *, action: str = "typing") -> None:
        self.typing_events.append((chat_id, active))
        if active:
            self.timeline.append(f"typing:{action}")

    async def set_online(self, online: bool) -> None:
        self.online_events.append(online)
        self.timeline.append("online" if online else "offline")

    async def mark_read(self, chat_id: str, message_id: str | None = None) -> None:
        self.read_events.append(chat_id)
        self.timeline.append("read")

    async def send_reaction(self, chat_id: str, message_id: str, emoji: str) -> None:
        self.reactions.append((chat_id, message_id, emoji))

    async def notify_update(self, event_type: str, payload: dict) -> None:
        self.updates.append((event_type, payload))


class FakeLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def complete(self, messages, *, tools=None, system="", temperature=None, max_tokens=None) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools, "system": system})
        if self.responses:
            return self.responses.pop(0)
        return LLMResponse(text="")

    async def close(self) -> None:
        pass


def _make_config(tmp_path: Path) -> YukiConfig:
    config = YukiConfig(base_dir=tmp_path)
    config.agent.data_dir = str(tmp_path / "data")
    config.agent.soul_file = str(tmp_path / "data" / "SOUL.md")
    config.agent.memory_file = str(tmp_path / "data" / "MEMORY.md")
    config.runtime.message_debounce_seconds = 0.02
    config.runtime.typing_hold_seconds = 0.15
    config.runtime.split_delay_min_seconds = 0.01
    config.runtime.split_delay_max_seconds = 0.02
    config.runtime.activity_interval_seconds = 60.0
    return config


def test_split_messages_preserves_code_blocks() -> None:
    text = "Hey there!\n\nLook at this snippet:\n\n```python\ndef hi():\n\n    return 1\n```\n\nPretty neat, right?"
    parts = split_messages(text)
    assert parts == [
        "Hey there!",
        "Look at this snippet:",
        "```python\ndef hi():\n\n    return 1\n```",
        "Pretty neat, right?",
    ]


def test_normalize_tool_order_handles_interleaved_and_orphan_messages() -> None:
    from yuki.engine import _normalize_tool_order

    raw = [
        {"role": "user", "content": "send a photo"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "send_image", "arguments": {}}]},
        {"role": "assistant", "content": "here you go"},
        {"role": "tool", "tool_call_id": "c1", "name": "send_image", "content": "image sent"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c_orphan", "name": "x", "arguments": {}}]},
        {"role": "user", "content": "next"},
    ]
    clean = _normalize_tool_order(raw)
    assert [m["role"] for m in clean] == ["user", "assistant", "tool", "assistant", "user"]
    assert clean[2]["tool_call_id"] == "c1"


async def test_dialog_split_delivery_presence_and_typing(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    connector = FakeConnector()
    llm = FakeLLM([LLMResponse(text="Hey!\n\nHow is your day going?", input_tokens=50, output_tokens=15)])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            sender_id="user-1",
            message_id="m-1",
            text="hi yuki",
        ))
        await asyncio.sleep(0.25)

        assert engine.state.mode == "dialog"
        assert [text for _, text, _ in connector.sent] == ["Hey!", "How is your day going?"]
        assert connector.read_events == ["chat-1"]
        assert connector.timeline.index("online") < connector.timeline.index("read") < connector.timeline.index("typing:typing")
        assert True in connector.online_events
        assert engine.state.online is True
        assert ("chat-1", True) in connector.typing_events
        assert connector.typing_events[-1] == ("chat-1", False)
    finally:
        await engine.stop()

    assert connector.online_events[-1] is False


async def test_typing_hold_delays_reply_until_user_finishes(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.runtime.typing_hold_seconds = 0.25
    connector = FakeConnector()
    llm = FakeLLM([LLMResponse(text="Got both!")])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-1",
            text="first part",
        ))
        await engine.handle_event(IncomingEvent(
            kind="typing",
            connector="fake",
            chat_id="chat-1",
            typing_active=True,
        ))
        await asyncio.sleep(0.1)
        assert connector.sent == []

        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-2",
            text="second part",
        ))
        await asyncio.sleep(0.2)
        assert [text for _, text, _ in connector.sent] == ["Got both!"]
    finally:
        await engine.stop()


async def test_no_reply_turns_offline_and_switches_to_activity(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    connector = FakeConnector()
    llm = FakeLLM([
        LLMResponse(
            tool_calls=[ToolCall(id="call-1", name="no_reply", arguments={"switch_to_activity": True})],
        ),
    ])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        default_id = await engine.storage.get_default_activity_id()
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-1",
            text="ok gn",
        ))
        await asyncio.sleep(0.2)
        assert connector.sent == []
        assert engine.state.mode == "activity"
        assert engine.state.active_activity_id == default_id
        assert engine.state.online is False
    finally:
        await engine.stop()


async def test_edit_delete_and_fts_search(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    connector = FakeConnector()
    llm = FakeLLM([])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-42",
            text="original astronomy question",
        ))
        found = await engine.storage.search_history("astronomy")
        assert len(found) == 1

        await engine.handle_event(IncomingEvent(
            kind="edit",
            connector="fake",
            chat_id="chat-1",
            message_id="m-42",
            text="edited astrophysics question",
        ))
        assert await engine.storage.search_history("astrophysics")

        await engine.handle_event(IncomingEvent(
            kind="delete",
            connector="fake",
            chat_id="chat-1",
            message_id="m-42",
        ))
        assert await engine.storage.search_history("astrophysics") == []
    finally:
        await engine.stop()


def test_locales_resolution_en_and_ru() -> None:
    repo_root = Path(__file__).resolve().parent.parent

    en_cfg = YukiConfig(base_dir=repo_root)
    en_cfg.agent.locale = "en"
    assert en_cfg.prompts_path == repo_root / "locales" / "en" / "prompts"
    assert "autonomous agent" in (en_cfg.prompts_path / "system.md").read_text(encoding="utf-8")

    ru_cfg = YukiConfig(base_dir=repo_root)
    ru_cfg.agent.locale = "ru"
    assert ru_cfg.prompts_path == repo_root / "locales" / "ru" / "prompts"
    assert "автономный агент" in (ru_cfg.prompts_path / "system.md").read_text(encoding="utf-8")

    fallback_cfg = YukiConfig(base_dir=repo_root)
    fallback_cfg.agent.locale = "nonexistent"
    assert fallback_cfg.prompts_path == repo_root / "locales" / "en" / "prompts"


async def test_deferred_mcp_loads_on_demand(tmp_path: Path) -> None:
    from yuki.config import MCPConfig, MCPServerConfig
    from yuki.models import ToolSpec
    from yuki.mcp import MCPManager

    config = _make_config(tmp_path)
    config.mcp = MCPConfig(servers={
        "ozon": MCPServerConfig(url="http://127.0.0.1:3333/mcp", defer=True),
        "vein": MCPServerConfig(url="http://127.0.0.1:18765/mcp", defer=False),
    })

    mcp = MCPManager(config.mcp)
    mcp._sessions["ozon"] = object()
    mcp._sessions["vein"] = object()
    mcp._tools["ozon__search"] = (ToolSpec(name="ozon__search", description="Search Ozon", source="mcp:ozon"), "ozon", "search")
    mcp._tools["vein__agenda"] = (ToolSpec(name="vein__agenda", description="Agenda", source="mcp:vein"), "vein", "agenda")

    engine = Engine(config, llm=FakeLLM([]), mcp=mcp, connectors=[FakeConnector()])
    await engine.storage.open()
    try:
        initial = {t.name for t in engine._available_tools("dialog")}
        assert "vein__agenda" in initial
        assert "ozon__search" not in initial
        assert "load_mcp" in initial

        res = await engine.load_mcp(server="ozon")
        assert "ozon__search" in res

        after = {t.name for t in engine._available_tools("dialog")}
        assert "ozon__search" in after
        assert "load_mcp" not in after

        await engine.switch_mode("activity")
        reset = {t.name for t in engine._available_tools("activity")}
        assert "ozon__search" not in reset
        assert "load_mcp" in reset
    finally:
        await engine.storage.close()


async def test_typing_interrupts_inflight_generation_and_resumes_after_typing_ends(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.runtime.typing_hold_seconds = 0.25
    connector = FakeConnector()
    started = asyncio.Event()

    class SlowLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, messages, *, tools=None, system="", temperature=None, max_tokens=None) -> LLMResponse:
            self.calls += 1
            started.set()
            if self.calls == 1:
                await asyncio.sleep(0.3)
                return LLMResponse(text="Too early")
            return LLMResponse(text="Waited for you!")

        async def close(self) -> None:
            pass

    llm = SlowLLM()
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-1",
            text="wait for me",
        ))
        await asyncio.wait_for(started.wait(), timeout=1.0)

        # User starts typing while LLM is mid-generation
        await engine.handle_event(IncomingEvent(
            kind="typing",
            connector="fake",
            chat_id="chat-1",
            typing_active=True,
        ))
        await asyncio.sleep(0.12)
        assert connector.sent == []

        # User stops typing without sending a second message -> engine still replies once hold ends
        await engine.handle_event(IncomingEvent(
            kind="typing",
            connector="fake",
            chat_id="chat-1",
            typing_active=False,
        ))
        await asyncio.sleep(0.2)
        assert [text for _, text, _ in connector.sent] == ["Waited for you!"]
    finally:
        await engine.stop()


async def test_typing_halts_remaining_split_messages(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.runtime.split_delay_min_seconds = 0.2
    config.runtime.split_delay_max_seconds = 0.25
    connector = FakeConnector()
    llm = FakeLLM([LLMResponse(text="First sentence.\n\nSecond sentence.\n\nThird sentence.")])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-1",
            text="hey",
        ))
        # Wait until the first chunk is sent, then start typing during the inter-chunk delay
        deadline = asyncio.get_running_loop().time() + 1.0
        while not connector.sent and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)

        assert [text for _, text, _ in connector.sent] == ["First sentence."]

        await engine.handle_event(IncomingEvent(
            kind="typing",
            connector="fake",
            chat_id="chat-1",
            typing_active=True,
        ))
        await asyncio.sleep(0.35)
        # Remaining chunks must not be sent while the user is typing
        assert [text for _, text, _ in connector.sent] == ["First sentence."]
    finally:
        await engine.stop()


async def test_send_image_with_caption_ends_dialog_turn_without_duplicate_text(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.image.enabled = True
    connector = FakeConnector()
    connector.capabilities.media = True
    media_sent: list[tuple[str, Path, str]] = []

    async def _send_media(chat_id: str, path: Path, *, caption: str = "", reply_to: str | None = None) -> str:
        media_sent.append((chat_id, path, caption))
        return "img-1"

    connector.send_media = _send_media

    class ImageLLM(FakeLLM):
        async def generate_image(self, prompt: str, *, references=None) -> bytes:
            return b"\x89PNG\r\n\x1a\nfake"

    llm = ImageLLM([
        LLMResponse(tool_calls=[
            ToolCall(id="c-img", name="send_image", arguments={"prompt": "cozy morning", "caption": "держи уюта)"}),
        ]),
        LLMResponse(text="держи уюта)"),  # Must NOT be called or sent!
    ])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-1",
            text="скинь фотку",
        ))
        await asyncio.sleep(0.25)

        assert len(media_sent) == 1
        assert media_sent[0][2] == "держи уюта)"
        assert connector.sent == []
        assert len(llm.calls) == 1
        assert engine.state.online is True
    finally:
        await engine.stop()


async def test_activity_sees_local_chat_history_and_current_soul(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.agent.timezone = "Europe/Moscow"
    engine = Engine(config, llm=FakeLLM([]))
    engine._ensure_files()
    engine.write_file("soul", "Share your discoveries.")
    engine.state.active_connector = "fake"
    engine.state.active_chat_id = "primary"
    engine.state.last_user_message_at = "2026-12-24T11:31:00+00:00"
    engine.state.last_agent_message_at = "2026-12-24T11:35:00+00:00"
    await engine.storage.open()
    try:
        await engine.storage.add_message(StoredMessage(
            connector="fake", chat_id="primary", role="user", content="my project",
            created_at=engine.state.last_user_message_at, archived=True,
        ))
        await engine.storage.add_message(StoredMessage(
            connector="fake", chat_id="primary", role="assistant", content="how did it go?",
            created_at=engine.state.last_agent_message_at,
        ))
        await engine.storage.add_message(StoredMessage(connector="fake", chat_id="other", content="unrelated"))
        for i in range(10):
            await engine.storage.add_message(StoredMessage(
                role="tool", connector="fake", chat_id="primary", content=f"tool output {i}",
            ))

        system, messages = await engine._build_context("activity", 0, heartbeat=True)
        assert "Share your discoveries." in system
        assert "Last incoming message: 2026-12-24 14:31 MSK" in system
        assert "Last outgoing message: 2026-12-24 14:35 MSK" in system
        assert messages[0]["content"].splitlines()[1:] == [
            "[12-24 14:31] user: my project",
            "[12-24 14:35] assistant: how did it go?",
        ]
        assert messages[-1]["content"] == "[activity tick]"
        engine.write_file("soul", "I like quiet evenings.")
        system, _ = await engine._build_context("activity", 0)
        assert "I like quiet evenings." in system
    finally:
        await engine.storage.close()


async def test_activity_chooses_when_to_sleep_and_reach_out(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    connector = FakeConnector()
    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="pause", name="meditate", arguments={"minutes": 87})]),
        LLMResponse(tool_calls=[ToolCall(id="send", name="send_message", arguments={"text": "a thought"})]),
        LLMResponse(tool_calls=[ToolCall(id="rest", name="meditate", arguments={"minutes": 13})]),
    ])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.storage.open()
    try:
        now = datetime.datetime.now(datetime.timezone.utc)
        engine.state.active_connector = connector.name
        engine.state.active_chat_id = "primary"
        engine.state.last_user_message_at = (now - datetime.timedelta(hours=5)).isoformat()
        engine._last_activity_tick -= config.runtime.activity_interval_seconds
        await engine._tick()
        await engine._turn_task
        assert {"meditate", "send_message"} <= {tool.name for tool in llm.calls[0]["tools"]}
        assert datetime.datetime.fromisoformat(engine.state.meditate_until) >= now + datetime.timedelta(minutes=87)
        engine._last_activity_tick -= config.runtime.activity_interval_seconds
        await engine._tick()
        assert len(llm.calls) == 1
        assert not connector.sent

        engine.state.meditate_until = (now - datetime.timedelta(seconds=1)).isoformat()
        await engine._tick()
        await engine._turn_task
        assert [(chat, text) for chat, text, _ in connector.sent] == [("primary", "a thought")]
        request, result, wake = llm.calls[1]["messages"][-3:]
        assert request["tool_calls"][0]["name"] == "meditate"
        assert request["tool_calls"][0]["id"] == result["tool_call_id"] == "pause"
        assert result["content"].endswith("] resting for 87 minutes")
        assert wake["content"].endswith("] [pause ended]")
        assert "Last outgoing message" in llm.calls[2]["system"]
        assert "a thought" in llm.calls[2]["messages"][0]["content"]
        assert datetime.datetime.fromisoformat(engine.state.meditate_until) < now + datetime.timedelta(minutes=14)
        history = await engine.storage.get_recent_messages(mode="activity")
        assert any(item.content == "resting for 87 minutes" for item in history)
    finally:
        await engine.storage.close()


async def test_dialog_idle_compacts_history_and_returns_to_activity(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.runtime.dialog_idle_minutes = 0.001
    connector = FakeConnector()
    llm = FakeLLM([
        LLMResponse(text="Morning chat summary."),
    ])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        default_id = await engine.storage.get_default_activity_id()
        old_ts = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=20)).isoformat()
        for idx in range(10):
            await engine.storage.add_message(StoredMessage(
                mode="dialog",
                connector="fake",
                chat_id="chat-1",
                role="user" if idx % 2 == 0 else "assistant",
                content=f"message {idx}",
                created_at=old_ts,
            ))

        engine.state.mode = "dialog"
        engine.state.active_activity_id = None
        engine.state.paused_activity_id = None
        engine.state.last_user_message_at = old_ts
        engine.state.last_agent_message_at = old_ts
        await engine.storage.save_state(engine.state)

        await engine._tick()
        assert engine._turn_task is not None
        await engine._turn_task
        assert engine.state.mode == "activity"
        assert engine.state.active_activity_id == default_id
        assert engine.state.online is False

        summaries = await engine.storage.get_recent_summaries()
        assert len(summaries) == 1
        assert summaries[0].text == "Morning chat summary."

        remaining = await engine.storage.get_active_messages("dialog")
        assert len(remaining) == 6
    finally:
        await engine.stop()


async def test_react_with_finish_turn_reacts_without_text_reply(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    connector = FakeConnector()
    llm = FakeLLM([
        LLMResponse(tool_calls=[
            ToolCall(id="c-r", name="react", arguments={"emoji": "❤️", "finish_turn": True}),
        ]),
        LLMResponse(text="should not be sent"),
    ])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-99",
            text="спокойной ночи",
        ))
        await asyncio.sleep(0.25)

        assert connector.reactions == [("chat-1", "m-99", "❤️")]
        assert connector.sent == []
        assert len(llm.calls) == 1
    finally:
        await engine.stop()


async def test_online_agent_marks_incoming_read_immediately_while_user_keeps_typing(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.runtime.typing_hold_seconds = 0.25
    connector = FakeConnector()
    llm = FakeLLM([LLMResponse(text="Got both!")])
    engine = Engine(config, llm=llm, connectors=[connector])
    await engine.start()

    try:
        engine.state.mode = "dialog"
        engine.state.online = True

        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-1",
            text="first part",
        ))
        await engine.handle_event(IncomingEvent(
            kind="typing",
            connector="fake",
            chat_id="chat-1",
            typing_active=True,
        ))
        await asyncio.sleep(0.05)

        # Already marked read while online, even though reply waits for typing to finish
        assert connector.read_events == ["chat-1"]
        assert connector.sent == []
    finally:
        await engine.stop()


async def test_last_tool_result_gets_a_reply_without_more_tools(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.runtime.max_tool_iterations = 8
    connector = FakeConnector()
    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id=f"call-{i}", name="load_mcp", arguments={"server": "missing"})])
        for i in range(8)
    ] + [LLMResponse(text="Finished checking.")])
    engine = Engine(config, llm=llm, connectors=[connector])
    engine._ensure_files()
    await engine.storage.open()
    try:
        await engine.handle_event(IncomingEvent(kind="message", connector="fake", chat_id="1", text="Done?"))
        await engine._run_turn(engine._input_revision)
        assert len(llm.calls) == 9
        assert llm.calls[-1]["tools"] is None
        assert llm.calls[-1]["messages"][-1]["tool_call_id"] == "call-7"
        assert connector.sent == [("1", "Finished checking.", None)]
    finally:
        await engine.stop()


async def test_monologue_migration_preserves_messages_summaries_and_state(tmp_path: Path) -> None:
    import sqlite3
    import json

    from yuki.storage import SCHEMA_SQL, Storage

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.execute(
        "INSERT INTO activities (id, title, description, created_at, updated_at) VALUES (1, 'Music shelf', 'Collect tracks', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
    )
    conn.execute(
        """
        INSERT INTO messages (mode, activity_id, connector, chat_id, external_id, role, content, created_at)
        VALUES ('monologue', NULL, 'system', '', '', 'assistant', 'Private monologue reflection', '2026-01-01T01:00:00+00:00')
        """
    )
    conn.execute(
        """
        INSERT INTO messages (mode, activity_id, connector, chat_id, external_id, role, content, created_at)
        VALUES ('dialog', NULL, 'telegram_user', '1', 'm1', 'user', 'Hello dialog', '2026-01-01T02:00:00+00:00')
        """
    )
    conn.execute(
        """
        INSERT INTO summaries (mode, activity_id, text, started_at, ended_at, created_at)
        VALUES ('monologue', NULL, 'Old monologue summary', '2026-01-01T00:00:00+00:00', '2026-01-01T01:00:00+00:00', '2026-01-01T01:00:00+00:00')
        """
    )
    conn.execute(
        "INSERT INTO kv_state (key, value) VALUES ('engine_state', ?)",
        (json.dumps({"mode": "monologue", "active_activity_id": None, "paused_activity_id": None}),),
    )
    conn.commit()
    conn.close()

    storage = Storage(db_path)
    await storage.open()
    try:
        default_id = await storage.get_default_activity_id()
        assert default_id == 0
        default_activity = await storage.get_activity(default_id)
        assert default_activity is not None
        assert default_activity.title == "Monologue"

        state = await storage.load_state()
        assert state.mode == "activity"
        assert state.active_activity_id == default_id

        migrated_msgs = await storage.get_active_messages("activity", activity_id=default_id)
        assert [m.content for m in migrated_msgs] == ["Private monologue reflection"]
        assert all(m.mode == "activity" and m.activity_id == default_id for m in migrated_msgs)

        dialog_msgs = await storage.get_active_messages("dialog")
        assert [m.content for m in dialog_msgs] == ["Hello dialog"]

        summaries = await storage.get_recent_summaries()
        assert len(summaries) == 1
        assert summaries[0].mode == "activity"
        assert summaries[0].activity_id == default_id
        assert summaries[0].text == "Old monologue summary"

        # FTS5 search still finds migrated entries
        assert await storage.search_history("reflection")
        assert await storage.search_history("summary")

        # Renaming Monologue and reopening must not create a duplicate
        await storage.update_activity(default_id, title="Personal Journal")
    finally:
        await storage.close()

    await storage.open()
    try:
        assert await storage.get_default_activity_id() == 0
        activities = await storage.list_activities()
        assert len(activities) == 2
        assert activities[0].id == 0
        assert {a.title for a in activities} == {"Music shelf", "Personal Journal"}
    finally:
        await storage.close()


async def test_dialog_idle_returns_to_default_monologue_and_direct_activity_switches(tmp_path: Path) -> None:
    import datetime

    config = _make_config(tmp_path)
    config.runtime.dialog_idle_minutes = 0.001
    connector = FakeConnector()
    engine = Engine(config, llm=FakeLLM([LLMResponse(text="Hi back")]), connectors=[connector])
    await engine.start()

    try:
        default_id = await engine.storage.get_default_activity_id()
        assert engine.state.mode == "activity"
        assert engine.state.active_activity_id == default_id

        listed = await engine.list_activities_with_notes()
        assert listed[0]["id"] == default_id
        assert listed[0]["default"] is True

        music = await engine.storage.create_activity("Music shelf", "Collect tracks")
        res = await engine.switch_mode("activity", activity_id=music.id)
        assert res == f"switched to activity #{music.id}"
        assert engine.state.active_activity_id == music.id
        assert engine.state.paused_activity_id is None

        # Incoming message pauses non-default activity and enters dialog
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-1",
            text="hey",
        ))
        assert engine.state.mode == "dialog"
        assert engine.state.active_activity_id is None
        assert engine.state.paused_activity_id == music.id

        # Idle timeout always returns to the default Monologue activity, keeping paused_activity_id visible
        old_ts = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=20)).isoformat()
        engine._pending_turn = False
        engine.state.last_user_message_at = old_ts
        engine.state.last_agent_message_at = old_ts
        await engine._tick()
        assert engine._turn_task is not None
        await engine._turn_task
        assert engine.state.mode == "activity"
        assert engine.state.active_activity_id == default_id
        assert engine.state.paused_activity_id == music.id

        # Inside Monologue, context shows both default marker and the paused activity
        system_prompt, _ = await engine._build_context("activity", default_id)
        assert f"Active activity #{default_id}: Monologue (default)" in system_prompt
        assert f"Paused activity: #{music.id} Music shelf" in system_prompt

        # From Monologue, Yuki can switch to another activity
        await engine.switch_mode("activity", activity_id=music.id)
        assert engine.state.active_activity_id == music.id
        assert engine.state.paused_activity_id is None

        # Switching back to default Monologue (without activity_id) remembers Music shelf as paused
        await engine.switch_mode("activity")
        assert engine.state.active_activity_id == default_id
        assert engine.state.paused_activity_id == music.id

        # Incoming message while in Monologue does not overwrite paused_activity_id with Monologue
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="fake",
            chat_id="chat-1",
            message_id="m-2",
            text="ping",
        ))
        assert engine.state.mode == "dialog"
        assert engine.state.paused_activity_id == music.id

        # From dialog, Yuki can switch directly to another activity
        await engine.switch_mode("activity", activity_id=music.id)
        assert engine.state.mode == "activity"
        assert engine.state.active_activity_id == music.id
        assert engine.state.paused_activity_id is None

        # Invalid activity_id fails without altering state
        err = await engine.switch_mode("activity", activity_id=999)
        assert "not found" in err
        assert engine.state.active_activity_id == music.id
    finally:
        await engine.stop()


def test_legacy_config_compat_for_monologue_settings() -> None:
    from yuki.config import MCPServerConfig, RuntimeConfig

    runtime = RuntimeConfig(monologue_interval_seconds=42.0)
    assert runtime.activity_interval_seconds == 42.0

    server_all = MCPServerConfig(url="http://127.0.0.1:1/mcp", modes=["dialog", "monologue", "activity"])
    assert server_all.modes == ["dialog", "activity"]

    server_mono = MCPServerConfig(url="http://127.0.0.1:1/mcp", modes=["monologue"])
    assert server_mono.modes == ["activity"]


async def test_monologue_migration_keeps_dialog_state_and_context_info(tmp_path: Path) -> None:
    import sqlite3
    import json

    from yuki.storage import SCHEMA_SQL

    config = _make_config(tmp_path)
    config.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.db_path)
    conn.executescript(SCHEMA_SQL)
    conn.execute(
        "INSERT INTO activities (id, title, description, created_at, updated_at) VALUES (1, 'Music', '', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
    )
    conn.execute(
        """
        INSERT INTO messages (mode, activity_id, connector, chat_id, external_id, role, content, created_at)
        VALUES ('monologue', NULL, 'system', '', '', 'assistant', 'Saved monologue note', '2026-01-01T01:00:00+00:00')
        """
    )
    conn.execute(
        "INSERT INTO kv_state (key, value) VALUES ('engine_state', ?)",
        (json.dumps({"mode": "dialog", "active_activity_id": None, "paused_activity_id": None}),),
    )
    conn.commit()
    conn.close()

    engine = Engine(config, llm=FakeLLM([]), connectors=[FakeConnector()])
    await engine.start()
    try:
        assert engine.state.mode == "dialog"
        assert engine.state.active_activity_id is None

        default_id = await engine.storage.get_default_activity_id()
        assert default_id == 0
        migrated = await engine.storage.get_active_messages("activity", activity_id=default_id)
        assert [m.content for m in migrated] == ["Saved monologue note"]

        ctx = await engine.get_context_info()
        assert set(ctx["modes"].keys()) == {"dialog", "activity"}
        assert ctx["modes"]["activity"]["active"] == 1
        assert ctx["modes"]["activity"]["tokens"] > 0

        err = await engine.request_no_reply(switch_to_activity=True, activity_id=999)
        assert "not found" in err
        assert engine.state.mode == "dialog"

        res = await engine.request_no_reply(switch_to_activity=True, activity_id=1)
        assert res == "ok"
        assert engine.state.mode == "activity"
        assert engine.state.active_activity_id == 1
    finally:
        await engine.stop()


async def test_migrates_existing_nonzero_default_monologue_to_id_zero(tmp_path: Path) -> None:
    import sqlite3
    import json

    from yuki.storage import SCHEMA_SQL, Storage

    db_path = tmp_path / "nonzero.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.execute(
        "INSERT INTO activities (id, title, description, created_at, updated_at) VALUES (1, 'Music', '', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
    )
    conn.execute(
        "INSERT INTO activities (id, title, description, created_at, updated_at) VALUES (2, 'Monologue', 'Inner space', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
    )
    conn.execute(
        """
        INSERT INTO messages (mode, activity_id, connector, chat_id, external_id, role, content, created_at)
        VALUES ('activity', 2, 'system', '', '', 'assistant', 'Monologue thought', '2026-01-01T01:00:00+00:00')
        """
    )
    conn.execute("INSERT INTO kv_state (key, value) VALUES ('default_activity_id', '2')")
    conn.execute(
        "INSERT INTO kv_state (key, value) VALUES ('engine_state', ?)",
        (json.dumps({"mode": "dialog", "active_activity_id": None, "paused_activity_id": 2}),),
    )
    conn.commit()
    conn.close()

    storage = Storage(db_path)
    await storage.open()
    try:
        assert await storage.get_default_activity_id() == 0
        acts = await storage.list_activities()
        assert [(a.id, a.title) for a in acts] == [(0, "Monologue"), (1, "Music")]
        msgs = await storage.get_active_messages("activity", activity_id=0)
        assert [m.content for m in msgs] == ["Monologue thought"]
        state = await storage.load_state()
        assert state.mode == "dialog"
        assert state.paused_activity_id is None
    finally:
        await storage.close()


async def test_old_tool_outputs_collapse_while_current_turn_stays_full_and_7_summaries_shown(tmp_path: Path) -> None:
    from yuki.models import StoredMessage, SummaryRecord

    config = _make_config(tmp_path)
    engine = Engine(config, llm=FakeLLM([]), connectors=[FakeConnector()])
    await engine.start()
    try:
        for i in range(1, 10):
            await engine.storage.add_summary(SummaryRecord(
                mode="dialog",
                text=f"Summary episode {i}",
                started_at=f"2026-12-24T10:0{i}:00+00:00",
                ended_at=f"2026-12-24T10:0{i}:30+00:00",
            ))

        big_old = "OLD_JSON_" + ("x" * 600)
        big_now = "NEW_JSON_" + ("y" * 600)

        await engine.storage.add_message(StoredMessage(mode="dialog", role="user", content="first"))
        await engine.storage.add_message(StoredMessage(
            mode="dialog",
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="tc-old", name="t3_thread_read", arguments={})],
        ))
        old_tool = await engine.storage.add_message(StoredMessage(
            mode="dialog",
            role="tool",
            tool_call_id="tc-old",
            tool_name="t3_thread_read",
            content=big_old,
        ))
        await engine.storage.add_message(StoredMessage(mode="dialog", role="assistant", content="done first"))
        await engine.storage.add_message(StoredMessage(mode="dialog", role="user", content="second"))
        await engine.storage.add_message(StoredMessage(
            mode="dialog",
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="tc-now", name="t3_thread_read", arguments={})],
        ))
        await engine.storage.add_message(StoredMessage(
            mode="dialog",
            role="tool",
            tool_call_id="tc-now",
            tool_name="t3_thread_read",
            content=big_now,
        ))

        system_prompt, llm_messages = await engine._build_context("dialog", None)

        # Exactly 7 most recent summaries (3..9) with refs
        assert "summary:2" not in system_prompt
        for i in range(3, 10):
            assert f"summary:{i}" in system_prompt
            assert f"Summary episode {i}" in system_prompt

        tool_msgs = [m for m in llm_messages if m["role"] == "tool"]
        assert len(tool_msgs) == 2
        assert "truncated" in tool_msgs[0]["content"]
        assert f"message:{old_tool.id}" in tool_msgs[0]["content"]
        assert len(tool_msgs[0]["content"]) < len(big_old)
        assert tool_msgs[1]["content"] == big_now

        # Full truncated tool output is still readable via history ref
        recalled = await engine.storage.read_history_ref(f"message:{old_tool.id}")
        assert recalled["messages"][0]["content"] == big_old
    finally:
        await engine.stop()


async def test_recall_russian_inflections_filters_and_excludes_tools_by_default(tmp_path: Path) -> None:
    from yuki.models import SummaryRecord
    from yuki.storage import Storage

    storage = Storage(tmp_path / "yuki.db")
    await storage.open()
    try:
        await storage.add_message(StoredMessage(
            mode="dialog",
            role="assistant",
            content="хочу сделать себе маленькую музыкальную полку для ночных треков",
            created_at="2026-12-23T20:00:00+00:00",
        ))
        await storage.add_message(StoredMessage(
            mode="dialog",
            role="tool",
            tool_name="raw_dump",
            content="музыкальная полка internal json payload",
            created_at="2026-12-23T20:01:00+00:00",
        ))
        await storage.add_summary(SummaryRecord(
            mode="activity",
            activity_id=0,
            text="Заметка про умные выключатели в квартире",
            started_at="2026-12-24T09:00:00+00:00",
            ended_at="2026-12-24T09:10:00+00:00",
        ))

        # Inflected Russian query matches conversational message and skips tool dump by default
        hits = await storage.search_history("музыкальная полка")
        assert len(hits) == 1
        assert hits[0]["role"] == "assistant"

        # include_tools=True surfaces the tool message too
        with_tools = await storage.search_history("музыкальная полка", include_tools=True)
        assert len(with_tools) == 2

        # Russian inflection on summary + mode/date filter
        switch_hits = await storage.search_history("выключатель", mode="activity", since="2026-12-24")
        assert len(switch_hits) == 1
        assert switch_hits[0]["ref"].startswith("summary:")

        # Empty query with since filter returns summaries from that day
        by_day = await storage.search_history("", since="2026-12-24", until="2026-12-24")
        assert len(by_day) == 1
        assert by_day[0]["mode"] == "activity"
    finally:
        await storage.close()


async def test_compaction_passes_previous_summary_and_skips_stale_leading_tools(tmp_path: Path) -> None:
    from yuki.models import StoredMessage, SummaryRecord

    config = _make_config(tmp_path)
    llm = FakeLLM([LLMResponse(text="Concise delta summary.")])
    engine = Engine(config, llm=llm, connectors=[FakeConnector()])
    await engine.start()
    try:
        await engine.storage.add_summary(SummaryRecord(
            mode="dialog",
            text="Earlier context already saved.",
            started_at="2026-12-24T08:00:00+00:00",
            ended_at="2026-12-24T08:10:00+00:00",
        ))

        for i in range(4):
            await engine.storage.add_message(StoredMessage(mode="dialog", role="user", content=f"u{i}"))
        await engine.storage.add_message(StoredMessage(
            mode="dialog",
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c1", name="read", arguments={})],
        ))
        await engine.storage.add_message(StoredMessage(
            mode="dialog",
            role="tool",
            tool_call_id="c1",
            tool_name="read",
            content="Z" * 1000,
        ))
        for i in range(4):
            await engine.storage.add_message(StoredMessage(mode="dialog", role="assistant", content=f"a{i}"))

        await engine._compact_session_tail("dialog", keep_tail=6)

        assert len(llm.calls) == 1
        prompt = llm.calls[0]["messages"][0]["content"]
        assert "Earlier context already saved." in prompt
        assert "Z" * 500 not in prompt

        remaining = await engine.storage.get_active_messages("dialog")
        assert [m.content for m in remaining] == ["a0", "a1", "a2", "a3"]
    finally:
        await engine.stop()


async def test_monologue_previews_other_notes_with_paused_activity_first(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = Engine(config, llm=FakeLLM([]), connectors=[FakeConnector()])
    await engine.storage.open()
    try:
        default_id = await engine._default_activity()
        projects = []
        for index in range(5):
            item = await engine.storage.create_activity(f"Project {index}")
            projects.append(item)
            path = config.activities_path / str(item.id) / "notes.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            notes = "Old details " + "x" * 1600 if index == 0 else ""
            path.write_text(notes + f"Next step {index}", encoding="utf-8")

        engine.state.paused_activity_id = projects[0].id
        await engine.storage.create_activity("Empty project")
        for heartbeat in (False, True):
            prompt, _ = await engine._build_context("activity", default_id, heartbeat=heartbeat)
            assert "Old details" not in prompt
            assert prompt.index("Next step 0") < prompt.index("Next step 4")
            assert prompt.count("Next step") == 4
            assert "Next step 1" not in prompt

        dialog, _ = await engine._build_context("dialog", None)
        assert "Next step" not in dialog
        active, _ = await engine._build_context("activity", projects[0].id)
        assert "Old details" in active
        assert "Next step 4" not in active
    finally:
        await engine.storage.close()


async def test_activity_context_timestamps_pauses_and_tools_and_tracks_starters(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.agent.timezone = "Europe/Moscow"
    engine = Engine(config, llm=FakeLLM([]), connectors=[FakeConnector()])
    await engine.storage.open()
    try:
        now = datetime.datetime.now(datetime.timezone.utc)
        engine.state.active_connector = "fake"
        engine.state.active_chat_id = "primary"
        engine.state.last_user_message_at = (now - datetime.timedelta(hours=3, minutes=5)).isoformat()
        engine.state.last_agent_message_at = (now - datetime.timedelta(hours=3, minutes=4)).isoformat()

        # Three distinct conversations (>30m apart): assistant, user, user
        convo_messages = [
            ("assistant", "good morning", now - datetime.timedelta(hours=10)),
            ("user", "morning", now - datetime.timedelta(hours=9, minutes=55)),
            ("user", "quick question", now - datetime.timedelta(hours=6)),
            ("assistant", "sure", now - datetime.timedelta(hours=5, minutes=58)),
            ("user", "check quotas", now - datetime.timedelta(hours=3, minutes=5)),
            ("assistant", "all good", now - datetime.timedelta(hours=3, minutes=4)),
        ]
        for role, content, ts in convo_messages:
            await engine.storage.add_message(StoredMessage(
                mode="dialog",
                connector="fake",
                chat_id="primary",
                role=role,
                content=content,
                created_at=ts.isoformat(),
            ))

        # Past activity tool call from yesterday + multiple accumulated [pause ended] markers
        yesterday = "2026-12-24T09:05:00+00:00"
        await engine.storage.add_message(StoredMessage(
            mode="activity",
            activity_id=0,
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c-send", name="send_message", arguments={"text": "ping"})],
            created_at=yesterday,
        ))
        await engine.storage.add_message(StoredMessage(
            mode="activity",
            activity_id=0,
            role="tool",
            tool_call_id="c-send",
            tool_name="send_message",
            content='["5884"]',
            created_at=yesterday,
        ))
        for hour in (10, 11):
            start = f"2026-12-24T{hour}:00:00+00:00"
            call = ToolCall(id=f"pause-{hour}", name="meditate", arguments={"minutes": 60})
            await engine.storage.add_message(StoredMessage(
                mode="activity", activity_id=0, role="assistant", content="",
                tool_calls=[call], created_at=start,
            ))
            await engine.storage.add_message(StoredMessage(
                mode="activity", activity_id=0, role="tool", tool_call_id=call.id,
                tool_name="meditate", content="resting for 60 minutes", created_at=start,
            ))
            await engine.storage.add_message(StoredMessage(
                mode="activity", activity_id=0, role="user", content="[pause ended]",
                metadata={"event_kind": "internal"}, created_at=f"2026-12-24T{hour + 1}:00:00+00:00",
            ))

        system_prompt, messages = await engine._build_context("activity", 0, heartbeat=False)
        assert "3h 5m ago" in system_prompt
        assert "3h 4m ago" in system_prompt
        assert "Recent conversation starters (oldest to newest): assistant, user, user" in system_prompt

        tool_msgs = [m for m in messages if m["role"] == "tool"]
        assert tool_msgs[0]["content"] == '[12-24 12:05] ["5884"]'
        assert [m["content"] for m in messages[-6:] if m["role"] != "assistant"] == [
            "[12-24 13:00] resting for 60 minutes",
            "[12-24 14:00] [pause ended]",
            "[12-24 14:00] resting for 60 minutes",
            "[12-24 15:00] [pause ended]",
        ]

        _, hb_messages = await engine._build_context("activity", 0, heartbeat=True)
        assert hb_messages[:-1] == messages
        assert hb_messages[-1]["content"] == "[activity tick]"
    finally:
        await engine.storage.close()


async def test_activity_reasoning_override_applies_only_in_activity_mode(tmp_path: Path) -> None:
    import json

    import httpx

    from yuki.config import LLMConfig
    from yuki.llm import LLMClient

    seen_efforts: list[str | None] = []

    def mock_openai(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_efforts.append(body.get("reasoning_effort"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    config = _make_config(tmp_path)
    config.llm = LLMConfig(provider="openai", model="gpt-6.1-terra", reasoning="none", activity_reasoning="low")
    client = LLMClient(config.llm)
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_openai))
    connector = FakeConnector()
    engine = Engine(config, llm=client, connectors=[connector])
    await engine.storage.open()
    try:
        engine.state.mode = "activity"
        engine.state.active_activity_id = 0
        await engine._run_turn(engine._input_revision, heartbeat=True)

        engine.state.mode = "dialog"
        engine.state.active_connector = connector.name
        engine.state.active_chat_id = "c1"
        await engine.storage.add_message(StoredMessage(mode="dialog", connector="fake", chat_id="c1", role="user", content="hi"))
        await engine._run_turn(engine._input_revision)

        assert seen_efforts == ["low", "none"]
    finally:
        await engine.stop()


async def test_mcp_media_resource_chunked_delivery_and_release(tmp_path: Path) -> None:
    from types import SimpleNamespace
    import base64
    import json

    from mcp.types import BlobResourceContents, CallToolResult, ReadResourceResult, TextContent
    from pydantic import AnyUrl

    from yuki.config import MCPConfig, MCPServerConfig
    from yuki.models import ToolSpec
    from yuki.mcp import MCPManager

    raw_audio = b"ID3" + b"0123456789"
    uri = "media://audio/0123456789abcdef0123456789abcdef"
    chunk_size = 5
    read_uris: list[str] = []
    released_uris: list[str] = []

    class FakeSession:
        async def call_tool(self, name: str, arguments: dict) -> CallToolResult:
            if name == "download":
                payload = {
                    "uri": uri,
                    "filename": "Hammock - Track.mp3",
                    "mime_type": "audio/mpeg",
                    "title": "Hammock - Track",
                    "artist": "Hammock",
                    "duration_seconds": 254,
                    "size": len(raw_audio),
                    "kind": "audio",
                    "chunk_size": chunk_size,
                }
                return CallToolResult(
                    content=[TextContent(type="text", text=json.dumps(payload))],
                    structuredContent=payload,
                )
            if name == "release_media":
                released_uris.append(arguments["uri"])
                return CallToolResult(content=[TextContent(type="text", text='{"released": true}')])
            raise AssertionError(f"Unexpected tool {name}")

        async def read_resource(self, target: AnyUrl) -> ReadResourceResult:
            text_uri = str(target)
            read_uris.append(text_uri)
            offset = int(text_uri.rsplit("/", 1)[-1])
            chunk = raw_audio[offset : offset + chunk_size]
            return ReadResourceResult(contents=[
                BlobResourceContents(
                    uri=target,
                    mimeType="audio/mpeg",
                    blob=base64.b64encode(chunk).decode("ascii"),
                )
            ])

    config = _make_config(tmp_path)
    config.mcp = MCPConfig(servers={
        "youtube": MCPServerConfig(url="http://127.0.0.1:5005/mcp", timeout_seconds=120.0),
    })
    mcp = MCPManager(config.mcp)
    mcp._sessions["youtube"] = FakeSession()  # type: ignore[assignment]
    mcp._release_tools.add("youtube")
    mcp._tools["youtube__download"] = (
        ToolSpec(name="youtube__download", description="Download", source="mcp:youtube"),
        "youtube",
        "download",
    )

    connector = FakeConnector()
    connector.capabilities.media = True
    delivered: list[tuple[str, str, bytes, dict | None]] = []

    async def _send_media(chat_id: str, path: Path, *, caption: str = "", reply_to: str | None = None, metadata=None) -> str:
        delivered.append((chat_id, path.name, path.read_bytes(), metadata))
        return "tg-audio-1"

    connector.send_media = _send_media
    engine = Engine(config, llm=FakeLLM([]), mcp=mcp, connectors=[connector])
    await engine.storage.open()
    try:
        engine.state.mode = "activity"
        engine.state.active_connector = connector.name
        engine.state.active_chat_id = "chat-1"

        result = await engine._execute_tool("youtube__download", {"query": "hammock", "kind": "audio"})

        assert "Media already delivered to chat as audio file" in result
        assert read_uris == [f"{uri}/0", f"{uri}/5", f"{uri}/10"]
        assert released_uris == [uri]
        assert len(delivered) == 1
        assert delivered[0][0] == "chat-1"
        assert delivered[0][1] == "Hammock - Track.mp3"
        assert delivered[0][2] == raw_audio
        assert delivered[0][3] == {
            "kind": "audio",
            "mime_type": "audio/mpeg",
            "title": "Hammock - Track",
            "artist": "Hammock",
            "duration_seconds": 254,
        }
        assert "typing:upload_audio" in connector.timeline
        assert engine._turn_sent_any is True
        assert engine.state.last_agent_message_at is not None

        recent = await engine.storage.get_recent_chat(connector.name, "chat-1")
        assert recent and recent[-1].content == "[audio: Hammock - Track]"
    finally:
        await engine.stop()

    # Verify TelegramUserConnector passes DocumentAttributeAudio and supports_streaming
    from telethon.tl.types import DocumentAttributeAudio
    from yuki.connectors.telegram_user import TelegramUserConnector
    from yuki.config import TelegramUserConfig

    sent_calls: list[dict] = []

    class FakeTelethon:
        async def send_file(self, entity, file, **kwargs):
            sent_calls.append({"entity": entity, "file": file, **kwargs})
            return SimpleNamespace(id=77)

    tg = TelegramUserConnector(TelegramUserConfig(enabled=True), client=FakeTelethon())
    mp3 = tmp_path / "song.mp3"
    mp4 = tmp_path / "clip.mp4"
    mp3.write_bytes(b"mp3")
    mp4.write_bytes(b"mp4")

    await tg.send_media("123", mp3, metadata={"kind": "audio", "title": "Song", "artist": "Band", "duration_seconds": 180})
    await tg.send_media("123", mp4, metadata={"kind": "video"})

    assert len(sent_calls) == 2
    attrs = sent_calls[0]["attributes"]
    assert len(attrs) == 1 and isinstance(attrs[0], DocumentAttributeAudio)
    assert attrs[0].title == "Song" and attrs[0].performer == "Band" and attrs[0].duration == 180
    assert sent_calls[1]["supports_streaming"] is True
