"""Tests for heartbeat-based CLI status collector, renderer, and `yuki status` command."""

from pathlib import Path
from io import StringIO

import datetime
import asyncio
import json

from rich.console import Console

from yuki.models import BackgroundJob, StoredMessage, SummaryRecord, LLMResponse, ToolCall, utc_now
from yuki.status import collect_status, render_status, watch_status
from yuki.config import MCPServerConfig, load_config
from yuki.connectors.base import Connector
from yuki.cli import main as cli_main
from yuki.engine import Engine


def _render_text(status: dict, *, show_all: bool = False, width: int = 80) -> str:
    buf = StringIO()
    Console(file=buf, width=width, force_terminal=False).print(
        render_status(status, show_all=show_all, width=width)
    )
    return buf.getvalue()


class BrokenConnector(Connector):
    name = "telegram_bad"

    async def start(self, on_event) -> None:
        raise RuntimeError("session expired")

    async def send_text(self, chat_id: str, text: str, *, reply_to: str | None = None) -> str | None:
        return None


def test_status_on_uninitialized_workspace_does_not_create_db(make_config) -> None:
    config = make_config()
    config.connectors.push.enabled = True
    config.mcp.servers["vein"] = MCPServerConfig(url="http://127.0.0.1:18765/mcp")

    status = collect_status(config)

    assert not config.db_path.exists()
    assert status["db_exists"] is False
    assert status["daemon"]["status"] == "not_initialized"
    assert status["daemon"]["running"] is False
    assert status["mcp"]["live"] is False
    assert status["mcp"]["servers"][0]["name"] == "vein"

    rendered = _render_text(status)
    assert "not initialized" in rendered
    assert "start with: yuki run" in rendered
    assert "push" not in rendered
    assert "configured" in rendered
    assert "push" in _render_text(status, show_all=True)
    assert "vein" in rendered


async def test_status_live_healthy_compact_and_all_views(make_config, fake_llm_factory) -> None:
    config = make_config()
    config.agent.name = "Юки"
    config.agent.timezone = "Europe/Moscow"
    config.stt.enabled = True
    config.image.enabled = True
    config.connectors.push.enabled = True
    config.connectors.push.port = 8776
    config.mcp.servers["vein"] = MCPServerConfig(url="http://127.0.0.1:18765/mcp")
    config.mcp.servers["t3code"] = MCPServerConfig(url="http://127.0.0.1:3773/mcp", defer=True)
    engine = Engine(config, llm=fake_llm_factory([]))
    engine._ensure_files()
    await engine.storage.open()
    try:
        music = await engine.storage.create_activity("Music [shelf]", "Night tracks")
        notes_path = config.activities_path / str(music.id) / "notes.md"
        notes_path.parent.mkdir(parents=True, exist_ok=True)
        notes_path.write_text("- Track 1\n", encoding="utf-8")

        now = datetime.datetime.now(datetime.timezone.utc)
        engine.state.mode = "activity"
        engine.state.active_activity_id = 0
        engine.state.paused_activity_id = music.id
        engine.state.active_connector = "telegram_user"
        engine.state.active_chat_id = "42"
        engine.state.last_user_message_at = (now - datetime.timedelta(minutes=40)).isoformat()
        engine.state.total_input_tokens = 1_250_000
        engine.state.total_output_tokens = 42_500
        engine.state.meditate_until = (now + datetime.timedelta(minutes=30)).isoformat()
        await engine.storage.save_state(engine.state)

        await engine.storage.save_runtime_status({
            "started_at": (now - datetime.timedelta(hours=3, minutes=12)).isoformat(),
            "stopped_at": None,
            "updated_at": now.isoformat(),
            "thinking": False,
            "turn_started_at": None,
            "connectors": [
                {"name": "telegram_user", "ok": True, "error": ""},
                {"name": "push", "ok": True, "error": ""},
            ],
            "mcp": [
                {"name": "vein", "connected": True, "tools": 12, "events": 2, "deferred": False, "error": ""},
                {"name": "t3code", "connected": True, "tools": 9, "events": 1, "deferred": True, "error": ""},
            ],
            "loaded_mcp": [],
            "background_running": 0,
        })

        await engine.storage.add_message(StoredMessage(
            mode="dialog",
            connector="telegram_user",
            chat_id="42",
            role="user",
            content="hello [world]",
        ))
        # Tool calls and internal ticks must stay out of the human recent feed
        await engine.storage.add_message(StoredMessage(
            mode="activity",
            activity_id=0,
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c1", name="meditate", arguments={"minutes": 30})],
        ))
        await engine.storage.add_message(StoredMessage(
            mode="activity",
            activity_id=0,
            role="user",
            content="[pause ended]",
            metadata={"event_kind": "internal"},
        ))
        await engine.storage.add_message(StoredMessage(
            mode="activity",
            activity_id=0,
            connector="push",
            role="system",
            content="[Snake] Job complete",
            metadata={"source": "Snake"},
        ))
        await engine.storage.add_schedule(
            (now + datetime.timedelta(minutes=15)).isoformat(),
            "Check [build]",
        )
        await engine.storage.save_job(BackgroundJob(
            id="job12345",
            prompt="Analyze [logs]",
            status="done",
        ))
        await engine.storage.conn.execute(
            "INSERT INTO mcp_watches (server, endpoint, event, arguments_json, cursor) VALUES (?, ?, ?, ?, ?)",
            ("t3code", "http://127.0.0.1:3773/mcp", "thread.settled", "{}", ""),
        )
        await engine.storage.conn.commit()
    finally:
        await engine.storage.close()

    status = collect_status(config, recent_limit=3)
    assert status["daemon"]["status"] == "running"
    assert status["daemon"]["running"] is True
    assert [item["preview"] for item in status["recent"]] == ["hello [world]", "[Snake] Job complete"]

    compact = _render_text(status, show_all=False, width=80)
    assert "Юки" in compact
    assert "resting until" in compact
    assert "model" in compact and "context" in compact
    assert "MCP" in compact and "vein" in compact and "t3code" in compact
    assert "╭─ Юки" in compact and "╰" in compact
    assert "uptime" in compact and "3h 12m" in compact
    left = "\n".join(line.split("│")[1] for line in compact.splitlines() if "│" in line)
    assert "activity" not in left and "Monologue" not in left
    assert "connector" in left and "telegram_user" in left
    assert "tokens · all time" in left and "1,292,500" in left
    assert "input" in left and "1,250,000" in left
    assert "output" in left and "42,500" in left
    assert "on hold" in compact and "Monologue" in compact
    assert "paused" in compact and "Music [shelf]" in compact
    assert compact.index("on hold") < compact.index("paused") < compact.index("scheduled")
    assert compact.index("Check [build]") < compact.index("working memory")
    assert "last chat" in compact and "40m ago" in compact
    assert "Track 1" not in compact
    assert "provider" in compact and config.llm.provider in compact
    assert "2/2 connected" in compact and "on demand" in compact
    for extra in ("features", "connectors", "ready", "hello [world]",
                  "[Snake] Job complete", "watches", "job12345"):
        assert extra not in compact

    narrow = _render_text(status, width=50)
    assert "resting until" in narrow
    assert "vein" in narrow and "t3code" in narrow

    full = _render_text(status, show_all=True, width=100)
    assert "uptime" in full and "3h 12m" in full
    assert "stt" in full and "image" in full
    assert not any("stt" in line and "image" in line for line in full.splitlines())
    assert "● telegram_user" in full
    assert "● push  127.0.0.1:8776" in full
    assert "2/2 connected" in full
    assert any("● vein" in line and "ready" in line for line in full.splitlines())
    assert any("● t3code" in line and "on demand" in line for line in full.splitlines())
    assert "hello [world]" in full and "[Snake] Job complete" in full
    assert full.count("Check [build]") == 1
    assert "meditate" not in full and "[pause ended]" not in full
    assert full.count("1,292,500") == 1
    assert "vein (12t, 2e)" in full
    assert "t3code: thread.settled" in full
    assert "Music [shelf] (notes)" in full
    assert "job12345" in full


async def test_context_tracks_compaction_scope_without_recent_feed(make_config, fake_llm_factory) -> None:
    config = make_config()
    config.runtime.context_token_budget = 2000
    config.llm.activity_reasoning = "low"
    engine = Engine(config, llm=fake_llm_factory([]))
    await engine.storage.open()
    try:
        activity = await engine.storage.create_activity("Test", "Find [tracks]")
        engine.state.active_activity_id = activity.id
        engine.state.mode = "activity"
        await engine.storage.save_state(engine.state)
        for message in (
            StoredMessage(mode="activity", activity_id=0, content="other"),
            StoredMessage(mode="activity", activity_id=activity.id, content="x" * 4000),
            StoredMessage(mode="activity", activity_id=activity.id, content="archived", archived=True),
            StoredMessage(mode="activity", activity_id=activity.id, content="deleted", deleted=True),
            StoredMessage(role="assistant", tool_calls=[ToolCall(id="1", name="read")]),
            StoredMessage(role="tool", content="x" * 8000, tool_call_id="1"),
            StoredMessage(role="user", content="next turn"),
        ):
            await engine.storage.add_message(message)

        snapshot = collect_status(config, recent_limit=0)
        assert snapshot["recent"] == []
        assert snapshot["context"] == {"mode": "activity", "used": 1000, "budget": 2000}
        assert "reasoning low" in _render_text(snapshot, show_all=True)
        assert snapshot["memory"]["active"] == 1
        assert snapshot["memory"]["summaries"] == 0
        assert snapshot["memory"]["focus"] == "Find [tracks]"
        assert "Find [tracks]" in _render_text(snapshot)

        for mode, scope_id, text in [
            ("activity", activity.id, "Older activity"),
            ("activity", activity.id, "Latest [activity]"),
            ("activity", 0, "Other activity"),
            ("dialog", None, "Latest dialog"),
        ]:
            await engine.storage.add_summary(SummaryRecord(
                mode=mode, activity_id=scope_id, text=text, started_at=utc_now(), ended_at=utc_now(),
            ))
        snapshot = collect_status(config, recent_limit=0)
        assert snapshot["memory"]["summaries"] == 2
        for width in (36, 50, 80, 120):
            output = _render_text(snapshot, width=width)
            assert "~1.0k / 2.0k" in output and "50%" in output
            assert config.llm.model in output
            assert "Find [tracks]" in output and "Latest [activity]" not in output
            assert "working memory" in output
            details = _render_text(snapshot, width=width, show_all=True)
            assert "Latest [activity]" in details
            assert "Other activity" not in details and "Latest dialog" not in details
            assert "Older activity" not in details
            if width >= 80:
                assert any("hint" in row and "last session" in row for row in output.splitlines())
            else:
                assert output.index("MCP") < output.index("last session")

        engine.state.mode = "dialog"
        await engine.storage.save_state(engine.state)
        info = await engine.get_context_info()
        dialog = collect_status(config, recent_limit=0)
        assert dialog["context"]["mode"] == "dialog"
        assert dialog["memory"]["active"] == 3
        assert dialog["memory"]["summaries"] == 1
        assert dialog["memory"]["focus"] == ""
        assert "Latest dialog" not in _render_text(dialog)
        details = _render_text(dialog, show_all=True)
        assert "Latest dialog" in details and "Latest [activity]" not in details
        assert 0 < dialog["context"]["used"] == info["modes"]["dialog"]["tokens"] < 100
        assert "reasoning low" not in _render_text(dialog, show_all=True)
    finally:
        await engine.storage.close()


async def test_agenda_shows_upcoming_items_in_local_time_and_skips_fired(make_config, fake_llm_factory) -> None:
    config = make_config()
    config.agent.timezone = "Europe/Moscow"
    engine = Engine(config, llm=fake_llm_factory([]))
    await engine.storage.open()
    try:
        for clock, title in [
            ("12:00", "Already fired"), ("21:30", "Tomorrow"), ("19:00", "First [task]"),
            ("19:00", "Second"), ("22:30", "Fourth"),
        ]:
            await engine.storage.add_schedule(f"2026-12-26T{clock}:00+00:00", title)
        await engine.storage.pop_due_schedules("2026-12-26T13:00:00+00:00")
        status = collect_status(config, recent_limit=0)
    finally:
        await engine.storage.close()

    status["agent"]["local_time"] = "2026-12-26T21:15:00+03:00"
    for width in (36, 76, 80, 120):
        compact = _render_text(status, width=width)
        assert "MSK" in compact and "22:00  First [task]" in compact
        assert compact.index("First [task]") < compact.index("Second") < compact.index("Tomorrow")
        assert "12-27 00:30" in compact
        assert "Already fired" not in compact and "Fourth" not in compact
        assert "more with --all" in compact
        full = _render_text(status, width=width, show_all=True)
        assert "Fourth" in full and full.count("First [task]") == 1


def test_agenda_dialog_and_stale_status(make_config) -> None:
    status = collect_status(make_config())
    status["db_exists"] = True
    status["agent"]["local_time"] = "2026-12-26T12:15:00+00:00"
    status["daemon"].update(status="running", running=True, background_running=2)
    status["state"].update(
        mode="dialog", last_user_message_at="2026-12-26T12:10:00+00:00",
        last_agent_message_at="2026-12-26T12:13:00+00:00",
    )
    status["activities"] = [dict(title="Music", active=False, paused=True)]
    out = _render_text(status)
    assert any("now" in line and "dialog" in line for line in out.splitlines())
    assert any("last message" in line and "5m ago" in line for line in out.splitlines())
    assert any("last reply" in line and "2m ago" in line for line in out.splitlines())
    assert any("background jobs" in line and "2" in line for line in out.splitlines())
    assert "paused" in out and "Music" in out
    assert any("scheduled" in line and "none" in line for line in out.splitlines())
    status["daemon"].update(status="no_signal", running=False, background_running=0)
    assert "last session" in _render_text(status)


def test_status_over_budget_and_mcp_states(make_config) -> None:
    status = collect_status(make_config())
    status["context"].update(used=30000, budget=24000)
    status["mcp"].update(live=True, loaded=["search"], servers=[
        {"name": "search", "connected": True, "deferred": True},
        {"name": "calendar", "connected": False},
    ])
    for width in (36, 80, 140):
        out = _render_text(status, width=width)
        assert "125%" in out and "─" not in next(line for line in out.splitlines() if "125%" in line)
        assert "MCP" in out and "1/2 connected" in out
        assert any("● search" in line and "loaded" in line for line in out.splitlines())
        assert any("offline" in line and "calendar" in line for line in out.splitlines())
        out = _render_text(status, show_all=True, width=width)
        assert "1/2 connected" in out
        assert any("● search" in line and "loaded" in line for line in out.splitlines())
        assert any("○ calendar" in line and "offline" in line for line in out.splitlines())


def test_lists_keep_one_item_per_line_in_every_layout(make_config) -> None:
    status = collect_status(make_config())
    names = ["vein", "calendar", "t3code", "ozon"]
    status["mcp"].update(live=True, servers=[{"name": name, "connected": True} for name in names])
    status["connectors"] = [{"name": name, "ok": True} for name in ("telegram_user", "push")]
    status["watches"] = [{"server": "vein", "event": event} for event in ("tick.created", "tick.done")]

    for width in (36, 80, 140):
        for show_all in (False, True):
            output = _render_text(status, show_all=show_all, width=width)
            expected = names + (["telegram_user", "push"] if show_all else [])
            rows = [line for line in output.splitlines() if any(f"● {name}" in line for name in expected)]
            assert len(rows) == len(expected)
            for name, row in zip(expected, rows, strict=True):
                assert f"● {name}" in row and row.count("●") == 1
            if show_all:
                assert sum("vein: tick." in line for line in output.splitlines()) == 2


def test_connector_uses_route_or_only_live_chat_connector(make_config) -> None:
    status = collect_status(make_config())
    status["daemon"].update(status="running", running=True)
    status["connectors"] = [
        {"name": "push", "ok": True},
        {"name": "telegram_user", "ok": True},
        {"name": "broken", "ok": False},
    ]
    assert "telegram_user" in _render_text(status)
    status["connectors"].append({"name": "telegram_bot", "ok": True})
    assert any("connector" in row and "—" in row for row in _render_text(status).splitlines())
    status["state"]["active_connector"] = "telegram_bot"
    assert "telegram_bot" in _render_text(status)


async def test_usage_persists_across_sessions_and_includes_helper_calls(make_config, fake_llm_factory) -> None:
    config = make_config()
    daemon = Engine(config, llm=fake_llm_factory([
        LLMResponse(text="updated notes", input_tokens=50, output_tokens=2),
        LLMResponse(text="summary", input_tokens=20, output_tokens=3),
    ]))
    chat = Engine(config, llm=fake_llm_factory([
        LLMResponse(text="updated memory", input_tokens=30, output_tokens=5),
    ]), publish_status=False)
    daemon._ensure_files()
    await daemon.storage.open()
    await chat.storage.open()
    try:
        daemon.state.total_input_tokens = 1_000
        daemon.state.total_output_tokens = 100
        await daemon.storage.save_state(daemon.state)
        chat.state = await chat.storage.load_state()
        await asyncio.gather(
            daemon.update_activity_notes(0, "test"),
            chat.update_memory(action="remember", statement="test"),
        )
        await daemon._compact_slice("dialog", None, [StoredMessage(content="test")])
        await chat.storage.save_state(chat.state)
    finally:
        await chat.storage.close()
        await daemon.storage.close()

    status = collect_status(config)
    assert status["state"]["total_input_tokens"] == 1_100
    assert status["state"]["total_output_tokens"] == 110
    for width in (36, 80, 120):
        assert "1,210" in _render_text(status, width=width)


def test_watch_keeps_newest_messages_and_footer(make_config, monkeypatch) -> None:
    config = make_config()
    snapshot = collect_status(config)
    snapshot["recent"] = [
        {"created_at": snapshot["agent"]["local_time"], "role": "user", "preview": f"entry {i:02}"}
        for i in range(15)
    ]
    monkeypatch.setattr("yuki.status.collect_status", lambda *args, **kwargs: snapshot)

    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr("yuki.status.time.sleep", interrupt)
    monkeypatch.setenv("TERM", "xterm-256color")
    buf = StringIO()
    console = Console(file=buf, width=80, height=20, force_terminal=True, color_system=None)
    assert watch_status(config, console) == 0
    assert "entry 14" not in buf.getvalue()
    buf = StringIO()
    console = Console(file=buf, width=80, height=28, force_terminal=True, color_system=None)
    assert watch_status(config, console, show_all=True) == 0
    output = buf.getvalue()
    assert "working memory" in output
    assert "entry 14" in output and "entry 00" not in output
    assert "Ctrl+C" in output


async def test_status_heartbeat_stopped_stale_failed_connector_and_chat_isolation(
    make_config,
    fake_connector_factory,
    fake_llm_factory,
) -> None:
    config = make_config()
    good_conn = fake_connector_factory(name="telegram_user")
    bad_conn = BrokenConnector()

    # 1. Start live daemon with one healthy and one broken connector
    engine = Engine(config, llm=fake_llm_factory([]), connectors=[good_conn, bad_conn])
    await engine.start()
    try:
        # 2. A concurrent `yuki chat` (publish_status=False) must NOT clobber or delete daemon status
        chat_engine = Engine(
            config,
            llm=fake_llm_factory([]),
            connectors=[fake_connector_factory(name="cli")],
            publish_status=False,
        )
        await chat_engine.start()
        await chat_engine.stop()

        live = collect_status(config)
        assert live["daemon"]["status"] == "running"
        assert live["daemon"]["running"] is True
        by_name = {item["name"]: item for item in live["connectors"]}
        assert by_name["telegram_user"]["ok"] is True
        assert by_name["telegram_bad"]["ok"] is False
        assert "session expired" in by_name["telegram_bad"]["error"]

        rendered_live = _render_text(live, width=90)
        assert "✖ telegram_bad" in rendered_live
        assert "session expired" in rendered_live
    finally:
        await engine.stop()

    # 3. Clean stop writes stopped_at (never contradicts with resting/online)
    stopped = collect_status(config)
    assert stopped["daemon"]["status"] == "stopped"
    assert stopped["daemon"]["running"] is False
    assert stopped["daemon"]["stopped_at"] is not None
    rendered_stopped = _render_text(stopped)
    assert "stopped" in rendered_stopped
    assert "start with: yuki run" in rendered_stopped
    assert "resting" not in rendered_stopped

    # 4. Stale heartbeat (process crashed/hung) -> no_signal
    stale_time = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=4)).isoformat()
    await engine.storage.open()
    try:
        await engine.storage.save_runtime_status({
            "started_at": stale_time,
            "stopped_at": None,
            "updated_at": stale_time,
            "thinking": True,
            "turn_started_at": stale_time,
            "connectors": [{"name": "telegram_user", "ok": True, "error": ""}],
            "mcp": [],
            "loaded_mcp": [],
            "background_running": 0,
        })
    finally:
        await engine.storage.close()

    stale = collect_status(config)
    assert stale["daemon"]["status"] == "no_signal"
    assert stale["daemon"]["running"] is False
    rendered_stale = _render_text(stale)
    assert "no signal for 4m" in rendered_stale
    assert "process crashed or hung" in rendered_stale

    # 5. DB exists but no runtime_status key -> no_status
    await engine.storage.open()
    try:
        await engine.storage.save_runtime_status(None)
    finally:
        await engine.storage.close()

    no_status = collect_status(config)
    assert no_status["daemon"]["status"] == "no_status"
    assert "no status yet" in _render_text(no_status)

    # 6. Thinking elapsed timer renders when running
    now = datetime.datetime.now(datetime.timezone.utc)
    await engine.storage.open()
    try:
        await engine.storage.save_runtime_status({
            "started_at": utc_now(),
            "stopped_at": None,
            "updated_at": now.isoformat(),
            "thinking": True,
            "turn_started_at": (now - datetime.timedelta(seconds=12)).isoformat(),
            "connectors": [{"name": "telegram_user", "ok": True, "error": ""}],
            "mcp": [{"name": "ozon", "connected": False, "tools": 0, "events": 0, "deferred": True, "error": "connection refused"}],
            "loaded_mcp": [],
            "background_running": 0,
        })
    finally:
        await engine.storage.close()

    thinking = collect_status(config)
    rendered_thinking = _render_text(thinking)
    assert "thinking 12s" in rendered_thinking
    assert "✖ ozon" in rendered_thinking
    assert "connection refused" in rendered_thinking


def test_cli_status_missing_config_json_and_doctor(tmp_path: Path, monkeypatch, capsys) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.chdir(empty_dir)
    monkeypatch.delenv("YUKI_HOME", raising=False)

    assert cli_main(["status"]) == 1
    assert "No yuki.toml" in capsys.readouterr().out

    cfg_file = tmp_path / "yuki.toml"
    cfg_file.write_text(
        '[agent]\nname = "YukiTest"\n\n[connectors.web]\nenabled = true\nhost = "127.0.0.1"\nport = 8777\n',
        encoding="utf-8",
    )

    loaded = load_config(cfg_file, base_dir=tmp_path)
    assert loaded.connectors.push.enabled is True
    assert loaded.connectors.push.port == 8777

    assert cli_main(["status", "-c", str(cfg_file), "--json", "-n", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["agent"]["name"] == "YukiTest"
    assert payload["context"] == {"mode": "activity", "used": 0, "budget": loaded.runtime.context_token_budget}
    assert payload["recent"] == []
    assert payload["connectors"] == [{"name": "push", "ok": None, "error": "", "endpoint": "127.0.0.1:8777"}]

    assert cli_main(["status", "-c", str(cfg_file)]) == 0
    out = capsys.readouterr().out
    assert "YukiTest" in out
    assert "context" in out and "✦" not in out

    assert cli_main(["status", "-c", str(cfg_file), "--all"]) == 0
    all_out = capsys.readouterr().out
    assert "tokens" in all_out

    assert cli_main(["doctor", "-c", str(cfg_file)]) == 0
    doc_out = capsys.readouterr().out
    assert "Push Webhook" in doc_out
    assert "8777" in doc_out
