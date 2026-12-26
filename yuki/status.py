"""Read-only CLI overview of Yuki’s runtime, activities and schedule."""

from zoneinfo import ZoneInfo
from typing import Any

import datetime
import textwrap
import sqlite3
import time
import json

from rich.console import Console, Group, RenderableType
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.text import Text
from rich import box

from yuki.storage import DEFAULT_ACTIVITY_DESCRIPTION, DEFAULT_ACTIVITY_ID
from yuki.context import CONTEXT_MESSAGE_LIMIT, context_tokens
from yuki.models import EngineState, StoredMessage
from yuki.config import YukiConfig


RUNTIME_STALE_SECONDS = 15.0
ACCENT = "#c4b5fd"
MUTED = "#968fa8"
BORDER = "#58516e"
GOOD = "#8cd9ba"
WARM = "#ffc895"


def _format_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"

    if count >= 1_000:
        return f"{count / 1_000:.1f}k"

    return str(count)


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"

    minutes, _ = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m"

    hours, rem_minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {rem_minutes}m" if rem_minutes else f"{hours}h"

    days, rem_hours = divmod(hours, 24)
    return f"{days}d {rem_hours}h" if rem_hours else f"{days}d"


def _parse_iso(value: str | None) -> datetime.datetime | None:
    if not value:
        return None

    try:
        parsed = datetime.datetime.fromisoformat(value)
    except ValueError:
        return None

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=datetime.timezone.utc)

    return parsed


def _format_relative(value: str | None, now_utc: datetime.datetime) -> str:
    parsed = _parse_iso(value)
    if parsed is None:
        return "—"

    delta = (now_utc - parsed.astimezone(datetime.timezone.utc)).total_seconds()
    if abs(delta) < 5:
        return "just now"

    if delta >= 0:
        return f"{_format_duration(delta)} ago"

    return f"in {_format_duration(-delta)}"


def _format_local_stamp(value: str | None, now_local: datetime.datetime) -> str:
    parsed = _parse_iso(value)
    if parsed is None:
        return "—"

    local = parsed.astimezone(now_local.tzinfo)
    if local.date() == now_local.date():
        return local.strftime("%H:%M")

    return local.strftime("%m-%d %H:%M")


def _is_quiet_hours(hour: int, start: int, end: int) -> bool:
    return (hour >= start or hour < end) if start > end else start <= hour < end


def _configured_connectors(config: YukiConfig) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if config.connectors.telegram_user.enabled:
        items.append({"name": "telegram_user", "ok": None, "error": ""})
    if config.connectors.telegram_bot.enabled:
        items.append({"name": "telegram_bot", "ok": None, "error": ""})
    if config.connectors.push.enabled:
        items.append({
            "name": "push",
            "ok": None,
            "error": "",
            "endpoint": f"{config.connectors.push.host}:{config.connectors.push.port}",
        })
    for spec in config.connectors.custom:
        items.append({"name": spec.rsplit(":", 1)[-1] or spec, "ok": None, "error": ""})
    return items


def _configured_mcp(config: YukiConfig) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "connected": False,
            "tools": 0,
            "events": 0,
            "deferred": server.defer,
            "error": "",
        }
        for name, server in config.mcp.servers.items()
        if server.enabled
    ]


def collect_status(config: YukiConfig, *, recent_limit: int = 3) -> dict[str, Any]:
    """Read persisted SQLite state and live heartbeat metadata without writing."""
    tz = ZoneInfo(config.agent.timezone)
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_local = now_utc.astimezone(tz)
    quiet_active = _is_quiet_hours(now_local.hour, config.runtime.quiet_start_hour, config.runtime.quiet_end_hour)

    state = EngineState(mode="activity", active_activity_id=DEFAULT_ACTIVITY_ID)
    used = 0
    memory: dict[str, Any] = {"active": 0, "summaries": 0, "summary": None, "focus": ""}
    default_activity_id = DEFAULT_ACTIVITY_ID
    runtime_raw: dict[str, Any] | None = None
    db_exists = config.db_path.is_file()

    activities: list[dict[str, Any]] = []
    watches: list[dict[str, Any]] = []
    schedules: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    recent: list[dict[str, Any]] = []

    if db_exists:
        conn = sqlite3.connect(f"file:{config.db_path}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            # Keep the meter, memory counts and summary on the same SQLite snapshot.
            conn.execute("BEGIN")
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            }

            if "kv_state" in tables:
                kv = dict(conn.execute(
                    "SELECT key, value FROM kv_state "
                    "WHERE key IN ('default_activity_id', 'engine_state', 'runtime_status')"
                ).fetchall())
                raw_default = kv.get("default_activity_id")
                if raw_default is not None and str(raw_default).isdigit():
                    default_activity_id = int(raw_default)

                if "engine_state" in kv:
                    parsed_state = json.loads(kv["engine_state"])
                    if isinstance(parsed_state, dict):
                        if parsed_state.get("mode") == "monologue":
                            parsed_state["mode"] = "activity"
                        state = EngineState.model_validate(parsed_state)

                if "runtime_status" in kv:
                    parsed_runtime = json.loads(kv["runtime_status"])
                    if isinstance(parsed_runtime, dict):
                        runtime_raw = parsed_runtime

            scope_activity_id = (
                state.active_activity_id
                if state.active_activity_id is not None
                else default_activity_id
            )

            scope = (state.mode, scope_activity_id)
            if "summaries" in tables:
                summary = conn.execute(
                    """
                    SELECT s.created_at, substr(s.text, 1, 1200) AS preview, stats.total
                    FROM (
                        SELECT COUNT(*) AS total, MAX(id) AS latest FROM summaries
                        WHERE mode = ? AND (mode = 'dialog' OR activity_id IS ?)
                    ) AS stats JOIN summaries s ON s.id = stats.latest
                    """,
                    scope,
                ).fetchone()
                if summary:
                    memory["summaries"] = summary["total"]
                    memory["summary"] = {
                        "text": " ".join(summary["preview"].split()),
                        "created_at": summary["created_at"],
                    }

            if "messages" in tables:
                memory["active"] = conn.execute(
                    """
                    SELECT COUNT(*) FROM messages
                    WHERE mode = ? AND archived = 0 AND deleted = 0
                      AND (mode = 'dialog' OR activity_id IS ?)
                    """,
                    scope,
                ).fetchone()[0]
                # Only read fields used by the compaction estimate, skipping images and reasoning.
                rows = conn.execute(
                    """
                    SELECT id, role, content, tool_calls_json FROM messages
                    WHERE mode = ? AND archived = 0 AND deleted = 0
                      AND (mode = 'dialog' OR activity_id IS ?)
                    ORDER BY id DESC LIMIT ?
                    """,
                    (*scope, CONTEXT_MESSAGE_LIMIT),
                ).fetchall()
                used = context_tokens([
                    StoredMessage(
                        id=row["id"], role=row["role"], content=row["content"],
                        tool_calls=json.loads(row["tool_calls_json"] or "[]"),
                    )
                    for row in reversed(rows)
                ])

            if "messages" in tables and recent_limit > 0:
                rows = conn.execute(
                    """
                    SELECT id, mode, activity_id, connector, role, content, metadata_json, created_at
                    FROM messages
                    WHERE deleted = 0
                      AND trim(content) != ''
                      AND (
                        role IN ('user', 'assistant')
                        OR (role = 'system' AND connector IN ('push', 'mcp', 'schedule', 'background'))
                      )
                    ORDER BY id DESC LIMIT ?
                    """,
                    (recent_limit + 10,),
                ).fetchall()

                filtered: list[dict[str, Any]] = []
                for row in rows:
                    meta = json.loads(row["metadata_json"] or "{}")
                    if meta.get("event_kind") == "internal":
                        continue
                    preview = " ".join((row["content"] or "").split())
                    if not preview:
                        continue
                    filtered.append({
                        "id": int(row["id"]),
                        "mode": row["mode"],
                        "connector": row["connector"],
                        "role": row["role"],
                        "source": str(meta.get("source") or row["connector"]),
                        "preview": preview,
                        "created_at": row["created_at"],
                    })
                    if len(filtered) >= recent_limit:
                        break
                recent = list(reversed(filtered))

            if "activities" in tables:
                act_rows = conn.execute(
                    "SELECT id, title, description, updated_at FROM activities "
                    "ORDER BY (id = ?) DESC, updated_at DESC, id DESC",
                    (default_activity_id,),
                ).fetchall()
                for row in act_rows:
                    act_id = int(row["id"])
                    if state.mode == "activity" and scope_activity_id == act_id:
                        description = row["description"]
                        if description and description != DEFAULT_ACTIVITY_DESCRIPTION:
                            memory["focus"] = " ".join(description[:1200].split())
                    notes_path = config.activities_path / str(act_id) / "notes.md"
                    has_notes = notes_path.is_file() and bool(notes_path.read_text(encoding="utf-8").strip())
                    activities.append({
                        "id": act_id,
                        "title": row["title"],
                        "updated_at": row["updated_at"],
                        "default": act_id == default_activity_id,
                        "active": state.mode == "activity" and scope_activity_id == act_id,
                        "paused": state.paused_activity_id == act_id,
                        "has_notes": has_notes,
                    })

            if "mcp_watches" in tables:
                for row in conn.execute("SELECT id, server, event FROM mcp_watches ORDER BY id ASC").fetchall():
                    watches.append({"id": int(row["id"]), "server": row["server"], "event": row["event"]})

            if "schedules" in tables:
                for row in conn.execute(
                    "SELECT id, run_at, text FROM schedules WHERE fired = 0 ORDER BY run_at ASC, id ASC LIMIT 5"
                ).fetchall():
                    schedules.append({"id": int(row["id"]), "run_at": row["run_at"], "text": row["text"]})

            if "background_jobs" in tables:
                for row in conn.execute(
                    "SELECT id, status, prompt, updated_at FROM background_jobs ORDER BY updated_at DESC LIMIT 4"
                ).fetchall():
                    jobs.append({
                        "id": row["id"],
                        "status": row["status"],
                        "prompt": row["prompt"],
                        "updated_at": row["updated_at"],
                    })
        finally:
            conn.close()

    # Classify daemon liveness from heartbeat metadata (works across PID namespaces / Docker)
    started_at: str | None = None
    stopped_at: str | None = None
    updated_at: str | None = None
    thinking = False
    turn_started_at: str | None = None
    background_running = 0

    if not db_exists:
        daemon_status = "not_initialized"
    elif runtime_raw is None:
        daemon_status = "no_status"
    else:
        started_at = runtime_raw.get("started_at")
        stopped_at = runtime_raw.get("stopped_at")
        updated_at = runtime_raw.get("updated_at")
        if stopped_at:
            daemon_status = "stopped"
        else:
            updated_dt = _parse_iso(updated_at)
            age = (
                (now_utc - updated_dt.astimezone(datetime.timezone.utc)).total_seconds()
                if updated_dt is not None
                else float("inf")
            )
            if age <= RUNTIME_STALE_SECONDS:
                daemon_status = "running"
                thinking = bool(runtime_raw.get("thinking"))
                turn_started_at = runtime_raw.get("turn_started_at")
                background_running = int(runtime_raw.get("background_running") or 0)
            else:
                daemon_status = "no_signal"

    running = daemon_status == "running"
    if running and runtime_raw is not None:
        state.active_connector = runtime_raw.get("active_connector", state.active_connector)
        connectors = []
        for entry in runtime_raw.get("connectors") or []:
            name = str(entry.get("name") or "")
            item: dict[str, Any] = {
                "name": name,
                "ok": bool(entry.get("ok", True)),
                "error": str(entry.get("error") or ""),
            }
            if name == "push":
                item["endpoint"] = f"{config.connectors.push.host}:{config.connectors.push.port}"
            connectors.append(item)
        mcp_servers = [
            item for item in runtime_raw.get("mcp") or []
            if item.get("connected") or item["name"] not in config.mcp.servers or config.mcp.servers[item["name"]].enabled
        ]
        loaded_mcp = list(runtime_raw.get("loaded_mcp") or [])
        mcp_live = True
    else:
        connectors = _configured_connectors(config)
        mcp_servers = _configured_mcp(config)
        loaded_mcp = []
        mcp_live = False

    return {
        "agent": {
            "name": config.agent.name,
            "locale": config.agent.locale,
            "timezone": config.agent.timezone,
            "local_time": now_local.isoformat(),
            "quiet_active": quiet_active,
        },
        "daemon": {
            "status": daemon_status,
            "running": running,
            "started_at": started_at,
            "stopped_at": stopped_at,
            "updated_at": updated_at,
            "thinking": thinking,
            "turn_started_at": turn_started_at,
            "background_running": background_running,
        },
        "db_exists": db_exists,
        "state": state.model_dump(),
        "memory": memory,
        "context": {
            "mode": state.mode,
            "used": used,
            "budget": config.runtime.context_token_budget,
        },
        "settings": {
            "provider": config.llm.provider,
            "model": config.llm.model,
            "reasoning": config.llm.reasoning,
            "activity_reasoning": config.llm.activity_reasoning,
            "stt": config.stt.enabled,
            "image": config.image.enabled,
            "image_provider": config.image.provider,
            "quiet_start_hour": config.runtime.quiet_start_hour,
            "quiet_end_hour": config.runtime.quiet_end_hour,
            "activity_interval_seconds": config.runtime.activity_interval_seconds,
            "dialog_idle_minutes": config.runtime.dialog_idle_minutes,
            "context_budget": config.runtime.context_token_budget,
        },
        "connectors": connectors,
        "mcp": {
            "live": mcp_live,
            "loaded": loaded_mcp,
            "servers": mcp_servers,
        },
        "activities": activities,
        "watches": watches,
        "schedules": schedules,
        "jobs": jobs,
        "recent": recent,
    }


def _primary_state(
    status: dict[str, Any],
    now_utc: datetime.datetime,
    now_local: datetime.datetime,
) -> tuple[Text, Text]:
    daemon = status["daemon"]
    state = status["state"]
    kind = daemon["status"]

    if kind == "not_initialized":
        return Text("○ not initialized", style="dim"), Text("start with: yuki run", style="dim")

    if kind == "no_status":
        return Text("? no status yet", style="yellow"), Text("restart yuki to enable live status", style="dim")

    if kind == "stopped":
        stopped = _format_relative(daemon["stopped_at"], now_utc)
        return Text(f"○ stopped {stopped}", style="dim"), Text("start with: yuki run", style="dim")

    if kind == "no_signal":
        updated_dt = _parse_iso(daemon["updated_at"])
        stale_str = (
            _format_duration((now_utc - updated_dt.astimezone(datetime.timezone.utc)).total_seconds())
            if updated_dt is not None
            else "?"
        )
        return Text(f"? no signal for {stale_str}", style="red"), Text("process crashed or hung", style="dim")

    # Running: pick one unified state
    badge = Text()
    if daemon["thinking"]:
        turn_dt = _parse_iso(daemon.get("turn_started_at"))
        elapsed = (
            max(0, int((now_utc - turn_dt.astimezone(datetime.timezone.utc)).total_seconds()))
            if turn_dt is not None
            else 0
        )
        badge.append(f"◐ thinking {elapsed}s" if elapsed >= 1 else "◐ thinking", style="bold yellow")
    else:
        meditate_dt = _parse_iso(state.get("meditate_until"))
        remaining = (
            (meditate_dt.astimezone(datetime.timezone.utc) - now_utc).total_seconds()
            if meditate_dt is not None
            else 0.0
        )
        if remaining > 0:
            until_str = _format_local_stamp(state["meditate_until"], now_local)
            badge.append(f"☾ resting until {until_str}", style="cyan")
            badge.append(f" · {_format_duration(remaining)} left", style="dim")
        elif state.get("mode") == "dialog":
            badge.append("● in dialog", style="green")
        elif state.get("online"):
            badge.append("● running", style="green")
        else:
            badge.append("● idle", style="green")

    return badge, Text()


def _heading(title: str, width: int) -> Text:
    line = Text.assemble((title, f"bold {ACCENT}"))
    if width - line.cell_len >= 6:
        line.append("  " + "─" * (width - line.cell_len - 2), BORDER)
    return line


def _pair(left: Text, right: Text, width: int) -> Text:
    """Keep the value at the right edge, or let it take the next line."""
    gap = width - left.cell_len - right.cell_len
    return Text.assemble(left, " " * gap if gap >= 2 else "\n", right, overflow="fold")


def _context_meter(context: dict[str, Any], width: int) -> Group:
    used, budget = context["used"], context["budget"]
    ratio = used / budget
    color = "#ef94aa" if ratio >= 1 else WARM if ratio >= 0.8 else ACCENT
    percent = "<1%" if 0 < ratio < 0.01 else f"{ratio:.0%}"
    amount = f"~{_format_tokens(used)} / {_format_tokens(budget)}"
    label = Text.assemble(("context", MUTED), ("  " + percent, f"bold {color}"))
    filled = min(width, max(int(used > 0), round(width * ratio)))
    bar = Text.assemble(("━" * filled, color), ("─" * (width - filled), BORDER))
    return Group(_pair(label, Text(amount, MUTED), width), bar)


def _agenda(status: dict[str, Any], width: int, now_local: datetime.datetime, show_all: bool) -> Group:
    state = status["state"]
    daemon = status["daemon"]
    memory = status["memory"]
    active = next((item for item in status["activities"] if item["active"]), None)
    paused = next((item for item in status["activities"] if item["paused"] and not item["active"]), None)
    heading = f"bold {ACCENT}"

    lines = []
    if not daemon["running"] and not status["db_exists"]:
        lines.append(Text("No saved activity yet", MUTED))
    else:
        label = "now" if daemon["running"] else "last session"
        until = _parse_iso(state["meditate_until"])
        if daemon["running"] and not daemon["thinking"] and until is not None and until > now_local:
            label = "on hold"
        lines.append(_pair(Text(label, heading), Text(state["mode"], MUTED), width))
        if state["mode"] == "dialog":
            for name, field in (("last message", "last_user_message_at"), ("last reply", "last_agent_message_at")):
                if state[field]:
                    lines.append(_pair(Text(name, MUTED), Text(_format_relative(state[field], now_local)), width))
        elif active:
            lines.append(Text(active["title"], "bold", overflow="fold"))
            if memory["focus"]:
                lines.append(Text(textwrap.fill(memory["focus"], width=max(4, width), max_lines=2, placeholder="…"), MUTED))
        else:
            lines.append(Text("No activity selected", MUTED))

        if daemon["background_running"]:
            lines.append(_pair(Text("background jobs", MUTED), Text(str(daemon["background_running"])), width))

    if paused:
        lines.extend([Text(), Text("paused", heading), Text(paused["title"], overflow="fold")])

    schedules = status["schedules"]
    if schedules:
        lines.extend([Text(), _pair(Text("scheduled", heading), Text(now_local.tzname() or "", MUTED), width)])
        visible = schedules if show_all else schedules[:3]
        for item in visible:
            stamp = _format_local_stamp(item["run_at"], now_local)
            run_at = _parse_iso(item["run_at"])
            color = WARM if run_at and run_at < now_local else MUTED
            body = textwrap.fill(
                " ".join(item["text"].split()), width=max(4, width - len(stamp) - 2),
                max_lines=None if show_all else 2, placeholder="…",
            )
            indent = " " * (len(stamp) + 2)
            lines.append(Text.assemble((stamp, color), "  ", body.replace("\n", "\n" + indent), overflow="fold"))
        if not show_all and len(schedules) > 3:
            lines.append(Text("more with --all", MUTED))
    else:
        lines.extend([Text(), _pair(Text("scheduled", heading), Text("none", MUTED), width)])

    lines.extend([
        Text(),
        Text("working memory", heading),
        _pair(Text("active messages", MUTED), Text(str(memory["active"])), width),
        _pair(Text("summaries", MUTED), Text(str(memory["summaries"])), width),
    ])
    last_talk = max(state["last_user_message_at"] or "", state["last_agent_message_at"] or "")
    if last_talk and state["mode"] != "dialog":
        lines.append(_pair(Text("last chat", MUTED), Text(_format_relative(last_talk, now_local)), width))

    return Group(*lines)


def _overview(status: dict[str, Any], width: int, now_local: datetime.datetime, show_all: bool) -> RenderableType:
    now_utc = now_local.astimezone(datetime.timezone.utc)
    badge, hint = _primary_state(status, now_utc, now_local)
    title = Text.assemble((status["agent"]["name"], f"bold {ACCENT}"), "   ", badge)
    daemon = status["daemon"]
    settings = status["settings"]
    framed = width >= 40 and title.cell_len <= width - 8
    split = width >= 74
    inner = width - 6 if framed else width
    left_width = (inner - 5) * 55 // 100 if split else inner
    lines: list[RenderableType] = []
    if not framed:
        lines.extend([title, Text()])
    if daemon["running"]:
        started = _parse_iso(daemon["started_at"])
        if started:
            uptime = _format_duration((now_utc - started).total_seconds())
            lines.append(_pair(Text("uptime", MUTED), Text(uptime), left_width))
    elif hint:
        lines.append(_pair(Text("hint", MUTED), hint, left_width))

    state = status["state"]
    connector = state["active_connector"]
    if not connector and daemon["running"]:
        routes = [item["name"] for item in status["connectors"] if item["ok"] and item["name"] != "push"]
        if len(routes) == 1:
            connector = routes[0]
    lines.append(_pair(Text("connector", MUTED), Text(connector or "—"), left_width))
    lines.append(Text())

    incoming = state["total_input_tokens"]
    outgoing = state["total_output_tokens"]
    lines.extend([
        _pair(Text("model", MUTED), Text(settings["model"], "bold"), left_width),
        _pair(Text("provider", MUTED), Text(settings["provider"]), left_width),
        Text(),
        _context_meter(status["context"], left_width),
        Text(),
        _pair(Text("tokens · all time", f"bold {ACCENT}"), Text(f"{incoming + outgoing:,}"), left_width),
        _pair(Text("  input", MUTED), Text(f"{incoming:,}"), left_width),
        _pair(Text("  output", MUTED), Text(f"{outgoing:,}"), left_width),
        Text(),
        _connections(status, left_width, show_all),
    ])
    if split:
        right_width = inner - left_width - 5
        body = Table(
            box=box.SQUARE, show_edge=False, show_header=False, border_style=BORDER,
            padding=(0, 2), pad_edge=False, expand=True,
        )
        body.add_column(width=left_width, overflow="fold")
        body.add_column(width=right_width, overflow="fold")
        body.add_row(Group(*lines), _agenda(status, right_width, now_local, show_all))
    else:
        body = Group(*lines, Text(), _agenda(status, inner, now_local, show_all))

    if framed:
        return Panel(body, title=title, title_align="left", padding=(1, 2), border_style="#51475f")
    return body


def _connections(status: dict[str, Any], width: int, show_all: bool) -> Group:
    mcp = status["mcp"]
    servers = mcp["servers"]
    loaded = set(mcp["loaded"])
    if not servers:
        detail = Text("none", MUTED)
    elif mcp["live"]:
        count = sum(bool(server.get("connected")) for server in servers)
        detail = Text(f"{count}/{len(servers)} connected", MUTED if count == len(servers) else "yellow")
    else:
        detail = Text(f"{len(servers)} configured", MUTED)

    lines = [_pair(Text("MCP", f"bold {ACCENT}"), detail, width)]
    for server in servers:
        connected = server.get("connected")
        if not mcp["live"]:
            marker, label = Text("  ○ ", MUTED), "on demand" if server.get("deferred") else ""
        elif not connected:
            marker, label = Text("  ○ ", "yellow"), "failed" if server.get("error") else "offline"
        elif server.get("deferred"):
            marker = Text("  ● ", GOOD)
            label = "loaded" if server["name"] in loaded else "on demand"
        else:
            marker, label = Text("  ● ", GOOD), "ready" if show_all else ""

        marker.append(server["name"], "default")
        if show_all and connected:
            marker.append(f" ({server.get('tools', 0)}t, {server.get('events', 0)}e)", MUTED)
        if label:
            tag = Text(label, MUTED if connected or not mcp["live"] else "yellow")
            marker = _pair(marker, tag, width)
        lines.append(marker)

    return Group(*lines)


def _connectors(status: dict[str, Any], width: int) -> Group:
    lines = [_heading("connectors", width)]
    for item in status["connectors"]:
        ok = item["ok"]
        line = Text("  ● ", GOOD) if ok else Text("  ○ ", MUTED if ok is None else "red")
        line.append(item["name"], "default")
        if item.get("endpoint"):
            line.append(f"  {item['endpoint']}", MUTED)
        if ok is False:
            line.append("  failed", "red")
        lines.append(line)
    return Group(*lines)


def render_status(
    status: dict[str, Any],
    *,
    show_all: bool = False,
    width: int = 80,
    show_recent: bool = False,
    watching: bool = False,
    db_busy: bool = False,
) -> Group:
    """Keep the overview focused on the agent, model, context and MCP connections."""
    agent = status["agent"]
    daemon = status["daemon"]
    state = status["state"]
    settings = status["settings"]
    tz = ZoneInfo(agent["timezone"])
    parsed_now = _parse_iso(agent["local_time"])
    now_local = parsed_now.astimezone(tz) if parsed_now is not None else datetime.datetime.now(tz)

    margin = 1 if width >= 44 else 0
    body_width = min(112, width - margin * 2)
    blocks: list[RenderableType] = [_overview(status, body_width, now_local, show_all)]

    if show_all:
        summary = status["memory"]["summary"]
        if summary and summary["text"]:
            stamp = _format_local_stamp(summary["created_at"], now_local)
            blocks.extend([
                Text(), _heading(f"last summary · {stamp}", body_width),
                Padding(Text(summary["text"], overflow="fold"), (0, 0, 0, 2)),
            ])
        if status["connectors"]:
            blocks.extend([Text(), _connectors(status, body_width)])
        meta = Table.grid(expand=True, padding=(0, 2))
        meta.add_column(style=MUTED, width=10, overflow="fold")
        meta.add_column(ratio=1, overflow="fold")
        extras = []
        reasoning = settings["reasoning"]
        if state["mode"] == "activity" and settings["activity_reasoning"] is not None:
            reasoning = settings["activity_reasoning"]
        if reasoning not in ("", "none", None):
            extras.append(f"reasoning {reasoning}")
        if settings["stt"]:
            extras.append("stt")
        if settings["image"]:
            extras.append("image")
        if extras:
            meta.add_row("features", Text("\n".join(extras)))

        q_start = settings["quiet_start_hour"]
        q_end = settings["quiet_end_hour"]
        quiet_str = f"quiet {q_start:02d}–{q_end:02d}" if q_start != q_end else "quiet off"
        quiet = quiet_str + (" (active)" if agent["quiet_active"] else "")
        meta.add_row("clock", Text(f"{agent['timezone']} · {quiet}"))
        meta.add_row("runtime", Text(
            f"tick {settings['activity_interval_seconds']:g}s · idle {settings['dialog_idle_minutes']:g}m"
        ))

        if status["watches"]:
            watch_str = "\n".join(f"{item['server']}: {item['event']}" for item in status["watches"])
            meta.add_row("watches", Text(watch_str, style="dim"))

        if status["activities"]:
            act_parts: list[str] = []
            for item in status["activities"]:
                tag = "▸ " if item["active"] else ("⏸ " if item["paused"] else "")
                suffix = " (notes)" if item["has_notes"] else ""
                act_parts.append(f"{tag}{item['title']}{suffix}")
            meta.add_row("activities", Text("\n".join(act_parts), style="dim"))

        blocks.extend([Text(), _heading("details", body_width), Padding(meta, (0, 0, 0, 2))])

    if (show_all or show_recent) and status["recent"]:
        feed = Table.grid(expand=True, padding=(0, 2))
        feed.add_column(style="dim", no_wrap=True)
        feed.add_column(style="dim", no_wrap=True)
        feed.add_column(ratio=1, no_wrap=True, overflow="ellipsis")

        for item in status["recent"]:
            stamp = _format_local_stamp(item["created_at"], now_local)
            if item["role"] == "user":
                who = "you"
            elif item["role"] == "assistant":
                who = agent["name"]
            else:
                who = item["source"]
            feed.add_row(stamp, Text(who), Text(item["preview"]))

        blocks.extend([Text(), _heading("recent", body_width), Padding(feed, (0, 0, 0, 2))])

    if show_all and status["jobs"]:
        queue = Table.grid(expand=True, padding=(0, 2))
        queue.add_column(style="dim", no_wrap=True)
        queue.add_column(style="dim", no_wrap=True)
        queue.add_column(ratio=1, no_wrap=True, overflow="ellipsis")

        for job in status["jobs"]:
            label = "bg" if job["status"] == "running" else f"bg:{job['status']}"
            queue.add_row(label, job["id"], Text(" ".join(job["prompt"].split())))

        blocks.extend([Text(), _heading("queue", body_width), Padding(queue, (0, 0, 0, 2))])

    errors: list[tuple[str, str]] = []
    if daemon["running"]:
        for item in status["connectors"]:
            if item.get("ok") is False:
                errors.append((item["name"], item.get("error") or "failed to start"))
        for item in status["mcp"]["servers"]:
            if item.get("error"):
                errors.append((item["name"], str(item["error"])))

    if errors:
        err_table = Table.grid(expand=True, padding=(0, 2))
        err_table.add_column(no_wrap=True)
        err_table.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        for name, reason in errors:
            left = Text("✖ ", style="red")
            left.append(name, style="red")
            err_table.add_row(left, Text(reason, style="dim"))
        blocks.extend([Text(""), err_table])

    if watching:
        footer = Text("watching · Ctrl+C to exit", style="dim")
        if db_busy:
            footer.append(" · db busy", style="yellow")
        blocks.extend([Text(""), footer])

    vertical = 0 if watching else 1
    return Group(Padding(Group(*blocks), (vertical, width - body_width - margin, vertical, margin)))


def watch_status(
    config: YukiConfig,
    console: Console,
    *,
    show_all: bool = False,
    recent_limit: int | None = None,
) -> int:
    """Fullscreen live status monitor refreshing once per second until Ctrl+C."""

    limit = (15 if show_all else 0) if recent_limit is None else recent_limit
    last_snapshot: dict[str, Any] | None = None

    def _frame() -> Group:
        nonlocal last_snapshot
        busy = False
        try:
            last_snapshot = collect_status(config, recent_limit=limit)
        except sqlite3.OperationalError:
            busy = True
            if last_snapshot is None:
                return Group(Text("  waiting for database…", style="yellow"))

        def render(snapshot: dict[str, Any]) -> Group:
            return render_status(
                snapshot, show_all=show_all, show_recent=limit > 0, width=console.width,
                watching=True, db_busy=busy,
            )

        if recent_limit is None and last_snapshot["recent"]:
            # Allow for variable-height art, wrapped names, jobs and connection errors.
            base = render({**last_snapshot, "recent": []})
            space = console.height - len(console.render_lines(base)) - 2
            if space <= 0:
                return base
            return render({**last_snapshot, "recent": last_snapshot["recent"][-space:]})
        return render(last_snapshot)

    try:
        with Live(_frame(), console=console, screen=True, refresh_per_second=4) as live:
            while True:
                time.sleep(1.0)
                live.update(_frame())
    except KeyboardInterrupt:
        return 0
