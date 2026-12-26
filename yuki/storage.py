"""Minimal SQLite + FTS5 storage for messages, summaries, activities, jobs and state."""

from pathlib import Path
from typing import Any

import datetime
import json
import re

import aiosqlite

from yuki.models import (
    BackgroundJob,
    ScheduledItem,
    StoredMessage,
    SummaryRecord,
    EngineState,
    ToolCall,
    Activity,
    utc_now,
    Mode,
)


DEFAULT_ACTIVITY_ID = 0
DEFAULT_ACTIVITY_TITLE = "Monologue"
DEFAULT_ACTIVITY_DESCRIPTION = "Private inner space for reflection, resting, or deciding what to do next."


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS kv_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    activity_id INTEGER,
    connector TEXT NOT NULL DEFAULT 'system',
    chat_id TEXT NOT NULL DEFAULT '',
    external_id TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    reasoning TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    tool_call_id TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL DEFAULT '',
    image_data_url TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    deleted INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    edited_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_messages_mode_active
    ON messages (mode, activity_id, archived, deleted, id);
CREATE INDEX IF NOT EXISTS idx_messages_external
    ON messages (connector, chat_id, external_id);

CREATE UNIQUE INDEX IF NOT EXISTS idx_app_event
    ON messages (connector, external_id)
    WHERE role = 'system' AND connector IN ('push', 'mcp') AND external_id != '';

CREATE TABLE IF NOT EXISTS mcp_watches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    server TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    event TEXT NOT NULL,
    arguments_json TEXT NOT NULL DEFAULT '{}',
    cursor TEXT NOT NULL DEFAULT '',
    UNIQUE (server, endpoint, event, arguments_json)
);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    content='messages',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF content, deleted ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
    INSERT INTO messages_fts(rowid, content)
    SELECT new.id, CASE WHEN new.deleted = 0 THEN new.content ELSE '' END;
END;

CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    activity_id INTEGER,
    text TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS summaries_fts USING fts5(
    text,
    content='summaries',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS summaries_ai AFTER INSERT ON summaries BEGIN
    INSERT INTO summaries_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS activities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS background_jobs (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    research INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'queued',
    result TEXT NOT NULL DEFAULT '',
    connector TEXT NOT NULL DEFAULT '',
    chat_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS schedules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    text TEXT NOT NULL,
    fired INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""


def _fts_term(token: str) -> str:
    clean = token.lower()
    if any("\u0400" <= ch <= "\u04ff" for ch in clean):
        if len(clean) >= 7:
            clean = clean[:-2]
        elif len(clean) >= 5:
            clean = clean[:-1]
    elif len(clean) >= 5 and clean.endswith("s") and not clean.endswith("ss"):
        clean = clean[:-1]
    return f'"{clean}"*'


def _build_fts_queries(query: str) -> list[str]:
    tokens = re.findall(r"\w+", query)
    if not tokens:
        return []

    filtered = [token for token in tokens if len(token) >= 2] or tokens
    terms = [_fts_term(token) for token in filtered]
    if len(terms) == 1:
        return [terms[0]]

    return [" ".join(terms), " OR ".join(terms)]


def _normalize_until(until: str) -> str:
    clean = until.strip()
    if len(clean) == 10 and clean[4:5] == "-" and clean[7:8] == "-":
        return clean + "\uffff"
    return clean


def _row_to_message(row: aiosqlite.Row) -> StoredMessage:
    raw_calls = json.loads(row["tool_calls_json"] or "[]")
    return StoredMessage(
        id=row["id"],
        mode=row["mode"],
        activity_id=row["activity_id"],
        connector=row["connector"],
        chat_id=row["chat_id"],
        external_id=row["external_id"],
        role=row["role"],
        content=row["content"],
        reasoning=row["reasoning"],
        tool_calls=[ToolCall(**item) for item in raw_calls],
        tool_call_id=row["tool_call_id"],
        tool_name=row["tool_name"],
        image_data_url=row["image_data_url"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        deleted=bool(row["deleted"]),
        archived=bool(row["archived"]),
        created_at=row["created_at"],
        edited_at=row["edited_at"],
    )


class Storage:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._default_activity_ensured = False

    async def open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        self._default_activity_ensured = False
        await self._conn.executescript(SCHEMA_SQL)
        await self._migrate_event_index()
        await self._migrate_monologue_mode()

    async def close(self) -> None:
        self._default_activity_ensured = False
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Storage is not open")

        return self._conn

    async def _ensure_default_activity(self) -> int:
        if self._default_activity_ensured:
            return DEFAULT_ACTIVITY_ID

        existing = await self.get_activity(DEFAULT_ACTIVITY_ID)
        if existing is None:
            now = utc_now()
            await self.conn.execute(
                "INSERT INTO activities (id, title, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (DEFAULT_ACTIVITY_ID, DEFAULT_ACTIVITY_TITLE, DEFAULT_ACTIVITY_DESCRIPTION, now, now),
            )

        cursor = await self.conn.execute("SELECT value FROM kv_state WHERE key = 'default_activity_id'")
        row = await cursor.fetchone()
        if row is None or str(row["value"]) != str(DEFAULT_ACTIVITY_ID):
            await self.conn.execute(
                "INSERT INTO kv_state (key, value) VALUES ('default_activity_id', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(DEFAULT_ACTIVITY_ID),),
            )

        self._default_activity_ensured = True
        return DEFAULT_ACTIVITY_ID

    async def get_default_activity_id(self) -> int:
        if self._default_activity_ensured:
            return DEFAULT_ACTIVITY_ID

        activity_id = await self._ensure_default_activity()
        await self.conn.commit()
        return activity_id

    async def _migrate_event_index(self) -> None:
        cursor = await self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_app_event'"
        )
        row = await cursor.fetchone()
        if row is not None and "'mcp'" not in (row["sql"] or ""):
            await self.conn.execute("DROP INDEX idx_app_event")
            await self.conn.execute(
                "CREATE UNIQUE INDEX idx_app_event ON messages (connector, external_id) "
                "WHERE role = 'system' AND connector IN ('push', 'mcp') AND external_id != ''"
            )
            await self.conn.commit()

    async def _migrate_monologue_mode(self) -> None:
        old_default_id: int | None = None
        cursor = await self.conn.execute("SELECT value FROM kv_state WHERE key = 'default_activity_id'")
        row = await cursor.fetchone()
        if row is not None and str(row["value"]).isdigit():
            candidate = int(row["value"])
            if candidate != DEFAULT_ACTIVITY_ID:
                old_default_id = candidate

        if old_default_id is not None:
            old_activity = await self.get_activity(old_default_id)
            if old_activity is not None and await self.get_activity(DEFAULT_ACTIVITY_ID) is None:
                await self.conn.execute(
                    "INSERT INTO activities (id, title, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        DEFAULT_ACTIVITY_ID,
                        old_activity.title,
                        old_activity.description,
                        old_activity.created_at,
                        old_activity.updated_at,
                    ),
                )
            await self.conn.execute(
                "UPDATE messages SET activity_id = ? WHERE activity_id = ?",
                (DEFAULT_ACTIVITY_ID, old_default_id),
            )
            await self.conn.execute(
                "UPDATE summaries SET activity_id = ? WHERE activity_id = ?",
                (DEFAULT_ACTIVITY_ID, old_default_id),
            )
            if old_activity is not None:
                await self.conn.execute("DELETE FROM activities WHERE id = ?", (old_default_id,))

        default_id = await self._ensure_default_activity()

        await self.conn.execute(
            """
            UPDATE messages
            SET mode = 'activity', activity_id = COALESCE(activity_id, ?)
            WHERE mode = 'monologue' OR (mode = 'activity' AND activity_id IS NULL)
            """,
            (default_id,),
        )
        await self.conn.execute(
            """
            UPDATE summaries
            SET mode = 'activity', activity_id = COALESCE(activity_id, ?)
            WHERE mode = 'monologue' OR (mode = 'activity' AND activity_id IS NULL)
            """,
            (default_id,),
        )

        cursor = await self.conn.execute("SELECT value FROM kv_state WHERE key = 'engine_state'")
        row = await cursor.fetchone()
        if row is not None:
            raw = json.loads(row["value"])
            if isinstance(raw, dict):
                changed = False
                if old_default_id is not None and raw.get("active_activity_id") == old_default_id:
                    raw["active_activity_id"] = default_id
                    changed = True
                paused_id = raw.get("paused_activity_id")
                if paused_id is not None and paused_id in (old_default_id, default_id):
                    raw["paused_activity_id"] = None
                    changed = True
                if raw.get("mode") == "monologue":
                    raw["mode"] = "activity"
                    if raw.get("active_activity_id") is None:
                        raw["active_activity_id"] = default_id
                    changed = True
                elif raw.get("mode") == "activity" and raw.get("active_activity_id") is None:
                    raw["active_activity_id"] = default_id
                    changed = True

                if changed:
                    await self.conn.execute(
                        "UPDATE kv_state SET value = ? WHERE key = 'engine_state'",
                        (json.dumps(raw, ensure_ascii=False),),
                    )

        await self.conn.commit()

    async def load_state(self) -> EngineState:
        cursor = await self.conn.execute("SELECT value FROM kv_state WHERE key = 'engine_state'")
        row = await cursor.fetchone()
        if row is None:
            return EngineState(mode="activity", active_activity_id=await self.get_default_activity_id())

        raw = json.loads(row["value"])
        if isinstance(raw, dict) and raw.get("mode") == "monologue":
            raw["mode"] = "activity"

        state = EngineState.model_validate(raw)
        if state.mode == "activity":
            if state.active_activity_id is None or await self.get_activity(state.active_activity_id) is None:
                state.active_activity_id = await self.get_default_activity_id()

        return state

    async def save_state(self, state: EngineState) -> None:
        # A concurrent chat or background worker may already have recorded more usage.
        await self.conn.execute(
            """
            INSERT INTO kv_state (key, value) VALUES ('engine_state', ?)
            ON CONFLICT(key) DO UPDATE SET value = json_set(
                excluded.value,
                '$.total_input_tokens', MAX(?, COALESCE(json_extract(value, '$.total_input_tokens'), 0)),
                '$.total_output_tokens', MAX(?, COALESCE(json_extract(value, '$.total_output_tokens'), 0))
            )
            """,
            (state.model_dump_json(), state.total_input_tokens, state.total_output_tokens),
        )
        await self.conn.commit()

    async def record_usage(self, state: EngineState, incoming: int, outgoing: int) -> None:
        """Increment persisted counters without replacing another session's state."""
        rows = await self.conn.execute_fetchall(
            """
            INSERT INTO kv_state (key, value) VALUES ('engine_state', json_set(
                ?, '$.total_input_tokens', ?, '$.total_output_tokens', ?
            ))
            ON CONFLICT(key) DO UPDATE SET value = json_set(
                value,
                '$.total_input_tokens', COALESCE(json_extract(value, '$.total_input_tokens'), 0) + ?,
                '$.total_output_tokens', COALESCE(json_extract(value, '$.total_output_tokens'), 0) + ?
            )
            RETURNING json_extract(value, '$.total_input_tokens'), json_extract(value, '$.total_output_tokens')
            """,
            (state.model_dump_json(), state.total_input_tokens + incoming, state.total_output_tokens + outgoing,
             incoming, outgoing),
        )
        await self.conn.commit()
        state.total_input_tokens = max(state.total_input_tokens, rows[0][0])
        state.total_output_tokens = max(state.total_output_tokens, rows[0][1])

    async def save_runtime_status(self, status: dict[str, Any] | None) -> None:
        if status is None:
            await self.conn.execute("DELETE FROM kv_state WHERE key = 'runtime_status'")
        else:
            await self.conn.execute(
                "INSERT INTO kv_state (key, value) VALUES ('runtime_status', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (json.dumps(status, ensure_ascii=False),),
            )
        await self.conn.commit()

    async def add_message(self, message: StoredMessage) -> StoredMessage:
        calls_json = json.dumps([item.model_dump() for item in message.tool_calls], ensure_ascii=False)
        meta_json = json.dumps(message.metadata, ensure_ascii=False)
        cursor = await self.conn.execute(
            """
            INSERT INTO messages (
                mode, activity_id, connector, chat_id, external_id, role,
                content, reasoning, tool_calls_json, tool_call_id, tool_name,
                image_data_url, metadata_json, deleted, archived, created_at, edited_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (connector, external_id)
                WHERE role = 'system' AND connector IN ('push', 'mcp') AND external_id != ''
                DO NOTHING
            """,
            (
                message.mode,
                message.activity_id,
                message.connector,
                message.chat_id,
                message.external_id,
                message.role,
                message.content,
                message.reasoning,
                calls_json,
                message.tool_call_id,
                message.tool_name,
                message.image_data_url,
                meta_json,
                int(message.deleted),
                int(message.archived),
                message.created_at,
                message.edited_at,
            ),
        )
        await self.conn.commit()
        message.id = cursor.lastrowid if cursor.rowcount else 0
        return message

    async def get_active_messages(
        self,
        mode: Mode,
        activity_id: int | None = None,
        limit: int = 200,
    ) -> list[StoredMessage]:
        if mode == "activity":
            cursor = await self.conn.execute(
                """
                SELECT * FROM messages
                WHERE mode = 'activity' AND activity_id IS ? AND archived = 0 AND deleted = 0
                ORDER BY id DESC LIMIT ?
                """,
                (activity_id, limit),
            )
        else:
            cursor = await self.conn.execute(
                """
                SELECT * FROM messages
                WHERE mode = ? AND archived = 0 AND deleted = 0
                ORDER BY id DESC LIMIT ?
                """,
                (mode, limit),
            )

        rows = await cursor.fetchall()
        return [_row_to_message(row) for row in reversed(rows)]

    async def get_recent_chat(self, connector: str, chat_id: str, limit: int = 16) -> list[StoredMessage]:
        cursor = await self.conn.execute(
            """
            SELECT * FROM messages
            WHERE mode = 'dialog' AND connector = ? AND chat_id = ? AND deleted = 0
              AND role IN ('user', 'assistant') AND tool_calls_json = '[]' AND content != ''
            ORDER BY id DESC LIMIT ?
            """,
            (connector, chat_id, limit),
        )
        return [_row_to_message(row) for row in reversed(await cursor.fetchall())]

    async def get_recent_conversation_starters(
        self,
        connector: str,
        chat_id: str,
        *,
        gap_minutes: float = 30.0,
        limit: int = 5,
    ) -> list[str]:
        if not connector or not chat_id:
            return []

        cursor = await self.conn.execute(
            """
            SELECT role, created_at FROM messages
            WHERE mode = 'dialog' AND connector = ? AND chat_id = ? AND deleted = 0
              AND role IN ('user', 'assistant') AND tool_calls_json = '[]' AND content != ''
            ORDER BY id DESC LIMIT 200
            """,
            (connector, chat_id),
        )
        rows = list(reversed(await cursor.fetchall()))
        if not rows:
            return []

        gap_seconds = gap_minutes * 60.0
        starters: list[str] = []
        prev_ts: datetime.datetime | None = None
        for row in rows:
            try:
                ts = datetime.datetime.fromisoformat(row["created_at"])
            except (TypeError, ValueError):
                continue
            if prev_ts is None or (ts - prev_ts).total_seconds() >= gap_seconds:
                starters.append(str(row["role"]))
            prev_ts = ts

        return starters[-limit:]

    async def get_recent_messages(
        self,
        mode: Mode | None = None,
        limit: int = 50,
    ) -> list[StoredMessage]:
        if mode is not None:
            cursor = await self.conn.execute(
                "SELECT * FROM messages WHERE mode = ? AND deleted = 0 ORDER BY id DESC LIMIT ?",
                (mode, limit),
            )
        else:
            cursor = await self.conn.execute(
                "SELECT * FROM messages WHERE deleted = 0 ORDER BY id DESC LIMIT ?",
                (limit,),
            )

        rows = await cursor.fetchall()
        return [_row_to_message(row) for row in reversed(rows)]

    async def find_by_external_id(
        self,
        connector: str,
        chat_id: str,
        external_id: str,
    ) -> StoredMessage | None:
        cursor = await self.conn.execute(
            """
            SELECT * FROM messages
            WHERE connector = ? AND chat_id = ? AND external_id = ? AND deleted = 0
            ORDER BY id DESC LIMIT 1
            """,
            (connector, chat_id, external_id),
        )
        row = await cursor.fetchone()
        return _row_to_message(row) if row is not None else None

    async def edit_by_external_id(
        self,
        connector: str,
        chat_id: str,
        external_id: str,
        new_text: str,
    ) -> StoredMessage | None:
        existing = await self.find_by_external_id(connector, chat_id, external_id)
        if existing is None:
            return None

        edited_at = utc_now()
        await self.conn.execute(
            "UPDATE messages SET content = ?, edited_at = ? WHERE id = ?",
            (new_text, edited_at, existing.id),
        )
        await self.conn.commit()
        existing.content = new_text
        existing.edited_at = edited_at
        return existing

    async def get_last_user_message(self, connector: str, chat_id: str) -> StoredMessage | None:
        cursor = await self.conn.execute(
            """
            SELECT * FROM messages
            WHERE mode = 'dialog' AND connector = ? AND chat_id = ? AND role = 'user'
              AND external_id != '' AND deleted = 0
            ORDER BY id DESC LIMIT 1
            """,
            (connector, chat_id),
        )
        row = await cursor.fetchone()
        return _row_to_message(row) if row is not None else None

    async def delete_by_external_id(
        self,
        connector: str,
        chat_id: str,
        external_id: str,
    ) -> list[int]:
        cursor = await self.conn.execute(
            """
            SELECT id FROM messages
            WHERE connector = ? AND chat_id = ? AND external_id = ? AND deleted = 0
            """,
            (connector, chat_id, external_id),
        )
        ids = [int(row["id"]) for row in await cursor.fetchall()]
        if not ids:
            return []

        placeholders = ",".join("?" for _ in ids)
        await self.conn.execute(
            f"UPDATE messages SET deleted = 1, content = '', reasoning = '', image_data_url = NULL WHERE id IN ({placeholders})",
            ids,
        )
        await self.conn.commit()
        return ids

    async def archive_messages(self, message_ids: list[int]) -> None:
        if not message_ids:
            return

        placeholders = ",".join("?" for _ in message_ids)
        await self.conn.execute(
            f"UPDATE messages SET archived = 1 WHERE id IN ({placeholders})",
            message_ids,
        )
        await self.conn.commit()

    async def add_summary(self, summary: SummaryRecord) -> SummaryRecord:
        cursor = await self.conn.execute(
            """
            INSERT INTO summaries (mode, activity_id, text, started_at, ended_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (summary.mode, summary.activity_id, summary.text, summary.started_at, summary.ended_at, summary.created_at),
        )
        await self.conn.commit()
        summary.id = cursor.lastrowid or 0
        return summary

    async def get_recent_summaries(self, limit: int = 12) -> list[SummaryRecord]:
        cursor = await self.conn.execute(
            "SELECT * FROM summaries ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [SummaryRecord(**dict(row)) for row in reversed(rows)]

    async def get_context_counts(self, activity_id: int | None = None) -> dict[str, dict[str, int]]:
        stats: dict[str, dict[str, int]] = {
            "dialog": {"active": 0, "archived": 0, "summaries": 0},
            "activity": {"active": 0, "archived": 0, "summaries": 0},
        }
        cursor = await self.conn.execute(
            "SELECT archived, COUNT(*) FROM messages WHERE mode = 'dialog' AND deleted = 0 GROUP BY archived"
        )
        for archived, count in await cursor.fetchall():
            stats["dialog"]["archived" if archived else "active"] = int(count)

        cursor = await self.conn.execute("SELECT COUNT(*) FROM summaries WHERE mode = 'dialog'")
        row = await cursor.fetchone()
        stats["dialog"]["summaries"] = int(row[0]) if row else 0

        if activity_id is None:
            cursor = await self.conn.execute(
                "SELECT archived, COUNT(*) FROM messages WHERE mode = 'activity' AND deleted = 0 GROUP BY archived"
            )
            sum_cursor = await self.conn.execute("SELECT COUNT(*) FROM summaries WHERE mode = 'activity'")
        else:
            cursor = await self.conn.execute(
                """
                SELECT archived, COUNT(*) FROM messages
                WHERE mode = 'activity' AND activity_id = ? AND deleted = 0
                GROUP BY archived
                """,
                (activity_id,),
            )
            sum_cursor = await self.conn.execute(
                "SELECT COUNT(*) FROM summaries WHERE mode = 'activity' AND activity_id = ?",
                (activity_id,),
            )

        for archived, count in await cursor.fetchall():
            stats["activity"]["archived" if archived else "active"] = int(count)

        sum_row = await sum_cursor.fetchone()
        stats["activity"]["summaries"] = int(sum_row[0]) if sum_row else 0
        return stats

    async def search_history(
        self,
        query: str = "",
        limit: int = 10,
        *,
        mode: Mode | None = None,
        since: str = "",
        until: str = "",
        include_tools: bool = False,
    ) -> list[dict]:
        query = query.strip()
        since_val = since.strip()
        until_val = _normalize_until(until)
        results: list[dict] = []
        seen: set[str] = set()

        def _append(entry: dict) -> None:
            ref = entry["ref"]
            if ref not in seen and len(results) < limit:
                seen.add(ref)
                results.append(entry)

        def _summary_filters(prefix: str = "") -> tuple[list[str], list[object]]:
            where: list[str] = []
            params: list[object] = []
            if mode is not None:
                where.append(f"{prefix}mode = ?")
                params.append(mode)
            if since_val:
                where.append(f"{prefix}ended_at >= ?")
                params.append(since_val)
            if until_val:
                where.append(f"{prefix}started_at <= ?")
                params.append(until_val)
            return where, params

        def _message_filters(prefix: str = "") -> tuple[list[str], list[object]]:
            where = [f"{prefix}deleted = 0", f"{prefix}content != ''"]
            params: list[object] = []
            if not include_tools:
                where.append(f"{prefix}role != 'tool'")
            if mode is not None:
                where.append(f"{prefix}mode = ?")
                params.append(mode)
            if since_val:
                where.append(f"{prefix}created_at >= ?")
                params.append(since_val)
            if until_val:
                where.append(f"{prefix}created_at <= ?")
                params.append(until_val)
            return where, params

        def _summary_entry(row: aiosqlite.Row) -> dict:
            return {
                "ref": f"summary:{row['id']}",
                "mode": row["mode"],
                "activity_id": row["activity_id"],
                "time": row["ended_at"],
                "snippet": row["text"][:300],
            }

        def _message_entry(row: aiosqlite.Row) -> dict:
            entry = {
                "ref": f"message:{row['id']}",
                "mode": row["mode"],
                "activity_id": row["activity_id"],
                "role": row["role"],
                "time": row["created_at"],
                "snippet": row["content"][:300],
            }
            if row["tool_name"]:
                entry["tool_name"] = row["tool_name"]
            return entry

        if not query:
            s_where, s_params = _summary_filters()
            clause = ("WHERE " + " AND ".join(s_where)) if s_where else ""
            cursor = await self.conn.execute(
                f"SELECT id, mode, activity_id, ended_at, text FROM summaries {clause} ORDER BY id DESC LIMIT ?",
                (*s_params, limit),
            )
            for row in await cursor.fetchall():
                _append(_summary_entry(row))

            if not results and (since_val or until_val):
                m_where, m_params = _message_filters()
                cursor = await self.conn.execute(
                    f"""
                    SELECT id, mode, activity_id, role, tool_name, created_at, content
                    FROM messages
                    WHERE {' AND '.join(m_where)}
                    ORDER BY id DESC LIMIT ?
                    """,
                    (*m_params, limit),
                )
                for row in await cursor.fetchall():
                    _append(_message_entry(row))

            return results

        fts_queries = _build_fts_queries(query)
        if not fts_queries:
            return results

        for fts_query in fts_queries:
            if len(results) >= limit:
                break

            s_where, s_params = _summary_filters("s.")
            cursor = await self.conn.execute(
                f"""
                SELECT s.id, s.mode, s.activity_id, s.ended_at, s.text
                FROM summaries_fts f
                JOIN summaries s ON s.id = f.rowid
                WHERE {' AND '.join(["summaries_fts MATCH ?", *s_where])}
                ORDER BY bm25(summaries_fts), s.id DESC LIMIT ?
                """,
                (fts_query, *s_params, limit),
            )
            for row in await cursor.fetchall():
                _append(_summary_entry(row))

            if len(results) >= limit:
                break

            m_where, m_params = _message_filters("m.")
            cursor = await self.conn.execute(
                f"""
                SELECT m.id, m.mode, m.activity_id, m.role, m.tool_name, m.created_at, m.content
                FROM messages_fts f
                JOIN messages m ON m.id = f.rowid
                WHERE {' AND '.join(["messages_fts MATCH ?", *m_where])}
                ORDER BY bm25(messages_fts), m.id DESC LIMIT ?
                """,
                (fts_query, *m_params, limit),
            )
            for row in await cursor.fetchall():
                _append(_message_entry(row))

        return results

    async def read_history_ref(self, ref: str, window: int = 8) -> dict:
        kind, _, raw_id = ref.partition(":")
        if not raw_id.isdigit():
            return {"error": f"Invalid reference: {ref}"}

        item_id = int(raw_id)
        if kind == "summary":
            cursor = await self.conn.execute("SELECT * FROM summaries WHERE id = ?", (item_id,))
            row = await cursor.fetchone()
            if row is None:
                return {"error": "Summary not found"}
            return dict(row)

        if kind == "message":
            cursor = await self.conn.execute(
                """
                SELECT id, mode, activity_id, role, tool_name, content, created_at
                FROM messages
                WHERE id = ? AND deleted = 0
                """,
                (item_id,),
            )
            target = await cursor.fetchone()
            if target is None:
                return {"error": "Message not found"}

            if target["role"] == "tool":
                return {"ref": ref, "messages": [dict(target)]}

            cursor = await self.conn.execute(
                """
                SELECT id, mode, activity_id, role, tool_name, content, created_at
                FROM messages
                WHERE id BETWEEN ? AND ? AND mode = ? AND activity_id IS ? AND deleted = 0
                ORDER BY id ASC
                """,
                (max(1, item_id - window // 2), item_id + window // 2, target["mode"], target["activity_id"]),
            )
            rows = [dict(row) for row in await cursor.fetchall()]
            return {"ref": ref, "messages": rows}

        return {"error": f"Unknown ref type: {kind}"}

    async def create_activity(self, title: str, description: str = "") -> Activity:
        now = utc_now()
        cursor = await self.conn.execute(
            "INSERT INTO activities (title, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (title, description, now, now),
        )
        await self.conn.commit()
        return Activity(id=cursor.lastrowid or 0, title=title, description=description, created_at=now, updated_at=now)

    async def list_activities(self) -> list[Activity]:
        cursor = await self.conn.execute(
            "SELECT * FROM activities ORDER BY (id = ?) DESC, updated_at DESC, id DESC",
            (DEFAULT_ACTIVITY_ID,),
        )
        return [Activity(**dict(row)) for row in await cursor.fetchall()]

    async def get_activity(self, activity_id: int) -> Activity | None:
        cursor = await self.conn.execute("SELECT * FROM activities WHERE id = ?", (activity_id,))
        row = await cursor.fetchone()
        return Activity(**dict(row)) if row is not None else None

    async def update_activity(
        self,
        activity_id: int,
        *,
        title: str | None = None,
        description: str | None = None,
    ) -> Activity | None:
        activity = await self.get_activity(activity_id)
        if activity is None:
            return None

        new_title = title if title is not None else activity.title
        new_description = description if description is not None else activity.description
        now = utc_now()
        await self.conn.execute(
            "UPDATE activities SET title = ?, description = ?, updated_at = ? WHERE id = ?",
            (new_title, new_description, now, activity_id),
        )
        await self.conn.commit()
        return Activity(
            id=activity.id,
            title=new_title,
            description=new_description,
            created_at=activity.created_at,
            updated_at=now,
        )

    async def save_job(self, job: BackgroundJob) -> None:
        await self.conn.execute(
            """
            INSERT INTO background_jobs (id, prompt, research, status, result, connector, chat_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status = excluded.status,
                result = excluded.result,
                updated_at = excluded.updated_at
            """,
            (
                job.id,
                job.prompt,
                int(job.research),
                job.status,
                job.result,
                job.connector,
                job.chat_id,
                job.created_at,
                job.updated_at,
            ),
        )
        await self.conn.commit()

    async def list_jobs(self, limit: int = 20) -> list[BackgroundJob]:
        cursor = await self.conn.execute(
            "SELECT * FROM background_jobs ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            BackgroundJob(
                id=row["id"],
                prompt=row["prompt"],
                research=bool(row["research"]),
                status=row["status"],
                result=row["result"],
                connector=row["connector"],
                chat_id=row["chat_id"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    async def add_schedule(self, run_at: str, text: str) -> ScheduledItem:
        now = utc_now()
        cursor = await self.conn.execute(
            "INSERT INTO schedules (run_at, text, fired, created_at) VALUES (?, ?, 0, ?)",
            (run_at, text, now),
        )
        await self.conn.commit()
        return ScheduledItem(id=cursor.lastrowid or 0, run_at=run_at, text=text, fired=False, created_at=now)

    async def pop_due_schedules(self, now_iso: str) -> list[ScheduledItem]:
        cursor = await self.conn.execute(
            "SELECT * FROM schedules WHERE fired = 0 AND run_at <= ? ORDER BY run_at ASC",
            (now_iso,),
        )
        rows = await cursor.fetchall()
        items = [ScheduledItem(**dict(row)) for row in rows]
        if items:
            placeholders = ",".join("?" for _ in items)
            await self.conn.execute(
                f"UPDATE schedules SET fired = 1 WHERE id IN ({placeholders})",
                [item.id for item in items],
            )
            await self.conn.commit()

        return items

    async def list_schedules(self) -> list[ScheduledItem]:
        cursor = await self.conn.execute("SELECT * FROM schedules WHERE fired = 0 ORDER BY run_at ASC")
        return [ScheduledItem(**dict(row)) for row in await cursor.fetchall()]

    async def cancel_schedule(self, schedule_id: int) -> bool:
        cursor = await self.conn.execute(
            "UPDATE schedules SET fired = 1 WHERE id = ? AND fired = 0",
            (schedule_id,),
        )
        await self.conn.commit()
        return cursor.rowcount > 0
