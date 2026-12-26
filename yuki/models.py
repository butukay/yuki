"""Core domain models shared across engine, storage, LLM, tools and connectors."""

from typing import Any, Literal

import datetime

from pydantic import BaseModel, Field


Mode = Literal["dialog", "activity"]
EventKind = Literal["message", "edit", "delete", "reaction", "typing", "push"]


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class ConnectorCapabilities(BaseModel):
    typing: bool = False
    presence: bool = False
    read_receipts: bool = False
    reactions: bool = False
    edits: bool = False
    deletes: bool = False
    media: bool = False
    reply: bool = False


class IncomingEvent(BaseModel):
    kind: EventKind
    connector: str = "system"
    chat_id: str = ""
    sender_id: str = ""
    sender_name: str = ""
    message_id: str = ""
    reply_to: str | None = None
    text: str = ""
    image_data_url: str | None = None
    reactions: list[str] = Field(default_factory=list)
    typing_active: bool = False
    is_primary: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    modes: list[Mode] = Field(default_factory=lambda: ["dialog", "activity"])
    background_allowed: bool = False
    source: str = "builtin"


class LLMResponse(BaseModel):
    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class StoredMessage(BaseModel):
    id: int = 0
    mode: Mode = "dialog"
    activity_id: int | None = None
    connector: str = "system"
    chat_id: str = ""
    external_id: str = ""
    role: Literal["user", "assistant", "tool", "system"] = "user"
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str = ""
    tool_name: str = ""
    image_data_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    deleted: bool = False
    archived: bool = False
    created_at: str = Field(default_factory=utc_now)
    edited_at: str | None = None


class SummaryRecord(BaseModel):
    id: int = 0
    mode: Mode = "dialog"
    activity_id: int | None = None
    text: str
    started_at: str
    ended_at: str
    created_at: str = Field(default_factory=utc_now)


class Activity(BaseModel):
    id: int = 0
    title: str
    description: str = ""
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


class BackgroundJob(BaseModel):
    id: str
    prompt: str
    research: bool = True
    status: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
    result: str = ""
    connector: str = ""
    chat_id: str = ""
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


class ScheduledItem(BaseModel):
    id: int = 0
    run_at: str
    text: str
    fired: bool = False
    created_at: str = Field(default_factory=utc_now)


class EngineState(BaseModel):
    mode: Mode = "activity"
    active_connector: str = ""
    active_chat_id: str = ""
    active_activity_id: int | None = None
    paused_activity_id: int | None = None
    online: bool = False
    meditate_until: str | None = None
    last_user_message_at: str | None = None
    last_agent_message_at: str | None = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
