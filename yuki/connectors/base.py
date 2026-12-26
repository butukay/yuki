"""Pluggable connector interface — implement this to connect Yuki to any platform."""

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import base64

from yuki.models import ConnectorCapabilities, IncomingEvent


EventHandler = Callable[[IncomingEvent], Awaitable[None]]
TranscribeFn = Callable[[bytes, str], Awaitable[str]]


def detect_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"

    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"

    if data.startswith(b"GIF8"):
        return "image/gif"

    return "image/jpeg"


def bytes_to_data_url(data: bytes) -> str:
    mime = detect_image_mime(data)
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class Connector:
    """Base class for all Yuki connectors (Telegram, Push, Discord, CLI, custom)."""

    name: str = "base"
    capabilities: ConnectorCapabilities = ConnectorCapabilities()

    async def start(self, on_event: EventHandler) -> None:
        """Start receiving events and pass them to `on_event`."""
        raise NotImplementedError

    async def stop(self) -> None:
        """Gracefully shut down the connector."""

    async def send_text(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to: str | None = None,
    ) -> str | None:
        """Send a single text message and optionally return its external message ID."""
        raise NotImplementedError

    async def set_typing(self, chat_id: str, active: bool, *, action: str = "typing") -> None:
        """Toggle a chat activity indicator (e.g. typing, upload_photo), if supported."""

    async def set_online(self, online: bool) -> None:
        """Toggle online/offline account presence, if supported."""

    async def mark_read(self, chat_id: str, message_id: str | None = None) -> None:
        """Mark incoming messages in a chat as read, if supported."""

    async def send_reaction(self, chat_id: str, message_id: str, emoji: str) -> None:
        """React to a specific message, if supported."""

    async def send_media(
        self,
        chat_id: str,
        path: Path,
        *,
        caption: str = "",
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        """Send a local image/audio/video/file, if supported."""
        return None

    async def notify_update(self, event_type: str, payload: dict[str, Any]) -> None:
        """Receive live runtime updates (thoughts, state changes, token usage) for UI observers."""
