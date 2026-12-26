"""Telethon user-account connector with live online presence, typing loops, edits, deletes and reactions."""

from pathlib import Path
from typing import Any

import asyncio
import logging
import os
import re

from yuki.connectors.base import Connector, EventHandler, TranscribeFn, bytes_to_data_url
from yuki.connectors.telegram_links import telegram_links, iter_links
from yuki.models import ConnectorCapabilities, IncomingEvent
from yuki.config import TelegramUserConfig


logger = logging.getLogger(__name__)


def _normalize_chat_id(chat_id: str) -> int | str:
    return int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id


def _format_caption(caption: str) -> tuple[str, list[Any]]:
    from telethon.extensions import markdown

    # Keep Telethon's other Markdown formatting, but let it recognize only
    # validated links. The marker cannot occur in the input or its labels.
    marker = "\x00"
    if marker in caption:
        return markdown.parse(caption, url_re=False)

    chunks = []
    last = 0
    for start, end, label, url in iter_links(caption):
        chunks.extend((caption[last:start], marker, label, marker, url, marker))
        last = end

    chunks.append(caption[last:])
    pattern = re.compile(r"\x00([^\x00]+)\x00([^\x00]+)\x00")
    text, entities = markdown.parse("".join(chunks), url_re=pattern)
    if marker in text:
        # Telethon may interpret an escaped backtick as a code delimiter.
        return markdown.parse(caption, url_re=False)

    return text, entities


def _format_sender_name(sender: Any, fallback_id: int) -> str:
    if sender is None:
        return str(fallback_id)

    username = getattr(sender, "username", None)
    if username:
        return f"@{username}"

    parts = [getattr(sender, "first_name", "") or "", getattr(sender, "last_name", "") or ""]
    full_name = " ".join(part.strip() for part in parts if part and part.strip())
    return full_name or str(fallback_id)


class TelegramUserConnector(Connector):
    """Telegram personal account connector powered by Telethon (optional extra)."""

    name = "telegram_user"
    capabilities = ConnectorCapabilities(
        typing=True,
        presence=True,
        read_receipts=True,
        reactions=True,
        edits=True,
        deletes=True,
        media=True,
        reply=True,
    )

    def __init__(
        self,
        config: TelegramUserConfig,
        *,
        session_path: Path | None = None,
        transcribe: TranscribeFn | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config
        self._session_path = session_path or Path(config.session_file)
        self._transcribe = transcribe
        self._client = client
        self._on_event: EventHandler | None = None

        allowed = set(config.allowed_user_ids)
        if config.primary_user_id is not None:
            allowed.add(config.primary_user_id)

        self._allowed_user_ids: set[int] = allowed
        self._primary_user_id: int | None = config.primary_user_id or (
            config.allowed_user_ids[0] if config.allowed_user_ids else None
        )

        self._is_online: bool = False
        self._online_task: asyncio.Task[None] | None = None
        self._typing_tasks: dict[str, asyncio.Task[None]] = {}
        self._typing_actions: dict[str, str] = {}
        self._online_interval: float = 30.0
        self._typing_interval: float = 3.5

    def _is_allowed(self, user_id: int | None) -> bool:
        return user_id is not None and user_id in self._allowed_user_ids

    def _is_primary(self, user_id: int | None) -> bool:
        if user_id is None:
            return False

        return self._primary_user_id is None or user_id == self._primary_user_id

    async def start(self, on_event: EventHandler) -> None:
        try:
            from telethon.tl.types import UpdateMessageReactions
            from telethon import TelegramClient, events
        except ImportError as exc:
            raise RuntimeError(
                "Telethon is not installed. Install it with: pip install 'yuki-ai[telegram]'"
            ) from exc

        self._on_event = on_event

        if self._client is None:
            api_id = self.config.resolved_api_id()
            api_hash = self.config.resolved_api_hash()
            phone = self.config.resolved_phone()

            if api_id is None or not api_hash:
                raise ValueError(
                    f"Missing Telegram API credentials ({self.config.api_id_env}, {self.config.api_hash_env})"
                )

            self._session_path.parent.mkdir(parents=True, exist_ok=True)
            self._client = TelegramClient(str(self._session_path), api_id, api_hash)

            if os.environ.get("YUKI_NONINTERACTIVE") == "1":
                await self._client.connect()
                if not await self._client.is_user_authorized():
                    raise RuntimeError(
                        "Telegram session is not authorized. Run interactively first to sign in."
                    )
                await self._client.get_me()
            else:
                await self._client.start(phone=phone or None)

        if not self._allowed_user_ids:
            logger.warning("TelegramUserConnector started with no allowed_user_ids or primary_user_id configured")
        else:
            for uid in self._allowed_user_ids:
                try:
                    await self._client.get_entity(uid)
                except Exception:
                    logger.debug("Could not prefetch Telegram entity %s", uid)

        self._client.add_event_handler(self._handle_new_message, events.NewMessage(incoming=True))
        self._client.add_event_handler(self._handle_edited_message, events.MessageEdited(incoming=True))
        self._client.add_event_handler(self._handle_deleted_message, events.MessageDeleted())
        self._client.add_event_handler(self._handle_user_update, events.UserUpdate())
        self._client.add_event_handler(self._handle_reaction, events.Raw(types=UpdateMessageReactions))

    async def stop(self) -> None:
        typing_tasks = list(self._typing_tasks.values())
        self._typing_tasks.clear()
        for task in typing_tasks:
            task.cancel()

        if typing_tasks:
            await asyncio.gather(*typing_tasks, return_exceptions=True)

        await self.set_online(False)

        if self._client is not None:
            await self._client.disconnect()

    async def _send_status(self, online: bool) -> None:
        if self._client is None:
            return

        from telethon.tl.functions.account import UpdateStatusRequest

        try:
            await self._client(UpdateStatusRequest(offline=not online))
        except Exception:
            logger.warning("Telegram presence update failed")

    async def set_online(self, online: bool) -> None:
        if online:
            self._is_online = True
            await self._send_status(True)
            if self._online_task is None or self._online_task.done():
                self._online_task = asyncio.create_task(self._keep_online())
            return

        self._is_online = False
        if self._online_task is not None:
            self._online_task.cancel()
            await asyncio.gather(self._online_task, return_exceptions=True)
            self._online_task = None

        await self._send_status(False)

    async def mark_read(self, chat_id: str, message_id: str | None = None) -> None:
        if self._client is None:
            return

        try:
            peer = await self._resolve_peer(chat_id)
            max_id = int(message_id) if message_id and message_id.isdigit() else None
            await self._client.send_read_acknowledge(peer, max_id=max_id, clear_mentions=True)
        except Exception:
            logger.debug("Telegram mark_read failed for chat %s", chat_id)

    async def _keep_online(self) -> None:
        while self._is_online:
            await asyncio.sleep(self._online_interval)
            if self._is_online:
                await self._send_status(True)

    async def _resolve_peer(self, chat_id: str) -> Any:
        if self._client is None:
            raise RuntimeError("Telegram client is not connected")

        return await self._client.get_input_entity(_normalize_chat_id(chat_id))

    async def set_typing(self, chat_id: str, active: bool, *, action: str = "typing") -> None:
        if active:
            existing = self._typing_tasks.get(chat_id)
            if existing is not None and not existing.done():
                if self._typing_actions.get(chat_id) == action:
                    return
                existing.cancel()
                await asyncio.gather(existing, return_exceptions=True)

            self._typing_actions[chat_id] = action
            self._typing_tasks[chat_id] = asyncio.create_task(self._typing_loop(chat_id, action))
            return

        self._typing_actions.pop(chat_id, None)
        task = self._typing_tasks.pop(chat_id, None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _typing_loop(self, chat_id: str, action: str = "typing") -> None:
        from telethon.tl.types import (
            SendMessageUploadAudioAction,
            SendMessageUploadPhotoAction,
            SendMessageUploadVideoAction,
            SendMessageCancelAction,
            SendMessageTypingAction,
        )
        from telethon.tl.functions.messages import SetTypingRequest

        def _tl_action() -> Any:
            if action == "upload_photo":
                return SendMessageUploadPhotoAction(progress=0)
            if action == "upload_audio":
                return SendMessageUploadAudioAction(progress=0)
            if action == "upload_video":
                return SendMessageUploadVideoAction(progress=0)
            return SendMessageTypingAction()

        peer = None
        try:
            peer = await self._resolve_peer(chat_id)
            while True:
                try:
                    await self._client(SetTypingRequest(peer=peer, action=_tl_action()))
                    if not self._is_online:
                        await self._send_status(False)
                except Exception:
                    logger.debug("Telegram chat action update failed")
                await asyncio.sleep(self._typing_interval)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Could not resolve typing recipient for chat %s", chat_id)
        finally:
            if peer is not None and self._client is not None:
                try:
                    await self._client(SetTypingRequest(peer=peer, action=SendMessageCancelAction()))
                except Exception:
                    pass

    async def send_text(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to: str | None = None,
    ) -> str | None:
        if self._client is None:
            raise RuntimeError("Telegram client is not connected")

        if not text.strip():
            return None

        target = _normalize_chat_id(chat_id)
        reply_id = int(reply_to) if reply_to and reply_to.isdigit() else None
        text, links = telegram_links(text)
        options = {}
        if links:
            from telethon.tl.types import MessageEntityTextUrl

            options["formatting_entities"] = [
                MessageEntityTextUrl(offset=link["offset"], length=link["length"], url=link["url"])
                for link in links
            ]

        message = await self._client.send_message(
            target,
            text,
            parse_mode=None,
            reply_to=reply_id,
            link_preview=self.config.link_preview,
            **options,
        )
        return str(message.id) if message is not None and getattr(message, "id", None) is not None else None

    async def send_reaction(self, chat_id: str, message_id: str, emoji: str) -> None:
        if self._client is None:
            raise RuntimeError("Telegram client is not connected")

        from telethon.tl.functions.messages import SendReactionRequest
        from telethon.tl.types import ReactionEmoji

        peer = await self._resolve_peer(chat_id)
        cleaned = emoji.strip()
        if not cleaned:
            await self._client(SendReactionRequest(peer=peer, msg_id=int(message_id), reaction=[]))
            return

        # Telegram MTProto expects some emojis (like ❤) without U+FE0F variation selector.
        candidates = [cleaned.replace("\ufe0f", "")]
        if cleaned not in candidates:
            candidates.append(cleaned)

        last_err: Exception | None = None
        for candidate in candidates:
            try:
                await self._client(
                    SendReactionRequest(peer=peer, msg_id=int(message_id), reaction=[ReactionEmoji(emoticon=candidate)])
                )
                return
            except Exception as exc:
                last_err = exc

        if last_err is not None:
            raise last_err

    async def send_media(
        self,
        chat_id: str,
        path: Path,
        *,
        caption: str = "",
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        if self._client is None:
            raise RuntimeError("Telegram client is not connected")

        target = _normalize_chat_id(chat_id)
        reply_id = int(reply_to) if reply_to and reply_to.isdigit() else None
        options: dict[str, Any] = {}
        if "](" in caption:
            caption, entities = _format_caption(caption)
            options = {"parse_mode": None, "formatting_entities": entities}

        meta = metadata or {}
        suffix = path.suffix.lower()
        kind = str(meta.get("kind") or "").lower()
        if kind == "audio" or suffix in {".mp3", ".m4a", ".wav", ".flac"}:
            title = str(meta.get("title") or "").strip() or None
            performer = str(meta.get("artist") or "").strip() or None
            duration = int(meta.get("duration_seconds") or 0)
            if title or performer or duration > 0:
                from telethon.tl.types import DocumentAttributeAudio

                options["attributes"] = [
                    DocumentAttributeAudio(duration=max(0, duration), title=title, performer=performer),
                ]
        elif kind == "video" or suffix in {".mp4", ".mov", ".webm"}:
            options["supports_streaming"] = True

        message = await self._client.send_file(
            target,
            str(path),
            caption=caption or None,
            reply_to=reply_id,
            **options,
        )
        return str(message.id) if message is not None and getattr(message, "id", None) is not None else None

    async def _emit(self, event: IncomingEvent) -> None:
        if self._on_event is not None:
            await self._on_event(event)

    async def _download_image_data_url(self, message: Any) -> str | None:
        try:
            data = await message.download_media(file=bytes)
        except Exception:
            logger.warning("Failed to download Telegram media")
            return None

        if isinstance(data, (bytes, bytearray)) and data:
            return bytes_to_data_url(bytes(data))

        return None

    async def _handle_new_message(self, event: Any) -> None:
        user_id = getattr(event, "sender_id", None)
        message = getattr(event, "message", None)

        if message is None or not getattr(event, "is_private", False) or getattr(message, "out", False):
            return

        if not self._is_allowed(user_id):
            return

        text = (getattr(event, "raw_text", None) or getattr(message, "message", None) or "").strip()
        image_data_url: str | None = None

        if getattr(message, "photo", None):
            image_data_url = await self._download_image_data_url(message)

        elif getattr(message, "sticker", None):
            sticker = message.sticker
            mime_type = getattr(sticker, "mime_type", "") or ""
            if mime_type.startswith("image/"):
                image_data_url = await self._download_image_data_url(message)

            alt = ""
            for attr in getattr(sticker, "attributes", None) or []:
                alt_val = getattr(attr, "alt", None)
                if alt_val:
                    alt = alt_val
                    break

            label = f"[Sticker {alt}]".strip() if alt else "[Sticker]"
            text = f"{text}\n\n{label}" if text else label

        transcript = ""
        if getattr(message, "voice", None):
            if self._transcribe is not None:
                try:
                    audio = await message.download_media(file=bytes)
                    if isinstance(audio, (bytes, bytearray)) and audio:
                        transcript = (await self._transcribe(bytes(audio), "voice.ogg")).strip()
                except Exception:
                    logger.warning("Voice transcription failed in TelegramUserConnector")

            if transcript:
                text = f"{text}\n\n{transcript}" if text else transcript
            elif not text:
                text = "[Voice message]"

        sender = None
        if hasattr(event, "get_sender"):
            try:
                sender = await event.get_sender()
            except Exception:
                sender = None

        reply_id = getattr(message, "reply_to_msg_id", None)
        await self._emit(
            IncomingEvent(
                kind="message",
                connector=self.name,
                chat_id=str(user_id),
                sender_id=str(user_id),
                sender_name=_format_sender_name(sender, user_id),
                message_id=str(message.id),
                reply_to=str(reply_id) if reply_id is not None else None,
                text=text,
                image_data_url=image_data_url,
                is_primary=self._is_primary(user_id),
            )
        )

        if transcript and self._client is not None:
            try:
                from telethon.tl.functions.messages import ReadMessageContentsRequest

                async with asyncio.timeout(5):
                    await self._client(ReadMessageContentsRequest(id=[message.id]))
            except Exception as exc:
                logger.warning("Telegram voice playback acknowledgement failed (%s)", type(exc).__name__)

    async def _handle_user_update(self, event: Any) -> None:
        user_id = getattr(event, "user_id", None)
        if user_id is None:
            orig = getattr(event, "original_update", None)
            user_id = getattr(orig, "user_id", None)
        if not self._is_allowed(user_id):
            return

        from telethon.tl.types import SendMessageCancelAction

        action = getattr(event, "action", None)
        if action is None:
            return

        if isinstance(action, SendMessageCancelAction):
            typing_active = False
        else:
            # Treat typing, voice/video recording, and media choosing/uploading as active input.
            typing_active = True

        logger.debug("Telegram user %s input activity: %s (%s)", user_id, typing_active, type(action).__name__)
        await self._emit(
            IncomingEvent(
                kind="typing",
                connector=self.name,
                chat_id=str(user_id),
                sender_id=str(user_id),
                typing_active=typing_active,
                is_primary=self._is_primary(user_id),
            )
        )

    async def _handle_edited_message(self, event: Any) -> None:
        user_id = getattr(event, "sender_id", None)
        message = getattr(event, "message", None)

        if message is None or not getattr(event, "is_private", False) or getattr(message, "out", False):
            return

        if not self._is_allowed(user_id):
            return

        text = (getattr(event, "raw_text", None) or getattr(message, "message", None) or "").strip()
        await self._emit(
            IncomingEvent(
                kind="edit",
                connector=self.name,
                chat_id=str(user_id),
                sender_id=str(user_id),
                message_id=str(message.id),
                text=text,
                is_primary=self._is_primary(user_id),
            )
        )

    async def _handle_deleted_message(self, event: Any) -> None:
        chat_id_raw = getattr(event, "chat_id", None)
        if chat_id_raw is not None and not self._is_allowed(chat_id_raw):
            return

        if chat_id_raw is not None:
            chat_id = str(chat_id_raw)
            is_primary = self._is_primary(chat_id_raw)
        elif self._primary_user_id is not None:
            chat_id = str(self._primary_user_id)
            is_primary = True
        else:
            chat_id = ""
            is_primary = True

        for message_id in getattr(event, "deleted_ids", None) or []:
            await self._emit(
                IncomingEvent(
                    kind="delete",
                    connector=self.name,
                    chat_id=chat_id,
                    message_id=str(message_id),
                    is_primary=is_primary,
                )
            )

    async def _handle_reaction(self, update: Any) -> None:
        from telethon.tl.types import PeerUser, ReactionCustomEmoji, ReactionEmoji

        peer = getattr(update, "peer", None)
        if not isinstance(peer, PeerUser) or not self._is_allowed(peer.user_id):
            return

        snapshot = getattr(update, "reactions", None)
        results = getattr(snapshot, "results", None) or []
        reactions: list[str] = []

        for result in results:
            own = 1 if getattr(result, "chosen_order", None) is not None else 0
            if getattr(result, "count", 0) <= own:
                continue

            reaction = getattr(result, "reaction", None)
            if isinstance(reaction, ReactionEmoji):
                reactions.append(reaction.emoticon)
            elif isinstance(reaction, ReactionCustomEmoji):
                reactions.append(f"custom_emoji:{reaction.document_id}")

        await self._emit(
            IncomingEvent(
                kind="reaction",
                connector=self.name,
                chat_id=str(peer.user_id),
                sender_id=str(peer.user_id),
                message_id=str(update.msg_id),
                reactions=reactions,
                is_primary=self._is_primary(peer.user_id),
            )
        )
