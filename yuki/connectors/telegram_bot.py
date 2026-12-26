"""Pure aiohttp Telegram Bot API connector with long polling, typing loops, media and reactions."""

from pathlib import Path
from typing import Any

import asyncio
import logging
import json

import aiohttp

from yuki.connectors.base import Connector, EventHandler, TranscribeFn, bytes_to_data_url
from yuki.models import ConnectorCapabilities, IncomingEvent
from yuki.connectors.telegram_links import telegram_links
from yuki.config import TelegramBotConfig


logger = logging.getLogger(__name__)

API_BASE = "https://api.telegram.org"


def _format_bot_sender(sender: dict[str, Any], fallback_id: int) -> str:
    username = sender.get("username")
    if username:
        return f"@{username}"

    parts = [str(sender.get("first_name", "")).strip(), str(sender.get("last_name", "")).strip()]
    full_name = " ".join(part for part in parts if part)
    return full_name or str(fallback_id)


def _normalize_chat_id(chat_id: str) -> int | str:
    return int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id


class TelegramBotConnector(Connector):
    """Telegram Bot API connector using pure aiohttp long polling."""

    name = "telegram_bot"
    capabilities = ConnectorCapabilities(
        typing=True,
        presence=False,
        reactions=True,
        edits=True,
        deletes=False,
        media=True,
        reply=True,
    )

    def __init__(
        self,
        config: TelegramBotConfig,
        *,
        transcribe: TranscribeFn | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.config = config
        self._transcribe = transcribe
        self._session = session
        self._owns_session = session is None
        self._token = config.resolved_token()
        self._on_event: EventHandler | None = None

        allowed = set(config.allowed_user_ids)
        if config.primary_user_id is not None:
            allowed.add(config.primary_user_id)

        self._allowed_user_ids: set[int] = allowed
        self._primary_user_id: int | None = config.primary_user_id or (
            config.allowed_user_ids[0] if config.allowed_user_ids else None
        )

        self._offset: int = 0
        self._poll_task: asyncio.Task[None] | None = None
        self._typing_tasks: dict[str, asyncio.Task[None]] = {}
        self._typing_actions: dict[str, str] = {}
        self._typing_interval: float = 4.0
        self._poll_timeout: int = 30

    def _is_allowed(self, user_id: int | None) -> bool:
        if user_id is None:
            return False

        if not self._allowed_user_ids:
            if self._primary_user_id is None:
                self._primary_user_id = user_id
                self._allowed_user_ids.add(user_id)
                logger.warning(
                    "Auto-detected primary Telegram user %s; set allowed_user_ids = [%s] in yuki.toml to persist",
                    user_id,
                    user_id,
                )
            return user_id in self._allowed_user_ids

        return user_id in self._allowed_user_ids

    def _is_primary(self, user_id: int | None) -> bool:
        if user_id is None:
            return False

        return self._primary_user_id is None or user_id == self._primary_user_id

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = aiohttp.ClientSession()
            self._owns_session = True

        return self._session

    async def _api_call(
        self,
        method: str,
        payload: dict[str, Any] | None = None,
        *,
        data: aiohttp.FormData | None = None,
    ) -> Any:
        token = self._token or self.config.resolved_token()
        if not token:
            raise ValueError(f"Missing Telegram bot token in {self.config.token_env}")

        session = self._ensure_session()
        url = f"{API_BASE}/bot{token}/{method}"

        request_kwargs: dict[str, Any] = {"data": data} if data is not None else {"json": payload or {}}
        async with session.post(url, **request_kwargs) as response:
            body = await response.json()

        if not body.get("ok"):
            description = body.get("description", "Unknown Telegram Bot API error")
            raise RuntimeError(f"Telegram Bot API {method} failed: {description}")

        return body.get("result")

    async def _download_file(self, file_id: str) -> bytes | None:
        try:
            info = await self._api_call("getFile", {"file_id": file_id})
            file_path = info.get("file_path") if isinstance(info, dict) else None
            if not file_path:
                return None

            token = self._token or self.config.resolved_token()
            session = self._ensure_session()
            url = f"{API_BASE}/file/bot{token}/{file_path}"

            async with session.get(url) as response:
                if response.status != 200:
                    return None
                return await response.read()
        except Exception:
            logger.warning("Failed to download Telegram bot file %s", file_id)
            return None

    async def start(self, on_event: EventHandler) -> None:
        self._token = self._token or self.config.resolved_token()
        if not self._token:
            raise ValueError(f"Missing Telegram bot token in {self.config.token_env}")

        self._on_event = on_event
        self._ensure_session()
        self._poll_task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        if self._poll_task is not None:
            self._poll_task.cancel()
            await asyncio.gather(self._poll_task, return_exceptions=True)
            self._poll_task = None

        typing_tasks = list(self._typing_tasks.values())
        self._typing_tasks.clear()
        for task in typing_tasks:
            task.cancel()

        if typing_tasks:
            await asyncio.gather(*typing_tasks, return_exceptions=True)

        if self._owns_session and self._session is not None:
            await self._session.close()
            self._session = None

    async def _poll_loop(self) -> None:
        while True:
            try:
                updates = await self._api_call(
                    "getUpdates",
                    {
                        "offset": self._offset,
                        "timeout": self._poll_timeout,
                        "allowed_updates": ["message", "edited_message", "message_reaction"],
                    },
                )
                for update in updates or []:
                    update_id = update.get("update_id")
                    if isinstance(update_id, int):
                        self._offset = max(self._offset, update_id + 1)

                    await self._process_update(update)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Telegram bot polling error: %s", exc)
                await asyncio.sleep(2.0)

    async def _emit(self, event: IncomingEvent) -> None:
        if self._on_event is not None:
            await self._on_event(event)

    async def _process_update(self, update: dict[str, Any]) -> None:
        if "message" in update and isinstance(update["message"], dict):
            await self._handle_message(update["message"])
            return

        if "edited_message" in update and isinstance(update["edited_message"], dict):
            await self._handle_edited_message(update["edited_message"])
            return

        if "message_reaction" in update and isinstance(update["message_reaction"], dict):
            await self._handle_reaction(update["message_reaction"])

    async def _handle_message(self, message: dict[str, Any]) -> None:
        chat = message.get("chat") or {}
        if chat.get("type") != "private":
            return

        sender = message.get("from") or {}
        user_id = sender.get("id")
        if not isinstance(user_id, int) or not self._is_allowed(user_id):
            return

        text = str(message.get("text") or message.get("caption") or "").strip()
        image_data_url: str | None = None

        photos = message.get("photo")
        if isinstance(photos, list) and photos:
            best = photos[-1]
            file_id = best.get("file_id") if isinstance(best, dict) else None
            if file_id:
                raw = await self._download_file(file_id)
                if raw:
                    image_data_url = bytes_to_data_url(raw)

        voice = message.get("voice")
        if isinstance(voice, dict) and voice.get("file_id"):
            transcript = ""
            if self._transcribe is not None:
                raw = await self._download_file(voice["file_id"])
                if raw:
                    try:
                        transcript = (await self._transcribe(raw, "voice.ogg")).strip()
                    except Exception:
                        logger.warning("Voice transcription failed in TelegramBotConnector")

            if transcript:
                text = f"{text}\n\n{transcript}" if text else transcript
            elif not text:
                text = "[Voice message]"

        reply_message = message.get("reply_to_message")
        reply_to = (
            str(reply_message["message_id"])
            if isinstance(reply_message, dict) and "message_id" in reply_message
            else None
        )

        await self._emit(
            IncomingEvent(
                kind="message",
                connector=self.name,
                chat_id=str(chat["id"]),
                sender_id=str(user_id),
                sender_name=_format_bot_sender(sender, user_id),
                message_id=str(message.get("message_id", "")),
                reply_to=reply_to,
                text=text,
                image_data_url=image_data_url,
                is_primary=self._is_primary(user_id),
            )
        )

    async def _handle_edited_message(self, message: dict[str, Any]) -> None:
        chat = message.get("chat") or {}
        if chat.get("type") != "private":
            return

        sender = message.get("from") or {}
        user_id = sender.get("id")
        if not isinstance(user_id, int) or not self._is_allowed(user_id):
            return

        text = str(message.get("text") or message.get("caption") or "").strip()
        await self._emit(
            IncomingEvent(
                kind="edit",
                connector=self.name,
                chat_id=str(chat["id"]),
                sender_id=str(user_id),
                message_id=str(message.get("message_id", "")),
                text=text,
                is_primary=self._is_primary(user_id),
            )
        )

    async def _handle_reaction(self, reaction: dict[str, Any]) -> None:
        chat = reaction.get("chat") or {}
        if chat.get("type") != "private":
            return

        user = reaction.get("user") or {}
        user_id = user.get("id")
        if not isinstance(user_id, int) or not self._is_allowed(user_id):
            return

        emojis: list[str] = []
        for item in reaction.get("new_reaction") or []:
            if not isinstance(item, dict):
                continue

            kind = item.get("type")
            if kind == "emoji" and item.get("emoji"):
                emojis.append(str(item["emoji"]))
            elif kind == "custom_emoji" and item.get("custom_emoji_id"):
                emojis.append(f"custom_emoji:{item['custom_emoji_id']}")

        await self._emit(
            IncomingEvent(
                kind="reaction",
                connector=self.name,
                chat_id=str(chat["id"]),
                sender_id=str(user_id),
                message_id=str(reaction.get("message_id", "")),
                reactions=emojis,
                is_primary=self._is_primary(user_id),
            )
        )

    async def send_text(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to: str | None = None,
    ) -> str | None:
        if not text.strip():
            return None

        text, entities = telegram_links(text)
        payload: dict[str, Any] = {
            "chat_id": _normalize_chat_id(chat_id),
            "text": text,
        }
        if entities:
            payload["entities"] = entities

        if not self.config.link_preview:
            payload["link_preview_options"] = {"is_disabled": True}

        if reply_to and reply_to.isdigit():
            payload["reply_to_message_id"] = int(reply_to)

        result = await self._api_call("sendMessage", payload)
        if isinstance(result, dict) and "message_id" in result:
            return str(result["message_id"])

        return None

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
        target = _normalize_chat_id(chat_id)
        try:
            while True:
                try:
                    await self._api_call("sendChatAction", {"chat_id": target, "action": action})
                except Exception:
                    logger.debug("Telegram bot chat action failed")
                await asyncio.sleep(self._typing_interval)
        except asyncio.CancelledError:
            raise

    async def send_reaction(self, chat_id: str, message_id: str, emoji: str) -> None:
        reactions = [{"type": "emoji", "emoji": emoji}] if emoji else []
        await self._api_call(
            "setMessageReaction",
            {
                "chat_id": _normalize_chat_id(chat_id),
                "message_id": int(message_id),
                "reaction": reactions,
            },
        )

    async def send_media(
        self,
        chat_id: str,
        path: Path,
        *,
        caption: str = "",
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        token = self._token or self.config.resolved_token()
        if not token:
            raise ValueError(f"Missing Telegram bot token in {self.config.token_env}")

        meta = metadata or {}
        suffix = path.suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
            method, field = "sendPhoto", "photo"
        elif suffix in {".ogg", ".oga"}:
            method, field = "sendVoice", "voice"
        elif suffix in {".mp3", ".wav", ".m4a", ".flac"}:
            method, field = "sendAudio", "audio"
        elif suffix in {".mp4", ".mov", ".webm"}:
            method, field = "sendVideo", "video"
        else:
            method, field = "sendDocument", "document"

        form = aiohttp.FormData()
        form.add_field("chat_id", str(_normalize_chat_id(chat_id)))
        if caption:
            caption, entities = telegram_links(caption)
            form.add_field("caption", caption)
            if entities:
                form.add_field("caption_entities", json.dumps(entities))
        if reply_to and reply_to.isdigit():
            form.add_field("reply_to_message_id", reply_to)
        if method == "sendAudio":
            if meta.get("title"):
                form.add_field("title", str(meta["title"]))
            if meta.get("artist"):
                form.add_field("performer", str(meta["artist"]))
            if meta.get("duration_seconds"):
                form.add_field("duration", str(int(meta["duration_seconds"])))
        elif method == "sendVideo":
            form.add_field("supports_streaming", "true")
            if meta.get("duration_seconds"):
                form.add_field("duration", str(int(meta["duration_seconds"])))

        form.add_field(field, path.read_bytes(), filename=path.name)
        result = await self._api_call(method, data=form)
        if isinstance(result, dict) and "message_id" in result:
            return str(result["message_id"])

        return None
