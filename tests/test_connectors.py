"""Tests for pluggable connector loader, PushConnector, TelegramBotConnector and TelegramUserConnector."""

from types import ModuleType, SimpleNamespace
from pathlib import Path
from typing import Any

import asyncio
import base64
import sys

import pytest

from aiohttp.test_utils import TestClient, TestServer

from yuki.connectors.telegram_user import TelegramUserConnector
from yuki.connectors.telegram_bot import TelegramBotConnector
from yuki.connectors.push import PushConnector
from yuki.connectors import load_connectors
from yuki.models import IncomingEvent
from yuki.engine import Engine
from yuki.config import (
    PushConnectorConfig,
    TelegramUserConfig,
    TelegramBotConfig,
    ConnectorsConfig,
    load_config,
    YukiConfig,
)


class FakeHTTPResponse:
    def __init__(self, *, json_data: Any = None, body: bytes = b"", status: int = 200) -> None:
        self._json_data = json_data
        self._body = body
        self.status = status

    async def json(self) -> Any:
        return self._json_data

    async def read(self) -> bytes:
        return self._body

    async def __aenter__(self) -> "FakeHTTPResponse":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class FakeHTTPSession:
    def __init__(self, responses: dict[str, FakeHTTPResponse] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[tuple[str, str, Any]] = []

    def post(self, url: str, *, json: Any = None, data: Any = None) -> FakeHTTPResponse:
        self.calls.append(("POST", url, json if json is not None else data))
        method = url.rsplit("/", 1)[-1]
        return self.responses.get(method, FakeHTTPResponse(json_data={"ok": True, "result": True}))

    def get(self, url: str) -> FakeHTTPResponse:
        self.calls.append(("GET", url, None))
        return self.responses.get("FILE", FakeHTTPResponse(body=b"", status=200))

    async def close(self) -> None:
        return None


def _install_fake_telethon(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    class UpdateStatusRequest:
        def __init__(self, *, offline: bool) -> None:
            self.offline = offline

    class SetTypingRequest:
        def __init__(self, *, peer: Any, action: Any) -> None:
            self.peer = peer
            self.action = action

    class SendReactionRequest:
        def __init__(self, *, peer: Any, msg_id: int, reaction: list[Any]) -> None:
            self.peer = peer
            self.msg_id = msg_id
            self.reaction = reaction

    class SendMessageTypingAction:
        pass

    class SendMessageCancelAction:
        pass

    class SendMessageUploadPhotoAction:
        def __init__(self, *, progress: int = 0) -> None:
            self.progress = progress

    class SendMessageUploadAudioAction:
        def __init__(self, *, progress: int = 0) -> None:
            self.progress = progress

    class SendMessageUploadVideoAction:
        def __init__(self, *, progress: int = 0) -> None:
            self.progress = progress

    class ReactionEmoji:
        def __init__(self, *, emoticon: str) -> None:
            self.emoticon = emoticon

    class ReactionCustomEmoji:
        def __init__(self, *, document_id: int) -> None:
            self.document_id = document_id

    class PeerUser:
        def __init__(self, user_id: int) -> None:
            self.user_id = user_id

    class MessageEntityTextUrl:
        def __init__(self, *, offset: int, length: int, url: str) -> None:
            self.offset = offset
            self.length = length
            self.url = url

    telethon_mod = ModuleType("telethon")
    tl_mod = ModuleType("telethon.tl")
    types_mod = ModuleType("telethon.tl.types")
    functions_mod = ModuleType("telethon.tl.functions")
    account_mod = ModuleType("telethon.tl.functions.account")
    messages_mod = ModuleType("telethon.tl.functions.messages")

    types_mod.SendMessageTypingAction = SendMessageTypingAction
    types_mod.SendMessageCancelAction = SendMessageCancelAction
    types_mod.SendMessageUploadPhotoAction = SendMessageUploadPhotoAction
    types_mod.SendMessageUploadAudioAction = SendMessageUploadAudioAction
    types_mod.SendMessageUploadVideoAction = SendMessageUploadVideoAction
    types_mod.ReactionEmoji = ReactionEmoji
    types_mod.ReactionCustomEmoji = ReactionCustomEmoji
    types_mod.MessageEntityTextUrl = MessageEntityTextUrl
    types_mod.PeerUser = PeerUser

    account_mod.UpdateStatusRequest = UpdateStatusRequest
    messages_mod.SetTypingRequest = SetTypingRequest
    messages_mod.SendReactionRequest = SendReactionRequest

    monkeypatch.setitem(sys.modules, "telethon", telethon_mod)
    monkeypatch.setitem(sys.modules, "telethon.tl", tl_mod)
    monkeypatch.setitem(sys.modules, "telethon.tl.types", types_mod)
    monkeypatch.setitem(sys.modules, "telethon.tl.functions", functions_mod)
    monkeypatch.setitem(sys.modules, "telethon.tl.functions.account", account_mod)
    monkeypatch.setitem(sys.modules, "telethon.tl.functions.messages", messages_mod)

    return SimpleNamespace(
        UpdateStatusRequest=UpdateStatusRequest,
        SetTypingRequest=SetTypingRequest,
        SendReactionRequest=SendReactionRequest,
        SendMessageTypingAction=SendMessageTypingAction,
        SendMessageCancelAction=SendMessageCancelAction,
        ReactionEmoji=ReactionEmoji,
        PeerUser=PeerUser,
    )


def test_load_connectors_builtin_and_custom(tmp_path: Path) -> None:
    config = YukiConfig(
        base_dir=tmp_path,
        connectors=ConnectorsConfig(
            push=PushConnectorConfig(enabled=True),
            telegram_bot=TelegramBotConfig(enabled=True),
            telegram_user=TelegramUserConfig(enabled=True),
            custom=["examples.custom_connector:EchoFileConnector"],
        ),
    )

    loaded = load_connectors(config)
    names = [connector.name for connector in loaded]

    assert names == ["push", "telegram_bot", "telegram_user", "file_echo"]


def test_load_connectors_legacy_web_config_alias(tmp_path: Path) -> None:
    config = YukiConfig.model_validate({
        "base_dir": tmp_path,
        "connectors": {"web": {"enabled": True, "host": "127.0.0.1", "port": 8776}},
    })
    assert config.connectors.push.enabled is True
    assert config.connectors.push.port == 8776
    assert [connector.name for connector in load_connectors(config)] == ["push"]


def test_load_connectors_rejects_invalid_custom_spec(tmp_path: Path) -> None:
    config = YukiConfig(
        base_dir=tmp_path,
        connectors=ConnectorsConfig(
            push=PushConnectorConfig(enabled=False),
            custom=["not_a_valid_spec"],
        ),
    )

    with pytest.raises(ValueError):
        load_connectors(config)


async def test_push_connector_accepts_push_and_has_no_web_panel() -> None:
    connector = PushConnector(PushConnectorConfig(enabled=True))
    received: list[IncomingEvent] = []

    async def on_event(event: IncomingEvent) -> None:
        received.append(event)

    connector._on_event = on_event

    async with TestClient(TestServer(connector.build_app())) as client:
        for removed_path in ("/", "/api/state", "/api/messages", "/api/files/soul", "/ws", "/static/app.js"):
            resp = await client.get(removed_path)
            assert resp.status == 404

        assert await connector.send_text("default", "No-op") is None

        push_resp = await client.post(
            "/api/push",
            json={"text": "Build succeeded", "source": "ci", "metadata": {"branch": "main"}},
        )
        assert push_resp.status == 200
        assert len(received) == 1
        assert received[0].kind == "push"
        assert received[0].connector == "push"
        assert received[0].text == "Build succeeded"
        assert received[0].metadata["branch"] == "main"
        assert received[0].metadata["source"] == "ci"


async def test_push_connector_bearer_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUKI_PUSH_KEY", "secret-token")
    connector = PushConnector(PushConnectorConfig(enabled=True))
    received: list[IncomingEvent] = []

    async def on_event(event: IncomingEvent) -> None:
        received.append(event)

    connector._on_event = on_event

    async with TestClient(TestServer(connector.build_app())) as client:
        unauth = await client.post("/api/push", json={"text": "ping"})
        assert unauth.status == 401

        query_auth = await client.post("/api/push?token=secret-token", json={"text": "ping"})
        assert query_auth.status == 401

        auth = await client.post(
            "/api/push",
            json={"text": "ping"},
            headers={"Authorization": "Bearer secret-token"},
        )
        assert auth.status == 200
        assert len(received) == 1


async def test_telegram_bot_parsing_and_send_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test-token")
    png_bytes = b"\x89PNG\r\n\x1a\nfake-image"

    session = FakeHTTPSession(
        responses={
            "sendMessage": FakeHTTPResponse(json_data={"ok": True, "result": {"message_id": 77}}),
            "getFile": FakeHTTPResponse(json_data={"ok": True, "result": {"file_path": "photos/p1.png"}}),
            "FILE": FakeHTTPResponse(body=png_bytes, status=200),
            "setMessageReaction": FakeHTTPResponse(json_data={"ok": True, "result": True}),
        }
    )

    async def fake_transcribe(data: bytes, filename: str) -> str:
        assert filename == "voice.ogg"
        return "transcribed voice"

    connector = TelegramBotConnector(
        TelegramBotConfig(enabled=True),
        transcribe=fake_transcribe,
        session=session,
    )

    events: list[IncomingEvent] = []

    async def on_event(event: IncomingEvent) -> None:
        events.append(event)

    connector._on_event = on_event

    # Private text + photo with empty allowed_user_ids -> allowed & primary
    await connector._process_update(
        {
            "update_id": 1,
            "message": {
                "message_id": 10,
                "chat": {"id": 42, "type": "private"},
                "from": {"id": 42, "username": "alice"},
                "caption": "look at this",
                "photo": [{"file_id": "small"}, {"file_id": "large"}],
                "reply_to_message": {"message_id": 5},
            },
        }
    )

    assert len(events) == 1
    assert events[0].kind == "message"
    assert events[0].sender_name == "@alice"
    assert events[0].text == "look at this"
    assert events[0].reply_to == "5"
    assert events[0].is_primary is True
    assert events[0].image_data_url == f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"

    # Voice note transcription
    await connector._process_update(
        {
            "update_id": 2,
            "message": {
                "message_id": 11,
                "chat": {"id": 42, "type": "private"},
                "from": {"id": 42, "first_name": "Alice"},
                "voice": {"file_id": "voice_1"},
            },
        }
    )
    assert events[-1].text == "transcribed voice"

    # Edited message and reaction
    await connector._process_update(
        {
            "update_id": 3,
            "edited_message": {
                "message_id": 10,
                "chat": {"id": 42, "type": "private"},
                "from": {"id": 42},
                "text": "edited caption",
            },
        }
    )
    assert events[-1].kind == "edit"
    assert events[-1].text == "edited caption"

    await connector._process_update(
        {
            "update_id": 4,
            "message_reaction": {
                "message_id": 77,
                "chat": {"id": 42, "type": "private"},
                "user": {"id": 42},
                "new_reaction": [{"type": "emoji", "emoji": "❤️"}],
            },
        }
    )
    assert events[-1].kind == "reaction"
    assert events[-1].reactions == ["❤️"]

    # Outgoing send_text & reaction
    sent_id = await connector.send_text("42", "hello back", reply_to="10")
    assert sent_id == "77"

    await connector.send_reaction("42", "10", "🔥")
    post_methods = [url.rsplit("/", 1)[-1] for method, url, _ in session.calls if method == "POST"]
    assert "sendMessage" in post_methods
    assert "setMessageReaction" in post_methods


async def test_telegram_user_presence_and_typing_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    tl = _install_fake_telethon(monkeypatch)
    requests: list[Any] = []

    class FakeTelethonClient:
        async def __call__(self, request: Any) -> None:
            requests.append(request)

        async def get_input_entity(self, target: Any) -> Any:
            return f"peer:{target}"

        async def send_message(self, target: Any, text: str, **kwargs: Any) -> Any:
            return SimpleNamespace(id=501)

        async def disconnect(self) -> None:
            return None

    connector = TelegramUserConnector(
        TelegramUserConfig(enabled=True, allowed_user_ids=[99], primary_user_id=99),
        client=FakeTelethonClient(),
    )
    connector._online_interval = 0.02
    connector._typing_interval = 0.02

    # 1. Online presence heartbeat + clean offline transition
    await connector.set_online(True)
    await asyncio.sleep(0.05)
    await connector.set_online(False)

    status_requests = [req for req in requests if isinstance(req, tl.UpdateStatusRequest)]
    assert len(status_requests) >= 3
    assert status_requests[0].offline is False
    assert status_requests[-1].offline is True
    assert connector._online_task is None

    # 2. Typing while offline keeps account offline after typing ticks and cancels cleanly on stop
    requests.clear()
    await connector.set_typing("99", True)
    await asyncio.sleep(0.05)
    await connector.set_typing("99", False)

    typing_requests = [req for req in requests if isinstance(req, tl.SetTypingRequest)]
    offline_enforcements = [req for req in requests if isinstance(req, tl.UpdateStatusRequest) and req.offline]

    assert any(isinstance(req.action, tl.SendMessageTypingAction) for req in typing_requests)
    assert isinstance(typing_requests[-1].action, tl.SendMessageCancelAction)
    assert len(offline_enforcements) >= 1

    # 3. Incoming typing & reaction & send_text
    received: list[IncomingEvent] = []

    async def on_event(event: IncomingEvent) -> None:
        received.append(event)

    connector._on_event = on_event

    await connector._handle_user_update(SimpleNamespace(user_id=99, action=tl.SendMessageTypingAction()))
    await connector._handle_reaction(
        SimpleNamespace(
            peer=tl.PeerUser(99),
            msg_id=501,
            reactions=SimpleNamespace(
                results=[
                    SimpleNamespace(
                        count=1,
                        chosen_order=None,
                        reaction=tl.ReactionEmoji(emoticon="👍"),
                    )
                ]
            ),
        )
    )

    assert received[0].kind == "typing"
    assert received[0].typing_active is True
    assert received[1].kind == "reaction"
    assert received[1].reactions == ["👍"]
    assert await connector.send_text("99", "ping") == "501"


def test_telegram_link_preview_config_loading(tmp_path: Path) -> None:
    default_cfg = load_config(base_dir=tmp_path)
    assert default_cfg.connectors.telegram_bot.link_preview is False
    assert default_cfg.connectors.telegram_user.link_preview is False

    enabled_path = tmp_path / "enabled.toml"
    enabled_path.write_text(
        "[connectors.telegram_bot]\nlink_preview = true\n\n"
        "[connectors.telegram_user]\nlink_preview = true\n",
        encoding="utf-8",
    )
    enabled_cfg = load_config(enabled_path, base_dir=tmp_path)
    assert enabled_cfg.connectors.telegram_bot.link_preview is True
    assert enabled_cfg.connectors.telegram_user.link_preview is True

    disabled_path = tmp_path / "disabled.toml"
    disabled_path.write_text(
        "[connectors.telegram_bot]\nlink_preview = false\n\n"
        "[connectors.telegram_user]\nlink_preview = false\n",
        encoding="utf-8",
    )
    disabled_cfg = load_config(disabled_path, base_dir=tmp_path)
    assert disabled_cfg.connectors.telegram_bot.link_preview is False
    assert disabled_cfg.connectors.telegram_user.link_preview is False


@pytest.mark.parametrize("link_preview", [False, True])
async def test_telegram_link_preview_split_outgoing(
    link_preview: bool,
    make_config,
    fake_llm_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test-token")
    _install_fake_telethon(monkeypatch)

    bot_session = FakeHTTPSession(
        responses={
            "sendMessage": FakeHTTPResponse(json_data={"ok": True, "result": {"message_id": 101}}),
        }
    )
    bot = TelegramBotConnector(
        TelegramBotConfig(enabled=True, link_preview=link_preview),
        session=bot_session,
    )

    user_calls: list[dict[str, Any]] = []

    class FakeTelethonClient:
        async def send_message(self, target: Any, text: str, **kwargs: Any) -> Any:
            user_calls.append({"target": target, "text": text, **kwargs})
            return SimpleNamespace(id=200 + len(user_calls))

        async def get_input_entity(self, target: Any) -> Any:
            return f"peer:{target}"

        async def __call__(self, request: Any) -> None:
            return None

        async def disconnect(self) -> None:
            return None

    user = TelegramUserConnector(
        TelegramUserConfig(enabled=True, allowed_user_ids=[99], primary_user_id=99, link_preview=link_preview),
        client=FakeTelethonClient(),
    )

    config = make_config()
    config.runtime.split_delay_min_seconds = 0.0
    config.runtime.split_delay_max_seconds = 0.0
    engine = Engine(config, llm=fake_llm_factory([]), connectors=[bot, user], publish_status=False)
    await engine.storage.open()

    try:
        message = "Check https://example.org/one\n\nAnd [two](https://example.org/two)"
        await engine.send_outgoing(text=message, connector="telegram_bot", chat_id="42", reply_to="7")
        await engine.send_outgoing(text=message, connector="telegram_user", chat_id="99", reply_to="8")
    finally:
        await bot.stop()
        await user.stop()
        await engine.storage.close()

    bot_payloads = [payload for method, url, payload in bot_session.calls if method == "POST" and url.endswith("/sendMessage")]
    assert len(bot_payloads) == 2
    assert bot_payloads[0]["reply_to_message_id"] == 7
    assert "reply_to_message_id" not in bot_payloads[1]
    for payload in bot_payloads:
        if link_preview:
            assert "link_preview_options" not in payload
        else:
            assert payload["link_preview_options"] == {"is_disabled": True}

    assert len(user_calls) == 2
    assert user_calls[0]["reply_to"] == 8
    assert user_calls[1]["reply_to"] is None
    assert [call["link_preview"] for call in user_calls] == [link_preview, link_preview]
