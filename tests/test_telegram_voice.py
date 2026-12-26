"""Offline checks for Telegram voice playback acknowledgements."""

from unittest.mock import AsyncMock
from types import SimpleNamespace

import asyncio

import pytest

from yuki.connectors.telegram_user import TelegramUserConnector
from yuki.config import TelegramUserConfig


@pytest.fixture
def voice():
    client = AsyncMock()
    transcribe = AsyncMock(return_value="  Готово  ")
    connector = TelegramUserConnector(
        TelegramUserConfig(allowed_user_ids=[42]), client=client, transcribe=transcribe,
    )
    connector._on_event = AsyncMock()
    message = SimpleNamespace(id=73, voice=True, download_media=AsyncMock(return_value=b"audio"))
    event = SimpleNamespace(sender_id=42, is_private=True, message=message)
    return connector, event, client, transcribe


async def test_playback_after_transcription_only(voice):
    messages = pytest.importorskip("telethon.tl.functions.messages")
    connector, event, client, transcribe = voice
    started = asyncio.Event()
    finish = asyncio.Event()

    async def delayed(audio, filename):
        started.set()
        await finish.wait()
        return "  Готово  "

    transcribe.side_effect = delayed
    task = asyncio.create_task(connector._handle_new_message(event))
    await asyncio.wait_for(started.wait(), timeout=1)
    client.assert_not_called()
    finish.set()
    await task

    transcribe.assert_awaited_once_with(b"audio", "voice.ogg")
    client.assert_awaited_once_with(messages.ReadMessageContentsRequest(id=[73]))
    assert connector._on_event.await_args.args[0].text == "Готово"


@pytest.mark.parametrize("failure", ["disabled", "empty", "download", "stt", "cancelled"])
async def test_unsuccessful_transcription_never_marks_playback(voice, failure):
    connector, event, client, transcribe = voice
    event.raw_text = "Подпись"
    if failure == "disabled":
        connector._transcribe = None
    elif failure == "empty":
        transcribe.return_value = " \n "
    elif failure == "download":
        event.message.download_media.side_effect = OSError()
    elif failure == "stt":
        transcribe.side_effect = RuntimeError()
    else:
        transcribe.side_effect = asyncio.CancelledError()

    if failure == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await connector._handle_new_message(event)
        connector._on_event.assert_not_called()
    else:
        await connector._handle_new_message(event)
        assert connector._on_event.await_args.args[0].text == "Подпись"
    client.assert_not_called()


@pytest.mark.parametrize("error", [TimeoutError, RuntimeError])
async def test_playback_failure_does_not_interrupt_dialogue(voice, error, caplog):
    pytest.importorskip("telethon")
    connector, event, client, _ = voice

    async def fail(request):
        assert connector._on_event.await_count == 1
        raise error("private detail")

    client.side_effect = fail
    await connector._handle_new_message(event)
    assert connector._on_event.await_args.args[0].text == "Готово"
    assert error.__name__ in caplog.text
    assert "private detail" not in caplog.text

    event.message = SimpleNamespace(id=74, message="Дальше")
    await connector._handle_new_message(event)
    assert connector._on_event.await_args.args[0].text == "Дальше"
    client.assert_awaited_once()


@pytest.mark.parametrize("case", ["outgoing", "group", "unauthorized"])
async def test_only_allowed_incoming_private_voices(voice, case):
    connector, event, client, transcribe = voice
    if case == "outgoing":
        event.message.out = True
    elif case == "group":
        event.is_private = False
    else:
        event.sender_id = 99

    await connector._handle_new_message(event)
    event.message.download_media.assert_not_called()
    transcribe.assert_not_called()
    client.assert_not_called()
