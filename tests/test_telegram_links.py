"""Offline Telegram formatting and transport tests."""

from unittest.mock import AsyncMock, MagicMock
from types import SimpleNamespace
from pathlib import Path

import json

import pytest

from yuki.connectors.telegram_user import TelegramUserConnector
from yuki.connectors.telegram_bot import TelegramBotConnector
from yuki.config import TelegramBotConfig, TelegramUserConfig
from yuki.connectors.telegram_links import telegram_links
from yuki.engine import split_messages


URL = "https://example.org/a_(b)?q=x%20y&n=2#part"
SOURCE = f"😀 [Я🚀]({URL}) + [B](http://example.org)"
VISIBLE = "😀 Я🚀 + B"
ENTITIES = [
    {"type": "text_link", "offset": 3, "length": 3, "url": URL},
    {"type": "text_link", "offset": 9, "length": 1, "url": "http://example.org"},
]


def test_links_and_split_messages() -> None:
    assert telegram_links(SOURCE) == (VISIBLE, ENTITIES)
    first, second = split_messages(f"{SOURCE}\n\n[тут]({URL})")
    assert telegram_links(first) == (VISIBLE, ENTITIES)
    assert telegram_links(second) == ("тут", [dict(ENTITIES[0], offset=0)])


@pytest.mark.parametrize("text", [
    "https://example.org **bold** <tag> & _ # !",
    r"\[x](https://example.org)", "![image](https://example.org)",
    "[ ](https://example.org)", "[](https://example.org)",
    "[x](https://example.org/a(b)", "[x](https://example.org",
    "`[x](https://example.org)`", "```py\n[x](https://example.org)\n```",
    "~~~\n[x](https://example.org)\n~~~", "``a ` [x](https://example.org)``",
])
def test_literal_text(text: str) -> None:
    assert telegram_links(text) == (text, [])


@pytest.mark.parametrize("url", [
    "javascript:alert(1)", "data:text/html,hi", "tg://user?id=1", "//example.org",
    "https:///path", "https://", "https://[bad", "https://user:pw@example.org",
    "https://example.org:99999", "https://host:bad", "https://a..b",
    "https://a b", "https://a\tb", "https://a\nb", "https://a/\x00b",
    "https://example.org/\u202eabc", r"https://example.org\path", "https://a/%zz",
    "https://999.1.1.1", "http://127.1", "https://[::1]:0",
    "https://good.org%40bad.org", "https://[::1]bad", "https://-bad.org",
])
def test_invalid_urls_stay_visible(url: str) -> None:
    text = f"[bad]({url})"
    assert telegram_links(text) == (text, [])


def test_adjacent_links_with_ip_addresses() -> None:
    first = "http://192.0.2.1:8000/a"
    second = "https://[2001:db8::1]/"
    assert telegram_links(f"[🚀]({first})[a]({second})") == ("🚀a", [
        {"type": "text_link", "offset": 0, "length": 2, "url": first},
        {"type": "text_link", "offset": 2, "length": 1, "url": second},
    ])


def test_escaped_delimiters_and_mixed_input() -> None:
    prefix = r"\[x](https://example.org) [bad](data:x) `[c](https://example.org)` "
    text = prefix + r"[a\]b](https://пример.рф/a\(b\))."
    assert telegram_links(text) == (prefix + "a]b.", [
        {"type": "text_link", "offset": len(prefix), "length": 3, "url": "https://пример.рф/a(b)"},
    ])


async def test_bot_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TelegramBotConfig, "resolved_token", lambda self: "dummy")
    session = MagicMock()
    session.post.return_value.__aenter__.return_value.json = AsyncMock(
        return_value={"ok": True, "result": {"message_id": 5}}
    )
    bot = TelegramBotConnector(TelegramBotConfig(), session=session)
    assert await bot.send_text("42", SOURCE, reply_to="7") == "5"
    assert session.post.call_args.kwargs["json"] == {
        "chat_id": 42,
        "text": VISIBLE,
        "entities": ENTITIES,
        "link_preview_options": {"is_disabled": True},
        "reply_to_message_id": 7,
    }
    await bot.send_text("42", "<raw> & **plain**")
    assert session.post.call_args.kwargs["json"] == {
        "chat_id": 42,
        "text": "<raw> & **plain**",
        "link_preview_options": {"is_disabled": True},
    }

    bot_preview = TelegramBotConnector(TelegramBotConfig(link_preview=True), session=session)
    await bot_preview.send_text("42", SOURCE, reply_to="7")
    assert session.post.call_args.kwargs["json"] == {
        "chat_id": 42,
        "text": VISIBLE,
        "entities": ENTITIES,
        "reply_to_message_id": 7,
    }

    path = tmp_path / "fake.jpg"
    path.write_bytes(b"fake")
    assert await bot.send_media("42", path, caption=SOURCE, reply_to="7") == "5"
    fields = {meta["name"]: value for meta, _, value in session.post.call_args.kwargs["data"]._fields}
    assert fields["caption"] == VISIBLE
    assert json.loads(fields["caption_entities"]) == ENTITIES
    assert fields["reply_to_message_id"] == "7"


async def test_user_payloads(tmp_path: Path) -> None:
    types = pytest.importorskip("telethon.tl.types")
    client = AsyncMock()
    client.send_message.return_value = client.send_file.return_value = SimpleNamespace(id=5)
    user = TelegramUserConnector(TelegramUserConfig(), client=client)
    assert await user.send_text("42", SOURCE, reply_to="7") == "5"
    links = [types.MessageEntityTextUrl(e["offset"], e["length"], e["url"]) for e in ENTITIES]
    client.send_message.assert_awaited_once_with(
        42, VISIBLE, parse_mode=None, reply_to=7, link_preview=False, formatting_entities=links,
    )

    user_preview = TelegramUserConnector(TelegramUserConfig(link_preview=True), client=client)
    assert await user_preview.send_text("42", SOURCE, reply_to="7") == "5"
    client.send_message.assert_awaited_with(
        42, VISIBLE, parse_mode=None, reply_to=7, link_preview=True, formatting_entities=links,
    )

    path = tmp_path / "fake.jpg"
    assert await user.send_media("42", path, caption=SOURCE, reply_to="7") == "5"
    client.send_file.assert_awaited_once_with(
        42, str(path), caption=VISIBLE, parse_mode=None, reply_to=7, formatting_entities=links,
    )
    await user.send_media("42", path, caption="**old**")
    client.send_file.assert_awaited_with(42, str(path), caption="**old**", reply_to=None)

    await user.send_media("42", path, caption=f"**hi** [🚀]({URL}) [bad](javascript:x)")
    args = client.send_file.call_args.kwargs
    assert args["caption"] == "hi 🚀 [bad](javascript:x)"
    assert args["formatting_entities"] == [types.MessageEntityBold(0, 2), types.MessageEntityTextUrl(3, 2, URL)]

    code = "[x](https://example.org)"
    await user.send_media("42", path, caption=f"`{code}` [a]({URL})")
    args = client.send_file.call_args.kwargs
    assert args["caption"] == f"{code} a"
    assert args["formatting_entities"] == [
        types.MessageEntityCode(0, len(code)), types.MessageEntityTextUrl(len(code) + 1, 1, URL),
    ]

    for raw in ("[bad](javascript:x)", r"\[x](https://example.org)"):
        await user.send_media("42", path, caption=raw)
        client.send_file.assert_awaited_with(
            42, str(path), caption=raw, parse_mode=None, reply_to=None, formatting_entities=[],
        )
