"""Recognize inline links without interpreting the rest of the message as Markdown."""

from ipaddress import IPv4Address, IPv6Address
from collections.abc import Iterator
from urllib.parse import urlsplit

import re


_LABEL = re.compile(r"\[((?:\\[^\r\n]|[^\[\]\\`\r\n])+)\]\(")
_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.ASCII)


def _safe_url(url: str) -> bool:
    if any(not c.isprintable() or c.isspace() for c in url):
        return False
    if re.search(r'[\\<>"{}|`^]|%(?![0-9a-fA-F]{2})', url):
        return False

    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
            return False
        if parts.port == 0 or parts.netloc.endswith(":") or "%" in parts.netloc:
            return False

        if parts.netloc.startswith("["):
            IPv6Address(parts.hostname)
            return bool(re.fullmatch(r"\[[^\]]+\](?::[0-9]+)?", parts.netloc))

        host = parts.hostname.encode("idna").decode("ascii").removesuffix(".")
        if re.fullmatch(r"[0-9.]+", host):
            IPv4Address(host)
            return True

        return len(host) <= 253 and all(_HOST_LABEL.fullmatch(label) for label in host.split("."))
    except ValueError:
        return False


def iter_links(text: str) -> Iterator[tuple[int, int, str, str]]:
    i = 0
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue

        if text[i] == "`" or text.startswith("~~~", i):
            end = i + 1
            while end < len(text) and text[end] == text[i]:
                end += 1
            delimiter = text[i:end]
            close = text.find(delimiter, end)
            if close < 0:
                if len(delimiter) >= 3:
                    return
                i = end
                continue
            i = close + len(delimiter)
            continue

        match = _LABEL.match(text, i)
        if not match or (i and text[i - 1] == "!"):
            i += 1
            continue

        start = i
        i = match.end()
        depth = 1
        while i < len(text) and depth and not text[i].isspace():
            if text[i] == "\\" and text[i + 1:i + 2] in ("(", ")"):
                i += 2
                continue
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
            i += 1

        if depth:
            continue

        label = re.sub(r"\\([\[\]\\()])", r"\1", match[1])
        url = re.sub(r"\\([()])", r"\1", text[match.end():i - 1])
        if label.strip() and _safe_url(url):
            yield start, i, label, url


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def telegram_links(text: str) -> tuple[str, list[dict]]:
    chunks = []
    entities = []
    offset = last = 0

    for start, end, label, url in iter_links(text):
        prefix = text[last:start]
        chunks.extend((prefix, label))
        offset += _utf16_length(prefix)
        length = _utf16_length(label)
        entities.append({"type": "text_link", "offset": offset, "length": length, "url": url})
        offset += length
        last = end

    chunks.append(text[last:])
    return "".join(chunks), entities
