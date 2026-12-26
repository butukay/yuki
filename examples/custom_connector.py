"""Example custom connector for Yuki (~40 lines).

Register it in `yuki.toml`:

    [connectors]
    custom = ["examples.custom_connector:EchoFileConnector"]
"""

from pathlib import Path

import asyncio

from yuki.connectors.base import Connector, EventHandler
from yuki.models import ConnectorCapabilities, IncomingEvent


class EchoFileConnector(Connector):
    """Minimal connector that reads lines from inbox.txt and writes replies to outbox.txt."""

    name = "file_echo"
    capabilities = ConnectorCapabilities(typing=False, presence=False)

    def __init__(self, inbox: str = "data/inbox.txt", outbox: str = "data/outbox.txt") -> None:
        self.inbox = Path(inbox)
        self.outbox = Path(outbox)
        self._task: asyncio.Task | None = None

    async def start(self, on_event: EventHandler) -> None:
        self.inbox.parent.mkdir(parents=True, exist_ok=True)
        self._task = asyncio.create_task(self._poll(on_event))

    async def _poll(self, on_event: EventHandler) -> None:
        while True:
            if self.inbox.is_file():
                text = self.inbox.read_text(encoding="utf-8").strip()
                if text:
                    self.inbox.write_text("", encoding="utf-8")
                    await on_event(IncomingEvent(
                        kind="message",
                        connector=self.name,
                        chat_id="local",
                        sender_id="local",
                        sender_name="Local",
                        text=text,
                    ))
            await asyncio.sleep(1.0)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()

    async def send_text(self, chat_id: str, text: str, *, reply_to: str | None = None) -> str | None:
        with open(self.outbox, "a", encoding="utf-8") as file:
            file.write(text + "\n")
        return None
