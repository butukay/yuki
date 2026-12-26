from pathlib import Path

import pytest

from yuki.models import ConnectorCapabilities, LLMResponse
from yuki.connectors.base import Connector
from yuki.config import YukiConfig


class FakeConnector(Connector):
    name = "fake"
    capabilities = ConnectorCapabilities(
        typing=True, presence=True, read_receipts=True, reactions=True, edits=True, deletes=True,
    )

    def __init__(self, *, name: str = "fake") -> None:
        self.name = name
        self.sent: list[tuple[str, str, str | None]] = []
        self.typing_events: list[tuple[str, bool]] = []
        self.online_events: list[bool] = []
        self.read_events: list[str] = []
        self.timeline: list[str] = []
        self.reactions: list[tuple[str, str, str]] = []
        self.updates: list[tuple[str, dict]] = []
        self.on_event = None
        self._counter = 0

    async def start(self, on_event) -> None:
        self.on_event = on_event

    async def send_text(self, chat_id: str, text: str, *, reply_to: str | None = None) -> str | None:
        self._counter += 1
        self.sent.append((chat_id, text, reply_to))
        self.timeline.append(f"send:{text}")
        return f"ext-{self._counter}"

    async def set_typing(self, chat_id: str, active: bool, *, action: str = "typing") -> None:
        self.typing_events.append((chat_id, active))
        if active:
            self.timeline.append(f"typing:{action}")

    async def set_online(self, online: bool) -> None:
        self.online_events.append(online)
        self.timeline.append("online" if online else "offline")

    async def mark_read(self, chat_id: str, message_id: str | None = None) -> None:
        self.read_events.append(chat_id)
        self.timeline.append("read")

    async def send_reaction(self, chat_id: str, message_id: str, emoji: str) -> None:
        self.reactions.append((chat_id, message_id, emoji))

    async def notify_update(self, event_type: str, payload: dict) -> None:
        self.updates.append((event_type, payload))


class FakeLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def complete(self, messages, *, tools=None, system="", temperature=None, max_tokens=None) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools, "system": system})
        if self.responses:
            return self.responses.pop(0)
        return LLMResponse(text="")

    async def close(self) -> None:
        pass


def make_test_config(tmp_path: Path) -> YukiConfig:
    config = YukiConfig(base_dir=tmp_path)
    config.agent.data_dir = str(tmp_path / "data")
    config.agent.soul_file = str(tmp_path / "data" / "SOUL.md")
    config.agent.memory_file = str(tmp_path / "data" / "MEMORY.md")
    config.runtime.message_debounce_seconds = 0.02
    config.runtime.typing_hold_seconds = 0.15
    config.runtime.split_delay_min_seconds = 0.01
    config.runtime.split_delay_max_seconds = 0.02
    config.runtime.activity_interval_seconds = 60.0
    return config


@pytest.fixture(autouse=True)
def _isolate_yuki_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("YUKI_PUSH_KEY", raising=False)


@pytest.fixture
def make_config(tmp_path: Path):
    def _factory() -> YukiConfig:
        return make_test_config(tmp_path)

    return _factory


@pytest.fixture
def fake_connector_factory():
    return FakeConnector


@pytest.fixture
def fake_llm_factory():
    return FakeLLM
