"""End-to-end integration test: Engine + messaging connector + Push webhook + CLI status."""

from io import StringIO

import asyncio

from aiohttp.test_utils import TestClient, TestServer

from rich.console import Console

from yuki.status import collect_status, render_status
from yuki.models import IncomingEvent, LLMResponse
from yuki.connectors.push import PushConnector
from yuki.config import PushConnectorConfig
from yuki.engine import Engine


async def test_engine_push_and_cli_status_end_to_end(
    make_config,
    fake_connector_factory,
    fake_llm_factory,
) -> None:
    config = make_config()
    chat_connector = fake_connector_factory(name="telegram_mock")
    push_connector = PushConnector(PushConnectorConfig(enabled=True, host="127.0.0.1", port=0), push_key="")
    llm = fake_llm_factory([
        LLMResponse(text="Hey!\n\nGood to see you here.", input_tokens=40, output_tokens=12),
    ])
    engine = Engine(config, llm=llm, connectors=[chat_connector])
    engine.register_connector(push_connector)

    await engine.start()
    try:
        await engine.handle_event(IncomingEvent(
            kind="message",
            connector="telegram_mock",
            chat_id="42",
            sender_id="42",
            message_id="m-1",
            text="hello yuki",
        ))

        deadline = asyncio.get_running_loop().time() + 3.0
        while asyncio.get_running_loop().time() < deadline and len(chat_connector.sent) < 2:
            await asyncio.sleep(0.02)

        assert [text for _, text, _ in chat_connector.sent] == ["Hey!", "Good to see you here."]
        assert True in chat_connector.online_events
        assert ("42", True) in chat_connector.typing_events

        async with TestClient(TestServer(push_connector.build_app())) as client:
            assert (await client.get("/")).status == 404
            push_resp = await client.post("/api/push", json={"source": "sensor", "title": "Door", "text": "Opened"})
            assert push_resp.status == 200

        recent = await engine.storage.get_recent_messages(limit=10)
        assert any(msg.role == "system" and "[sensor: Door] Opened" in msg.content for msg in recent)

        status = collect_status(config, recent_limit=5)
        assert status["daemon"]["status"] == "running"
        assert status["daemon"]["running"] is True
        assert status["state"]["mode"] == "dialog"
        assert status["state"]["active_connector"] == "telegram_mock"
        assert status["state"]["total_input_tokens"] == 40
        assert status["state"]["total_output_tokens"] == 12
        assert {item["name"] for item in status["connectors"]} == {"telegram_mock", "push"}

        buf = StringIO()
        console = Console(file=buf, width=90, force_terminal=False)
        console.print(render_status(status, width=90))
        rendered = buf.getvalue()
        assert "in dialog" in rendered
        assert "connector" in rendered and "telegram_mock" in rendered
        assert any("tokens · all time" in line and "52" in line for line in rendered.splitlines())
        assert "[sensor: Door] Opened" not in rendered

        with console.capture() as capture:
            console.print(render_status(status, width=90, show_all=True))
        details = capture.get()
        assert "telegram_mock" in details
        assert "[sensor: Door] Opened" in details
    finally:
        await engine.stop()

    stopped_status = collect_status(config, recent_limit=5)
    assert stopped_status["daemon"]["status"] == "stopped"
    assert stopped_status["daemon"]["running"] is False
    assert stopped_status["daemon"]["stopped_at"] is not None
