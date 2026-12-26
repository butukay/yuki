"""First-run behavior in an isolated workspace."""

from pathlib import Path
from io import StringIO

import tomllib
import sys
import os

import pytest

from yuki.prompts import bundled_locales_dir
from yuki.cli import main, _CLIConnector


@pytest.mark.parametrize("filename", ["yuki.toml", ".env"])
def test_init_leaves_existing_workspace_untouched(tmp_path: Path, filename: str) -> None:
    target = tmp_path / filename
    target.touch()
    before = target.stat()

    assert main(["init", "--dir", str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == [target]
    assert target.stat().st_mtime_ns == before.st_mtime_ns


def test_init_from_terminal(tmp_path: Path, monkeypatch, capsys) -> None:
    answers = ["Nova", "ru", "Invalid/Zone", "UTC", "assistant", "ollama", "", "", "n", "n", "n"]
    monkeypatch.setattr(sys, "stdin", StringIO("\n".join(answers) + "\n"))
    assert main(["init", "--dir", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "Unknown timezone" in output and "yuki chat" in output
    config = tomllib.loads((tmp_path / "yuki.toml").read_text())
    assert config["agent"]["name"] == "Nova"
    assert config["agent"]["timezone"] == "UTC"
    assert config["llm"]["provider"] == "ollama"
    assert not (tmp_path / ".env").exists()
    preset = bundled_locales_dir() / "ru/souls/assistant.md"
    assert (tmp_path / "data/SOUL.md").read_text() == preset.read_text()
    assert (tmp_path / "data/MEMORY.md").is_file()
    assert not (tmp_path / "data/yuki.db").exists()


def test_init_telegram_restricts_access(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("getpass.getpass", lambda *args, **kwargs: "")
    answers = ["", "", "", "", "", "", "n", "y", "n", "-1", "42"]
    monkeypatch.setattr(sys, "stdin", StringIO("\n".join(answers) + "\n"))
    assert main(["init", "--dir", str(tmp_path)]) == 0

    config = tomllib.loads((tmp_path / "yuki.toml").read_text())
    bot = config["connectors"]["telegram_bot"]
    assert bot["allowed_user_ids"] == [42]
    assert bot["primary_user_id"] == 42
    if os.name == "posix":
        assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600


async def test_chat_prints_chosen_name_and_literal_message(capsys) -> None:
    await _CLIConnector("Nova").send_text("cli", "[red]example[/red]")
    assert "Nova: [red]example[/red]" in capsys.readouterr().out
