"""CLI entrypoints: `yuki init`, `yuki run`, `yuki status`, `yuki chat`, `yuki doctor`, `yuki mcp-login`."""

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pathlib import Path

import argparse
import asyncio
import logging
import signal
import json
import sys
import os

from rich.prompt import Confirm, IntPrompt, Prompt
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from yuki.status import collect_status, render_status, watch_status
from yuki.models import ConnectorCapabilities, IncomingEvent
from yuki.connectors.base import Connector
from yuki.config import load_config
from yuki import __version__


console = Console()


class _CLIConnector(Connector):
    name = "cli"
    capabilities = ConnectorCapabilities(typing=False, presence=False)

    def __init__(self, agent_name: str) -> None:
        self.agent_name = agent_name
        self._on_event = None

    async def start(self, on_event) -> None:
        self._on_event = on_event

    async def send_text(self, chat_id: str, text: str, *, reply_to: str | None = None) -> str | None:
        console.print(Text.assemble((f"\n{self.agent_name}: ", "bold magenta"), text))
        return None

    async def emit_user_line(self, text: str) -> None:
        if self._on_event is not None:
            await self._on_event(IncomingEvent(
                kind="message",
                connector=self.name,
                chat_id="cli",
                sender_id="cli",
                sender_name="You",
                text=text,
            ))


def _cmd_init(args: argparse.Namespace) -> int:
    from yuki.prompts import bundled_locales_dir

    root = Path(args.dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    for path in (root / "yuki.toml", root / ".env"):
        if path.exists() or path.is_symlink():
            console.print(Text(f"Refusing to overwrite {path}. Use yuki init --dir <new-directory>.", "red"))
            return 1

    console.print(Panel.fit(
        "[bold magenta]Yuki setup[/bold magenta]\nPress Enter to accept a default.",
        border_style="magenta",
    ))

    locales_root = bundled_locales_dir()
    found_locales = sorted(p.name for p in locales_root.iterdir() if p.is_dir()) if locales_root is not None else []
    available_locales = found_locales or ["en"]

    name = Prompt.ask("Agent name", default="Yuki")
    locale = Prompt.ask("Prompt locale", choices=available_locales, default="en" if "en" in available_locales else available_locales[0])

    while True:
        timezone = Prompt.ask("Timezone (e.g. UTC, Europe/Moscow, America/New_York)", default="UTC")
        try:
            ZoneInfo(timezone)
            break
        except (ValueError, ZoneInfoNotFoundError):
            console.print("[yellow]Unknown timezone. Enter an IANA timezone name.[/yellow]")

    soul_preset = Prompt.ask("Starting personality preset", choices=["companion", "assistant", "researcher"], default="companion")

    provider = Prompt.ask("LLM provider", choices=["openrouter", "openai", "anthropic", "ollama", "custom"], default="openrouter")
    default_models = {
        "openrouter": "anthropic/claude-sonnet-4",
        "openai": "gpt-4.1",
        "anthropic": "claude-sonnet-4-20250514",
        "ollama": "qwen2.5:14b",
        "custom": "gpt-4.1",
    }
    model = Prompt.ask("Model ID", default=default_models[provider])

    base_url = ""
    if provider in ("ollama", "custom"):
        default_url = "http://127.0.0.1:11434/v1" if provider == "ollama" else "http://127.0.0.1:8000/v1"
        base_url = Prompt.ask("Base URL", default=default_url)

    env_lines: list[str] = []
    key_env_map = {
        "openrouter": "OPENROUTER_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    if provider in key_env_map:
        api_key = Prompt.ask(f"{key_env_map[provider]} (leave blank to fill later)", password=True, default="")
        env_lines.append(f"{key_env_map[provider]}={api_key}")

    enable_push = Confirm.ask("Enable local Push Webhook API (POST /api/push for external notifications)?", default=False)
    enable_tg_bot = Confirm.ask("Enable Telegram Bot connector?", default=False)
    if enable_tg_bot:
        bot_token = Prompt.ask("TELEGRAM_BOT_TOKEN", password=True, default="")
        env_lines.append(f"TELEGRAM_BOT_TOKEN={bot_token}")

    enable_tg_user = Confirm.ask("Enable Telegram Userbot (Telethon, full online/typing presence)?", default=False)
    if enable_tg_user:
        env_lines.append(f"TELEGRAM_API_ID={Prompt.ask('TELEGRAM_API_ID', default='')}")
        env_lines.append(f"TELEGRAM_API_HASH={Prompt.ask('TELEGRAM_API_HASH', password=True, default='')}")
        env_lines.append(f"TELEGRAM_PHONE={Prompt.ask('TELEGRAM_PHONE (e.g. +1234567890)', default='')}")

    allowed_line = ""
    if enable_tg_bot or enable_tg_user:
        user_id = IntPrompt.ask("Telegram user ID allowed to talk to Yuki")
        while user_id <= 0:
            user_id = IntPrompt.ask("Enter a positive Telegram user ID")
        allowed_line = f"allowed_user_ids = [{user_id}]\nprimary_user_id = {user_id}\n"

    base_url_line = f"base_url = {json.dumps(base_url)}\n" if base_url else ""

    toml_content = f"""[agent]
name = {json.dumps(name, ensure_ascii=False)}
locale = {json.dumps(locale)}
timezone = {json.dumps(timezone)}
data_dir = "data"
soul_file = "data/SOUL.md"
memory_file = "data/MEMORY.md"

[llm]
provider = {json.dumps(provider)}
model = {json.dumps(model)}
{base_url_line}temperature = 0.7
max_tokens = 4096

[runtime]
activity_interval_seconds = 60
message_debounce_seconds = 2.5
typing_hold_seconds = 8.0
dialog_idle_minutes = 15
auto_dialog_on_message = true

[connectors.push]
enabled = {str(enable_push).lower()}
host = "127.0.0.1"
port = 8766

[connectors.telegram_bot]
enabled = {str(enable_tg_bot).lower()}
{allowed_line}link_preview = false

[connectors.telegram_user]
enabled = {str(enable_tg_user).lower()}
{allowed_line}session_file = "data/telegram.session"
link_preview = false
"""

    with (root / "yuki.toml").open("x", encoding="utf-8") as file:
        file.write(toml_content)
    if env_lines:
        fd = os.open(root / ".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write("\n".join(env_lines) + "\n")

    data_dir = root / "data"
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    preset_file = (locales_root / locale / "souls" / f"{soul_preset}.md") if locales_root is not None else None
    if preset_file is None or not preset_file.is_file():
        preset_file = (locales_root / "en" / "souls" / f"{soul_preset}.md") if locales_root is not None else None
    soul_target = data_dir / "SOUL.md"
    if not soul_target.is_file():
        if preset_file is not None and preset_file.is_file():
            soul_target.write_text(preset_file.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            soul_target.write_text(f"# {name}\n\nWarm, curious autonomous agent.\n", encoding="utf-8")

    memory_target = data_dir / "MEMORY.md"
    if not memory_target.is_file():
        memory_target.write_text("# Memory\n\n", encoding="utf-8")

    if root != Path.cwd():
        console.print(Text(f"Workspace created in {root}. Switch to that directory first."))
    command = "yuki run" if enable_push or enable_tg_bot or enable_tg_user else "yuki chat"
    console.print(f"Run [bold]yuki doctor[/bold] to check your setup, then [bold]{command}[/bold].")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    table = Table(title="Yuki Diagnostics")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")

    api_key = config.llm.resolved_api_key()
    key_ok = bool(api_key) or config.llm.provider in ("ollama", "custom")
    table.add_row(
        "LLM",
        "[green]OK[/green]" if key_ok else "[red]MISSING KEY[/red]",
        f"{config.llm.provider} / {config.llm.model} ({config.llm.resolved_base_url()})",
    )
    table.add_row("Agent", "[green]OK[/green]", f"{config.agent.name} (locale={config.agent.locale}, tz={config.agent.timezone})")
    table.add_row("SOUL.md", "[green]OK[/green]" if config.soul_path.is_file() else "[yellow]WILL CREATE[/yellow]", str(config.soul_path))
    table.add_row(
        "Push Webhook",
        "[green]ENABLED[/green]" if config.connectors.push.enabled else "disabled",
        f"http://{config.connectors.push.host}:{config.connectors.push.port}/api/push",
    )

    if config.connectors.telegram_bot.enabled:
        has_token = bool(config.connectors.telegram_bot.resolved_token())
        table.add_row("Telegram Bot", "[green]OK[/green]" if has_token else "[red]MISSING TOKEN[/red]", config.connectors.telegram_bot.token_env)

    if config.connectors.telegram_user.enabled:
        try:
            import telethon  # noqa: F401
            telethon_ok = True
        except ImportError:
            telethon_ok = False
        creds_ok = bool(config.connectors.telegram_user.resolved_api_id() and config.connectors.telegram_user.resolved_api_hash())
        status = "[green]OK[/green]" if (telethon_ok and creds_ok) else "[red]NEEDS SETUP[/red]"
        details = "telethon installed" if telethon_ok else "install with: pip install 'yuki-ai[telegram]'"
        table.add_row("Telegram Userbot", status, details)

    table.add_row("MCP Servers", str(len(config.mcp.servers)), ", ".join(config.mcp.servers.keys()) or "(none)")
    console.print(table)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    if args.config is None:
        root = Path(os.environ.get("YUKI_HOME") or Path.cwd()).expanduser().resolve()
        if not (root / "yuki.toml").is_file():
            console.print(f"[red]No yuki.toml in {root}.[/red] Set [bold]YUKI_HOME[/bold] or pass [bold]-c <path>[/bold].")
            return 1

    try:
        config = load_config(args.config)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    if args.json:
        limit = 3 if args.recent is None else args.recent
        snapshot = collect_status(config, recent_limit=limit)
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
        return 0

    if args.watch:
        return watch_status(config, console, show_all=args.all, recent_limit=args.recent)

    limit = (3 if args.all else 0) if args.recent is None else args.recent
    snapshot = collect_status(config, recent_limit=limit)
    console.print(render_status(
        snapshot, show_all=args.all, show_recent=limit > 0, width=console.width,
    ))
    return 0


async def _run_daemon(config_path: str | None) -> None:
    from yuki.connectors import load_connectors
    from yuki.engine import Engine

    config = load_config(config_path)
    engine = Engine(config)
    for connector in load_connectors(config, transcribe=engine.llm.transcribe if config.stt.enabled else None):
        engine.register_connector(connector)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await engine.start()

    lines = [
        f"[bold magenta]{config.agent.name}[/bold magenta] is alive.",
        f"LLM: [cyan]{config.llm.provider} / {config.llm.model}[/cyan]",
        f"Connectors: [green]{', '.join(engine.connectors.keys()) or 'none'}[/green]",
    ]
    if config.connectors.push.enabled:
        lines.append(
            f"Push Webhook: [bold]http://{config.connectors.push.host}:{config.connectors.push.port}/api/push[/bold]"
        )
    console.print(Panel("\n".join(lines), border_style="magenta"))

    try:
        await stop_event.wait()
    finally:
        console.print("\nShutting down...")
        await engine.stop()


async def _run_chat(config_path: str | None) -> None:
    from yuki.engine import Engine

    config = load_config(config_path)
    config.runtime.message_debounce_seconds = 0.0
    cli_connector = _CLIConnector(config.agent.name)
    engine = Engine(config, connectors=[cli_connector], publish_status=False)
    await engine.start()

    console.print(Panel.fit(
        f"Chatting with [bold magenta]{config.agent.name}[/bold magenta] ({config.llm.provider}/{config.llm.model}). Type [bold]/quit[/bold] to exit.",
        border_style="magenta",
    ))

    loop = asyncio.get_running_loop()
    try:
        while True:
            line = await loop.run_in_executor(None, lambda: input("\nYou: "))
            text = line.strip()
            if not text:
                continue
            if text in ("/quit", "/exit"):
                break
            await cli_connector.emit_user_line(text)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        await engine.stop()


async def _run_mcp_login(config_path: str | None, server_name: str, open_browser: bool) -> int:
    from yuki.mcp import oauth_login

    config = load_config(config_path)
    server = config.mcp.servers.get(server_name)
    if server is None:
        console.print(f"[red]Unknown MCP server:[/red] {server_name}")
        return 1
    if not server.url or not server.oauth:
        console.print(f"[red]MCP server '{server_name}' is not configured for HTTP OAuth (requires url and oauth=true).[/red]")
        return 1

    def _show_url(url: str) -> None:
        console.print(f"\n[bold cyan]Open to authorize '{server_name}':[/bold cyan]\n{url}\n", soft_wrap=True)

    count = await oauth_login(
        server_name,
        server,
        config.mcp_auth_path,
        open_browser=open_browser,
        on_url=_show_url,
    )
    console.print(f"[green]Authorized '{server_name}'[/green] ({count} tools discovered).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="yuki", description="Yuki — autonomous AI companion & agent platform")
    parser.add_argument("--version", action="version", version=f"yuki {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command")

    p_init = sub.add_parser("init", help="Interactive setup wizard")
    p_init.add_argument("--dir", default=".", help="Target directory")

    p_run = sub.add_parser("run", help="Run Yuki with all enabled connectors")
    p_run.add_argument("-c", "--config", default=None, help="Path to yuki.toml")

    p_status = sub.add_parser("status", help="Show a compact overview of agent status")
    p_status.add_argument("-c", "--config", default=None, help="Path to yuki.toml")
    p_status.add_argument("-w", "--watch", action="store_true", help="Live fullscreen status monitor")
    p_status.add_argument("-a", "--all", action="store_true", help="Show full runtime, tokens, watches, and activities")
    p_status.add_argument("-n", "--recent", type=int, default=None, help="Show N recent messages (default: 0, or 3 with --all)")
    p_status.add_argument("--json", action="store_true", help="Output raw status as JSON")

    p_chat = sub.add_parser("chat", help="Quick terminal chat with Yuki")
    p_chat.add_argument("-c", "--config", default=None, help="Path to yuki.toml")

    p_doc = sub.add_parser("doctor", help="Check configuration and dependencies")
    p_doc.add_argument("-c", "--config", default=None, help="Path to yuki.toml")

    p_oauth = sub.add_parser("mcp-login", help="Authorize an OAuth-protected MCP server")
    p_oauth.add_argument("server", help="MCP server name from yuki.toml")
    p_oauth.add_argument("-c", "--config", default=None, help="Path to yuki.toml")
    p_oauth.add_argument("--no-browser", action="store_true", help="Print URL instead of opening a browser")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "init":
        return _cmd_init(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "mcp-login":
        return asyncio.run(_run_mcp_login(args.config, args.server, not args.no_browser))
    if args.command == "chat":
        asyncio.run(_run_chat(args.config))
        return 0

    asyncio.run(_run_daemon(getattr(args, "config", None)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
