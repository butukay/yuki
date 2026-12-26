<h1 align="center">Yuki</h1>

Yuki is a self-hosted AI agent that can keep working between conversations. Talk to it in a terminal or on Telegram. Give it a project, interrupt it with a question, then let it return to its notes.

For example, ask Yuki to plan a Saturday hike. It can compare train times with a search tool, save a shortlist, and schedule a reminder to check the weather. While you chat about something else, the trail guide keeps its own history.

<p align="center">
  <img src="docs/status.png" width="760" alt="Yuki terminal status with a trail guide in progress, a paused reading list and two reminders">
  <br>
  <em>Sample output from <code>yuki status</code> with fictional data.</em>
</p>

## Try it in a terminal

Start in the repository directory with **Python 3.11+** and [uv](https://docs.astral.sh/uv/). Choose a model that supports tool calls. You can use Ollama locally or connect to OpenAI, Anthropic, OpenRouter, or a compatible endpoint.

```sh
uv sync --locked
uv run yuki init
uv run yuki doctor
uv run yuki chat
```

The wizard asks for a model, language, timezone and personality. Skip the connectors for a terminal session. For Ollama, start the server and enter the name of a model you have installed. For a hosted model, supply the provider key when prompted. Type `/quit` to stop.

> **Before leaving Yuki running**
> Yuki can call the model, use tools and send messages between chats. Hosted calls can incur charges. The default activity interval is 60 seconds. Quiet hours guide the agent, but do not stop the loop.

## Run with a connector

Enable Telegram or the push webhook during setup, or edit `yuki.toml` using the [example configuration](yuki.example.toml). For a Telegram bot, use your own numeric Telegram ID in the allowlist. The optional [Telegram user account](docs/configuration.md#connectors) connector also needs Telethon.

```sh
uv run yuki run
```

Keep one engine running per workspace. In a second terminal, use the read-only status command to see what Yuki is doing.

| Command | What it shows |
| --- | --- |
| `uv run yuki status` | Model, token use, MCP connections, current activity and reminders |
| `uv run yuki status --watch` | A live view until you press Ctrl+C |
| `uv run yuki status -n 3` | The three most recent messages alongside the overview |
| `uv run yuki status --all` | Connection details, history summary, jobs and runtime settings |
| `uv run yuki status --json -n 0` | A machine-readable snapshot without the recent message feed |

## How it works

- **Dialog.** Yuki groups rapid messages, waits while you type where supported, and can send a reply in several parts.
- **Activities.** Each project has separate notes and history. After a conversation goes idle, Yuki returns to its default activity and can resume a paused project, start another task or rest. Messages, reminders and subscribed events can wake it.
- **Memory.** SQLite stores searchable history, summaries and schedules. Edit `data/SOUL.md` to change the personality and `data/MEMORY.md` for long-term facts. English and Russian [presets](locales) are included.
- **Tools.** Connect [MCP servers](docs/configuration.md#connecting-mcp-servers) over HTTP or stdio. Choose which tools are available during dialog, autonomous work and background research.

## What stays on your machine

The default workspace keeps state in `data/`. Model requests can include messages, notes, summaries and memory. Connected tools receive their arguments. The wizard starts without MCP servers. The example configuration enables Exa for web search.

Keep your configuration, credentials, Telegram sessions and database private. Review [security and data handling](SECURITY.md) before adding tools or sharing diagnostics.

## Further reading

[Docker and configuration](docs/configuration.md) · [Custom connector example](examples/custom_connector.py) · [Development and tests](CONTRIBUTING.md)
