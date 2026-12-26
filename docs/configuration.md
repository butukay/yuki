# Configuration

[Main guide](../README.md) · [Example settings](../yuki.example.toml) · [Environment template](../.env.example)

## Workspace

Use `yuki init` in a new directory or `yuki init --dir my-agent`. Change into the workspace before running other commands. The wizard stops if `yuki.toml` or `.env` already exists.

To run the CLI outside the repository, install it from the checkout with `uv tool install .`. Set `YUKI_HOME` to the absolute workspace directory. This selects the base for the configuration, local environment file and relative paths. The `-c` flag selects a different TOML file within that base.

Use `yuki doctor` to check local settings. The Python SQLite library must support FTS5, JSON functions and `RETURNING`. It does not send a test message or validate the provider account.

## Docker Compose

From a fresh checkout, copy the templates once. Skip this step if you already have a workspace.

```sh
cp yuki.example.toml yuki.toml
cp .env.example .env
chmod 600 .env
```

Choose a provider and model, set its credentials, and configure a connector. The example enables Exa and leaves messaging connectors off. Compose mounts the configuration and locales read-only and persists `/app/data` on the host. The image includes the Telegram bot connector. Use the Python installation with the Telegram extra for a personal account.

```sh
docker compose build
docker compose run --rm yuki yuki doctor
docker compose up -d
docker compose exec yuki yuki status
docker compose down
```

For push notifications in Docker, set `host = "0.0.0.0"` under `[connectors.push]`, enable the connector and set `YUKI_PUSH_KEY`. The Compose port is bound to the host's loopback interface. Inside a container, `127.0.0.1` addresses the container itself. Use an address reachable from the container for local model or MCP servers.

## Reading status

The context meter estimates how much of `runtime.context_token_budget` the active dialog or activity uses.
It follows Yuki's history compaction rules. The provider's full context window may differ.
All-time tokens sum reported input and output usage for the workspace. Older totals may omit helper calls.
The connector row shows the current route or the only live chat connector if no route is set.
With the daemon offline, the MCP list shows configured servers.

The right pane shows the current activity or dialog, any paused activity and the next three scheduled
reminders in Yuki's timezone. Below 76 columns, this pane moves below the overview.
Use `--all` for the latest saved summary and up to five reminders with full text.
Add `-n 0` to omit the message feed. Summaries, schedules and other private data may still be visible.

## Connectors

Enable connectors in `yuki.toml`.

| Connector | Extra deps | Online presence | Typing | Edits / Deletes | Setup |
| --- | --- | :---: | :---: | :---: | --- |
| **Telegram Userbot** (`telegram_user`) | `yuki-ai[telegram]` | Yes | Yes | Both | Set `TELEGRAM_API_ID`, `TELEGRAM_API_HASH`, `TELEGRAM_PHONE` |
| **Telegram Bot** (`telegram_bot`) | Built-in | — | Yes | Edits | Set `TELEGRAM_BOT_TOKEN` in `.env` |
| **Push Webhook** (`push`) | Built-in | — | — | — | Receive-only `POST /api/push` webhook on `:8766` |
| **Custom** (`connectors.custom`) | Yours | Optional | Optional | Optional | Subclass `yuki.connectors.base.Connector` |

Install the Telegram extra and keep it enabled when starting the user account connector.

```sh
uv sync --locked --extra telegram
uv run --extra telegram yuki run
```

Set `allowed_user_ids` and `primary_user_id` before connecting Telegram. The wizard uses the ID you supply.
With an empty allowlist in a manual bot configuration, the first sender can become the primary user
for that process. The personal account connector requires explicit IDs.

Outgoing Telegram URL previews are disabled by default (`link_preview = false`) for both `[connectors.telegram_user]` and `[connectors.telegram_bot]`. Set `link_preview = true` under the connector section in `yuki.toml` to enable them.

### Writing Your Own Connector

Implement the [connector interface](../yuki/connectors/base.py) and register an importable class
or factory. The [file connector](../examples/custom_connector.py) reads from `data/inbox.txt`
and appends replies to `data/outbox.txt`. From the repository root, add this section and run
`uv run python -m yuki run` so Python can import `examples` from the checkout.

```toml
[connectors]
custom = ["examples.custom_connector:EchoFileConnector"]
```

## Web search and page reading

The example configuration uses [Exa MCP](https://exa.ai/docs/get-started/exa-mcp) for search and page reading.
Yuki exposes `exa__web_search_exa` and `exa__web_fetch_exa` in dialogs, activities and background research.
Both tools work without a key and are rate-limited.

```toml
[mcp.servers.exa]
url = "https://mcp.exa.ai/mcp?tools=web_search_exa,web_fetch_exa"
background_allowed = true

# [mcp.servers.tavily]
# url = "https://mcp.tavily.com/mcp/"
# headers = { "X-Tavily-Access-Mode" = "keyless" }
# background_allowed = true
```

Check the connection with `yuki status`. To enable [Tavily MCP](https://docs.tavily.com/documentation/keyless)
as a second provider, uncomment its block and restart Yuki. Only send public queries and URLs to search providers.

## Connecting MCP Servers

Use one table per MCP server. This example connects to a local HTTP server and makes its tools
available during dialog and independent activities. With `defer = true`, Yuki connects at startup
and loads the tool schemas into the model context on demand.

```toml
[mcp.servers.tasks]
url = "http://127.0.0.1:18765/mcp"
modes = ["dialog", "activity"]
background_allowed = false
defer = true
```

For stdio, set `command` and `args` instead of `url`. Use a trusted executable and limit its access.
The [example configuration](../yuki.example.toml) shows environment substitution in headers.
For media results, [the MCP client](../yuki/mcp.py) reads `media://` resources with `resources/read`.
[The engine](../yuki/engine.py) can deliver audio and video attachments directly to Telegram.

## LLM Providers

Choose the provider and model in the `[llm]` section of `yuki.toml`.

- `openrouter` — a tool-capable model on OpenRouter (`OPENROUTER_API_KEY`)
- `openai` — OpenAI Chat Completions (`OPENAI_API_KEY`)
- `anthropic` — Anthropic Messages API with native thinking (`ANTHROPIC_API_KEY`)
- `ollama` — local Ollama (`http://127.0.0.1:11434/v1`)
- `custom` — any OpenAI-compatible server (vLLM, llama.cpp, LM Studio, LiteLLM)

## Locales & Custom Prompts

Yuki ships with minimal-directive prompt and soul locales under `locales/` (`en` and `ru` out of the box).

```toml
[agent]
locale = "en"   # or "ru", or your own folder under locales/
```

To add a new language, copy `locales/en/` to `locales/<your-lang>/` — no Python code changes required. You can also point `prompts_dir` in `yuki.toml` to any custom directory.

## Application Notifications

Enable `[connectors.push]` in `yuki.toml` (legacy `[connectors.web]` is still accepted as an alias) and POST JSON to `/api/push` with `Content-Type: application/json`.
Set `YUKI_PUSH_KEY` and send `Authorization: Bearer <key>` to authenticate requests.
Without `YUKI_PUSH_KEY`, only loopback requests to a loopback listener are accepted for local compatibility.
Set `YUKI_PUSH_KEY` even on localhost when using proxies or sharing the machine.

```json
{"source":"ci","event_id":"build-42","title":"Build","text":"Passed","metadata":{"branch":"main"}}
```

The event wakes Yuki in the current mode. It is stored as a system event with
untrusted data, without changing the user or chat. Only connect trusted senders.
Use a stable event ID per source or an `Idempotency-Key` header for safe retries.
Unidentified events are delivered individually. Existing Vein webhooks use
`item_id` and either `remindAt` for reminders or `version` for assignments.
Use the push key as Vein's webhook token.

## MCP OAuth & Event Streams

Any streamable-http MCP server configured with `oauth = true` in `yuki.toml` can
be authorized from the command line.

```bash
uv run yuki mcp-login tasks
```

Use `--no-browser` on headless machines to print the authorization URL instead
of opening a browser. Re-running `uv run yuki mcp-login tasks` always performs a
fresh OAuth 2.1 PKCE login (and keeps existing credentials untouched if login is
cancelled). Tokens are stored with `0600` permissions under `data/mcp_auth/` and
bound to the server's endpoint URL. You can also declare per-tool default
arguments on any MCP server via `tool_defaults` (e.g.
`[mcp.servers.tasks.tool_defaults.list_tasks]`).

When an HTTP MCP server supports the MCP `2026-07-28` events extension
(`io.modelcontextprotocol/events`), `MCPManager` discovers its push-capable
event types automatically via `events/list` on connect — no extra server entry
or app-specific config is needed. Whenever at least one connected server exposes
events, Yuki enables the built-in `mcp_watch` tool.

- `action = "events"` — inspect available event types and filter schemas.
- `action = "subscribe"` — capture a starting cursor via `events/poll`, persist
  the subscription in SQLite (`mcp_watches`), and open a background SSE
  `events/stream`.
- `action = "list"` / `action = "unsubscribe"` — view or remove active watches.

To keep permanent event streams subscribed automatically on startup, set
`watches = ["event.name"]` (or `watches = ["*"]`) on the server entry in
`yuki.toml`.

Incoming events wake Yuki as system push notifications and deduplicate safely
across reconnects using persisted cursors. Truncated history produces a gap
notice. Remote event endpoints with authentication require HTTPS (loopback HTTP
is also allowed). Configure `[mcp] max_watches = 20` (1–100) to bound concurrent
streams.
