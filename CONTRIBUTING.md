# Contributing to Yuki

## Development setup

Use Python 3.11 or newer and uv. The Telegram extra lets the test suite exercise the optional Telethon integration. Tests use temporary workspaces and simulated providers. No personal configuration is required.

```sh
uv sync --locked --extra dev --extra telegram
uv run --no-sync ruff check yuki tests examples
uv run --no-sync pytest -q
uv build
```

For a targeted run, pass a file such as `tests/test_status.py` to pytest. When changing dependencies, update `uv.lock` with `uv lock` and include it with the change.

## Making changes

- Keep platform behavior inside [connectors](yuki/connectors/). Use the [file connector](examples/custom_connector.py) as a small example.
- Keep imports free of network requests and filesystem writes. Initialize clients and load configuration explicitly.
- Keep prompts short. When changing shared behavior, check both [English](locales/en/prompts) and [Russian](locales/ru/prompts) and the fallback prompts.
- Add a focused test for behavior changes. For CLI changes include sample output using fictional data and check a narrow terminal.
- Follow the [project style](AGENTS.md). Prefer small changes with a clear reason and avoid unrelated formatting.

## Before opening a pull request

Describe the problem, the user-visible result and the checks you ran. Document configuration changes in [the example](yuki.example.toml) and the [configuration guide](docs/configuration.md).
Run `git diff --check` and inspect the files you are about to share. See [SECURITY.md](SECURITY.md) for private reports.
