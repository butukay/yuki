"""Connector loader and built-in connector exports."""

import importlib
import inspect

from yuki.connectors.base import Connector, EventHandler, TranscribeFn
from yuki.connectors.telegram_user import TelegramUserConnector
from yuki.connectors.telegram_bot import TelegramBotConnector
from yuki.connectors.push import PushConnector
from yuki.config import YukiConfig


def _load_custom_connector(spec: str, config: YukiConfig) -> Connector:
    module_name, sep, attr_name = spec.partition(":")
    if not sep or not module_name.strip() or not attr_name.strip():
        raise ValueError(f"Invalid custom connector spec {spec!r}; expected 'module.path:ClassName'")

    module = importlib.import_module(module_name.strip())
    factory = getattr(module, attr_name.strip())

    params = list(inspect.signature(factory).parameters.values())
    required = [
        param
        for param in params
        if param.default is inspect.Parameter.empty
        and param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    instance = factory(config) if required else factory()

    if not isinstance(instance, Connector):
        raise TypeError(f"Custom connector {spec!r} must inherit from Connector")

    return instance


def load_connectors(
    config: YukiConfig,
    *,
    transcribe: TranscribeFn | None = None,
) -> list[Connector]:
    """Instantiate all enabled built-in and custom connectors from config."""
    connectors: list[Connector] = []

    if config.connectors.push.enabled:
        connectors.append(PushConnector(config.connectors.push))

    if config.connectors.telegram_bot.enabled:
        connectors.append(TelegramBotConnector(config.connectors.telegram_bot, transcribe=transcribe))

    if config.connectors.telegram_user.enabled:
        session_path = config.resolve_path(config.connectors.telegram_user.session_file)
        connectors.append(
            TelegramUserConnector(
                config.connectors.telegram_user,
                session_path=session_path,
                transcribe=transcribe,
            )
        )

    for spec in config.connectors.custom:
        connectors.append(_load_custom_connector(spec, config))

    return connectors


__all__ = [
    "TelegramUserConnector",
    "TelegramBotConnector",
    "load_connectors",
    "PushConnector",
    "EventHandler",
    "Connector",
]
