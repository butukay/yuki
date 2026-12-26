"""Minimal aiohttp Push Webhook receiver (`POST /api/push`) for external notifications."""

import logging
import secrets
import json
import os

from aiohttp import web

from yuki.models import ConnectorCapabilities, IncomingEvent
from yuki.connectors.base import Connector, EventHandler
from yuki.config import PushConnectorConfig


logger = logging.getLogger(__name__)
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
LOOPBACK_REMOTES = ("127.0.0.1", "::1")


class PushConnector(Connector):
    """Receive-only HTTP webhook connector accepting `POST /api/push` JSON events."""

    name = "push"
    capabilities = ConnectorCapabilities()

    def __init__(
        self,
        config: PushConnectorConfig,
        *,
        push_key: str | None = None,
    ) -> None:
        self.config = config
        self._explicit_push_key = push_key
        self._on_event: EventHandler | None = None
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None

    def _resolved_push_key(self) -> str:
        if self._explicit_push_key is not None:
            return self._explicit_push_key.strip()

        return os.environ.get("YUKI_PUSH_KEY", "").strip()

    def _is_authorized(self, request: web.Request) -> bool:
        push_key = self._resolved_push_key()
        if not push_key:
            return request.remote in LOOPBACK_REMOTES and self.config.host in LOOPBACK_HOSTS

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return False

        token = auth_header[7:].strip()
        return secrets.compare_digest(token.encode("utf-8"), push_key.encode("utf-8"))

    def build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/api/push", self._handle_push)
        return app

    async def start(self, on_event: EventHandler) -> None:
        self._on_event = on_event
        app = self.build_app()
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.config.host, self.config.port)
        await self._site.start()
        logger.info("Push webhook listening at http://%s:%s/api/push", self.config.host, self.config.port)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    async def send_text(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to: str | None = None,
    ) -> str | None:
        return None

    async def _handle_push(self, request: web.Request) -> web.Response:
        if not self._is_authorized(request):
            return web.json_response({"error": "Unauthorized"}, status=401)

        if request.content_type != "application/json":
            return web.json_response({"error": "Expected application/json"}, status=415)

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)

        if not isinstance(body, dict):
            return web.json_response({"error": "JSON object expected"}, status=400)

        text = str(body.get("text") or body.get("message") or "").strip()
        if not text:
            return web.json_response({"error": "Field 'text' is required"}, status=400)

        metadata = dict(body.get("metadata") or {}) if isinstance(body.get("metadata"), dict) else {}
        for extra_key in ("title", "source", "priority", "url"):
            if extra_key in body and extra_key not in metadata:
                metadata[extra_key] = body[extra_key]

        source = str(metadata.get("source") or "push")
        identity = body.get("event_id") or request.headers.get("Idempotency-Key") or metadata.get("event_id")
        if source == "vein" and metadata.get("item_id"):
            kind = metadata.get("kind")
            revision = metadata.get("remindAt" if kind == "reminder" else "version")
            if kind in ("assignment", "reminder") and revision is not None:
                identity = [kind, metadata["item_id"], revision]

        if self._on_event is None:
            return web.json_response({"error": "Receiver unavailable"}, status=503)

        event = IncomingEvent(
            kind="push",
            message_id=json.dumps([source, identity]) if identity else "",
            connector="push",
            chat_id=str(body.get("chat_id") or "default"),
            sender_id=source,
            sender_name=source,
            text=text,
            metadata=metadata,
        )

        await self._on_event(event)

        return web.json_response({"ok": True, "created_at": event.created_at})
