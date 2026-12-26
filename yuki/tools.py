"""Minimal, generalized built-in tools for Yuki."""

from typing import Any, Literal

import json

from pydantic import ConfigDict, create_model

from yuki.models import Mode, ToolSpec


class BuiltinTools:
    """Compact registry of core runtime tools with short, self-evident schemas."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._inputs: dict[str, type] = {}

        self._register(
            "mcp_watch",
            "Inspect available MCP event streams or subscribe/unsubscribe to push notifications from an MCP server.",
            action=(Literal["events", "list", "subscribe", "unsubscribe"], ...),
            server=(str, ""),
            event=(str, ""),
            arguments=(dict[str, Any] | None, None),
            watch_id=(int | None, None),
        )

        self._register(
            "no_reply",
            "Stay silent for this turn, optionally leaving dialog for the default activity (Monologue) or a specific activity_id.",
            modes=["dialog"],
            switch_to_activity=(bool, False),
            activity_id=(int | None, None),
        )
        self._register(
            "switch_mode",
            "Switch between dialog and activity. Omit activity_id for the default activity (Monologue), or pass activity_id to switch directly to a specific activity.",
            mode=(Mode, ...),
            connector=(str, ""),
            chat_id=(str, ""),
            activity_id=(int | None, None),
        )
        self._register(
            "send_message",
            "Send a message to the current or specified chat.",
            modes=["activity"],
            text=(str, ...),
            connector=(str, ""),
            chat_id=(str, ""),
            reply_to=(str, ""),
        )
        self._register(
            "react",
            "React to a message with an emoji (e.g. ❤️, 👍, 🔥, 🤔, 👀). Set finish_turn=true to react without sending text.",
            modes=["dialog"],
            emoji=(str, ...),
            message_id=(str, ""),
            finish_turn=(bool, False),
        )
        self._register(
            "meditate",
            "Pause autonomous ticks for a number of minutes.",
            modes=["activity"],
            minutes=(float, ...),
        )
        self._register(
            "memory",
            "Add or remove a long-term fact in MEMORY.md.",
            action=(Literal["remember", "forget"], ...),
            statement=(str, ...),
        )
        self._register(
            "history",
            "Recall past conversations, summaries, or archived tool outputs by query/time filter, or read a specific ref (e.g. summary:1 or message:42).",
            background_allowed=True,
            query=(str, ""),
            ref=(str, ""),
            mode=(Literal["", "dialog", "activity"], ""),
            since=(str, ""),
            until=(str, ""),
            include_tools=(bool, False),
            limit=(int, 10),
        )
        self._register(
            "activity",
            "Manage independent activities and their notes: list, create, read, or update.",
            action=(Literal["list", "create", "read", "update"], ...),
            activity_id=(int | None, None),
            title=(str, ""),
            description=(str, ""),
            notes_edit=(str, ""),
        )
        self._register(
            "background",
            "Start, inspect, or cancel a background worker task.",
            action=(Literal["start", "status", "cancel"], ...),
            prompt=(str, ""),
            research=(bool, True),
            job_id=(str, ""),
        )
        self._register(
            "schedule",
            "Add, list, or cancel internal reminders (action='add' with text and in_minutes/at_iso, action='list', or action='cancel' with schedule_id).",
            action=(Literal["add", "list", "cancel"], "add"),
            text=(str, ""),
            in_minutes=(float | None, None),
            at_iso=(str, ""),
            schedule_id=(int | None, None),
        )
        self._register(
            "load_mcp",
            "Enable tools from an on-demand MCP server.",
            background_allowed=True,
            server=(str, ...),
        )
        self._register(
            "send_image",
            "Generate an image (optionally using named references like ['yuki']) and send it to the active chat.",
            prompt=(str, ...),
            references=(list[str], []),
            caption=(str, ""),
        )

    def _register(
        self,
        name: str,
        description: str,
        /,
        *,
        modes: list[Mode] | None = None,
        background_allowed: bool = False,
        **fields: Any,
    ) -> None:
        inputs = create_model(name, __config__=ConfigDict(extra="forbid"), **fields)
        schema = inputs.model_json_schema()
        schema.pop("title")
        for field in schema["properties"].values():
            field.pop("title", None)

        self._inputs[name] = inputs
        self._specs[name] = ToolSpec(
            name=name,
            description=description,
            parameters=schema,
            modes=modes if modes is not None else ["dialog", "activity"],
            background_allowed=background_allowed,
        )

    def list_tools(self, *, mode: Mode, background: bool = False) -> list[ToolSpec]:
        return [
            tool for tool in self._specs.values()
            if mode in tool.modes and (not background or tool.background_allowed)
        ]

    def has_tool(self, name: str) -> bool:
        return name in self._specs

    async def execute(self, engine: Any, name: str, arguments: dict[str, Any]) -> str:
        if not self.has_tool(name):
            raise ValueError(f"Unknown built-in tool: {name}")

        args = self._inputs[name].model_validate(arguments).model_dump()
        match name:
            case "mcp_watch":
                result = await engine.mcp.manage_watches(**args)
            case "no_reply":
                result = await engine.request_no_reply(**args)
            case "switch_mode":
                result = await engine.switch_mode(**args)
            case "send_message":
                result = await engine.send_outgoing(**args)
            case "react":
                result = await engine.send_reaction(**args)
            case "meditate":
                result = await engine.meditate(**args)
            case "memory":
                result = await engine.update_memory(**args)
            case "history":
                if args["ref"]:
                    result = await engine.storage.read_history_ref(ref=args["ref"])
                else:
                    result = await engine.storage.search_history(
                        query=args["query"],
                        limit=args["limit"],
                        mode=args["mode"] or None,
                        since=args["since"],
                        until=args["until"],
                        include_tools=args["include_tools"],
                    )
            case "activity":
                action = args["action"]
                if action == "list":
                    result = await engine.storage.list_activities()
                elif action == "create":
                    if not args["title"].strip():
                        return "Error: title is required"
                    item = await engine.storage.create_activity(title=args["title"], description=args["description"])
                    notes = (
                        await engine.update_activity_notes(item.id, args["notes_edit"])
                        if args["notes_edit"]
                        else ""
                    )
                    result = {**item.model_dump(), "notes": notes}
                else:
                    activity_id = args["activity_id"]
                    if activity_id is None:
                        return "Error: activity_id is required"
                    if action == "read":
                        item = await engine.storage.get_activity(activity_id)
                        if item is None:
                            return f"Activity {activity_id} not found"
                        notes = engine.read_activity_notes(activity_id)
                    else:
                        item = await engine.storage.update_activity(
                            activity_id,
                            title=args["title"] or None,
                            description=args["description"] or None,
                        )
                        if item is None:
                            return f"Activity {activity_id} not found"
                        notes = (
                            await engine.update_activity_notes(activity_id, args["notes_edit"])
                            if args["notes_edit"]
                            else engine.read_activity_notes(activity_id)
                        )
                    result = {**item.model_dump(), "notes": notes}
            case "background":
                if args["action"] == "start":
                    if not args["prompt"].strip():
                        return "Error: prompt is required"
                    result = await engine.start_background(prompt=args["prompt"], research=args["research"])
                else:
                    result = await engine.manage_background(action=args["action"], job_id=args["job_id"])
            case "schedule":
                if args["action"] == "list":
                    result = await engine.storage.list_schedules()
                elif args["action"] == "cancel":
                    if args["schedule_id"] is None:
                        return "Error: schedule_id is required"
                    cancelled = await engine.storage.cancel_schedule(args["schedule_id"])
                    result = f"cancelled #{args['schedule_id']}" if cancelled else f"Schedule #{args['schedule_id']} not found"
                else:
                    if not args["text"].strip():
                        return "Error: text is required"
                    result = await engine.schedule_event(
                        text=args["text"],
                        in_minutes=args["in_minutes"],
                        at_iso=args["at_iso"],
                    )
            case "load_mcp":
                result = await engine.load_mcp(**args)
            case "send_image":
                result = await engine.send_image(**args)

        if result is None:
            return "OK"
        if isinstance(result, str):
            return result

        return json.dumps(result, ensure_ascii=False, default=lambda item: item.model_dump())
