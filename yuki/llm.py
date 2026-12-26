"""Async chat completions and optional speech transcription."""

from pathlib import Path
from typing import Any

import mimetypes
import asyncio
import logging
import base64
import json

import httpx

from yuki.config import ImageConfig, LLMConfig, STTConfig
from yuki.models import LLMResponse, ToolCall, ToolSpec


logger = logging.getLogger(__name__)
OPENAI_DEFAULT_TEMP_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")


def _openai_uses_default_temperature(model: str) -> bool:
    lowered = model.lower()
    return lowered.startswith(OPENAI_DEFAULT_TEMP_PREFIXES)


def _openai_supports_none_reasoning(model: str) -> bool:
    lowered = model.lower()
    return lowered.startswith(("gpt-5.", "gpt-6"))


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def _tool_call(call: dict[str, Any]) -> ToolCall:
    function = call.get("function", call)
    arguments = function.get("arguments") or {}

    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    return ToolCall(id=call["id"], name=function["name"], arguments=arguments)


def _openai_message(message: dict[str, Any]) -> dict[str, Any]:
    clean = {key: value for key, value in message.items() if key != "untrusted"}
    if not clean.get("tool_calls"):
        return clean

    calls = []
    for item in clean["tool_calls"]:
        if "function" in item:
            calls.append(item)
            continue

        call = _tool_call(item)
        calls.append({
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
        })

    return {**clean, "tool_calls": calls}


def _anthropic_blocks(content: str | list | None) -> list[dict[str, Any]]:
    if not content:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]

    blocks = []
    for block in content:
        if block["type"] != "image_url":
            blocks.append(block)
            continue

        url = block["image_url"]["url"]
        if url.startswith("data:"):
            media_type, separator, data = url[5:].partition(";base64,")
            if not separator:
                raise ValueError("Expected a base64 image data URL")

            source = {"type": "base64", "media_type": media_type, "data": data}
        else:
            source = {"type": "url", "url": url}

        blocks.append({"type": "image", "source": source})

    return blocks


def _anthropic_messages(
    messages: list[dict[str, Any]],
    system: str,
    signed_turns: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    instructions = [system] if system else []
    turns: list[dict[str, Any]] = []

    for message in messages:
        role = message["role"]
        content = message.get("content")
        blocks = _anthropic_blocks(content)

        if role == "system":
            if message.get("untrusted"):
                role = "user"
            else:
                instructions.extend(block["text"] for block in blocks if block["type"] == "text")
                continue

        if role == "tool":
            role = "user"
            blocks = [{
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": blocks if isinstance(content, list) else content or "",
            }]
        elif role == "assistant" and message.get("tool_calls"):
            calls = message["tool_calls"]
            original = signed_turns.get(calls[0]["id"])
            if original:
                blocks = original.copy()
            else:
                for item in calls:
                    call = _tool_call(item)
                    blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})

        if not blocks:
            continue

        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": blocks})

    if messages and messages[-1]["role"] == "system" and (not turns or turns[-1]["role"] == "assistant"):
        turns.append({"role": "user", "content": [{"type": "text", "text": "[application event tick]"}]})

    payload: dict[str, Any] = {"messages": turns}
    if instructions:
        payload["system"] = "\n\n".join(instructions)

    return payload


def _anthropic_response(data: dict[str, Any]) -> LLMResponse:
    blocks = data["content"]
    usage = data.get("usage") or {}

    return LLMResponse(
        text="".join(block["text"] for block in blocks if block["type"] == "text"),
        reasoning="".join(block["thinking"] for block in blocks if block["type"] == "thinking"),
        tool_calls=[
            ToolCall(id=block["id"], name=block["name"], arguments=block["input"])
            for block in blocks if block["type"] == "tool_use"
        ],
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
    )


def _parse_rpc_response(response: httpx.Response, expected_id: Any) -> dict[str, Any]:
    content_type = response.headers.get("content-type", "").lower()
    if "text/event-stream" in content_type:
        data_lines: list[str] = []
        matched: dict[str, Any] | None = None
        fallback: dict[str, Any] | None = None

        def _flush() -> None:
            nonlocal matched, fallback
            raw = "\n".join(data_lines).strip()
            data_lines.clear()
            if not raw:
                return
            frame = json.loads(raw)
            if not isinstance(frame, dict):
                return
            if expected_id is not None and frame.get("id") == expected_id:
                matched = frame
            elif "result" in frame or "error" in frame:
                fallback = frame

        for line in response.text.splitlines():
            if not line.strip():
                _flush()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        _flush()

        payload = matched or fallback
        if payload is None:
            raise RuntimeError("MCP SSE response did not contain a JSON-RPC result")
    else:
        payload = response.json()

    if isinstance(payload, dict) and payload.get("error"):
        err = payload["error"]
        message = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        raise RuntimeError(f"MCP error: {message}")

    return payload


class LLMClient:
    def __init__(
        self,
        config: LLMConfig,
        stt_config: STTConfig | None = None,
        image_config: ImageConfig | None = None,
    ) -> None:
        self.config = config
        self.stt_config = stt_config or STTConfig()
        self.image_config = image_config or ImageConfig()
        self._client = httpx.AsyncClient(timeout=config.timeout_seconds)
        self._signed_turns: dict[str, list[dict[str, Any]]] = {}

    async def close(self) -> None:
        self._signed_turns.clear()
        await self._client.aclose()

    async def _post(self, url: str, **kwargs: Any) -> dict[str, Any]:
        for attempt in range(3):
            try:
                response = await self._client.post(url, **kwargs)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if attempt == 2 or (status != 429 and status < 500):
                    logger.error("LLM HTTP %s from %s: %s", status, url, exc.response.text[:500])
                    raise
            except httpx.TransportError:
                if attempt == 2:
                    raise

            await asyncio.sleep(0.25 * 2**attempt)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolSpec] | None = None,
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning: str | None = None,
    ) -> LLMResponse:
        config = self.config
        base_url = config.resolved_base_url()
        key = config.resolved_api_key()
        limit = config.max_tokens if max_tokens is None else max_tokens
        temp = config.temperature if temperature is None else temperature
        effort = config.reasoning if reasoning is None else reasoning
        payload: dict[str, Any] = {
            "model": config.model,
        }
        if temp is not None:
            payload["temperature"] = temp

        if config.provider == "anthropic":
            payload["max_tokens"] = limit
            payload.update(_anthropic_messages(messages, system, self._signed_turns))
            if tools:
                payload["tools"] = [
                    {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
                    for tool in tools
                ]

            if effort != "none":
                budget = {"low": 1024, "medium": 2048, "high": 4096}.get(effort, 2048)
                if limit <= 1024:
                    raise ValueError("Anthropic thinking requires max_tokens above 1024")

                payload.pop("temperature", None)
                payload["thinking"] = {"type": "enabled", "budget_tokens": min(budget, limit - 1)}

            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
            data = await self._post(f"{base_url}/messages", headers=headers, json=payload)
            response = _anthropic_response(data)

            # The engine stores normalized tool calls without Anthropic's thinking signatures.
            if response.tool_calls and "thinking" in payload:
                self._signed_turns[response.tool_calls[0].id] = data["content"]
                if len(self._signed_turns) > 32:
                    del self._signed_turns[next(iter(self._signed_turns))]

            return response

        if config.provider == "openai":
            payload["max_completion_tokens"] = limit
            if _openai_uses_default_temperature(config.model):
                payload.pop("temperature", None)
        else:
            payload["max_tokens"] = limit

        prefix = [{"role": "system", "content": system}] if system else []
        payload["messages"] = prefix + [_openai_message(message) for message in messages]
        if tools:
            payload["tools"] = [
                {"type": "function", "function": {
                    "name": tool.name, "description": tool.description, "parameters": tool.parameters,
                }}
                for tool in tools
            ]

        if config.provider == "openai":
            if effort != "none":
                payload["reasoning_effort"] = effort
            elif _openai_supports_none_reasoning(config.model):
                payload["reasoning_effort"] = "none"
        elif effort != "none" and config.provider == "openrouter":
            payload["reasoning"] = {"effort": effort}

        data = await self._post(f"{base_url}/chat/completions", headers=_bearer(key), json=payload)
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}

        return LLMResponse(
            text=message.get("content") or "",
            reasoning=message.get("reasoning") or message.get("reasoning_content") or "",
            tool_calls=[_tool_call(item) for item in message.get("tool_calls") or []],
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

    async def transcribe(self, audio_bytes: bytes, filename: str = "voice.ogg") -> str:
        stt = self.stt_config
        if not stt.enabled:
            raise RuntimeError("Speech transcription is disabled")

        data = await self._post(
            f"{stt.base_url.rstrip('/')}/audio/transcriptions",
            headers=_bearer(stt.resolved_api_key()),
            data={"model": stt.model},
            files={"file": (filename, audio_bytes)},
        )
        return data["text"]

    async def generate_image(
        self,
        prompt: str,
        *,
        references: list[Path] | None = None,
    ) -> bytes:
        img = self.image_config
        if not img.enabled:
            raise RuntimeError("Image generation is disabled")

        refs = [path for path in (references or []) if path.is_file()]
        if img.provider == "mcp":
            return await self._generate_image_mcp(prompt, refs)

        return await self._generate_image_openai(prompt, refs)

    async def _generate_image_openai(self, prompt: str, references: list[Path]) -> bytes:
        img = self.image_config
        base_url = img.base_url.rstrip("/")
        headers = _bearer(img.resolved_api_key())

        try:
            if references:
                files = []
                for path in references:
                    mime = mimetypes.guess_type(path.name)[0] or "image/png"
                    files.append(("image[]", (path.name, path.read_bytes(), mime)))
                framed_prompt = (
                    "Use the attached reference image(s) only for the subject's facial identity and appearance, "
                    "creating a fresh composition, pose, and background with natural anatomy:\n\n"
                    + prompt
                )
                form_data = {
                    "model": img.model,
                    "prompt": framed_prompt,
                    "size": img.size,
                }
                if img.quality:
                    form_data["quality"] = img.quality
                data = await self._post(
                    f"{base_url}/images/edits",
                    headers=headers,
                    data=form_data,
                    files=files,
                    timeout=img.timeout_seconds,
                )
            else:
                payload = {
                    "model": img.model,
                    "prompt": prompt,
                    "size": img.size,
                }
                if img.quality:
                    payload["quality"] = img.quality
                data = await self._post(
                    f"{base_url}/images/generations",
                    headers=headers,
                    json=payload,
                    timeout=img.timeout_seconds,
                )
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:300]
            raise RuntimeError(f"Image API HTTP {exc.response.status_code}: {detail}") from exc

        item = data["data"][0]
        if item.get("b64_json"):
            return base64.b64decode(item["b64_json"])
        if item.get("url"):
            resp = await self._client.get(item["url"], timeout=img.timeout_seconds)
            resp.raise_for_status()
            return resp.content

        raise RuntimeError("Image API returned neither b64_json nor url")

    async def _post_rpc(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        for attempt in range(3):
            try:
                response = await self._client.post(url, headers=headers, json=payload, timeout=timeout)
                response.raise_for_status()
                return _parse_rpc_response(response, payload.get("id"))
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if attempt == 2 or (status != 429 and status < 500):
                    logger.error("MCP RPC HTTP %s from %s: %s", status, url, exc.response.text[:500])
                    raise
            except httpx.TransportError:
                if attempt == 2:
                    raise

            await asyncio.sleep(0.25 * 2**attempt)

    async def _generate_image_mcp(self, prompt: str, references: list[Path]) -> bytes:
        img = self.image_config
        headers = {
            **_bearer(img.resolved_api_key()),
            "Accept": "application/json, text/event-stream",
        }
        width, height = 1024, 1024
        if "x" in img.size.lower():
            raw_w, _, raw_h = img.size.lower().partition("x")
            if raw_w.isdigit() and raw_h.isdigit():
                width, height = int(raw_w), int(raw_h)

        arguments: dict[str, Any] = {"prompt": prompt, "width": width, "height": height}
        if references:
            arguments["references"] = [str(path) for path in references]

        call_resp = await self._post_rpc(
            img.mcp_url,
            headers=headers,
            payload={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "generate_image", "arguments": arguments},
            },
            timeout=img.timeout_seconds,
        )
        result = call_resp.get("result") or {}
        if result.get("isError"):
            text = " ".join(c.get("text", "") for c in result.get("content", []) if isinstance(c, dict))
            raise RuntimeError(text or "Local imagegen MCP failed")

        meta = result.get("structuredContent")
        if not isinstance(meta, dict):
            for chunk in result.get("content", []):
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    meta = json.loads(chunk["text"])
                    break

        uri = (meta or {}).get("uri")
        if not uri:
            raise RuntimeError("Local imagegen MCP did not return a resource URI")

        try:
            read_resp = await self._post_rpc(
                img.mcp_url,
                headers=headers,
                payload={"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": uri}},
                timeout=img.timeout_seconds,
            )
            contents = (read_resp.get("result") or {}).get("contents") or []
            if not contents or not contents[0].get("blob"):
                raise RuntimeError("Local imagegen MCP returned empty image data")
            return base64.b64decode(contents[0]["blob"])
        finally:
            try:
                await self._post_rpc(
                    img.mcp_url,
                    headers=headers,
                    payload={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "release_media", "arguments": {"uri": uri}},
                    },
                    timeout=10.0,
                )
            except Exception:
                pass
