"""OpenAI through the Responses API, and every server that speaks Chat Completions."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from ..errors import ModelError
from .base import HttpModel, Message, Reply, Request, Usage, answer_schema, arguments


class OpenAI(HttpModel):
    provider = "OpenAI"
    key_name = "OPENAI_API_KEY"

    def __init__(self, name: str, base_url: str = "https://api.openai.com/v1") -> None:
        super().__init__(name, base_url)
        self.name = name

    def body(self, request: Request) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "store": False,  # the conversation stays here, so the reasoning has to travel along
            "include": ["reasoning.encrypted_content"],
            "input": self._input(request.messages),
        }
        if request.instructions:
            body["instructions"] = request.instructions
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.schema,
                    "strict": False,
                }
                for t in request.tools
            ]
        if request.schema:
            form = {
                "type": "json_schema",
                "name": "answer",
                "schema": answer_schema(request.schema),
                "strict": True,
            }
            body["text"] = {"format": form}
        return body | request.options

    def _input(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "tool":
                out.append({"type": "function_call_output", "call_id": m["id"], "output": m["text"]})
            elif m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m.get("by") == self.name and m.get("raw"):
                out += m["raw"]
            else:
                if m["text"]:
                    out.append({"role": "assistant", "content": m["text"]})
                for c in m.get("calls", ()):
                    args = json.dumps(c["args"], ensure_ascii=False)
                    out.append({"type": "function_call", "call_id": c["id"], "name": c["name"], "arguments": args})
        return out

    async def stream(self, request: Request) -> AsyncIterator[str | Reply]:
        items: dict[int, dict[str, Any]] = {}
        text: list[str] = []
        async for event in self.events("/responses", self.body(request)):
            kind = event.get("type")
            if kind in ("response.output_text.delta", "response.refusal.delta"):
                text.append(event["delta"])
                yield event["delta"]
            elif kind == "response.output_item.done":
                items[event["output_index"]] = event["item"]
            elif kind in ("response.completed", "response.incomplete"):
                response = event["response"]
                used = response.get("usage") or {}
                raw = [items[i] for i in sorted(items)]
                calls = [
                    {"id": i["call_id"], "name": i["name"], "args": arguments(i["arguments"])}
                    for i in raw
                    if i["type"] == "function_call"
                ]
                counts = used.get("input_tokens", 0), used.get("output_tokens", 0)
                usage = Usage(*counts, *_cache(used.get("input_tokens_details"), request))
                yield Reply("".join(text), calls, usage, raw, kind == "response.incomplete")
                return
            elif kind in ("response.failed", "error"):
                problem = (event.get("response") or {}).get("error") or event.get("error") or event
                retry = problem.get("code") in ("server_error", "rate_limit_exceeded")
                raise ModelError(f"OpenAI: {problem.get('message', 'unknown error')}", retry=retry)
        raise ModelError("OpenAI ended the answer early.", retry=True)


def _cache(details: dict[str, Any] | None, request: Request) -> tuple[int, int, int]:
    """Tokens read from the cache, written to it, and written for the longer time."""
    details = details or {}
    read, write = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
    long = (request.options.get("prompt_cache_options") or {}).get("ttl") == "12h"
    return (read, 0, write) if long else (read, write, 0)


_NOT_SIGNED = "skip_thought_signature_validator"


class OpenAICompatible(HttpModel):
    """Any server with an OpenAI-style /chat/completions endpoint, such as Ollama, vLLM or a gateway."""

    def __init__(self, name: str, base_url: str, *, key: str = "", provider: str = "") -> None:
        """``key`` is the name of the environment variable that holds the key, not the key itself."""
        super().__init__(name, base_url, key)
        self.provider = provider or self.base_url.split("//")[-1].split("/")[0]
        self.name = f"{provider.lower()}/{name}" if provider else name

    def body(self, request: Request) -> dict[str, Any]:
        system = [{"role": "system", "content": request.instructions}] if request.instructions else []
        body: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": system + [self._message(m) for m in request.messages],
        }
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.schema},
                }
                for t in request.tools
            ]
        if request.schema:
            form = {"name": "answer", "schema": answer_schema(request.schema), "strict": True}
            body["response_format"] = {"type": "json_schema", "json_schema": form}
        return body | request.options

    def _message(self, m: Message) -> dict[str, Any]:
        if m["role"] == "tool":
            return {"role": "tool", "tool_call_id": m["id"], "content": m["text"]}
        if m["role"] == "user":
            return {"role": "user", "content": m["text"]}
        out: dict[str, Any] = {"role": "assistant", "content": m["text"] or None}
        if m.get("by") == self.name and m.get("raw"):
            out["tool_calls"] = m["raw"]
        elif m.get("calls"):
            out["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)},
                }
                for c in m["calls"]
            ]
            if "generativelanguage.googleapis.com" in self.base_url:
                # Gemini wants its signature on the first call, and this value where another model made the call.
                out["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": _NOT_SIGNED}}
        return out

    async def stream(self, request: Request) -> AsyncIterator[str | Reply]:
        text: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        usage, reason = Usage(), ""
        async for event in self.events("/chat/completions", self.body(request)):
            if problem := event.get("error"):
                raise ModelError(f"{self.provider}: {problem.get('message', problem)}", retry=True)
            if used := event.get("usage"):
                counts = used.get("prompt_tokens") or 0, used.get("completion_tokens") or 0
                usage = Usage(*counts, *_cache(used.get("prompt_tokens_details"), request))
            for choice in event.get("choices") or ():
                delta = choice.get("delta") or {}
                if piece := delta.get("content"):
                    text.append(piece)
                    yield piece
                for part in delta.get("tool_calls") or ():
                    self._merge(calls, part)
                reason = choice.get("finish_reason") or reason
        if not reason:
            raise ModelError(f"{self.provider} ended the answer early.", retry=True)
        raw = [calls[i] for i in sorted(calls)]
        made = [
            {"id": c["id"], "name": c["function"]["name"], "args": arguments(c["function"]["arguments"])} for c in raw
        ]
        yield Reply("".join(text), made, usage, raw, reason == "length")

    @staticmethod
    def _merge(calls: dict[int, dict[str, Any]], part: dict[str, Any]) -> None:
        """Add a fragment of a call. Unknown fields are kept, because Gemini needs its signatures back."""
        index = part.get("index")
        known = calls.get(index) if index is not None else None
        # Some servers send whole calls without a position, or all of them with position 0.
        if index is None or (known and part.get("id") and known["id"] != part["id"]):
            index = len(calls)
        call = calls.setdefault(
            index, {"id": f"call_{index}", "type": "function", "function": {"name": "", "arguments": ""}}
        )
        call |= {k: v for k, v in part.items() if k not in ("index", "function") and v}
        function = part.get("function") or {}
        call["function"]["name"] = function.get("name") or call["function"]["name"]
        call["function"]["arguments"] += function.get("arguments") or ""
