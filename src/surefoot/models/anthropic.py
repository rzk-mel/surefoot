"""Claude, through the Messages API."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Iterator
from typing import TYPE_CHECKING, Any

from ..errors import ModelError
from .base import HttpModel, Message, Reply, Request, Usage, answer_schema, arguments, put_together, within

if TYPE_CHECKING:
    from .places import Place


class Anthropic(HttpModel):
    provider = "Anthropic"
    key_name = "ANTHROPIC_API_KEY"

    def __init__(self, name: str, base_url: str = "https://api.anthropic.com/v1") -> None:
        super().__init__(name, base_url)
        self.name = name

    def headers(self) -> dict[str, str]:
        return {"x-api-key": self.key(), "anthropic-version": "2023-06-01"}

    def batches(self) -> Place:
        from .places import AnthropicPlace

        return AnthropicPlace(self)

    def body(self, request: Request) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 32_000,
            "stream": True,
            "cache_control": {"type": "ephemeral"},  # repeated context is cheaper and faster
            "messages": self._messages(request.messages),
        }
        if request.instructions:
            body["system"] = request.instructions
        if request.tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.schema} for t in request.tools
            ]
        options = dict(request.options)
        if request.schema:
            form = {"format": {"type": "json_schema", "schema": answer_schema(request.schema)}}
            body["output_config"] = form | options.pop("output_config", {})
        return within(put_together(body, options), request.most, "max_tokens")

    def _messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "assistant":
                content = m["raw"] if m.get("by") == self.name and m.get("raw") else self._rebuild(m)
                if content:
                    out.append({"role": "assistant", "content": content})
                continue
            if m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["id"], "content": m["text"] or "(empty)"}
                if m.get("files"):
                    block["content"] = [*_files(m["files"]), {"type": "text", "text": m["text"] or "(empty)"}]
                if m.get("error"):
                    block["is_error"] = True
            else:
                block = {"type": "text", "text": m["text"]}
            blocks = [*_files(m.get("files", ()) if m["role"] == "user" else ()), block]
            if block["type"] == "text" and not m["text"].strip() and len(blocks) > 1:
                blocks.pop()  # a picture without words; empty text is refused
            if out and out[-1]["role"] == "user":
                out[-1]["content"] += blocks
            else:
                out.append({"role": "user", "content": blocks})
        return out

    @staticmethod
    def _rebuild(m: Message) -> list[dict[str, Any]]:
        text = [{"type": "text", "text": m["text"]}] if m["text"].strip() else []
        calls = [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in m.get("calls", ())]
        return text + calls

    async def stream(self, request: Request) -> AsyncIterator[str | Reply]:
        blocks: dict[int, dict[str, Any]] = {}
        partial: dict[int, list[str]] = {}
        counts: dict[str, int] = {}
        reason = ""
        async for event in self.events("/messages", self.body(request)):
            kind = event.get("type")
            if kind == "content_block_delta":
                delta, index = event["delta"], event["index"]
                block = blocks[index]
                if delta["type"] == "text_delta":
                    block["text"] += delta["text"]
                    yield delta["text"]
                elif delta["type"] == "input_json_delta":
                    partial.setdefault(index, []).append(delta["partial_json"])
                elif delta["type"] == "thinking_delta":
                    block["thinking"] = block.get("thinking", "") + delta["thinking"]
                elif delta["type"] == "signature_delta":
                    block["signature"] = delta["signature"]
            elif kind == "content_block_start":
                blocks[event["index"]] = dict(event["content_block"])
            elif kind == "message_start":
                counts |= _counts(event["message"].get("usage"))
            elif kind == "message_delta":
                counts |= _counts(event.get("usage"))
                reason = event["delta"].get("stop_reason") or reason
            elif kind == "error":
                problem = event.get("error", {})
                retry = problem.get("type") in ("overloaded_error", "api_error", "rate_limit_error")
                raise ModelError(f"Anthropic: {problem.get('message', 'unknown error')}", retry=retry)
        if not reason:
            raise ModelError("Anthropic ended the answer early.", retry=True)
        calls = []
        for index, block in blocks.items():
            if block["type"].endswith("tool_use"):  # some are for tools that the provider runs itself
                args = arguments("".join(partial.get(index, [])))
                block["input"] = {} if "__broken__" in args else args
            if block["type"] == "tool_use":
                calls.append({"id": block["id"], "name": block["name"], "args": args})
        yield self._reply(list(blocks.values()), calls, reason, counts)

    def read(self, message: dict[str, Any]) -> Reply:
        """An answer that came in one piece."""
        blocks = message["content"]
        calls = [{"id": b["id"], "name": b["name"], "args": b["input"]} for b in blocks if b["type"] == "tool_use"]
        return self._reply(blocks, calls, message.get("stop_reason") or "", _counts(message.get("usage")))

    @staticmethod
    def _reply(blocks: list[dict[str, Any]], calls: list[Any], reason: str, counts: dict[str, int]) -> Reply:
        text = "".join(b["text"] for b in blocks if b["type"] == "text")
        if reason == "refusal" and not text:
            raise ModelError("The model declined this request.")
        read, write = counts.get("cache_read_input_tokens", 0), counts.get("cache_creation_input_tokens", 0)
        long = min(counts.get("ephemeral_1h_input_tokens", 0), write)
        total = counts.get("input_tokens", 0) + read + write
        usage = Usage(total, counts.get("output_tokens", 0), read, write - long, long)
        # The API refuses empty text blocks when they are sent back.
        raw = [b for b in blocks if b["type"] != "text" or b["text"].strip()]
        return Reply(text, calls, usage, raw, reason == "max_tokens")


def _files(files: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for f in files:
        if f.get("label"):
            yield {"type": "text", "text": f"{f['label']}:"}
        yield _file(f)


def _file(f: dict[str, str]) -> dict[str, Any]:
    kind = "document" if f["type"] == "application/pdf" else "image"
    return {"type": kind, "source": {"type": "base64", "media_type": f["type"], "data": f["data"]}}


def _counts(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    # cache_creation splits the written tokens by how long they are kept.
    return {k: v for k, v in {**usage, **(usage.get("cache_creation") or {})}.items() if isinstance(v, int)}
