"""OpenAI through the Responses API, and every server that speaks Chat Completions."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from ..errors import ModelError
from .base import DONE, HttpModel, Message, Reply, Request, Usage, answer_schema, arguments, put_together, within

if TYPE_CHECKING:
    from .places import Place


class OpenAI(HttpModel):
    provider = "OpenAI"
    key_name = "OPENAI_API_KEY"

    def __init__(self, name: str, base_url: str = "https://api.openai.com/v1") -> None:
        super().__init__(name, base_url)
        self.name = name

    def batches(self) -> Place:
        from .places import OpenAIPlace

        return OpenAIPlace(self, "/v1/responses")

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
        return within(put_together(body, request.options), request.most, "max_output_tokens")

    def _input(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "tool":
                output = _parts(m) if m.get("files") else m["text"]
                out.append({"type": "function_call_output", "call_id": m["id"], "output": output})
            elif m["role"] == "user":
                out.append({"role": "user", "content": _parts(m) if m.get("files") else m["text"]})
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
                raw = [items[i] for i in sorted(items)]
                yield self._reply(event["response"], "".join(text), raw, request, kind == "response.incomplete")
                return
            elif kind in ("response.failed", "error"):
                problem = (event.get("response") or {}).get("error") or event.get("error") or event
                retry = problem.get("code") in ("server_error", "rate_limit_exceeded")
                raise ModelError(f"OpenAI: {problem.get('message', 'unknown error')}", retry=retry)
        raise ModelError("OpenAI ended the answer early.", retry=True)

    def read(self, response: dict[str, Any], request: Request) -> Reply:
        """An answer that came in one piece."""
        if response.get("status") == "failed":
            raise ModelError(f"OpenAI: {(response.get('error') or {}).get('message', 'unknown error')}", retry=True)
        raw = response.get("output") or []
        parts = [c for i in raw if i["type"] == "message" for c in i.get("content") or ()]
        text = "".join(c.get("text") or c.get("refusal") or "" for c in parts)
        return self._reply(response, text, raw, request, response.get("status") == "incomplete")

    @staticmethod
    def _reply(response: dict[str, Any], text: str, raw: list[Any], request: Request, cut: bool) -> Reply:
        used = response.get("usage") or {}
        calls = [
            {"id": i["call_id"], "name": i["name"], "args": arguments(i["arguments"])}
            for i in raw
            if i["type"] == "function_call"
        ]
        counts = used.get("input_tokens", 0), used.get("output_tokens", 0)
        usage = Usage(*counts, *_cache(used.get("input_tokens_details"), request))
        return Reply(text, calls, usage, raw, cut)


def _address(f: dict[str, str]) -> str:
    return f"data:{f['type']};base64,{f['data']}"


def _parts(m: Message) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"type": "input_text", "text": m["text"]}] if m["text"].strip() else []
    for f in m["files"]:
        if f.get("label"):
            parts.append({"type": "input_text", "text": f"{f['label']}:"})
        if f["type"] == "application/pdf":
            parts.append({"type": "input_file", "filename": f["name"], "file_data": _address(f)})
        else:
            parts.append({"type": "input_image", "image_url": _address(f), "detail": "auto"})
    return parts


def _cache(details: dict[str, Any] | None, request: Request) -> tuple[int, int, int]:
    """Tokens read from the cache, written to it, and written for the longer time."""
    details = details or {}
    read, write = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
    long = (request.options.get("prompt_cache_options") or {}).get("ttl") == "12h"
    return (read, 0, write) if long else (read, write, 0)


def _words(content: Any) -> str:
    """The text of an answer. Mistral sends a list if there are thoughts in it."""
    if isinstance(content, list):
        return "".join(c.get("text") or "" for c in content if isinstance(c, dict) and c.get("type") == "text")
    return content or ""


def _think(thoughts: dict[str, Any], delta: dict[str, Any]) -> None:
    """Collect the thoughts between tool calls. Models such as DeepSeek and Kimi refuse to go on without them.

    Every provider has its own name for the field and wants it back under the same one.
    """
    if details := delta.get("reasoning_details"):  # OpenRouter: a list whose items arrive in pieces
        kept = thoughts.setdefault("reasoning_details", [])
        for new in details:
            same = kept and kept[-1].get("type") == new.get("type") and kept[-1].get("index") == new.get("index")
            if not same:
                kept.append(dict(new))
                continue
            for name, value in new.items():
                joined = name in ("text", "summary", "data") and isinstance(kept[-1].get(name), str) and value
                kept[-1][name] = kept[-1][name] + value if joined else value or kept[-1].get(name)
        return
    for name in ("reasoning_content", "reasoning", "reasoning_text"):
        if isinstance(piece := delta.get(name), str) and piece and "reasoning_details" not in thoughts:
            thoughts[name] = thoughts.get(name, "") + piece
            return


_NOT_SIGNED = "skip_thought_signature_validator"


class OpenAICompatible(HttpModel):
    """Any server with an OpenAI-style /chat/completions endpoint, such as Ollama, vLLM or a gateway."""

    def __init__(self, name: str, base_url: str, *, key: str = "", provider: str = "",
                 batches: bool = False) -> None:  # fmt: skip
        """``key`` is the name of the environment variable that holds the key, not the key itself.

        ``batches`` says that the server also has ``/files`` and ``/batches`` like OpenAI, for ``bulk(batch=True)``.
        """
        super().__init__(name, base_url, key)
        self.provider = provider or self.base_url.split("//")[-1].split("/")[0]
        self.name = f"{provider.lower()}/{name}" if provider else name
        if provider.lower() == "ollama":  # many others refuse this, or refuse it for some models
            self.steady = {"temperature": 0, "seed": 1}
        host = self.base_url.split("//")[-1].split("/")[0]
        self._wants_thoughts = host.endswith(("deepseek.com", "moonshot.ai", "moonshot.cn"))
        self.takes_pdf = "openrouter.ai" in self.base_url
        self._sight: bool | None = None
        # How to ask for JSON: these servers know no schemas. Others are found out with the first request.
        self._gemini = host == "generativelanguage.googleapis.com"
        self._form = "object" if self._wants_thoughts or host.endswith("z.ai") else "schema"
        self._batches = batches or host == "api.groq.com"

    def batches(self) -> Place | None:
        from .places import GeminiPlace, MistralPlace, OpenAIPlace

        if self._gemini:
            return GeminiPlace(self, "/v1/chat/completions")
        if "api.mistral.ai" in self.base_url:
            return MistralPlace(self, "/v1/chat/completions")
        return OpenAIPlace(self, "/v1/chat/completions") if self._batches else None

    async def sees(self) -> bool | None:
        """Ollama says it. With a model that sees nothing, it leaves pictures out without a word."""
        if self._sight is None and self.provider.lower() == "ollama":
            try:
                about = await self.post("/api/show", {"model": self.model}, self.base_url.removesuffix("/v1"))
                self._sight = "vision" in about["capabilities"]
            except (ModelError, KeyError, TypeError):
                return None
        return self._sight

    def body(self, request: Request) -> dict[str, Any]:
        instructions = request.instructions
        # Servers such as Ollama force every answer into the schema. The model then cannot call a tool and makes
        # something up, so with tools the schema is only told in words. The engine checks the answer in any case.
        form = "words" if request.tools and not self._gemini else self._form
        if request.schema and form != "schema":
            schema = json.dumps(answer_schema(request.schema), ensure_ascii=False)
            ask = f"Give your final answer only as a JSON object that fits this JSON schema:\n{schema}"
            instructions = f"{instructions}\n\n{ask}".strip()
        system = [{"role": "system", "content": instructions}] if instructions else []
        body: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": system + self._messages(request.messages),
        }
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.schema},
                }
                for t in request.tools
            ]
        if request.schema and form == "object":
            body["response_format"] = {"type": "json_object"}
        elif request.schema and form == "schema":
            answer = {"name": "answer", "schema": answer_schema(request.schema), "strict": True}
            body["response_format"] = {"type": "json_schema", "json_schema": answer}
        return within(put_together(body, request.options), request.most, "max_tokens", "max_completion_tokens")

    def _messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        shown: list[dict[str, Any]] = []  # files of tools; their messages can only have text
        for m in messages:
            if shown and m["role"] != "tool":
                out.append({"role": "user", "content": shown})
                shown = []
            out.append(self._message(m))
            if m["role"] == "tool" and m.get("files"):
                shown += [{"type": "text", "text": f"What {m['name']} returned:"}, *self._parts(m["files"])]
        return [*out, {"role": "user", "content": shown}] if shown else out

    def _parts(self, files: list[dict[str, Any]]) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        for f in files:
            if f.get("label"):
                parts.append({"type": "text", "text": f"{f['label']}:"})
            if f["type"] != "application/pdf":
                parts.append({"type": "image_url", "image_url": {"url": _address(f)}})
            elif "openrouter.ai" in self.base_url:
                parts.append({"type": "file", "file": {"filename": f["name"], "file_data": _address(f)}})
            else:  # most of these servers know no PDF
                from ..files import pdf_parts

                text, pages = pdf_parts(f["data"], f["name"])
                if f.get("words"):  # this model sees nothing
                    pages, text = (), f"{text}\n[You cannot see the pictures in {f['name']}]"
                parts += [{"type": "text", "text": text}, *self._parts(list(pages))]
        return parts

    def _message(self, m: Message) -> dict[str, Any]:
        if m["role"] == "tool":
            return {"role": "tool", "tool_call_id": m["id"], "content": m["text"]}
        if m["role"] == "user":
            if not m.get("files"):
                return {"role": "user", "content": m["text"]}
            words = [{"type": "text", "text": m["text"]}] if m["text"].strip() else []
            return {"role": "user", "content": [*words, *self._parts(m["files"])]}
        out: dict[str, Any] = {"role": "assistant", "content": m["text"] or None}
        if m.get("by") == self.name and m.get("raw"):
            raw = m["raw"]
            out |= raw if isinstance(raw, dict) else {"tool_calls": raw}  # a list in older histories
            return out
        if m.get("calls"):
            out["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)},
                }
                for c in m["calls"]
            ]
            if self._gemini:
                # Gemini wants its signature on the first call, and this value where another model made the call.
                out["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": _NOT_SIGNED}}
            if self._wants_thoughts:
                out["reasoning_content"] = ""  # the field must be there, but another model made the call
        return out

    def stream(self, request: Request) -> AsyncIterator[str | Reply]:
        return self._read(self._ask(request), request)

    async def read(self, answer: dict[str, Any], request: Request) -> Reply:
        """An answer that came in one piece."""

        async def once() -> AsyncIterator[dict[str, Any]]:
            yield answer | {"choices": [c | {"delta": c.get("message")} for c in answer.get("choices") or ()][:1]}

        async for item in self._read(once(), request):
            if isinstance(item, Reply):
                return item
        raise AssertionError("unreachable")

    async def _read(self, events: AsyncIterator[dict[str, Any]], request: Request) -> AsyncIterator[str | Reply]:
        text: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        thoughts: dict[str, Any] = {}
        usage, reason, done = Usage(), "", False
        async for event in events:
            if problem := event.get("error"):
                problem = problem if isinstance(problem, dict) else {"message": problem}
                raise ModelError(f"{self.provider}: {problem.get('message', problem)}", retry=True)
            done = done or DONE in event
            if used := event.get("usage"):
                counts = used.get("prompt_tokens") or 0, used.get("completion_tokens") or 0
                usage = Usage(*counts, *_cache(used.get("prompt_tokens_details"), request))
            for choice in event.get("choices") or ():
                delta = choice.get("delta") or {}
                if piece := _words(delta.get("content")):
                    text.append(piece)
                    yield piece
                for part in delta.get("tool_calls") or ():
                    self._merge(calls, part)
                _think(thoughts, delta)
                reason = choice.get("finish_reason") or reason
        if not reason and not done:
            raise ModelError(f"{self.provider} ended the answer early.", retry=True)
        raw = [calls[i] for i in sorted(calls)]
        made = [
            {"id": c["id"], "name": c["function"]["name"], "args": arguments(c["function"]["arguments"])} for c in raw
        ]
        back = {**({"tool_calls": raw} if raw else {}), **(thoughts if raw or self._wants_thoughts else {})}
        yield Reply("".join(text), made, usage, back or None, reason == "length")

    async def _ask(self, request: Request) -> AsyncIterator[dict[str, Any]]:
        """Send the request. A server that refuses the way to ask for JSON is asked in a simpler way."""
        while True:
            try:
                async for event in self.events("/chat/completions", self.body(request)):
                    yield event
                return
            except ModelError as error:
                if not self.simpler(request, error, self._form):
                    raise

    def simpler(self, request: Request, error: ModelError, form: str) -> bool:
        """Ask for JSON in another way if ``form`` was refused. False if that is not the reason."""
        about_json = any(w in str(error).lower() for w in ("response_format", "json_schema", "json_object"))
        if not (request.schema and error.status in (400, 422) and about_json and form != "words"):
            return False
        if self._form == form:  # and not changed already, because of another question
            self._form = "object" if form == "schema" else "words"
        return True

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
