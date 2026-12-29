"""Read hundreds of real recorded answers with surefoot and with the official packages, and compare. Needs no keys.

The recordings are those of the tests of Pydantic AI, which are renewed whenever a service changes:

git clone --depth 1 https://github.com/pydantic/pydantic-ai /tmp/pydantic-ai
python scripts/compare_recordings.py /tmp/pydantic-ai/tests
"""

import asyncio
import json
import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from anthropic._models import construct_type as claude_type
from anthropic.lib.streaming._messages import accumulate_event
from anthropic.types import RawMessageStreamEvent
from openai._models import construct_type as openai_type
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletionChunk

from surefoot import OpenAICompatible
from surefoot.errors import ModelError
from surefoot.models import Reply, Request
from surefoot.models.anthropic import Anthropic
from surefoot.models.base import DONE
from surefoot.models.openai import OpenAI

FORMATS = {"/messages": "claude", "/responses": "responses", "/chat/completions": "chat"}
Answer = tuple[str, list[Any]]


def recordings(folder: Path) -> Iterator[tuple[str, str, str, str]]:
    """File, format, server and text of every recorded stream."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)  # data only, nothing in the files is run
    for file in sorted(folder.glob("**/cassettes/**/*.yaml")):
        if file.stat().st_size > 4e6:
            continue
        try:
            content = yaml.load(file.read_text("utf-8"), loader)
            for item in content["interactions"]:
                url, response = urlsplit(item["request"]["uri"]), item["response"]
                form = next((f for end, f in FORMATS.items() if url.path.endswith(end)), None)
                body = response.get("body") or ""
                text = body if isinstance(body, str) else body.get("string") or body.get("content") or ""
                text = text.decode() if isinstance(text, bytes) else text
                if form and text.lstrip().startswith(("data:", "event:", ":")):
                    yield str(file.relative_to(folder)), form, url.hostname or "", text
        except (yaml.YAMLError, KeyError, TypeError, AttributeError, UnicodeDecodeError):
            continue  # another kind of file


def decoded(text: str) -> list[dict[str, Any]]:
    data = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
    return [{DONE: True} if d == "[DONE]" else json.loads(d) for d in data if d]


def surefoot(form: str, events: list[dict[str, Any]]) -> Answer:
    makers = {"claude": Anthropic, "responses": OpenAI, "chat": lambda name: OpenAICompatible(name, "http://x")}
    model: Any = makers[form]("m")

    async def replay(*_: Any) -> AsyncIterator[dict[str, Any]]:
        for event in events:
            yield event

    async def ask() -> Reply:
        parts = [p async for p in model.stream(Request("", [{"role": "user", "text": "?"}]))]
        return parts[-1]

    model.events = replay
    reply = asyncio.run(ask())
    return reply.text, [(c["id"], c["name"], c["args"]) for c in reply.calls]


def official(form: str, events: list[dict[str, Any]]) -> Answer:
    if form == "claude":
        message: Any = None
        buffers: dict[Any, Any] = {}
        for event in events:
            if event["type"] not in ("ping", "error"):
                made: Any = claude_type(value=event, type_=RawMessageStreamEvent)
                message = accumulate_event(event=made, current_snapshot=message, json_bufs=buffers)
        calls = [(b.id, b.name, b.input) for b in message.content if b.type == "tool_use"]
        return "".join(b.text for b in message.content if b.type == "text"), calls
    if form == "responses":
        ends = ("response.completed", "response.incomplete")
        output = next(e["response"] for e in reversed(events) if e.get("type") in ends)["output"]
        if not output and any(e.get("type") == "response.output_item.done" for e in events):
            raise ValueError("The summary at the end is empty, so there is nothing to compare with.")
        parts = [c for item in output if item["type"] == "message" for c in item["content"]]
        calls = [
            (i["call_id"], i["name"], json.loads(i["arguments"] or "{}"))
            for i in output
            if i["type"] == "function_call"
        ]
        return "".join(p.get("text") or p.get("refusal") or "" for p in parts), calls
    state: Any = ChatCompletionStreamState()
    for event in events:
        if any(isinstance((c.get("delta") or {}).get("content"), list) for c in event.get("choices") or ()):
            raise ValueError("The official package expects text, and Mistral sends a list.")
        if DONE not in event:
            state.handle_chunk(openai_type(value=event, type_=ChatCompletionChunk))
    message = state.current_completion_snapshot.choices[0].message
    calls = [(c.id, c.function.name, json.loads(c.function.arguments or "{}")) for c in message.tool_calls or []]
    return message.content or "", calls


def main(folder: Path) -> int:
    warnings.simplefilter("ignore")  # the official packages warn about fields that they do not know
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    problems = []
    for file, form, server, text in recordings(folder):
        try:
            events = decoded(text)
        except ValueError:
            continue  # cut in the middle on purpose
        if any("error" in e for e in events) or any(e.get("type") == "response.failed" for e in events):
            counts[server]["error of the service"] += 1
            try:
                surefoot(form, events)
                problems.append(f"{server}  {file}: the error went unnoticed")
            except ModelError:
                pass
            continue
        try:
            ours: Answer | str = surefoot(form, events)
        except Exception as error:
            ours = repr(error)
        if isinstance(ours, str) and "ended the answer early" in ours:
            counts[server]["cut off, and noticed"] += 1
            continue
        try:
            theirs = official(form, events)
        except Exception:
            counts[server]["not readable for the official package"] += 1
            if isinstance(ours, str):
                problems.append(f"{server}  {file}: {ours}")
            continue
        counts[server]["same" if ours == theirs else "different"] += 1
        if ours != theirs:
            problems.append(f"{server}  {file}\n    surefoot: {str(ours)[:200]}\n    official: {str(theirs)[:200]}")
    for server, count in sorted(counts.items()):
        print(f"{server:45}", ", ".join(f"{n} {what}" for what, n in count.items()))
    print(f"\n{sum(c['same'] for c in counts.values())} the same, {len(problems)} to look at")
    print("\n".join(problems))
    return len(problems) if counts else 1


if __name__ == "__main__":
    sys.exit(min(main(Path(sys.argv[1])), 1))
