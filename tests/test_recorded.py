"""Real answers of real services, and requests checked against the types of the official packages.

So no key is needed to know that surefoot understands a service. See recorded/LICENSE for where the answers come from.
"""

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from test_models import Fake

from surefoot import Agent, OpenAICompatible, tool
from surefoot.errors import ModelError
from surefoot.models import Reply, Request
from surefoot.models.anthropic import Anthropic
from surefoot.models.openai import OpenAI
from surefoot.testing import Scripted

FOLDER = Path(__file__).parent / "recorded"
EXPECTED = json.loads((FOLDER / "expected.json").read_text("utf-8"))
MAKE = {
    "claude": lambda url: Anthropic("m", url),
    "responses": lambda url: OpenAI("m", url),
    "chat": lambda url: OpenAICompatible("m", url),
}


@pytest.fixture
def fake(monkeypatch):
    for name in ("ANTHROPIC", "OPENAI"):
        monkeypatch.setenv(f"{name}_API_KEY", "secret")
    made = Fake()
    yield made
    made.server.shutdown()
    made.server.server_close()


@pytest.mark.parametrize("name", EXPECTED)
def test_answer(fake, name):
    expected = EXPECTED[name]
    model = MAKE[expected["format"]](fake.url)
    fake.replies = [(200, {"Content-Type": "text/event-stream"}, (FOLDER / f"{name}.sse").read_bytes())]

    async def ask():
        return [piece async for piece in model.stream(Request("", [{"role": "user", "text": "?"}]))]

    if "error" in expected:
        with pytest.raises(ModelError) as caught:
            asyncio.run(ask())
        assert expected["error"] in str(caught.value)
        return
    *pieces, reply = asyncio.run(ask())
    assert isinstance(reply, Reply)
    assert "".join(pieces) == reply.text == expected["text"]
    assert [[c["id"], c["name"], c["args"]] for c in reply.calls] == expected["calls"]
    assert [reply.usage.input, reply.usage.output] == expected["usage"]
    assert reply.cut == expected["cut"]
    if isinstance(reply.raw, dict) and reply.calls:
        assert sorted(set(reply.raw) - {"tool_calls"}) == expected["back"]


@tool(effect="read")
def stock(product: str, size: int | None = None) -> int:
    """Items left."""
    return 12


def request_types():
    from anthropic.types.message_create_params import MessageCreateParamsStreaming
    from openai.types.chat.completion_create_params import CompletionCreateParamsStreaming
    from openai.types.responses.response_create_params import ResponseCreateParamsStreaming

    return {
        "claude": MessageCreateParamsStreaming,
        "responses": ResponseCreateParamsStreaming,
        "chat": CompletionCreateParamsStreaming,
    }


def plain(value):
    """The validated value with its lazy parts read, so that they are checked too."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, str | int | float | bool | None):
        return value
    return [plain(v) for v in value]


@pytest.mark.parametrize("name", [n for n, e in EXPECTED.items() if "error" not in e and e["calls"] and not e["cut"]])
def test_request(fake, name):
    """The request after a real tool call has the form that the official package describes."""
    kind = EXPECTED[name]["format"]
    model = MAKE[kind](fake.url)
    fake.replies = [(200, {"Content-Type": "text/event-stream"}, (FOLDER / f"{name}.sse").read_bytes())]

    async def ask():
        return [piece async for piece in model.stream(Request("", [{"role": "user", "text": "?"}]))][-1]

    reply = asyncio.run(ask())
    own = {"role": "assistant", "text": reply.text, "calls": reply.calls, "raw": reply.raw, "by": model.name}
    results = [{"role": "tool", "id": c["id"], "name": c["name"], "text": "12"} for c in reply.calls]
    foreign = own | {"by": "another-model"}
    schema = {"type": "object", "properties": {"left": {"type": "integer"}}, "required": ["left"]}
    tools = [*Agent(model=Scripted("x"), tools=[stock]).tools.values()]
    check = TypeAdapter(request_types()[kind])
    for answer in (own, foreign):
        history = [{"role": "user", "text": "?"}, answer, *results, {"role": "user", "text": "And now?"}]
        body = model.body(Request("Help.", history, tools, schema))
        valid = plain(check.validate_python(body))
        assert set(valid) == set(body)  # no unknown parameters
        if name.startswith(("claude", "openai")):
            assert valid == body  # and none further inside
