"""Real HTTP against a local server that speaks the providers' formats."""

import asyncio
import datetime as dt
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TypedDict

import pytest

from surefoot import Agent, OpenAICompatible, SurefootError, record, tool
from surefoot.errors import ModelError
from surefoot.models import _OTHERS, Request, Usage, bill, find
from surefoot.models.anthropic import Anthropic
from surefoot.models.openai import OpenAI
from surefoot.models.prices import CHANGES, PRICES


@tool(effect="read")
def stock(product: str) -> int:
    """Items left."""
    return 12


class Fake:
    def __init__(self):
        self.replies, self.seen, self.connections = [], [], set()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_POST(self):
                fake.connections.add(self.client_address)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.seen.append((self.path, dict(self.headers), body))
                reply = fake.replies.pop(0)
                if isinstance(reply, tuple):
                    status, headers, data = reply
                    data = data if isinstance(data, bytes) else json.dumps(data).encode()
                else:
                    status, headers = 200, {"Content-Type": "text/event-stream"}
                    data = "".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in reply).encode()
                self.send_response(status)
                for k, v in {**headers, "Content-Length": len(data)}.items():
                    self.send_header(k, str(v))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fake(monkeypatch):
    for name in ("ANTHROPIC", "OPENAI", "GEMINI"):
        monkeypatch.setenv(f"{name}_API_KEY", "secret")
    made = Fake()
    yield made
    made.server.shutdown()
    made.server.server_close()


THINK = {"type": "thinking", "thinking": "", "signature": ""}


def claude(*blocks, reason="end_turn"):
    usage = {
        "input_tokens": 10,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 5,
        "output_tokens": 1,
    }
    out = [{"type": "message_start", "message": {"usage": usage}}, {"type": "ping"}]
    for i, (start, deltas) in enumerate(blocks):
        out.append({"type": "content_block_start", "index": i, "content_block": start})
        out += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        out.append({"type": "content_block_stop", "index": i})
    done = {"type": "message_delta", "delta": {"stop_reason": reason}, "usage": {"output_tokens": 20}}
    return [*out, done, {"type": "message_stop"}]


def words(text):
    return {"type": "text", "text": ""}, [{"type": "text_delta", "text": t} for t in (text[:3], text[3:])]


def test_claude(fake):
    use = {"type": "tool_use", "id": "t1", "name": "stock", "input": {}}
    parts = [{"type": "input_json_delta", "partial_json": p} for p in ('{"prod', 'uct": "tea"}')]
    thinking = [{"type": "thinking_delta", "thinking": "hm"}, {"type": "signature_delta", "signature": "sig"}]
    fake.replies = [
        claude((THINK, thinking), words("  "), (use, parts), reason="tool_use"),
        claude(words("12 left")),
    ]
    model = Anthropic("claude-opus-5-6", fake.url)
    result = Agent("Help.", model=model, tools=[stock], options={"max_tokens": 99}).run("tea?")
    assert result.text == "12 left"
    assert result.usage == Usage(230, 40, 200, 10)
    assert result.cost == pytest.approx((20 * 4 + 200 * 0.2 + 10 * 5 + 40 * 20) / 1e6)
    path, headers, first = fake.seen[0]
    assert (path, headers["x-api-key"], headers["anthropic-version"]) == ("/messages", "secret", "2023-06-01")
    assert (first["system"], first["max_tokens"], first["cache_control"]) == ("Help.", 99, {"type": "ephemeral"})
    assert first["tools"][0]["input_schema"]["required"] == ["product"]
    second = fake.seen[1][2]["messages"]
    # The thinking goes back unchanged, and the blank text is left out.
    assert second[1]["content"] == [
        {"type": "thinking", "thinking": "hm", "signature": "sig"},
        {"type": "tool_use", "id": "t1", "name": "stock", "input": {"product": "tea"}},
    ]
    assert second[2]["content"] == [{"type": "tool_result", "tool_use_id": "t1", "content": "12"}]
    assert len(fake.connections) == 1  # the connection is reused


def test_claude_structured_answers_and_other_histories(fake):
    fake.replies = [claude(words('{"value": 5}'))]
    history = [
        {"role": "user", "text": "a"},
        {
            "role": "assistant",
            "text": "",
            "calls": [{"id": "x", "name": "stock", "args": {}}],
            "raw": ["?"],
            "by": "gpt",
        },
        {"role": "tool", "id": "x", "name": "stock", "text": "", "error": True},
    ]
    options = {"output_config": {"effort": "low"}}
    agent = Agent(model=Anthropic("claude-x", fake.url), output=int, options=options)
    result = agent.run("b", history=history)
    assert (result.output, result.cost) == (5, None)
    body = fake.seen[0][2]
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert body["messages"][1]["content"][0]["type"] == "tool_use"
    assert [c["type"] for c in body["messages"][2]["content"]] == ["tool_result", "text"]
    assert body["messages"][2]["content"][0]["is_error"]


def gpt(*items, text="", kind="response.completed", **response):
    out = [{"type": "response.created"}]
    out += [{"type": "response.output_text.delta", "delta": t} for t in (text[:2], text[2:]) if t]
    out += [{"type": "response.output_item.done", "output_index": i, "item": item} for i, item in enumerate(items)]
    usage = {"input_tokens": 50, "input_tokens_details": {"cached_tokens": 30}, "output_tokens": 7}
    return [*out, {"type": kind, "response": {"usage": usage, **response}}]


def test_openai(fake):
    reasoning = {"type": "reasoning", "id": "r", "encrypted_content": "zz", "summary": []}
    use = {"type": "function_call", "call_id": "c1", "name": "stock", "arguments": '{"product": "tea"}'}
    fake.replies = [gpt(reasoning, use), gpt({"type": "message"}, text='{"value": true}')]
    result = Agent("Help.", model=OpenAI("gpt-x", fake.url), tools=[stock], output=bool).run("tea?")
    assert result.output is True
    assert result.usage == Usage(100, 14, 60, 0)
    path, headers, body = fake.seen[1]
    assert (path, headers["Authorization"]) == ("/responses", "Bearer secret")
    assert body["input"] == [
        {"role": "user", "content": "tea?"}, reasoning, use,
        {"type": "function_call_output", "call_id": "c1", "output": "12"},
    ]  # fmt: skip
    assert body["text"]["format"]["strict"] is True
    assert (body["instructions"], body["store"]) == ("Help.", False)


def test_openai_with_a_history_from_elsewhere(fake):
    fake.replies = [gpt(text="ok")]
    history = [
        {"role": "assistant", "text": "x", "calls": [{"id": "1", "name": "stock", "args": {"a": 1}}]},
        {"role": "tool", "id": "1", "name": "stock", "text": "r"},
    ]
    Agent(model=OpenAI("gpt-x", fake.url)).run("b", history=history)
    call = {"type": "function_call", "call_id": "1", "name": "stock", "arguments": '{"a": 1}'}
    assert fake.seen[0][2]["input"][:2] == [{"role": "assistant", "content": "x"}, call]


def chunk(finish=None, **delta):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def test_compatible_servers_and_gemini_signatures(fake):
    start = {
        "index": 0, "id": "c1", "type": "function", "function": {"name": "stock", "arguments": '{"product"'},
        "extra_content": {"google": {"thought_signature": "sig"}},
    }  # fmt: skip
    rest = {"index": 0, "function": {"arguments": ': "tea"}'}}
    usage = {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}
    fake.replies = [
        [chunk(tool_calls=[start]), chunk(tool_calls=[rest]), chunk("tool_calls"), usage, "[DONE]"],
        [chunk(content="12 "), chunk(content="left"), chunk("stop"), usage, "[DONE]"],
    ]
    model = OpenAICompatible("gemini-x", fake.url, key="GEMINI_API_KEY", provider="Gemini")
    result = Agent("Help.", model=model, tools=[stock]).run("tea?")
    assert result.text == "12 left"
    assert result.usage == Usage(18, 6)
    messages = fake.seen[1][2]["messages"]
    assert messages[0] == {"role": "system", "content": "Help."}
    sent = messages[2]["tool_calls"][0]
    assert sent["extra_content"] == {"google": {"thought_signature": "sig"}}
    assert sent["function"] == {"name": "stock", "arguments": '{"product": "tea"}'}
    assert messages[3] == {"role": "tool", "tool_call_id": "c1", "content": "12"}


def test_compatible_servers_with_whole_calls(fake):
    calls = [{"function": {"name": "stock", "arguments": '{"product": "a"}'}}] * 2
    fake.replies = [[chunk("stop", tool_calls=calls)], [chunk("stop", content='{"value": 1}')]]
    result = Agent(model=OpenAICompatible("m", fake.url), tools=[stock], output=int).run("?")
    assert result.output == 1
    assert [m["id"] for m in result.messages if m["role"] == "tool"] == ["call_0", "call_1"]
    assert "Authorization" not in fake.seen[0][1]


def test_gemini_accepts_calls_of_other_models(fake, monkeypatch):
    calls = [{"id": "a", "name": "stock", "args": {}}, {"id": "b", "name": "stock", "args": {}}]
    history = [
        {"role": "user", "text": "?"},
        {"role": "assistant", "text": "", "calls": calls, "raw": [{"x": 1}], "by": "gemini/other"},
    ]
    gemini = find("gemini-x").body(Request("", history))["messages"][1]["tool_calls"]
    signature = {"google": {"thought_signature": "skip_thought_signature_validator"}}
    assert [c.get("extra_content") for c in gemini] == [signature, None]
    others = OpenAICompatible("m", fake.url).body(Request("", history))["messages"][1]["tool_calls"]
    assert not any("extra_content" in c for c in others)


def test_parallel_calls_that_all_have_position_0(fake):
    def part(id, product):
        return {"index": 0, "id": id, "function": {"name": "stock", "arguments": json.dumps({"product": product})}}

    fake.replies = [
        [chunk(tool_calls=[part("a", "tea")]), chunk(tool_calls=[part("b", "milk")]), chunk("tool_calls")],
        [chunk("stop", content="ok")],
    ]
    result = Agent(model=OpenAICompatible("m", fake.url), tools=[stock]).run("?")
    assert [c["args"] for c in result.messages[1]["calls"]] == [{"product": "tea"}, {"product": "milk"}]


@pytest.mark.parametrize("make", [Anthropic, OpenAI, OpenAICompatible])
def test_errors_and_retries(fake, make):
    model = make("m", fake.url)
    good = {
        Anthropic: claude(words("fine")),
        OpenAI: gpt(text="fine"),
        OpenAICompatible: [chunk("stop", content="fine")],
    }
    busy = (429, {"Retry-After": "0"}, {"error": {"message": "slow down"}})
    fake.replies = [busy, (503, {"Retry-After": "soon"}, b"<html>"), [], good[make]]
    assert Agent(model=model).run("?").text == "fine"
    fake.replies = [(404, {}, {"error": {"message": "no such model"}})]
    with pytest.raises(ModelError, match=r"404: no such model.*Check the model name 'm'"):
        Agent(model=model).run("?")
    fake.replies = [(401, {}, [{"error": "bad key"}])]
    with pytest.raises(ModelError, match="401: bad key"):
        Agent(model=model).run("?")


def test_the_time_to_wait_from_google(fake):
    def limited(delay):
        info = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}
        return (429, {}, [{"error": {"message": "quota", "details": [{"@type": "other"}, info]}}])

    model = OpenAICompatible("m", fake.url)
    fake.replies = [limited("0.2s"), [chunk("stop", content="fine")]]
    result = Agent(model=model).run("?")
    assert result.text == "fine"
    assert result.seconds >= 0.2
    fake.replies = [limited("3600s")]  # nobody wants to wait for an hour
    with pytest.raises(ModelError, match="quota"):
        Agent(model=model).run("?")


def test_errors_inside_a_stream(fake):
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    fake.replies = [[overloaded], claude(words("fine"))]
    assert Agent(model=Anthropic("c", fake.url)).run("?").text == "fine"
    # After visible text there is no second try, because the text would appear twice.
    fake.replies = [[*claude(words("half"))[:4], overloaded]]
    with pytest.raises(ModelError, match="Overloaded"):
        Agent(model=Anthropic("c", fake.url)).run("?")
    fake.replies = [claude(reason="refusal")]
    with pytest.raises(ModelError, match="declined"):
        Agent(model=Anthropic("c", fake.url)).run("?")
    fake.replies = [[{"type": "response.failed", "response": {"error": {"code": "x", "message": "nope"}}}]]
    with pytest.raises(ModelError, match="nope"):
        Agent(model=OpenAI("g", fake.url)).run("?")
    fake.replies = [[{"error": {"message": "broken"}}]] * 6
    with pytest.raises(ModelError, match="broken"):
        Agent(model=OpenAICompatible("g", fake.url)).run("?")


def test_a_cut_answer_is_not_trusted(fake):
    fake.replies = [claude(words('{"value": 1}'), reason="max_tokens"), claude(words('{"value": 2}'))]
    assert Agent(model=Anthropic("c", fake.url), output=int).run("?").output == 2


def test_nobody_answers():
    with pytest.raises(ModelError, match="Is the local model server running"):
        Agent(model=OpenAICompatible("m", "http://127.0.0.1:1")).run("?")


def test_names_find_their_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "box:99")
    urls = {n: (type(find(n)).__name__, find(n).model, find(n).base_url) for n in (
        "claude-a", "anthropic/b", "gpt-c", "openai/d", "gemini-e", "gemini/f", "ollama/qwen3:8b")}  # fmt: skip
    google = "https://generativelanguage.googleapis.com/v1beta/openai"
    assert urls == {
        "claude-a": ("Anthropic", "claude-a", "https://api.anthropic.com/v1"),
        "anthropic/b": ("Anthropic", "b", "https://api.anthropic.com/v1"),
        "gpt-c": ("OpenAI", "gpt-c", "https://api.openai.com/v1"),
        "openai/d": ("OpenAI", "d", "https://api.openai.com/v1"),
        "gemini-e": ("OpenAICompatible", "gemini-e", google),
        "gemini/f": ("OpenAICompatible", "f", google),
        "ollama/qwen3:8b": ("OpenAICompatible", "qwen3:8b", "http://box:99/v1"),
    }
    assert bill("ollama/x", Usage(5, 5)) == (0, 0)
    assert bill("gpt-c", Usage(5, 5)) == (None, None)


def test_a_missing_key_is_explained(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SurefootError, match="export ANTHROPIC_API_KEY"):
        Agent(model="claude-x").run("?")


def test_async_code_with_its_own_loop(fake):
    async def go():
        agent = Agent(model=Anthropic("c", fake.url))
        return [(await agent.arun("?")).text for _ in range(2)]

    for _ in range(2):  # every asyncio.run is a new loop and needs its own connection
        fake.replies = [claude(words("fine")), claude(words("fine"))]
        assert asyncio.run(go()) == ["fine", "fine"]
    assert len(fake.connections) == 2


M = 1_000_000


@pytest.mark.parametrize(
    ("model", "usage", "cost", "saved"),
    [
        # one million tokens each: fresh, read, written, written for longer, and out
        ("claude-opus-5-6", Usage(4 * M, M, M, M, M), 4 + 0.2 + 5 + 8 + 20, 16 - 17.2),
        ("claude-sonnet-5-6-20261101", Usage(2 * M, 0, M), 2 + 0.1, 1.9),
        ("claude-haiku-5-5", Usage(100_000, 100_000), 0.01 + 0.05, 0),
        ("claude-haiku-5-5", Usage(100_001, 100_000, 100_001), 0.05 * 0.100001 + 0.25, 0.45 * 0.100001),
        ("gpt-6-luna", Usage(200_000, 0, 0, 100_000, 100_000), 0.0125 + 0.025, 0.02 - 0.0375),
        ("gpt-6.3-astra", Usage(M, M, M), 0.8 + 60, 16 - 0.8),
        ("gemini/gemini-3.1-pro-preview", Usage(200_001, 0, 200_001), 0.4 * 0.200001, 3.6 * 0.200001),
        ("azure/gpt-6-luna", Usage(M), None, None),
    ],
)
def test_prices_with_cache_and_long_prompts(model, usage, cost, saved):
    assert bill(model, usage) == (pytest.approx(cost), pytest.approx(saved))


def test_announced_price_changes():
    flash = "gemini/gemini-3.8-flash"
    assert bill(flash, Usage(M, M), dt.date(2026, 12, 31))[0] == 4.5
    assert bill(flash, Usage(M, M), dt.date(2027, 1, 1))[0] == 9
    assert bill("gemini/gemini-4-neon", Usage(M, 0, 0, M), dt.date(2027, 1, 12))[0] == 3.75
    assert set(CHANGES) <= set(PRICES)


def test_own_prices_come_first(project):
    (project / "surefoot.toml").write_text(
        '[prices."gpt-6-luna"]\ninput = 1\noutput = 2\n[prices.half]\ninput = 1\n'
        "[prices.full]\ninput = 1\noutput = 1\ncached = 0.5\ncache_write = 3\ncache_write_long = 4\n"
    )
    assert bill("azure/gpt-6-luna", Usage(M, M, M)) == (3, 0)
    assert bill("full", Usage(3 * M, 0, M, M, M))[0] == 7.5
    with pytest.raises(SurefootError, match="needs 'output'"):
        bill("half", Usage())


def test_long_caches_are_told_apart(fake):
    events = claude(words("hi"))
    events[0]["message"]["usage"] |= {
        "cache_creation": {"ephemeral_5m_input_tokens": 2, "ephemeral_1h_input_tokens": 3},
    }
    fake.replies = [events]
    result = Agent(model=Anthropic("claude-opus-5-6", fake.url)).run("?")
    assert result.usage == Usage(115, 20, 100, 2, 3)
    assert result.cost == pytest.approx((10 * 4 + 100 * 0.2 + 2 * 5 + 3 * 8 + 20 * 20) / 1e6)
    assert result.saved == pytest.approx((100 * 3.8 - 2 * 1 - 3 * 4) / 1e6)
    kept = record.list_runs()[0]
    assert (kept["tokens_cached"], kept["tokens_written"], kept["saved"]) == (100, 5, pytest.approx(result.saved))

    for options, expected in (
        ({}, Usage(50, 7, 30, 9)),
        ({"prompt_cache_options": {"ttl": "12h"}}, Usage(50, 7, 30, 0, 9)),
    ):
        events = gpt(text="hi")
        events[-1]["response"]["usage"]["input_tokens_details"]["cache_write_tokens"] = 9
        fake.replies = [events]
        assert Agent(model=OpenAI("gpt-6-luna", fake.url), options=options).run("?").usage == expected


class Shop(TypedDict):
    left: int


def test_a_server_without_schemas_is_asked_in_words(fake):
    def refuse(what):
        return (400, {}, {"error": {"message": f"This {what} type is unavailable now"}})

    done = [{"choices": [{"delta": {"content": '```json\n{"left": 12}\n```'}, "finish_reason": "stop"}]}]
    fake.replies = [refuse("response_format"), refuse("json_object"), done, done]
    agent = Agent("Help.", model=OpenAICompatible("m", fake.url), output=Shop)
    assert agent.run("tea?").output == agent.run("tea?").output == {"left": 12}
    forms = [body.get("response_format", {}).get("type") for _, _, body in fake.seen]
    assert forms == ["json_schema", "json_object", None, None]  # and it remembers
    assert '"left"' in fake.seen[1][2]["messages"][0]["content"]
    assert fake.seen[0][2]["messages"][0]["content"] == "Help."
    fake.replies = [(400, {}, {"error": {"message": "no such product"}})]
    with pytest.raises(ModelError, match="no such product"):
        agent.run("tea?")


def test_a_schema_does_not_keep_the_model_from_using_tools(fake):
    schema = {"type": "object", "properties": {"left": {"type": "integer"}}}
    local = OpenAICompatible("m", fake.url)
    tools = [*Agent(model=local, tools=[stock]).tools.values()]
    body = local.body(Request("", [], tools, schema))
    assert "response_format" not in body
    assert '"left"' in body["messages"][0]["content"]
    assert local.body(Request("", [], (), schema))["response_format"]["json_schema"]["strict"] is True
    assert find("gemini-e").body(Request("", [], tools, schema))["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize(
    ("pieces", "back"),
    [
        ([{"reasoning_content": "h"}, {"reasoning_content": "m"}], {"reasoning_content": "hm"}),
        ([{"reasoning": "h"}, {"reasoning": "m"}], {"reasoning": "hm"}),
        (
            [
                {"reasoning": "h", "reasoning_details": [{"type": "reasoning.text", "index": 0, "text": "h"}]},
                {"reasoning": "m", "reasoning_details": [{"type": "reasoning.text", "index": 0, "text": "m"}]},
                {"reasoning_details": [{"type": "reasoning.text", "index": 0, "signature": "s"}]},
                {"reasoning_details": [{"type": "reasoning.encrypted", "index": 1, "data": "x"}]},
            ],
            {
                "reasoning_details": [
                    {"type": "reasoning.text", "index": 0, "text": "hm", "signature": "s"},
                    {"type": "reasoning.encrypted", "index": 1, "data": "x"},
                ]
            },
        ),
    ],
)
def test_thoughts_go_back_with_the_calls(fake, pieces, back):
    call = {"index": 0, "id": "c", "type": "function", "function": {"name": "stock", "arguments": '{"product": "tea"}'}}
    asked = [{"choices": [{"delta": d}]} for d in [*pieces, {"tool_calls": [call]}]]
    fake.replies = [[*asked, "[DONE]"], [{"choices": [{"delta": {"content": "12"}, "finish_reason": "stop"}]}]]
    result = Agent(model=OpenAICompatible("m", fake.url), tools=[stock]).run("tea?")
    sent = fake.seen[1][2]["messages"][1]
    assert {k: v for k, v in sent.items() if k not in ("role", "content", "tool_calls")} == back
    assert result.text == "12"
    # Another model must not get them.
    other = OpenAICompatible("n", fake.url)._message(result.messages[1])
    assert set(other) == {"role", "content", "tool_calls"}


def test_deepseek_gets_all_thoughts_back(fake, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret")
    model = find("deepseek/deepseek-flash")
    assert model.body(Request("", [], schema={"type": "object"}))["response_format"] == {"type": "json_object"}
    model.base_url = fake.url
    delta = {"reasoning_content": "hm", "content": "hi"}
    fake.replies = [[{"choices": [{"delta": delta, "finish_reason": "stop"}]}]]
    answer = Agent(model=model).run("hello").messages[-1]
    assert model._message(answer) == {"role": "assistant", "content": "hi", "reasoning_content": "hm"}
    call = {"id": "c", "name": "stock", "args": {}}
    foreign = {"role": "assistant", "text": "", "calls": [call], "raw": ["?"], "by": "gpt"}
    assert model._message(foreign)["reasoning_content"] == ""


def test_a_wrong_call_that_the_server_refuses_is_tried_again(fake):
    refused = {"error": {"message": "Tool call validation failed", "code": "tool_use_failed"}}
    fake.replies = [(400, {}, refused), [{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}]]
    assert Agent(model=OpenAICompatible("m", fake.url)).run("hi").text == "ok"


@pytest.mark.parametrize("prefix", _OTHERS)
def test_short_names(prefix, monkeypatch):
    address, key, _ = _OTHERS[prefix]
    monkeypatch.delenv(key, raising=False)
    model = find(f"{prefix}/some/model")
    assert (model.model, model.base_url, model.name) == ("some/model", address, f"{prefix}/some/model")
    with pytest.raises(SurefootError, match=key):
        model.check()
