"""Models at Amazon and Microsoft, and settings for one model of several."""

import hashlib
import hmac
import json
import re
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from test_models import Fake, stock

from surefoot import Agent, Auto, Azure, Bedrock, OpenAICompatible, SurefootError, Use
from surefoot.errors import ModelError
from surefoot.models import Request, find
from surefoot.testing import Scripted

CLAUDE = [
    {"type": "message_start", "message": {"usage": {"input_tokens": 5}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
]
GPT = [
    {"type": "response.output_text.delta", "delta": "Hi"},
    {"type": "response.completed", "response": {"usage": {"input_tokens": 5, "output_tokens": 2}}},
]
CHAT = [
    {"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]},
    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    "[DONE]",
]


@pytest.fixture
def there(monkeypatch):
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "AZURE_OPENAI_API_KEY", "AWS_PROFILE", "AWS_DEFAULT_REGION", "AWS_REGION",
                 "AZURE_OPENAI_ENDPOINT"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nowhere")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nowhere")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    return Fake()


def lower(headers):
    return {k.lower(): v for k, v in headers.items()}


# -- Use ---------------------------------------------------------------------


def test_each_model_gets_its_own(there, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "k")
    claude = Use("claude-sonnet-5-6", headers={"anthropic-beta": "new"}, thinking={"type": "adaptive"}, max_tokens=9)
    gpt = Use("gpt-6-luna", reasoning={"effort": "high"}, text={"verbosity": "low"})
    for model in (claude, gpt):
        model.base_url = there.url
    there.replies = [(400, {}, {"error": {"message": "no"}}), GPT]
    agent = Agent(model=[claude, gpt], options={"metadata": {"a": "b"}, "max_tokens": 5}, output=list[int])
    there.replies[1] = [GPT[0] | {"delta": '{"value": [1]}'}, GPT[1]]
    assert agent.run("Hi").output == [1]
    (_, first, one), (_, second, two) = there.seen
    assert (one["thinking"], one["max_tokens"], one["metadata"]) == ({"type": "adaptive"}, 9, {"a": "b"})
    assert "reasoning" not in one
    assert (two["reasoning"], two["metadata"], "thinking" in two) == ({"effort": "high"}, {"a": "b"}, False)
    assert (two["text"]["verbosity"], two["text"]["format"]["type"]) == ("low", "json_schema")
    assert (lower(first)["anthropic-beta"], "anthropic-beta" in lower(second)) == ("new", False)


def test_use_in_other_places():
    plain = find("gpt-6-luna")
    made = Use(Use(plain, a=1, b=1), b=2)
    assert (dict(made.options), dict(plain.options), made.name) == ({"a": 1, "b": 2}, {}, "gpt-6-luna")
    seen = []
    cheap = Use(Scripted(lambda r: seen.append(r.options) or "ok"), top_p=0.5)
    assert Agent(model=Auto(cheap, "ollama/x"), options={"top_p": 1, "n": 1}).run("Hi").text == "ok"
    assert seen == [{"top_p": 0.5, "n": 1}]
    with pytest.raises(SurefootError, match="no headers"):
        Use(Scripted("a"), headers={"a": "b"})
    with pytest.raises(SurefootError, match="needs a text"):
        Use("gpt-6-luna", headers={"a": 1})


def test_options_do_not_take_away_tools():
    for name in ("claude-sonnet-5-6", "gpt-6-luna", "groq/x"):
        body = find(name).body(
            Request("", [{"role": "user", "text": "a"}], [stock], options={"tools": [{"type": "web"}]})
        )
        assert len(body["tools"]) == 2


# -- Amazon ------------------------------------------------------------------


def proven(path, headers, raw, secret, address):
    """Check a signature of AWS as its servers do, without the package that has made it."""
    headers = lower(headers) | {"host": urlsplit(address).netloc}
    found = re.fullmatch(r"AWS4-HMAC-SHA256 Credential=(\S+?)/(\S+), SignedHeaders=(\S+), Signature=(\w+)",
                         headers["authorization"])  # fmt: skip
    _, scope, names, signature = found.groups()
    signed = "".join(f"{n}:{' '.join(headers[n].split())}\n" for n in names.split(";"))
    asked = "\n".join(["POST", path, "", signed, names, hashlib.sha256(raw).hexdigest()])
    text = "\n".join(["AWS4-HMAC-SHA256", headers["x-amz-date"], scope, hashlib.sha256(asked.encode()).hexdigest()])
    key = f"AWS4{secret}".encode()
    for part in scope.split("/"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    return scope.split("/")[1:3], hmac.new(key, text.encode(), hashlib.sha256).hexdigest() == signature


def caught(monkeypatch, there):
    """Let requests go to this computer, and keep exactly what was sent."""
    from surefoot.models import base

    sent, before = [], base._client

    class Client:
        def __getattr__(self, name):
            return getattr(before(), name)

        def stream(self, method, address, **more):
            sent.append((address, more["headers"], more["content"]))
            return before().stream(method, there.url + urlsplit(address).path, **more)

    monkeypatch.setattr(base, "_client", Client)
    return sent


def test_bedrock_with_a_login(there, monkeypatch):
    sent = caught(monkeypatch, there)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKID")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "session")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    there.replies = [CLAUDE, GPT, CHAT, CLAUDE]
    models = [find("bedrock/global.anthropic.claude-sonnet-5"), find("bedrock/us.openai.gpt-5.6-sol"),
              find("bedrock/openai.gpt-oss-120b-1:0"),
              Bedrock("anthropic.claude-sonnet-5", region="eu-west-1", endpoint="mantle")]  # fmt: skip
    for model in models:
        assert Agent("Be kind. é", model=model).run("Grüße").text == "Hi"
    runtime = "https://bedrock-runtime.us-east-1.amazonaws.com"
    assert [s[0] for s in sent] == [
        f"{runtime}/anthropic/v1/messages", f"{runtime}/openai/v1/responses", f"{runtime}/openai/v1/chat/completions",
        "https://bedrock-mantle.eu-west-1.api.aws/anthropic/v1/messages",
    ]  # fmt: skip
    for (address, _, raw), (path, headers, body), service in zip(
        sent, there.seen, ["bedrock"] * 3 + ["bedrock-mantle"], strict=True
    ):
        where, right = proven(path, headers, raw, "secret", address)
        assert (where, right) == ([address.split(".")[1], service], True)
        assert lower(headers)["x-amz-security-token"] == "session"
        assert json.loads(raw) == body
    assert there.seen[0][2]["model"] == "global.anthropic.claude-sonnet-5"
    assert lower(there.seen[0][1])["anthropic-version"] == "2023-06-01"


def test_bedrock_marks_what_to_keep(there, monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "key")
    model = Bedrock("anthropic.claude-sonnet-5", region="us-east-1", base_url=there.url)
    there.replies = [CLAUDE, CLAUDE]
    agent = Agent("Rules", model=model)
    agent.run("Hi", history=[{"role": "user", "text": "a"}, {"role": "assistant", "text": "b"}])
    _, headers, body = there.seen[0]
    mark = {"type": "ephemeral"}
    assert "cache_control" not in body  # the real one answers that with an error
    assert body["system"] == [{"type": "text", "text": "Rules", "cache_control": mark}]
    assert body["messages"][-1]["content"][-1] == {"type": "text", "text": "Hi", "cache_control": mark}
    assert json.dumps(body).count("cache_control") == 2
    assert lower(headers)["authorization"] == "Bearer key"
    assert "x-api-key" not in lower(headers)
    Agent("Rules", model=Use(model, cache_control=None)).run("Hi")
    assert "ephemeral" not in json.dumps(there.seen[1][2])
    assert model.batches() is None


def test_what_is_missing_at_amazon(there, monkeypatch):
    with pytest.raises(SurefootError, match="Which region"):
        Agent(model="bedrock/anthropic.claude-sonnet-5").run("Hi")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    with pytest.raises(ModelError, match="no AWS login"):
        Agent(model="bedrock/anthropic.claude-sonnet-5").run("Hi")
    with pytest.raises(SurefootError, match="runtime"):
        Bedrock("a", endpoint="other")
    monkeypatch.setitem(sys.modules, "botocore", None)
    monkeypatch.setitem(sys.modules, "botocore.session", None)
    with pytest.raises(SurefootError, match="pip install botocore"):
        Agent(model="bedrock/anthropic.claude-sonnet-5").run("Hi")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "key")
    there.replies = [(403, {}, {"message": "not for you"})]
    with pytest.raises(ModelError, match="not for you Check AWS_BEARER_TOKEN_BEDROCK"):
        Agent(model=Bedrock("x", base_url=there.url)).run("Hi")


# -- Microsoft ---------------------------------------------------------------


def test_addresses_of_azure(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://shop.openai.azure.com/")
    assert find("azure/claude-sonnet-5-6").base_url == "https://shop.services.ai.azure.com/anthropic/v1"
    assert find("azure/gpt-6-luna").base_url == "https://shop.openai.azure.com/openai/v1"
    made = Azure("mine", model="gpt-6-luna", endpoint="https://x.openai.azure.com/openai/v1/responses?a=b")
    assert (made.base_url, made.name, made.model) == ("https://x.openai.azure.com/openai/v1", "azure/mine", "mine")
    kinds = {
        "gpt-oss-120b": "_AzureOther",
        "deepseek-v4": "_AzureOther",
        "o4-mini": "_AzureOpenAI",
        "claude-x": "_AzureClaude",
    }
    assert {n: type(Azure(n)).__name__ for n in kinds} == kinds
    with pytest.raises(SurefootError, match="is like"):
        Azure("a", endpoint="shop")


def test_azure_with_a_key(there, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "key")
    there.replies = [GPT, CLAUDE, CHAT]
    for name in ("gpt-6-luna", "claude-sonnet-5-6", "deepseek-v4"):
        assert Agent(model=Azure(name, endpoint=there.url)).run("Hi").text == "Hi"
    assert [p for p, _, _ in there.seen] == [
        "/openai/v1/responses", "/anthropic/v1/messages", "/openai/v1/chat/completions"]  # fmt: skip
    first, second, _ = (lower(h) for _, h, _ in there.seen)
    assert first["authorization"] == "Bearer key"
    assert (second["x-api-key"], "authorization" in second) == ("key", False)
    assert there.seen[1][2]["cache_control"] == {"type": "ephemeral"}


def test_azure_with_a_login(there, monkeypatch):
    asked = []

    class Login:
        def get_token(self, scope):
            if len(asked) == 3:
                raise RuntimeError("Please run az login\nand more")
            asked.append(scope)
            return SimpleNamespace(
                token=f"token {len(asked)}", expires_on=time.time() + (100 if len(asked) == 1 else 3600)
            )

    monkeypatch.setitem(sys.modules, "azure", SimpleNamespace(__spec__=SimpleNamespace(), __path__=[]))
    monkeypatch.setitem(sys.modules, "azure.identity", SimpleNamespace(DefaultAzureCredential=Login, __spec__=1))
    there.replies = [GPT, GPT, GPT, (401, {}, {"error": {"message": "no"}})]
    agent = Agent(model=Azure("gpt-6-luna", endpoint=there.url))
    for _ in range(3):
        agent.run("Hi")
    # The first token was about to end, and the second one was used again.
    assert [lower(h)["authorization"] for _, h, _ in there.seen] == [
        "Bearer token 1",
        "Bearer token 2",
        "Bearer token 2",
    ]
    assert set(asked) == {"https://ai.azure.com/.default"}
    with pytest.raises(ModelError, match="Foundry User"):
        agent.run("Hi")
    asked.append("x")
    with pytest.raises(ModelError, match=r"AZURE_OPENAI_API_KEY. \(Please run az login\)$"):
        Agent(model=Azure("gpt-6-luna", endpoint=there.url)).run("Hi")


def test_what_is_missing_at_microsoft(there, monkeypatch):
    with pytest.raises(SurefootError, match="AZURE_OPENAI_ENDPOINT"):
        Agent(model="azure/gpt-6-luna").run("Hi")
    monkeypatch.setitem(sys.modules, "azure", None)
    monkeypatch.setitem(sys.modules, "azure.identity", None)
    with pytest.raises(SurefootError, match="pip install azure-identity"):
        Agent(model=Azure("gpt-6-luna", endpoint=there.url)).run("Hi")


def test_other_servers_keep_their_way(there):
    there.replies = [CHAT]
    made = Use(OpenAICompatible("m", there.url), headers={"x-team": "shop"}, temperature=0)
    assert Agent(model=made).run("Hi \ud800").text == "Hi"  # half a letter is not sent on
    _, headers, body = there.seen[0]
    assert (lower(headers)["x-team"], body["temperature"]) == ("shop", 0)
