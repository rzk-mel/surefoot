"""Embeddings and rerankers over real HTTP. The answers have the form of recorded ones."""

import asyncio
import math
import sys
import types
from array import array

import pytest
from test_models import Fake

from surefoot import Agent, Knowledge, SurefootError, engine
from surefoot.errors import ModelError
from surefoot.rank import find_embedder, find_reranker, similar
from surefoot.testing import Scripted, call

KEYS = ("GEMINI", "OPENAI", "COHERE", "VOYAGE", "JINA", "OPENROUTER")
OPENAI_LIKE = {
    "object": "list",
    "data": [{"embedding": [0, 2], "index": 1}, {"embedding": [3, 4], "index": 0}],
    "usage": {"prompt_tokens": 7, "total_tokens": 7},
}


@pytest.fixture
def fake(monkeypatch):
    for name in KEYS:
        monkeypatch.setenv(f"{name}_API_KEY", "secret")
    made = Fake()
    yield made
    made.server.shutdown()
    made.server.server_close()


def embedded(fake, name, answer, question=False):
    model = find_embedder(name)
    model.service.base_url = fake.url
    fake.replies = [(200, {}, answer)]
    vectors = asyncio.run(model(["a", "b"], question))
    assert [[round(n, 5) for n in v] for v in vectors] == [[0.6, 0.8], [0, 1]]
    return fake.seen[-1]


@pytest.mark.parametrize(
    ("name", "answer", "path", "sent"),
    [
        ("openai/text-embedding-3-small", OPENAI_LIKE, "/embeddings", {"input": ["a", "b"], "dimensions": 768}),
        ("ollama/nomic-embed-text", OPENAI_LIKE, "/embeddings", {"input": ["a", "b"]}),
        ("voyage/voyage-4", OPENAI_LIKE, "/embeddings", {"input": ["a", "b"], "input_type": "document"}),
        (
            "cohere/embed-v4.0",
            {"embeddings": {"float": [[3, 4], [0, 1]]}, "meta": {"billed_units": {"input_tokens": 4}}},
            "/embed",
            {"texts": ["a", "b"], "input_type": "search_document", "embedding_types": ["float"]},
        ),
    ],
)
def test_embeddings(fake, name, answer, path, sent):
    got_path, headers, body = embedded(fake, name, answer)
    assert got_path == path
    assert body == {"model": name.partition("/")[2], **sent}
    assert headers.get("Authorization") == (None if name.startswith("ollama") else "Bearer secret")


def test_gemini_embeddings(fake):
    answer = {"embeddings": [{"values": [3, 4]}, {"values": [0, 1]}], "usageMetadata": {"promptTokenCount": 7}}
    path, headers, body = embedded(fake, "gemini/gemini-embedding-2", answer)
    assert path == "/models/gemini-embedding-2:batchEmbedContents"
    assert headers["x-goog-api-key"] == "secret"
    assert body["requests"][0] == {
        "model": "models/gemini-embedding-2",
        "content": {"parts": [{"text": "title: none | text: a"}]},
        "outputDimensionality": 768,
    }
    body = embedded(fake, "gemini/gemini-embedding-2", answer, question=True)[2]
    assert body["requests"][1]["content"]["parts"][0]["text"] == "task: search result | query: b"
    body = embedded(fake, "gemini/gemini-embedding-001", answer, question=True)[2]
    assert body["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert body["requests"][0]["content"]["parts"][0]["text"] == "a"


def reranked(fake, name, answer):
    model = find_reranker(name)
    model.service.base_url = fake.url
    fake.replies = [(200, {}, answer)]
    made = asyncio.run(model("q", ["a", "b", "c"]))
    path, _, body = fake.seen[-1]
    assert (path, body) == ("/rerank", {"model": name.partition("/")[2], "query": "q", "documents": ["a", "b", "c"]})
    return made


RESULTS = [{"index": 0, "relevance_score": 0.2}, {"index": 2, "relevance_score": 0.9}]


@pytest.mark.parametrize(
    ("name", "answer"),
    [
        ("cohere/rerank-v5.0-fast", {"results": RESULTS, "meta": {"billed_units": {"search_units": 1}}}),
        ("jina/jina-reranker-v3.5", {"results": RESULTS, "usage": {"total_tokens": 9}}),
        ("voyage/rerank-3", {"object": "list", "data": RESULTS, "usage": {"total_tokens": 9}}),
        ("openrouter/cohere/rerank-4-pro", {"results": RESULTS, "usage": {"search_units": 1}}),
    ],
)
def test_rerankers(fake, name, answer):
    assert reranked(fake, name, answer) == [(2, 0.9), (0, 0.2)]


def test_costs_belong_to_the_run(fake, project):
    (project / "a.txt").write_text("tea")
    (project / "b.txt").write_text("coffee")
    know = Knowledge(
        project / "a.txt", project / "b.txt", embed="openai/text-embedding-3-small", rerank="voyage/rerank-3"
    )
    know.embedder.service.base_url = know.rerankers[0].service.base_url = fake.url
    one = {"data": [{"embedding": [1, 0], "index": 0}], "usage": {"total_tokens": 1_000_000}}
    fake.replies = [
        (200, {}, OPENAI_LIKE | {"usage": {"total_tokens": 1_000_000}}),
        (200, {}, one),
        (200, {}, {"data": [{"index": 0, "relevance_score": 1}], "usage": {"total_tokens": 2_000_000}}),
    ]
    result = Agent(model=Scripted(call("search_documents", question="tea"), "ok"), tools=[know]).run("?")
    assert result.usage.units == {"token": 4_000_000}
    assert result.cost == pytest.approx(0.02 + 0.02 + 0.1)


def test_a_language_model_as_reranker_counts_too(project):
    (project / "a.txt").write_text("tea")
    know = Knowledge(project / "a.txt", rerank=Scripted({"best": [1]}))
    result = Agent(model=Scripted(call("search_documents", question="tea"), "ok"), tools=[know]).run("?")
    plain = Agent(model=Scripted(call("search_documents", question="tea"), "ok"), tools=[Knowledge(project / "a.txt")])
    assert result.usage.input > plain.run("?").usage.input


def test_busy_services_are_asked_again(fake, monkeypatch):
    monkeypatch.setattr(engine, "BACKOFF", 0.001)
    model = find_embedder("openai/x")
    model.service.base_url = fake.url
    answer = {"data": [{"embedding": [1], "index": 0}]}
    fake.replies = [(503, {}, {"error": {"message": "busy"}}), (429, {}, {}), (200, {}, answer)]
    assert asyncio.run(model(["a"])) == [array("f", [1])]
    fake.replies = [(400, {}, {"detail": "no such model"})]
    with pytest.raises(ModelError, match="OpenAI answered 400: no such model"):
        asyncio.run(model(["a"]))
    fake.replies = [(200, {}, {"data": []})]
    with pytest.raises(SurefootError, match="0 vectors for 1 texts"):
        asyncio.run(model(["a"]))
    fake.replies = [(200, {}, b"<html>")] * 6
    with pytest.raises(ModelError, match="no valid answer"):
        asyncio.run(model(["a"]))


def test_a_missing_key_stops_the_run_at_once(project, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    (project / "a.txt").write_text("tea")
    agent = Agent(model=Scripted("x"), tools=[Knowledge(project / "a.txt", rerank="cohere/rerank-v5.0-pro")])
    with pytest.raises(SurefootError, match="COHERE_API_KEY"):
        agent.run("?")


def test_large_amounts_are_split():
    sizes = []

    def own(texts):
        sizes.append(len(texts))
        return [[float(t), 1] for t in texts]

    made = asyncio.run(find_embedder(own)([str(i) for i in range(150)]))
    assert sorted(sizes) == [22, 64, 64]
    assert made[100][0] / made[100][1] == pytest.approx(100, rel=1e-4)  # the order stays
    with pytest.raises(SurefootError, match="without a direction"):
        asyncio.run(find_embedder(lambda texts: [[0, 0]])(["a"]))


def test_similar_with_and_without_numpy(monkeypatch):
    vectors = [array("f", v) for v in ([1, 0], [0.6, 0.8], [-1, 0])]
    question = array("f", [1, 0])
    expected = pytest.approx([1, 0.6, -1])
    assert similar(vectors, question) == expected
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert similar(vectors, question) == expected
    monkeypatch.delattr(math, "sumprod", raising=False)
    assert similar(vectors, question) == expected


def test_models_on_this_computer(monkeypatch):
    class SentenceTransformer:
        def __init__(self, name):
            self.name = name

        def encode_document(self, texts):
            return [[1, 0] for _ in texts]

        def encode_query(self, texts):
            return [[0, 1] for _ in texts]

    class CrossEncoder(SentenceTransformer):
        def predict(self, pairs):
            return [len(text) for _, text in pairs]

    module = types.SimpleNamespace(SentenceTransformer=SentenceTransformer, CrossEncoder=CrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    model = find_embedder("local/tiny")
    model.check()
    assert asyncio.run(model(["a"], question=True)) == [array("f", [0, 1])]
    rerank = find_reranker("local/other")
    rerank.check()
    assert asyncio.run(rerank("q", ["a", "bbb"])) == [(1, 3.0), (0, 1.0)]
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(SurefootError, match="pip install sentence-transformers"):
        model.check()
