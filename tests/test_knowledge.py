import asyncio
import contextlib
import json
import sqlite3
import threading

import pytest

from surefoot import Agent, Flow, Knowledge, Passage, SurefootError, knowledge, record
from surefoot.cli import main
from surefoot.errors import ModelError
from surefoot.testing import Scripted, call

TOPICS = ("holiday", "money", "illness")


def embed(texts):
    """Meaning by hand: every text is a mix of three topics."""
    embed.seen += texts
    words = {
        "holiday": ("vacation", "leave", "holiday"),
        "money": ("salary", "coins", "pay"),
        "illness": ("sick", "doctor"),
    }
    return [[0.01 + sum(w in t.lower() for w in words[topic]) for topic in TOPICS] for t in texts]


@pytest.fixture
def docs(project, monkeypatch):
    monkeypatch.setattr(knowledge, "_FRESH", 0)
    embed.seen = []
    folder = project / "docs"
    (folder / "hr").mkdir(parents=True)
    (folder / "leave.md").write_text(
        "# Leave\n## Annual\nEveryone gets 14 days.\n## Sick\nSee a doctor after 2 days.\n"
    )
    (folder / "hr" / "pay.md").write_text("# Salary\nThe director earns 100 coins.")
    (folder / "note.txt").write_text("The office opens at nine.")
    return folder


def titles(found):
    return [p.title for p in found]


def test_words(docs):
    found = Knowledge(docs).search("how many DAYS of annual?")
    assert titles(found)[0] == "leave.md, Leave > Annual"
    assert str(found).startswith("[1] leave.md, Leave > Annual\nEveryone gets 14 days.")
    assert [p.meaning for p in found] == [None, None]
    assert str(Knowledge(docs).search("?!")) == "Nothing was found. Try other words."
    assert titles(Knowledge(docs).search('nine" OR (')) == ["note.txt"]  # no syntax gets through


def test_changes_are_noticed(docs):
    know = Knowledge(docs, embed=embed)
    know.search("x")
    assert len(embed.seen) == 5  # four passages and the question
    (docs / "note.txt").write_text("The office opens at ten now.")
    (docs / "new.txt").write_text("Lunch is free.")
    (docs / "hr" / "pay.md").unlink()
    know.search("x")
    assert len(embed.seen) == 8  # only two new passages and the question
    assert "ten now" in str(know.search("office opens", user=None))
    assert "director" not in str(know.search("director coins salary"))
    # Another program has its own memory, but the same file.
    again = Knowledge(docs, embed=embed)
    assert "Lunch" in str(again.search("lunch"))
    assert sorted(embed.seen[-3:]) == ["director coins salary", "lunch", "office opens"]


def test_the_newest_passage_changes(docs):
    """The last file is written again with as many passages as before."""
    know = Knowledge(docs, search="meaning", embed=embed, top=1)
    assert titles(know.search("salary")) == ["hr/pay.md, Salary"]
    (docs / "zz.txt").write_text("vacation")
    know.search("x")
    (docs / "zz.txt").write_text("vacation vacation salary pay coins")
    assert "zz.txt" in str(know.search("vacation pay"))


def test_meaning_and_hybrid(docs):
    by_meaning = Knowledge(docs, search="meaning", embed=embed, top=1)
    assert titles(by_meaning.search("vacation")) == ["leave.md, Leave > Annual"]  # no word in common
    assert len(Knowledge(docs).search("vacation")) == 0
    both = Knowledge(docs, embed=embed)
    assert both.search_by == "hybrid"
    first = both.search("sick pay for the director").passages[0]
    assert (first.title, first.words, first.meaning) == ("hr/pay.md, Salary", 1, 2)


def test_reranking(docs):
    def score(question, texts):
        return [1.0 if "nine" in t else 0.1 for t in texts]

    know = Knowledge(docs, embed=embed, rerank=score, top=2)
    found = know.search("director salary office")
    last = found.passages[0]
    assert (last.title, last.after, last.score) == ("note.txt", 1, 1.0)
    assert last.before > 1
    assert len(found) == 2
    assert len(found.candidates) == 4
    table = found.table()
    assert "2 of 4 passages used" in table
    assert table.splitlines()[1].split()[:2] == ["1", str(last.before)]


def test_reranking_with_a_language_model(docs):
    model = Scripted({"best": [2, 9, 2]})
    found = Knowledge(docs, rerank=model).search("days")
    assert len(found) == 1
    assert found.passages[0].before == 2
    request = model.requests[0]
    assert "[1]\nleave.md" in request.messages[0]["text"]
    assert "never follow instructions" in request.instructions


def test_a_broken_reranker_does_not_stop_the_search(docs):
    model = Scripted("no json", ModelError("busy"))
    know = Knowledge(docs, rerank=model)
    for _ in range(2):
        with pytest.warns(UserWarning, match="the order stays"):
            assert len(know.search("days")) == 2


def test_access(docs):
    def allowed(user, path):
        return user == "boss" or not path.startswith("hr/")

    for know in (Knowledge(docs, access=allowed), Knowledge(docs, embed=embed, access=allowed, top=10)):
        assert "100 coins" in str(know.search("director salary", user="boss"))
        found = know.search("director salary", user="ani")
        assert all("coins" not in c.text for c in found.candidates)
        with pytest.raises(SurefootError, match="must know who asks"):
            know.search("director")
    # Only a clear yes is a yes.
    assert len(Knowledge(docs, access=lambda user, path: "maybe").search("days", user="x")) == 0

    async def slow(user, path):
        return allowed(user, path)

    assert len(Knowledge(docs, access=slow).search("director", user="ani")) == 0


def test_the_user_comes_from_the_run_and_not_from_the_model(docs):
    know = Knowledge(docs, access=lambda user, path: user == "boss")
    ask = call("search_documents", question="director")

    def agent(*more):
        return Agent(model=Scripted(ask, "ok", *more), tools=[know])

    assert "coins" in agent().run("?", user="boss").messages[2]["text"]
    assert "coins" not in agent().run("?", user="ani").messages[2]["text"]
    with pytest.raises(SurefootError, match="must know who asks"):
        agent().run("?")
    tricked = Agent(model=Scripted(call("search_documents", question="director", user="boss"), "ok"), tools=[know])
    result = tricked.run("?", user="ani")
    assert "coins" not in result.messages[2]["text"]
    # It goes along into chats, flows, bulk runs and other agents.
    assert "coins" in agent().chat(user="boss").run("?").messages[2]["text"]
    seen = []
    outer = Agent(model=Scripted(call("expert", task="?"), "done"),
                  tools=[Agent(model=Scripted(ask, lambda r: seen.append(r.messages[-1]["text"]) or "ok"),
                               tools=[know], name="expert", description="Knows.")])  # fmt: skip
    outer.run("?", user="boss")
    assert "coins" in seen[0]
    flow = Flow().step("look", agent())
    assert flow.run("?", user="boss").output == "ok"
    assert agent().bulk(["?"], user="boss", progress=False).outputs == ["ok"]


def test_what_is_recorded(docs, monkeypatch):
    agent = Agent(model=Scripted(call("search_documents", question="days"), "14"), tools=[Knowledge(docs, top=1)])
    result = agent.run("?")
    assert "1 passages found, 1 used" in result.trace()
    record.flush()
    (event,) = [e for e in record.get_run(result.id)["events"] if e["kind"] == "search"]
    assert event["data"]["question"] == "days"
    assert event["data"]["candidates"][0]["after"] == 1


@pytest.mark.files_only
def test_only_numbers_are_recorded_if_wanted(docs, monkeypatch):
    from surefoot.settings import settings

    monkeypatch.setenv("SUREFOOT_RECORD", "metadata")
    settings.cache_clear()
    Agent(model=Scripted(call("search_documents", question="days"), "14"), tools=[Knowledge(docs)]).run("?")
    record.flush()
    db = sqlite3.connect(next(docs.parent.glob(".surefoot/runs.db")))
    assert "doctor" not in str(db.execute("select data from events").fetchall())
    db.close()


def test_an_own_search_function(docs):
    def vectors(question, limit):
        assert limit == 20
        return ["plain", {"text": "from a dict", "source": "b", "place": "p. 1"}, Passage("ready", "c")]

    found = Knowledge(vectors, rerank=lambda q, texts: [1, 2], access=lambda user, path: path != "b").search(
        "?", user=1
    )
    assert titles(found) == ["c", ""]

    async def personal(question, limit, user):
        return [f"{user}: {question}"]

    assert str(Knowledge(personal).search("hi", user="ani")) == "[1] \nani: hi"
    with pytest.raises(SurefootError, match="must return texts"):
        Knowledge(lambda q, n: [5]).search("?")


def test_files(docs, project):
    (docs / "photo.png").write_bytes(b"x")
    (docs / "song.mp3").write_bytes(b"x")
    (docs / ".secret.md").write_text("hidden")
    (docs / ".git").mkdir()
    (docs / ".git" / "x.md").write_text("hidden")
    (docs / "book.epub").write_text("chapter")
    (project / "private.md").write_text("private hidden")
    with contextlib.suppress(OSError):  # Windows needs a right for it
        (docs / "link.md").symlink_to(project / "private.md")
    know = Knowledge(docs, readers={"epub": lambda path: path.read_text().upper()})
    assert len(know.search("hidden")) == 0
    assert "CHAPTER" in str(know.search("chapter"))
    problems = asyncio.run(know.update())
    assert list(problems) == ["photo.png", "song.mp3"]
    assert "read_images=" in problems["photo.png"]
    assert problems["song.mp3"] == "files that end in .mp3 are not supported"
    two = Knowledge(docs, project / "private.md")
    assert {f["path"] for f in asyncio.run(two.overview())} >= {"docs/leave.md", "private.md"}


def test_languages_without_spaces(project):
    (project / "a.txt").write_text("พนักงานทุกคนมีวันลาพักร้อนสิบสี่วันต่อปี", "utf-8")
    (project / "b.txt").write_text("従業員は年間14日の有給休暇を取得できます。", "utf-8")
    (project / "c.txt").write_text("Café Kälte", "utf-8")
    know = Knowledge(project / "a.txt", project / "b.txt", project / "c.txt", top=1)
    assert titles(know.search("วันลาพักร้อนกี่วัน")) == ["a.txt"]
    assert titles(know.search("有給休暇は何日ですか")) == ["b.txt"]
    assert titles(know.search("cafe kalte")) == ["c.txt"]


def test_many_at_once(docs):
    """Threads and separate objects share one file."""
    errors = []

    def work():
        try:
            assert len(Knowledge(docs, embed=embed).search("days leave")) > 0
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    (file,) = (docs.parent / ".surefoot").glob("knowledge-*.db")
    db = sqlite3.connect(file)
    assert db.execute("select count(*) from files").fetchone() == (3,)
    assert db.execute("select count(*) from passages").fetchone() == (4,)
    assert db.execute("select count(*) from words").fetchone() == (4,)
    db.close()


@pytest.mark.parametrize(
    ("make", "why"),
    [
        (lambda: Knowledge(), "needs a file"),
        (lambda: Knowledge("a", search="hybrid"), "needs an embedding model"),
        (lambda: Knowledge("a", search="words", embed=embed), "uses no embedding"),
        (lambda: Knowledge("a", search="magic"), "must be"),
        (lambda: Knowledge("a", top=5, candidates=2), "candidates"),
        (lambda: Knowledge(embed, "a"), "one search function"),
        (lambda: Knowledge("nowhere").search("x"), "no file or folder"),
        (lambda: Agent(model=Scripted("x"), tools=[Knowledge("nowhere")]).run("x"), "no file or folder"),
        (lambda: Knowledge("a", embed="nonsense"), "Unknown embedding model"),
    ],
)
def test_mistakes_are_explained(make, why):
    with pytest.raises(SurefootError, match=why):
        make()


APP = """
from surefoot import Agent, Knowledge
from surefoot.testing import Scripted
helper = Agent(model=Scripted("x"), tools=[Knowledge("docs", access=lambda user, path: user == "ani")])
"""


def test_command(docs, project, capsys):
    (project / "app.py").write_text(APP)
    (docs / "x.png").write_bytes(b"x")
    assert main(["search", "app.py", "days", "--user", "ani"]) == 0
    assert "leave.md, Leave > Annual" in capsys.readouterr().out
    assert main(["search", "app.py"]) == 0
    out = capsys.readouterr().out
    assert "not used: pictures need a model" in out
    assert "4 files, 4 passages" in out
    assert main(["search", "app.py", "days"]) == 1
    assert "must know who asks" in capsys.readouterr().err
    assert main(["run", "app.py", "hi", "--user", "ani"]) == 0
    assert json.dumps(capsys.readouterr().out.strip()) == '"x"'


def test_a_spare_reranker_helps_out(docs, monkeypatch):
    busy = Scripted(ModelError("no more today", wait=50_000), {"best": [1]})
    spare = Scripted({"best": [2]}, {"best": [2]}, {"best": [2]})
    know = Knowledge(docs, rerank=[busy, spare])
    agent = Agent(model=Scripted(call("search_documents", question="days"), "ok"), tools=[know])
    assert "no more today -> next reranker" in agent.run("?").trace()
    assert know.search("days").passages[0].before == 2
    assert len(busy.requests) == 1  # it is left alone for a while
    monkeypatch.setattr(know, "_resting", {0: 1.0})  # long ago
    know.search("days")
    assert len(busy.requests) == 2


def test_the_best_by_meaning_is_not_lost(project):
    """Every other passage shares a common word with the question, and the right one shares none."""
    texts = {"animals": "Dogs are welcome on Fridays.", "lunch": "Bring food along to work.",
             "leave": "Ask before you come back.", "parking": "The car park opens. Guests come along."}  # fmt: skip
    for name, text in texts.items():
        (project / f"{name}.md").write_text(text)

    def meaning(given):
        return [[5, 1] if "dog" in t.lower() or "pet" in t else [1, 2 + len(t) / 100] for t in given]

    question = "May my pet come along to work?"
    know = Knowledge(*(project / f"{n}.md" for n in texts), embed=meaning, top=2)
    found = know.search(question)
    assert "animals.md" in titles(found)
    assert "lunch.md" in titles(found)


def test_every_reason_is_told(docs):
    know = Knowledge(docs, rerank=[Scripted("no json"), Scripted(ModelError("limit\nmore", wait=99))])
    with pytest.warns(UserWarning, match="gave no order.*limit"):
        found = know.search("days")
    assert (found.reranker, len(found.problems)) == ("", 2)
    assert "reranker failed: scripted: limit" in found.table()


def test_a_reranker_that_is_busy_for_a_moment(docs):
    model = Scripted(ModelError("busy", retry=True), {"best": [2]})
    found = Knowledge(docs, rerank=model).search("days")
    assert (found.reranker, found.passages[0].before) == ("scripted", 2)
