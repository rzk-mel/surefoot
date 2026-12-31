import asyncio
import dataclasses
import json
import threading
import time

import pytest

from surefoot import Agent, SurefootError, engine, record, tool
from surefoot.context import size
from surefoot.errors import LimitReached, ModelError, NeedsApproval
from surefoot.testing import Scripted, call


@tool(effect="read")
def stock(product: str) -> int:
    """Items left."""
    return {"coffee": 12, "tea": 3}[product]


@tool(effect="write")
def order(product: str) -> str:
    """Order more."""
    return f"ordered {product}"


def agent(*answers, **options):
    model = Scripted(*answers)
    made = Agent("Help.", model=model, **options)
    return made, model


def test_a_run_uses_tools_and_answers():
    a, model = agent(call("stock", product="coffee"), "12 left", tools=[stock])
    result = a.run("How much coffee?")
    assert (result.text, result.output, str(result), result.cost, result.stopped) == ("12 left",) * 3 + (0.0, False)
    assert model.requests[1].messages[-1] == {
        "role": "tool", "id": "call_0_0", "name": "stock", "text": "12", "error": False,
        "private": True,
    }  # fmt: skip
    assert "stock(product='coffee') -> '12'" in result.trace()


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (call("stock", product="milk"), "KeyError: 'milk'"),
        (call("stock"), "missing field product"),
        (call("stock", product="tea", size=1), "unknown field size"),
        (call("stok", product="tea"), "there is no tool 'stok'; available: stock"),
        ({"name": "stock", "args": {"__broken__": "{"}}, "not a JSON object"),
    ],
)
def test_the_model_learns_about_its_mistakes(bad, message):
    a, model = agent(bad, "sorry", tools=[stock])
    assert a.run("?").text == "sorry"
    last = model.requests[1].messages[-1]
    assert last["error"]
    assert message in last["text"]


def test_lookups_run_together_and_changes_in_order():
    log = []
    together = threading.Barrier(3, timeout=20)  # nobody goes on before all three are there

    @tool(effect="read")
    def look(n: int) -> int:
        """Look."""
        together.wait()
        return n

    @tool(ask=False)
    def change(n: int) -> int:
        """Change."""
        log.append(n)
        time.sleep(0.02 if n == 1 else 0)
        log.append(-n)
        return n

    calls = [call("look", n=1), call("look", n=2), call("look", n=3), call("change", n=1), call("change", n=2)]
    a, model = agent(calls, "ok", tools=[look, change])
    a.run("go")
    assert log == [1, -1, 2, -2]
    assert [m["text"] for m in model.requests[1].messages[-5:]] == ["1", "2", "3", "1", "2"]


# -- permission ------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "seen"),
    [
        (True, "ordered tea"),
        (False, "did not allow"),
        ("too expensive", "Reason: too expensive"),
        ("always", "ordered tea"),
    ],
)
def test_a_function_decides(answer, seen):
    asked = []
    a, model = agent(
        call("order", product="tea"), call("order", product="tea"), "ok",
        tools=[order], approve=lambda ask: asked.append(ask) or answer,
    )  # fmt: skip
    a.run("?")
    assert seen in model.requests[1].messages[-1]["text"]
    assert len(asked) == (1 if answer == "always" else 2)
    assert (asked[0].tool, asked[0].arguments, asked[0].declared) == ("order", {"product": "tea"}, True)


def test_nobody_to_ask_is_an_error_that_explains_itself(monkeypatch):
    monkeypatch.setattr("sys.stdin", None)
    ran = []

    def mystery(x: int) -> int:
        """Unknown effect."""
        ran.append(x)
        return x

    a, _ = agent(call("mystery", x=1), tools=[mystery])
    with pytest.raises(NeedsApproval, match='effect="read"'):
        a.run("?")
    assert ran == []


def test_the_terminal_question(monkeypatch):
    class Terminal:
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", Terminal())
    questions = []
    answers = iter(["n", "a"])
    monkeypatch.setattr("builtins.input", lambda q: questions.append(q) or next(answers))
    a, model = agent(*[call("order", product="tea")] * 3, "ok", tools=[order])
    a.run("?")
    results = [m["text"][:7] for m in model.requests[3].messages if m["role"] == "tool"]
    assert results == ["The use", "ordered", "ordered"]
    assert "wants to run order(product='tea')" in questions[0]


def test_auto_never_asks():
    a, _ = agent(call("order", product="tea"), "ok", tools=[order], approve="auto")
    assert a.run("?").text == "ok"


# -- answers ---------------------------------------------------------------


@dataclasses.dataclass
class Review:
    stars: int
    reason: str


def test_structured_answers_are_checked_and_repaired():
    a, model = agent("no json", {"stars": "many", "reason": "x"}, {"stars": 4, "reason": "good"}, output=Review)
    assert a.run("?").output == Review(4, "good")
    assert "not JSON" in model.requests[1].messages[-1]["text"]
    assert "answer.stars: expected int" in model.requests[2].messages[-1]["text"]
    with pytest.raises(SurefootError, match="after 3 tries"):
        agent("a", "b", "c", output=Review)[0].run("?")


def test_plain_types_work_as_answers():
    assert agent('{"value": ["a", "b"]}', output=list[str])[0].run("?").output == ["a", "b"]
    assert agent('```json\n{"value": 3}\n```', output=int)[0].run("?").output == 3
    assert agent("3", '{"value": 3}', output=int)[0].run("?").output == 3


# -- live ------------------------------------------------------------------


def test_events_arrive_while_it_runs():
    a, _ = agent(call("stock", product="tea"), "three are left", tools=[stock])
    stream = a.stream("?")
    events = list(stream)
    assert [e.type for e in events] == ["tool_start", "tool_end", "text", "text", "text", "done"]
    assert "".join(e.text for e in events if e.type == "text") == "three are left"
    assert stream.result() is events[-1].data
    assert events[1].data["value"] == 3


def test_stop_keeps_the_text_so_far():
    a = Agent(model=Scripted("one two three four five six", delay=0.03))
    stream = a.stream("?")
    for event in stream:
        if event.text.strip() == "two":
            stream.stop()
    result = stream.result()
    assert result.stopped
    assert result.text.startswith("one two")
    assert "six" not in result.text
    assert result.messages[-1]["text"] == result.text


def test_stop_while_waiting_for_a_busy_model():
    a, model = agent(ModelError("busy", retry=True, wait=30), "never")
    stream = a.stream("?")
    for event in stream:
        if event.type == "retry":
            stream.stop()
    assert stream.result().stopped
    assert stream.result().seconds < 5
    assert len(model.requests) == 1


def test_leaving_the_loop_stops_the_run():
    a = Agent(model=Scripted("one two three four five six", delay=0.03))
    stream = a.stream("?")
    for _ in stream:
        break
    assert stream.result().stopped


def test_a_started_tool_is_never_cut():
    finished = threading.Event()

    @tool(ask=False)
    def slow() -> str:
        """Slow."""
        time.sleep(0.15)
        finished.set()
        return "x"

    a, model = agent([call("slow"), call("slow")], "never", tools=[slow])
    stream = a.stream("?")
    for event in stream:
        if event.type == "tool_start":
            stream.stop()
    result = stream.result()
    assert finished.is_set()
    assert result.stopped
    assert [m["text"][:8] for m in result.messages if m["role"] == "tool"] == ["x", "The user"]
    assert len(model.requests) == 1


def test_say_reaches_the_model_on_its_next_turn():
    there = threading.Event()  # the tool can be faster than the line that begins the run

    @tool(effect="read")
    def think() -> str:
        """Think."""
        assert there.wait(20)
        stream.say("in French please")
        return "done"

    a, model = agent(call("think"), "oui", tools=[think])
    stream = a.stream("?")
    there.set()
    assert stream.result().text == "oui"
    assert model.requests[1].messages[-1] == {"role": "user", "text": "in French please"}


def test_async_versions():
    async def go():
        a, _ = agent("hello there")
        assert (await a.arun("?")).text == "hello there"
        stream = agent("one two")[0].astream("?")
        assert [e.text async for e in stream if e.type == "text"] == ["one", " two"]
        assert (await stream.result()).text == "one two"
        async with Agent(model=Scripted("a b c d e f", delay=0.05)).astream("?") as left:
            async for _ in left:
                break
        assert (await left.result()).stopped

    asyncio.run(go())


def test_run_inside_the_background_loop_explains_itself():
    @tool(effect="read")
    async def wrong() -> str:
        """Wrong."""
        return agent("x")[0].run("?").text

    a, model = agent(call("wrong"), "ok", tools=[wrong])
    a.run("?")
    assert "await agent.arun" in model.requests[1].messages[-1]["text"]


# -- conversations ---------------------------------------------------------


def test_chat_remembers():
    a, model = agent("hi Ana", "Ana")
    chat = a.chat()
    chat.run("I am Ana")
    assert list(chat.stream("Who am I?"))[-1].type == "done"
    assert [m["text"] for m in model.requests[1].messages] == ["I am Ana", "hi Ana", "Who am I?"]
    later = agent("yes")[0].chat(json.loads(json.dumps(chat.messages)))
    later.run("still?")
    assert len(later.messages) == 6


def test_async_chat():
    async def go():
        chat = agent("1", "2")[0].chat()
        await chat.arun("a")
        await chat.astream("b").result()
        return [m["text"] for m in chat.messages]

    assert asyncio.run(go()) == ["a", "1", "b", "2"]


def test_long_conversations_are_shortened():
    old = []
    for i in range(20):
        old += [
            {"role": "user", "text": f"question {i} " + "x" * 200},
            {"role": "assistant", "text": "", "calls": [{"id": str(i), "name": "stock", "args": {}}]},
            {"role": "tool", "id": str(i), "name": "stock", "text": "y" * 2000},
            {"role": "assistant", "text": f"answer {i}"},
        ]
    # Trimming old tool results is enough.
    a, model = agent("fine", context_limit=12_000, tools=[stock])
    result = a.run("now?", history=old)
    assert size(model.requests[0].messages) < size(old) / 2
    assert "shortened old tool results" in result.trace()
    # Here it is not, so the model writes a summary first.
    a, model = agent("SUMMARY", "fine", context_limit=3_000, tools=[stock])
    a.run("now?", history=old)
    sent = model.requests[1].messages
    assert "SUMMARY" in sent[0]["text"]
    assert sent[-1]["text"] == "now?"
    assert sent[1]["role"] != "tool"


# -- several agents --------------------------------------------------------


def test_agents_can_hand_work_to_each_other():
    expert, _ = agent(call("stock", product="tea"), "3", tools=[stock], name="expert", description="Knows the stock.")
    boss, model = agent(call("expert", task="tea?"), "three", tools=[expert], name="boss")
    result = boss.run("?")
    assert model.requests[1].messages[-1]["text"] == "3"
    assert result.usage.output > 0
    record.flush()
    (top,) = record.list_runs()
    assert [r["name"] for r in record.get_run(top["id"])["runs"]] == ["expert"]
    with pytest.raises(SurefootError, match="name and a description"):
        agent("x", tools=[agent("y")[0]])


def test_stopping_the_outer_run_stops_the_inner_one():
    inner = Agent(model=Scripted(" ".join("a" * 2000), delay=0.1), name="inner", description="Slow.")
    outer, _ = agent(call("inner", task="go"), "never", tools=[inner])
    stream = outer.stream("?")
    pieces = 0
    for event in stream:
        if event.type == "text":
            pieces += 1
            stream.stop()
    assert stream.result().stopped
    assert pieces < 100


# -- limits and failures ---------------------------------------------------


def test_endless_runs_end():
    a, _ = agent(*[call("stock", product="tea")] * 5, tools=[stock], max_steps=3)
    with pytest.raises(LimitReached, match="max_steps"):
        a.run("?")


def test_a_budget_needs_and_uses_prices(project):
    with pytest.raises(SurefootError, match="needs the price"):
        Agent(model="gpt-x", max_cost=1)
    a, _ = agent(call("stock", product="tea"), call("stock", product="tea"), "x", tools=[stock], max_cost=0.5)
    engine_bill = engine.bill
    try:
        engine.bill = lambda *_, **__: (0.4, 0)
        with pytest.raises(LimitReached, match="max_cost"):
            a.run("?")
    finally:
        engine.bill = engine_bill


def test_retries_and_the_next_model():
    busy = ModelError("busy", retry=True)
    a, model = agent(busy, busy, "finally")
    assert a.run("?").text == "finally"
    assert len(model.requests) == 3
    dead = Scripted(ModelError("no such model"))
    backup = Scripted("from backup")
    result = Agent(model=[dead, backup]).run("?")
    assert result.text == "from backup"
    assert "next model" in result.trace()
    with pytest.raises(ModelError, match="no such model"):
        Agent(model=Scripted(ModelError("no such model"))).run("?")
    with pytest.raises(ModelError, match=r"busy \(Tried 6 times.*second model"):
        Agent(model=Scripted(*[ModelError("busy", retry=True) for _ in range(6)])).run("?")
    crowded = Scripted(*[busy] * 6)
    assert Agent(model=[crowded, Scripted("from backup")]).run("?").text == "from backup"
    assert len(crowded.requests) == 3  # with a second model there is no reason to wait long


def test_a_run_stays_with_the_model_that_works():
    busy = ModelError("busy")
    first = Scripted(busy, "first again")
    second = Scripted(call("stock", product="tea"), call("stock", product="tea"), busy)
    result = Agent(model=[first, second], tools=[stock]).run("?")
    assert result.text == "first again"  # after the second one failed too
    assert (len(first.requests), len(second.requests)) == (2, 3)


def test_a_slow_tool_times_out():
    @tool(effect="read", timeout=0.05)
    async def slow() -> None:
        """Slow."""
        await asyncio.sleep(1)

    a, model = agent(call("slow"), "ok", tools=[slow])
    a.run("?")
    assert "no answer within 0.05 seconds" in model.requests[1].messages[-1]["text"]


def test_huge_results_are_cut():
    @tool(effect="read")
    def huge() -> str:
        """Huge."""
        return "x" * 100_000

    a, model = agent(call("huge"), "ok", tools=[huge], context_limit=10**6)
    a.run("?")
    assert "[cut: 40000 more characters]" in model.requests[1].messages[-1]["text"]


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Agent(), "Which model"),
        (lambda: Agent(model="llama"), "Unknown model"),
        (lambda: Agent(model=3), "must be a name"),
        (lambda: Agent(model="claude-x", tools=[3]), "is not a tool"),
        (lambda: Agent(model="claude-x", tools=[stock, stock]), "Two tools"),
        (lambda: Agent(model="claude-x", approve="maybe"), "approve"),
        (lambda: Agent(model="claude-x", output=object), "cannot describe"),
        (lambda: agent("x")[0].run(3), "takes text"),
    ],
)
def test_mistakes_are_found_early(make, message):
    with pytest.raises(SurefootError, match=message):
        make()


def test_instructions_can_be_computed_and_copies_are_independent():
    a = Agent(lambda: "Today is Monday.", model=Scripted("x"))
    a.run("?")
    assert a.models[0].requests[0].instructions == "Today is Monday."
    b = a.copy(instructions="Other", max_steps=2)
    assert (b.instructions, b.max_steps, a.max_steps) == ("Other", 2, 20)
    assert "scripted" in repr(a)
