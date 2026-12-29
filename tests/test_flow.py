import asyncio
import threading
import time

import pytest

from surefoot import END, Agent, Flow, SurefootError, tool
from surefoot.errors import LimitReached
from surefoot.testing import Scripted, call


def test_steps_get_what_they_ask_for_and_run_together():
    together = threading.Barrier(2, timeout=20)  # nobody goes on before both are there

    def slow(value):
        def work(input):
            together.wait()
            return f"{input}{value}"

        return work

    flow = Flow().step("a", slow(1)).step("b", slow(2))
    flow.step("join", lambda a, b, state: [a, b, sorted(state)], after=["a", "b"])
    result = flow.run("x")
    assert result.output == ["x1", "x2", ["a", "b", "input"]]
    assert result.state["a"] == "x1"


def test_agents_as_steps():
    writer, short = Scripted("long text"), Scripted("short")
    flow = Flow("post").step("facts", lambda input: ["f1"]).step("write", Agent(model=writer), after="facts")
    flow.step("cut", Agent(model=short), after="write", prompt="Shorten for {input}: {write}")
    result = flow.run("kids")
    assert result.text == "short"
    assert writer.requests[0].messages[0]["text"] == '<input>\nkids\n</input>\n\n<facts>\n["f1"]\n</facts>'
    assert short.requests[0].messages[0]["text"] == "Shorten for kids: long text"
    assert "write ->" in result.trace()


def test_loops_end_through_a_branch():
    flow = Flow().step("count", lambda state: state.get("count", 0) + 1)
    flow.branch("count", lambda count: count >= 3, {True: END, False: "count"})
    assert flow.run(None).output == 3
    endless = Flow(max_steps=5).step("a", lambda: 1).branch("a", lambda: "a", ["a"])
    with pytest.raises(LimitReached, match="without ending"):
        endless.run(None)


@pytest.mark.parametrize(("way", "expected"), [("left", "L"), ("right", "R"), (["left", "right"], "LR"), (END, None)])
def test_a_join_does_not_wait_for_a_way_not_taken(way, expected):
    ran = []
    flow = Flow().step("start", lambda: None).step("left", lambda: "L").step("right", lambda: "R")
    flow.branch("start", lambda: way, ["left", "right", END])
    flow.step("join", lambda left, right: ran.append(1) or f"{left or ''}{right or ''}", after=["left", "right"])
    assert flow.run(None).output == expected
    assert len(ran) == (0 if way == END else 1)


def test_a_join_waits_for_a_longer_way():
    flow = Flow().step("quick", lambda: 1).step("one", lambda: time.sleep(0.05)).step("two", lambda: 2, after="one")
    flow.step("join", lambda quick, two: quick + two, after=["quick", "two"])
    result = flow.run(None)
    assert result.output == 3
    assert result.trace().count("join") == 1


def test_retry_timeout_and_errors():
    tries = []

    def shaky():
        tries.append(1)
        if len(tries) < 2:
            raise ValueError("first")
        return "ok"

    assert Flow().step("a", shaky, retry=1).run(None).output == "ok"

    async def slow():
        await asyncio.sleep(1)

    with pytest.raises(TimeoutError, match=r"'a' took longer than 0\.05"):
        Flow().step("a", slow, timeout=0.05).run(None)
    with pytest.raises(ValueError, match="boom"):
        Flow().step("a", slow).step("b", lambda: (_ for _ in ()).throw(ValueError("boom"))).run(None)


def test_nested_flows_stream_and_stop():
    inner = Flow().step("talk", Agent(model=Scripted("a b c d e f g h", delay=0.05)))
    outer = (
        Flow().step("pre", lambda input: input).step("inner", inner, after="pre").step("post", lambda: 1, after="inner")
    )
    stream = outer.stream("x")
    seen = []
    for event in stream:
        seen.append((event.type, event.name))
        if event.type == "text":
            stream.stop()
    result = stream.result()
    assert result.stopped
    assert ("step_start", "talk") in seen
    assert ("step_start", "post") not in seen


def test_a_flow_can_be_drawn():
    flow = Flow().step("a", lambda: 1).step("b", Agent(model=Scripted()), after="a").step("c", lambda: 1)
    flow.branch("b", lambda b: b, {"again": "a", "done": END}).branch("c", lambda: END, [END])
    drawn = flow.mermaid()
    for line in ("start([input]) --> a", "a --> b", "b[[b]]", "b -.->|again| a", "b -.->|done| finish([end])"):
        assert line in drawn


def nothing():
    pass


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Flow(), "no steps"),
        (lambda: Flow().step("a", nothing).step("a", nothing), "already is"),
        (lambda: Flow().step("input", nothing), "cannot be a step name"),
        (lambda: Flow().step("a", 3), "needs a function"),
        (lambda: Flow().step("a", nothing, prompt="x"), "only works with an agent"),
        (lambda: Flow().step("a", nothing, after="b"), "does not exist"),
        (lambda: Flow().step("a", lambda b: b), "asks for 'b'"),
        (lambda: Flow().step("a", nothing, after="b").step("b", nothing, after="a"), "nothing can start"),
        (
            lambda: Flow().step("s", nothing).step("a", nothing, after="b").step("b", nothing, after="a"),
            "Nothing leads",
        ),
        (lambda: Flow().step("a", nothing).branch("x", nothing, []), "branch after 'x'"),
        (lambda: Flow().step("a", nothing).branch("a", nothing, ["y"]), "can go to 'y'"),
        (lambda: Flow().step("a", nothing).branch("a", nothing, []).branch("a", nothing, []), "already has"),
        (lambda: Flow().step("a", nothing).branch("a", lambda: "z", [END]), "returned 'z'"),
        (lambda: Flow().step("a", Agent(model=Scripted()), prompt="{later}"), "has no value"),
    ],
)
def test_mistakes_are_explained(make, message):
    with pytest.raises(SurefootError, match=message):
        make().run("x")


def test_async_and_tools_inside():
    @tool(effect="read")
    def one() -> int:
        """One."""
        return 1

    async def go():
        flow = Flow().step("a", Agent(model=Scripted(call("one"), "done"), tools=[one]))
        stream = flow.astream("x")
        kinds = [e.type async for e in stream]
        return kinds, (await stream.result()).output

    kinds, output = asyncio.run(go())
    assert output == "done"
    assert kinds[0] == "step_start"
    assert "tool_end" in kinds
