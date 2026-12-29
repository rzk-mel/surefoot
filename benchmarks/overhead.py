"""Time that a framework adds to a run. The model answers at once, so everything measured is overhead.

    python benchmarks/overhead.py surefoot
    python benchmarks/overhead.py langgraph     # needs langchain and langgraph

Every run asks the model, calls one tool, and asks the model again.
"""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

RUNS = 500


def surefoot():
    from surefoot import Agent, tool
    from surefoot.testing import Scripted, call

    @tool(effect="read")
    def stock(product: str) -> int:
        """Items left."""
        return 12

    script = Scripted(*[call("stock", product="tea"), "12 left"] * (RUNS + 50))
    agent = Agent("Help.", model=script, tools=[stock])
    return lambda: agent.run("tea?").text


def langgraph():
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    @tool
    def stock(product: str) -> int:
        """Items left."""
        return 12

    class Fake(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    def script():
        while True:
            yield AIMessage("", tool_calls=[{"name": "stock", "args": {"product": "tea"}, "id": "1"}])
            yield AIMessage("12 left")

    agent = create_agent(Fake(messages=script()), tools=[stock], system_prompt="Help.")
    return lambda: agent.invoke({"messages": [{"role": "user", "content": "tea?"}]})["messages"][-1].text


def measure(name):
    os.chdir(tempfile.mkdtemp())
    run = globals()[name]()
    for _ in range(50):
        assert run() == "12 left"
    times = []
    for _ in range(RUNS):
        started = time.perf_counter()
        run()
        times.append((time.perf_counter() - started) * 1000)
    times.sort()
    return {"median_ms": round(statistics.median(times), 3), "p95_ms": round(times[int(RUNS * 0.95)], 3)}


def import_time(code):
    """Best of 7 new processes, without the start of Python itself."""

    def best(c):
        times = []
        for _ in range(7):
            started = time.perf_counter()
            subprocess.run([sys.executable, "-c", c], check=True)
            times.append(time.perf_counter() - started)
        return min(times)

    return round((best(code) - best("pass")) * 1000)


if __name__ == "__main__":
    which = sys.argv[1]
    code = {
        "surefoot": "from surefoot import Agent, Flow, tool",
        "langgraph": "from langchain.agents import create_agent; from langgraph.graph import StateGraph",
    }[which]
    print(json.dumps({"framework": which, "import_ms": import_time(code), **measure(which)}))
