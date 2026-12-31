"""A program for test_api.py: python serving.py PORT [durable]. It writes down what it does in log.txt."""

import sys
import time
from pathlib import Path

from surefoot import API, Agent, call_id, tool
from surefoot.api import serve
from surefoot.testing import Scripted, call


def log(text):
    with Path("log.txt").open("a", encoding="utf-8") as file:
        file.write(text + "\n")


@tool(ask=False)
def pay(to: str) -> str:
    """Pay somebody."""
    log(f"begin {to}")
    while not Path("go.txt").exists():
        time.sleep(0.01)
    log(f"pay {to} {call_id()}")
    return "paid"


def answer(request):
    asked = [m for m in request.messages if m["role"] == "user"]
    if request.messages[-1]["role"] == "tool":
        return f"answer {len(asked)}"
    return call("pay", to=asked[-1]["text"]) if "pay" in asked[-1]["text"] else f"answer {len(asked)}"


payer = Agent(name="payer", tools=[pay], model=Scripted(*[answer] * 50))  # the API itself keeps it
api = API(payer, public=True, work=True)

if __name__ == "__main__":
    serve(api, "127.0.0.1", int(sys.argv[1]))
