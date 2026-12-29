"""Check surefoot against a real model. Costs a few cents at most.

Free keys allow only a few requests per minute, so it can pause for up to a minute.

export ANTHROPIC_API_KEY=...
python scripts/live_check.py claude-sonnet-5-6
"""

import sys
from dataclasses import dataclass

from surefoot import Agent, SurefootError, record, tool


@tool(effect="read")
def stock(product: str) -> int:
    """How many items of a product are left."""
    return {"coffee": 12, "tea": 3}[product.lower()]


@dataclass
class Answer:
    product: str
    left: int


@record.on_event
def waiting(event: dict) -> None:
    if event["kind"] == "retry":
        print(f"      waiting for the model: {event['data'].get('action', '')}")


def main(model: str) -> None:
    agent = Agent("Use the tools. Answer in one short sentence.", model=model, tools=[stock])

    pieces = [e.text for e in agent.stream("Count from 1 to 5.") if e.type == "text"]
    check("streaming", len(pieces) > 0, f"{len(pieces)} pieces")

    result = agent.run("How much coffee and how much tea is left?")
    used = [m for m in result.messages if m["role"] == "tool"]
    check("tools", "12" in result.text and "3" in result.text and len(used) == 2, result.text)

    chat = agent.chat()
    chat.run("My name is Rara. How much tea is left?")
    check("conversation after a tool", "rara" in chat.run("What is my name?").text.lower())

    typed = agent.copy(output=Answer).run("How much tea is left?")
    check("structured answer with tools", typed.output.left == 3, repr(typed.output))

    check("token counts", result.usage.input > 0 and result.usage.output > 0, str(result.usage))
    print(f"cost of the tool run: {'unknown' if result.cost is None else f'${result.cost:.5f}'}")
    print(result.trace())


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'}  {name}  {detail}")


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "claude-sonnet-5-6")
    except SurefootError as error:
        sys.exit(f"stopped  {error}")
