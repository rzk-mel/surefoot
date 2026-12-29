"""An agent with two tools, permission for one of them, a check, a loop and traces."""

from dataclasses import dataclass

from surefoot import END, Agent, Flow, tool


@tool(effect="read")
def find_order(id: str) -> dict:
    """Look up an order."""
    return {"id": id, "status": "lost", "price": 18}


@tool(effect="write")
def refund(id: str, amount: int) -> str:
    """Pay money back."""
    return f"refunded {amount} for {id}"


@dataclass
class Check:
    ok: bool
    reason: str


def build(chat_model, check_model):
    support = Agent("Help customers. Look up the order first.", model=chat_model, tools=[find_order, refund])
    checker = Agent("Is this polite and complete?", model=check_model, output=Check)
    flow = Flow("support").step("answer", support).step("check", checker, after="answer")
    return flow.branch("check", lambda check: check.ok, {True: END, False: "answer"})


def ask(app, text: str) -> str:
    return app.run(text).state["answer"]
