"""The same agent with LangChain, LangGraph and Langfuse. Compare with same_agent_surefoot.py."""

import os
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel

os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "pk")  # also needs an account or a self-hosted server
os.environ.setdefault("LANGFUSE_SECRET_KEY", "sk")


@tool
def find_order(id: str) -> dict:
    """Look up an order."""
    return {"id": id, "status": "lost", "price": 18}


@tool
def refund(id: str, amount: int) -> str:
    """Pay money back."""
    return f"refunded {amount} for {id}"


class Check(BaseModel):
    ok: bool
    reason: str


class State(MessagesState):
    draft: str
    check: Check


def build(chat_model, check_model):
    support = create_agent(
        chat_model,
        tools=[find_order, refund],
        system_prompt="Help customers. Look up the order first.",
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"refund": True, "find_order": False})],
    )
    checker = check_model.with_structured_output(Check)

    def answer(state: State) -> dict:
        result = support.invoke({"messages": state["messages"]})
        return {"messages": result["messages"][len(state["messages"]) :], "draft": result["messages"][-1].text}

    def check(state: State) -> dict:
        return {"check": checker.invoke(f"Is this polite and complete? {state['draft']}")}

    def route(state: State) -> Literal["answer", "__end__"]:
        return END if state["check"].ok else "answer"

    graph = StateGraph(State)
    graph.add_node("answer", answer)
    graph.add_node("check", check)
    graph.add_edge(START, "answer")
    graph.add_edge("answer", "check")
    graph.add_conditional_edges("check", route)
    return graph.compile(checkpointer=InMemorySaver())


def ask(app, text: str, thread: str) -> str:
    config = {"configurable": {"thread_id": thread}, "callbacks": [CallbackHandler()]}
    result = app.invoke({"messages": [{"role": "user", "content": text}]}, config)
    while pending := result.get("__interrupt__"):
        decisions = []
        for action in pending[0].value["action_requests"]:
            yes = input(f"Allow {action['name']}({action['args']})? ") == "y"
            decisions.append({"type": "approve"} if yes else {"type": "reject"})
        result = app.invoke(Command(resume={"decisions": decisions}), config)
    return result["draft"]
