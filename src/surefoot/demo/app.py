"""A small shop assistant that works without a key. Its model follows a script."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from surefoot import Agent, tool
from surefoot.models import Request
from surefoot.testing import Scripted, call

ORDERS = {"A12": ("coffee beans", "in transit", 18), "B07": ("tea pot", "delivered", 42)}


@tool(effect="read")
def find_order(id: str) -> dict[str, Any]:
    """Look up an order by its number."""
    time.sleep(0.4)
    if id not in ORDERS:
        raise ValueError(f"no order {id}")
    item, status, price = ORDERS[id]
    return {"id": id, "item": item, "status": status, "price": price}


@tool(effect="write")
def refund(id: str, amount: int) -> str:
    """Pay money back to the customer."""
    time.sleep(0.4)
    return f"refunded ${amount} for {id}"


class _Demo(Scripted):
    """Reacts to a few words instead of following a fixed list."""

    name = "demo"

    async def stream(self, request: Request) -> Any:
        self.answers = [_answer(request)] * (len(self.requests) + 1)
        async for item in super().stream(request):
            yield item


def _answer(request: Request) -> Any:
    last = request.messages[-1]
    said = next(m["text"] for m in reversed(request.messages) if m["role"] == "user")
    if last["role"] == "tool":
        if last["error"]:
            return f"That did not work: {last['text']}"
        if last["name"] == "refund":
            return f"Done, I {last['text']}. The money arrives in 3 to 5 days."
        if "refund" in said.lower():
            order = re.search(r"[AB]\d\d", said, re.I)
            code = order[0].upper() if order else "A12"
            return call("refund", id=code, amount=ORDERS[code][2]) if code in ORDERS else "I cannot find that order."
        order = json.loads(last["text"])
        return f"Order {order['id']} ({order['item']}, ${order['price']}) is {order['status']}."
    if order := re.search(r"\b[a-z]\d\d\b", said, re.I):
        return call("find_order", id=order[0].upper())
    return (
        "I am a demo without a real model, so I only know orders A12 and B07. "
        'Try "Where is order A12?" or "Refund order B07".'
    )


shop = Agent(
    "You help customers of a small shop. Look up the order before you answer.",
    model=_Demo(delay=0.03),
    tools=[find_order, refund],
    name="shop",
    description="Answers questions about orders.",
)
