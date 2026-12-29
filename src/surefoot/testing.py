"""Test agents without a real model, without a key and without cost."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

from .models.base import Model, Reply, Request, Usage
from .schema import to_text


def call(name: str, /, **arguments: Any) -> dict[str, Any]:
    """Let the scripted model call a tool."""
    return {"name": name, "args": arguments}


class Scripted(Model):
    """A model that gives prepared answers, one per turn.

    An answer is a text, a ``call(...)``, a list of calls, any value for a
    structured answer, an exception to raise, or a function that gets the
    request and returns one of these.
    """

    name = "scripted"

    def __init__(self, *answers: Any, delay: float = 0) -> None:
        self.answers, self.delay = list(answers), delay
        self.requests: list[Request] = []

    async def stream(self, request: Request) -> AsyncIterator[str | Reply]:
        turn = len(self.requests)
        self.requests.append(request)
        if turn >= len(self.answers):
            raise AssertionError(
                f"The script has {len(self.answers)} answers, but the model was asked {turn + 1} times."
            )
        answer = self.answers[turn]
        if callable(answer) and not isinstance(answer, type):
            answer = answer(request)
        if isinstance(answer, BaseException):
            raise answer
        calls = answer if _is_calls(answer) else [answer] if _is_calls([answer]) else []
        text = "" if calls else to_text(answer)
        for piece in re.findall(r"\s*\S+", text):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield piece
        made = [{"id": f"call_{turn}_{i}", **c} for i, c in enumerate(calls)]
        read = sum(len(m["text"]) for m in request.messages) // 4 + len(request.instructions) // 4
        yield Reply(text, made, Usage(read, len(text) // 4))


def _is_calls(answer: Any) -> bool:
    return (
        isinstance(answer, list)
        and bool(answer)
        and all(isinstance(a, dict) and set(a) == {"name", "args"} for a in answer)
    )


Answer = Callable[[Request], Any]
