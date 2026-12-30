"""Use tools that were made for LangChain."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Iterable
from functools import partial
from typing import Any

from .errors import SurefootError
from .outside import Offer, Source, plain_name
from .schema import to_text


def from_langchain(
    *tools: Any,
    name: str = "",
    read: Iterable[str] = (),
    only: Iterable[str] | None = None,
    timeout: float = 60,
    trusted: bool = False,
) -> Source:
    """LangChain tools, for ``Agent(tools=[from_langchain(search, calculator)])``.

    Args:
        tools: LangChain tools, or lists of them.
        name: A short name that goes in front of every tool name.
        read: Tools that only look things up. All others ask before they run.
        only: Use just these tools.
        timeout: Seconds for one call.
        trusted: Nobody outside can write what they return. See ``Agent(outside=...)``.
    """
    flat = [t for given in tools for t in (given if isinstance(given, list | tuple) else [given])]
    for one in flat:
        if not hasattr(one, "ainvoke") or not hasattr(one, "tool_call_schema"):
            raise SurefootError(f"{one!r} is not a LangChain tool.")
    made = LangChain(flat, name, only, read, timeout)
    made.trusted = trusted
    return made


class LangChain(Source):
    def __init__(
        self, tools: list[Any], name: str, only: Iterable[str] | None, read: Iterable[str], timeout: float
    ) -> None:
        self.given = tools
        super().__init__("langchain", name, only, read, timeout)

    async def offers(self) -> list[Offer]:
        return [Offer(plain_name(t.name), t.description, _schema(t), partial(_call, t)) for t in self.given]


def _schema(tool: Any) -> dict[str, Any]:
    kind = tool.tool_call_schema
    if not isinstance(kind, dict):
        kind = kind.model_json_schema() if hasattr(kind, "model_json_schema") else kind.schema()
    return {"type": "object", "properties": {}} | {k: v for k, v in kind.items() if k not in ("title", "description")}


async def _call(tool: Any, arguments: dict[str, Any]) -> str:
    if getattr(tool, "coroutine", None):
        return to_text(await tool.ainvoke(arguments))
    run = partial(contextvars.copy_context().run, tool.invoke, arguments)
    return to_text(await asyncio.to_thread(run))
