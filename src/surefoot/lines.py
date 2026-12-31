"""Read a stream line by line."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import httpx

_END = re.compile("\r\n|\n|\r")


async def lines_of(response: httpx.Response) -> AsyncIterator[str]:
    """Like ``aiter_lines`` of httpx, but that one also ends lines at letters such as U+2028 inside of a text."""
    parts: list[str] = []  # joined only when a line ends, because one can be megabytes long
    returned = False
    async for piece in response.aiter_text():
        if returned:  # the \n of a \r\n may come in the next piece
            piece = piece.removeprefix("\n")
            returned = False
        if not piece:
            continue
        returned = piece.endswith("\r")
        first, *rest = _END.split(piece)
        parts.append(first)
        for line in rest:
            yield "".join(parts)
            parts = [line]
    if any(parts):
        yield "".join(parts)
