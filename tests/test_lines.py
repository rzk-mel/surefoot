import asyncio
import json

import httpx
import pytest

from surefoot.lines import lines_of


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_only_line_ends_end_a_line(size):
    said = json.dumps({"text": "a\u2028b\x85c\u2029é"}, ensure_ascii=False)
    raw = f"data: {said}\r\n\r\ndata: 2\n\rdata: 3\r\n\nlast".encode()

    async def pieces():
        for n in range(0, len(raw), size):
            yield raw[n : n + size]

    async def read():
        return [line async for line in lines_of(httpx.Response(200, content=pieces()))]

    assert [x for x in asyncio.run(read()) if x] == [f"data: {said}", "data: 2", "data: 3", "last"]


def test_long_lines_do_not_get_slow():
    async def pieces():
        for _ in range(20_000):
            yield b"x" * 100

    async def read():
        return [len(line) async for line in lines_of(httpx.Response(200, content=pieces()))]

    assert asyncio.run(read()) == [2_000_000]
