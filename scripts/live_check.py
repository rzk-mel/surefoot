"""Check surefoot against a real model. Costs a few cents at most.

Free keys allow only a few requests per minute, so it can pause for up to a minute.

export ANTHROPIC_API_KEY=...
python scripts/live_check.py claude-sonnet-5-6
python scripts/live_check.py gemini-3.8-flash gemini-3.6-flash     # the second one if the first one is busy
"""

import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from surefoot import MCP, Agent, SurefootError, from_openapi, record, tool

failed: list[str] = []
SERVED = '''
from surefoot import tool, Agent
from surefoot.testing import Scripted

@tool(effect="read")
def opening_hours(day: str) -> str:
    """When the shop is open on a day of the week."""
    return "from 07:15 to 16:45"

unused = Agent(model=Scripted("x"), description="Not needed.")
'''
SPEC = {
    "openapi": "3.1.0",
    "info": {"title": "Shop"},
    "paths": {
        "/prices/{product}": {
            "get": {
                "operationId": "get_price",
                "summary": "The price of a product.",
                "parameters": [{"name": "product", "in": "path", "required": True, "schema": {"type": "string"}}],
            }
        }
    },
}


@tool(effect="read")
def stock(product: str) -> int:
    """How many items of a product are left."""
    return {"coffee": 12, "tea": 3}[product.lower()]


@dataclass
class Answer:
    product: str
    left: int


@record.on_event
def waiting(event: dict[str, Any]) -> None:
    if event["kind"] == "retry":
        print(f"      waiting for the model: {event['data'].get('action', '')}", flush=True)


def check(name: str, work: Callable[[], tuple[bool, str]]) -> None:
    """One check. The others still run if it fails."""
    try:
        ok, detail = work()
    except SurefootError as error:
        ok, detail = False, str(error)
    if not ok:
        failed.append(name)
    print(f"{'ok  ' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def main(models: list[str]) -> None:
    agent = Agent("Use the tools. Answer in one short sentence.", model=models, tools=[stock])

    def streaming() -> tuple[bool, str]:
        pieces = [e.text for e in agent.stream("Count from 1 to 5.") if e.type == "text"]
        return len(pieces) > 0, f"{len(pieces)} pieces"

    def tools() -> tuple[bool, str]:
        result = agent.run("How much coffee and how much tea is left?")
        used = [m for m in result.messages if m["role"] == "tool"]
        counted = result.usage.input > 0 and result.usage.output > 0
        cost = "unknown" if result.cost is None else f"${result.cost:.5f}"
        detail = f"{result.text.strip()} ({result.usage.input} tokens in, {result.usage.output} out, cost {cost})"
        return "12" in result.text and "3" in result.text and len(used) == 2 and counted, detail

    def conversation() -> tuple[bool, str]:
        chat = agent.chat()
        chat.run("My name is Rara. How much tea is left?")
        return "rara" in chat.run("What is my name?").text.lower(), ""

    def structured() -> tuple[bool, str]:
        typed = agent.copy(output=Answer).run("How much tea is left?")
        return typed.output.left == 3, repr(typed.output)

    def mcp() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            file = Path(folder) / "app.py"
            file.write_text(SERVED, "utf-8")
            command = [sys.executable, "-m", "surefoot", "serve", str(file), "--mcp", "--tools"]
            shop = MCP(command, name="shop", only=["opening_hours"], read=["opening_hours"])
            result = agent.copy(tools=[shop]).run("When does the shop open on Monday?")
            shop.close()
        return "7:15" in result.text, result.text.strip()

    def web_api() -> tuple[bool, str]:
        class Shop(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_GET(self) -> None:
                body = b'{"price": 4.35, "currency": "USD"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = HTTPServer(("127.0.0.1", 0), Shop)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        api = from_openapi(SPEC, base_url=f"http://127.0.0.1:{server.server_port}", read=["GET"])
        result = agent.copy(tools=[api]).run("What does coffee cost?")
        server.shutdown()
        server.server_close()
        return "4.35" in result.text or "4,35" in result.text, result.text.strip()

    check("streaming", streaming)
    check("tools, tokens and cost", tools)
    check("conversation after a tool", conversation)
    check("structured answer with tools", structured)
    check("tool of an MCP server", mcp)
    check("tool of a web API", web_api)
    print(f"\n{len(failed)} of 6 failed: {', '.join(failed)}" if failed else "\nEverything works.")


if __name__ == "__main__":
    main(sys.argv[1:] or ["claude-sonnet-5-6"])
    sys.exit(bool(failed))
