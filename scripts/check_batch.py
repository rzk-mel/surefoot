"""Try bulk(batch=True) with a real provider: python scripts/check_batch.py gemini-3.1-flash-lite

It asks three small questions, each with a tool, so there are two batches. It can take from a minute to a day. If you
stop it, the same command goes on.
"""

import sys
from pathlib import Path

from surefoot import Agent, tool


@tool(effect="read")
def price(item: str) -> int:
    """The price of an item in the shop."""
    return {"tea": 41, "coffee": 73, "juice": 58}[item.lower()]


file = Path("batch-check.jsonl")
agent = Agent("Look up every price with the tool. Answer with the number only.", model=sys.argv[1], tools=[price])
result = agent.bulk(["tea", "coffee", "juice"], prompt="What does {} cost?", batch=True, save=file, progress=True)
for item in result:
    print(item.input, "->", item.output or item.error)
file.unlink()
sys.exit(not all(n in str(o) for n, o in zip(("41", "73", "58"), result.outputs, strict=True)))
