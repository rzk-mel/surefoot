"""A program that uses batches and can be killed: python batching.py KIND URL COUNT [when]"""

import os
import sys

from provider import model_at

from surefoot import Agent, batches, tool


class There:
    url = sys.argv[2]

    def base(self, kind):
        return self.url + {"gemini": "/v1beta/openai"}.get(kind, "/v1")


@tool(effect="read")
def look(what: str) -> str:
    """Look something up."""
    return f"found {what}"


def die_at(name, after):
    old = getattr(batches.Batches, name)

    def new(self, *args):
        if not after:
            os._exit(9)
        made = old(self, *args)
        os._exit(9)
        return made

    setattr(batches.Batches, name, new)


kind, count, when = sys.argv[1], int(sys.argv[3]), (sys.argv[4:] or [""])[0]
batches._LOOK, batches._LOST, batches._CALM = (0.05, 0.1), 0.3, 0.1
if when:
    name, _, after = when.partition("+")
    die_at(name, bool(after))
agent = Agent(model=model_at(There(), kind), tools=[look], name="b", durable=os.environ.get("DURABLE") == "1")
result = agent.bulk([f"q{n}" for n in range(count)], batch=True, save="out.jsonl", progress=False)
print([i.error for i in result if not i.ok][:3], flush=True)
assert result.outputs == [f"<found q{n}>" for n in range(count)], result.outputs[:3]
