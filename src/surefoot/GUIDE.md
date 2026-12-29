# surefoot guide for coding agents

Read this before you write surefoot code. Everything here works in version 0.1. Do not invent other parameters.

## Agent

```python
from surefoot import Agent, tool


@tool(effect="read")
def find_order(id: str) -> dict:
    """Look up an order by its number."""  # the model reads this
    return {"id": id, "status": "sent"}


agent = Agent("You help customers.", model="claude-sonnet-5-6", tools=[find_order])
result = agent.run("Where is A12?")
result.text, result.output, result.cost, result.saved, result.usage, result.seconds, result.messages
print(result.trace())
```

`Agent(instructions, *, model, tools, output, name, description, approve, max_steps, max_cost, context_limit, options)`

- `model`: `claude-...`, `gpt-...`, `gemini-...`, `ollama/<name>`, a list to fall back on, or
  `OpenAICompatible(name, base_url, key="NAME_OF_ENV_VARIABLE")`. Without it, `surefoot.toml` or `SUREFOOT_MODEL` decides.
- `output`: a dataclass, TypedDict, pydantic model, or a type like `int` or `list[str]`. `result.output` has that type.
- `options`: extra fields for the provider's API, unchanged.
- `instructions` may be a function. It is called at the start of each run.

## Tools

- Every parameter needs a type hint. Describe parameters in an `Args:` section or with `Annotated[str, "text"]`.
- `effect="read"`: only looks things up. Runs without asking, and several run at the same time.
- `effect="write"`: changes something. Asks a person first.
- No effect given: treated like write. Always declare it.
- `@tool(ask=False)`: changes something but never asks. Only if the user wants that.
- `timeout=10`: seconds. Tools may be `async def`.
- Raise an exception for a failure. The model gets the message and can react.
- A tool that pays for something other than tokens says so with `used(what, quantity, unit, price)`, see below.
- An agent with `name` and `description` can be put into `tools=[...]` of another agent.

Who answers the question: `approve="ask"` (terminal, or a button in `surefoot dev`), `approve="auto"` (always yes), or a
function `def approve(ask): ...` that gets `ask.tool` and `ask.arguments` and returns `True`, `False`, `"always"`, or
a text with the reason for no. A server or a script without a terminal needs `"auto"` or a function.

### Costs that are not tokens

Images, sound, speech and searches are paid by the image, second, character or call. Count them inside the tool:

```python
from surefoot import tool, used


@tool(effect="read")
def transcribe(file: str) -> str:
    """Write down what is said in a recording."""
    text, seconds = speech_to_text(file)
    used("gpt-transcribe", seconds, "second")
    return text
```

- The amount is part of `result.cost`, `max_cost` and the record. Totals are in `result.usage.units`, here `{"second": 90}`.
- surefoot knows the list prices of common image, video, speech and search services. `surefoot prices` prints the names
  and units to use, `surefoot prices flux` only some.
- For anything else, or your own terms: `price=0.03` in dollars for one unit, or `[prices."my-model"]` with
  `minute = 0.006` in `surefoot.toml`.
- Minutes and hours are counted in seconds. Image prices often depend on the size, so the unit is for example `2k image`.
  FLUX bills by `megapixel`: call `used()` once for each image. 1024 x 1024 is one megapixel.
- With no price at all, the cost of the run is unknown, and a run with `max_cost` stops. Use `price=0` for free things.

## Ways to run

```python
agent.run(text)  # wait for the end
stream = agent.stream(text)  # events while it runs
for event in stream:
    if event.type == "text":
        print(event.text, end="")
result = stream.result()
stream.stop()
stream.say("In French, please")  # from another thread or inside the loop

chat = agent.chat()
chat.run("Hi")
chat.run("And now?")  # remembers
agent.bulk(["a", "b"], parallel=20)  # many at once: .outputs, .failed, .cost
agent.bulk("in.csv", prompt="Classify: {review}", save="out.jsonl", max_cost=5)  # repeat the call to continue
```

In async code: `await agent.arun(text)`, `agent.astream(text)` with `async for`, `await stream.result()`.
Never call `run()` inside `async def`.

Event types: `text`, `tool_start`, `tool_end`, `ask`, `say`, `shrink`, `retry`, `step_start`, `step_end`, `done`.

## Flow

Use a flow only when you must fix the order yourself. Otherwise give one agent several tools.

```python
from surefoot import END, Flow

flow = Flow("article")
flow.step("facts", collect)  # def collect(input): ...
flow.step("write", writer, after="facts")  # an Agent gets the input and the earlier outputs
flow.step("check", checker, after="write", prompt="Check this: {write}")
flow.branch("check", lambda check: check.ok, {True: END, False: "write"})
result = flow.run("coffee")
result.output, result.state["write"]
```

- A step function gets values by parameter name: `input`, `state`, or the name of any step.
- Steps that do not wait for each other run at the same time. `after=["a", "b"]` waits for both.
- `step(..., retry=2, timeout=30)`. `flow.mermaid()` draws the flow.
- `run`, `arun`, `stream`, `astream` and `bulk` work like on an agent.

## Tests

Never call a real model in tests.

```python
from surefoot.testing import Scripted, call


def test_agent():
    model = Scripted(call("find_order", id="A12"), "It was sent.")  # one answer per turn
    result = agent.copy(model=model).run("Where is A12?")
    assert result.text == "It was sent."
    assert "sent" in model.requests[1].messages[-1]["text"]  # what the tool returned
```

For structured answers, script a dict: `Scripted({"ok": True, "reason": "x"})`.

## Settings, record and commands

`surefoot.toml` has `[default]` and one section per environment, chosen with `SUREFOOT_ENV`. Keys: `model`, `max_steps`,
`max_cost`, `context_limit`, `record` (`full`, `metadata`, `off`), `path`. Prices in dollars per million tokens go under
`[prices."model-name"]` with `input`, `output`, and optionally `cached`, `cache_write`, `cache_write_long`. Prices of
other units go there too, in dollars for one unit. API keys stay in environment variables.

Every run is stored in `.surefoot/runs.db`. `surefoot dev` shows it, `surefoot runs` and `surefoot show <id>` print it.
