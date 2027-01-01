# surefoot

[![CI](https://github.com/rzk-mel/surefoot/actions/workflows/ci.yml/badge.svg)](https://github.com/rzk-mel/surefoot/actions/workflows/ci.yml)

Build, run, watch and test AI agents in one light Python framework.

```python
from surefoot import Agent, tool


@tool(effect="read")
def stock(product: str) -> int:
    """How many items are left."""
    return 12


agent = Agent(model="claude-sonnet-5-6", tools=[stock])
print(agent.run("Is there any coffee left?"))
```

Then run `surefoot dev` to talk to it in your browser and see every step, its time and its cost. No account, no server,
no tracing code.

![The dev page: runs on the left, a conversation in the middle, and the steps of the run on the right](docs/dev.png)

## Try it

You need Python 3.11 or newer.

```bash
pip install git+https://github.com/rzk-mel/surefoot
surefoot demo          # a small shop assistant, no key needed
```

Start your own:

```bash
surefoot new myagent && cd myagent
export ANTHROPIC_API_KEY=...      # or another provider, see below
surefoot dev
```

## What is inside

| You need | You write |
| --- | --- |
| An agent with tools | `Agent(tools=[...])` and `@tool` |
| Claude, GPT, Gemini, or a local model | `model="claude-..."`, `"gpt-..."`, `"gemini-..."`, `"ollama/..."` |
| Another service | `"mistral/..."`, `"deepseek/..."`, `"xai/..."`, `"moonshot/..."`, `"zai/..."`, `"groq/..."`, `"cerebras/..."`, `"together/..."`, `"fireworks/..."`, `"huggingface/..."`, `"openrouter/..."` |
| Amazon Bedrock, Microsoft Foundry and Azure OpenAI | `"bedrock/..."`, `"azure/..."`, with a key or your login there |
| Settings for one model of several | `Agent(model=[Use("claude-...", thinking={...}), Use("gpt-...", reasoning={...})])` |
| Any other server that speaks the format of OpenAI | `OpenAICompatible("name", "https://...", key="NAME_OF_THE_VARIABLE")` |
| A second model if the first one fails | `model=["claude-...", "gpt-..."]` |
| Answers with a fixed form | `Agent(output=MyDataclass)` |
| Text while it is written | `for event in agent.stream(text)` |
| To stop or correct a running agent | `stream.stop()`, `stream.say("In French, please")` |
| A conversation | `agent.chat()` |
| Pictures and flowcharts in documents | `agent.run("Explain the process", files=["leave.docx"])` |
| Your own code for pictures and files | `Agent(read_images=my_function, readers={".vsdx": read_visio})` |
| Thousands of inputs | `agent.bulk("in.csv", prompt="Classify: {text}", save="out.jsonl")` |
| The same for half the price, if it can wait | `agent.bulk(..., save="out.jsonl", batch=True)` |
| To go on after a crash, without doing anything twice | `Agent(name="payer", durable=True)` and `agent.resume_all()` |
| Work for later, tried again if it fails | `agent.later("Write the report", delay="2h")` and `surefoot work app.py` |
| Every morning at 8 | `agent.every("mon-fri 08:00", "Report", zone="Asia/Jakarta")` |
| To react when Stripe, GitHub, Midtrans or others report something | `agent.on("stripe", "Thank {data[object][customer_email]}", secret="STRIPE_SECRET", trust=True)` |
| To tell your own app how jobs end | `agent.tell("https://shop.example/told", secret="SHOP_SECRET")` |
| A chat on your website | `agent.widget(["https://shop.example"])`, and one line in the page |
| A bot in Telegram | `agent.telegram("TELEGRAM_TOKEN")` and `surefoot work app.py` |
| An app in Slack | `agent.slack()`, then `surefoot slack app.py` says how to make it |
| A number in WhatsApp, not yet tried with the real WhatsApp | `agent.whatsapp()`, then `surefoot whatsapp app.py` says how to connect it |
| Voice messages and recordings | nothing to do with Gemini, OpenAI, Groq and Mistral, otherwise `Agent(hear="gpt-transcribe")` |
| People who take over a conversation | `agent.handover(["budi"])`, at `/desk` |
| Agents behind an address, for an app or website | `surefoot serve app.py` |
| To use them from Python, a website or Node | `Client("https://...", key)`, and `surefoot client` for JavaScript |
| Containers with a server, workers and Postgres | `surefoot docker app.py`, with HTTPS: `--domain agents.example.com` |
| A chat that goes on in another program | `agent.chat(user="ani", id="1")` |
| To run on several servers or in the cloud | `SUREFOOT_DATABASE=postgresql://...` |
| Async code, such as FastAPI | `await agent.arun(...)`, `agent.astream(...)`, `await agent.abulk(...)` |
| Costs of images, sound or searches in the total | `used("flux-2-pro", 1, "megapixel")` inside a tool |
| Tools of an MCP server | `Agent(tools=[MCP("https://...")])`, or `MCP("npx -y some-server")` |
| Tools from a web API or from LangChain | `from_openapi("api.yaml")`, `from_langchain(tool)` |
| Your agent inside Claude Code or another program | `surefoot serve app.py --mcp` |
| Your own order of steps, with branches and loops | `Flow()` |
| Answers from your documents | `Agent(tools=[Knowledge("docs/")])` |
| An agent that remembers its users | `Agent(memory=True)` and `agent.run(text, user="ani")` |
| A cheap model for easy questions, a strong one for hard ones | `model=Auto("gemini-3.5-flash-lite", "gemini-3.8-flash")` |
| Look at photos and PDFs | `agent.run("What does it say?", files=["receipt.jpg"])` |
| Make pictures | `Agent(tools=[image_tool("gemini-3.1-flash-image", limit=4)])` |
| Answers that name their sources, checked | `Agent(tools=[docs], require_sources=True)` and `result.sources` |
| To hide private data from the model provider | `Agent(mask=True)` |
| Limits for each user | `Agent(limits=Limits(cost_per_day=1, runs_per_minute=5))` |
| Checks of questions and answers | `Agent(guards=[Links(["example.com"]), Leaks(), my_function])` |
| To be careful after reading web pages or e-mails | `Agent(outside="ask")` |
| To let the model write and run code | `Agent(tools=[Sandbox()])`, in a closed container |
| To act with the rights of the user | `MCP(url, as_user=wallet.of("crm"))`, and `current_user()` in your own tools |
| To ask less after it was right often enough | `Agent(approve=Earned(after=20))` |
| To show or delete everything about a user | `surefoot export ani`, `surefoot forget ani` |
| To stop everything at once | `surefoot stop` |
| Several agents that work together | `Agent(tools=[other_agent])` |
| Tests without a model | `surefoot.testing.Scripted` |
| Different settings on your laptop and in production | `surefoot.toml` |

`surefoot guide` prints a short guide with all of it. It is written for coding agents such as Claude Code or Cursor, and
it works for people too.

## Tools that change things ask first

A tool with `effect="read"` runs freely. Every other tool waits for a yes, in the terminal or as a button in
`surefoot dev`. A tool that says nothing about its effect counts as one that changes things.

```python
@tool(effect="write")
def refund(order: str, amount: int) -> str:
    """Pay money back."""


Agent(tools=[refund], approve=lambda ask: ask.arguments["amount"] < 50)  # or decide in code
```

For a team, `Approval` asks the right people, one after the other, with deadlines. Nobody can agree to their own request:

```python
approve = Approval(
    lambda ask: "manager" if ask.arguments["amount"] < 1000 else ["manager", "director"],
    people={"manager": ["budi", "sari"], "director": ["rina"]},
    deadline="4h",
    escalate={"manager": "director"},
)
```

`identity=Keys()` or `identity=CompanyLogin(...)` accepts only people who have proven who they are, with a personal key or
the login of Google, Microsoft and others.

A tool with `@tool(undo=...)` can be taken back with `result.undo()`, or later with `surefoot undo app.py`.

`surefoot audit` shows who asked, approved, did or undid what, and notices when somebody has changed that log. With a secret
in `SUREFOOT_SECRET`, whatever somebody has changed, deleted or replaced by an older copy in the folder is refused.

Tools from outside always ask, until you name them:

```python
from surefoot import MCP

files = MCP("npx -y @modelcontextprotocol/server-filesystem ./docs", read=["read_text_file"])
```

A server with a login: `surefoot login https://...` opens your browser once. If a server asks you something while it
works, the question appears in the terminal or as a form in `surefoot dev`.

`surefoot lock` remembers what outside tools look like. If a server changes one later, surefoot refuses it until you have
looked at the difference. A started server does not get your environment variables, so it cannot read your other keys.

## Your documents

```python
from surefoot import Agent, Knowledge

docs = Knowledge("docs/")  # Word, Excel, PowerPoint, PDF, Markdown, web pages, tables
agent = Agent("Answer from the handbook and name the source.", tools=[docs])
```

This searches by words and needs no other model. Two more words make it better:

```python
docs = Knowledge(
    "docs/",
    embed="gemini/gemini-embedding-2",  # also finds "holiday" if the text says "leave"
    rerank="cohere/rerank-v5.0-fast",  # puts the best passages first; any language model works, too
    access=lambda user, path: user.department in path,  # who may see which file
)
```

`surefoot dev` and `surefoot search app.py "a question"` show where every passage stood before and after the ranking. The
index is a file next to your record, and only what changed is read again. If you already have a vector database, give
`Knowledge` a function that asks it.

## Flows

```python
from surefoot import END, Flow

flow = Flow("article")
flow.step("facts", collect)
flow.step("write", writer, after="facts")
flow.step("check", checker, after="write")
flow.branch("check", lambda check: check.ok, {True: END, False: "write"})

flow.run("coffee")
```

Functions get what their parameters name: `input`, `state`, or any earlier step. Steps that do not wait for each other
run at the same time. `flow.mermaid()` draws the picture.

## After a crash

```python
agent = Agent("You pay invoices.", name="payer", tools=[pay], durable=True)
agent.resume_all()  # when your program starts
```

Every step is written down before the next one begins, so another program can go on where this one has died. What was done is
not done again. If it died in the middle of a payment, nobody can know whether the money has left: surefoot does not guess,
it asks. Tools can also answer that themselves, with `@tool(was_done=...)`, or give `call_id()` to the bank, which stays the
same. For Stripe, Adyen, Mollie, Midtrans and Resend, `from_openapi` does that by itself. A tool that writes into your own database needs none of this: with `@tool(db=connect)`, it is written exactly once.

Our tests kill the program at every moment at which something is written, also with encrypted and sealed data, and let
another one go on each time. They also take away everything that had not reached the disk yet, as a power failure would.
Nothing was done twice, and nothing was lost.

## Later, and every morning

```python
reporter = Agent("You write short reports.", name="reporter", tools=[read_sales])
reporter.later("Report for the board", user="ani")  # returns at once
reporter.every("mon-fri 08:00", "Report of yesterday", zone="Asia/Jakarta")
```

`surefoot work app.py` does it. There is no other server to install: the queue is in a file, or in your Postgres. Start as many
workers as you like, and each job is done by one of them. If a worker dies, another one goes on in the middle of the job.

## In production

On your laptop, the data is in files in `.surefoot`, and there is nothing to set up. In the cloud, containers lose their
files, and there are often several servers. Then one variable moves everything to Postgres, and your code stays the same:

```bash
pip install "surefoot[postgres] @ git+https://github.com/rzk-mel/surefoot"
export SUREFOOT_DATABASE="postgresql://user:password@host:5432/name"
surefoot database
```

`surefoot serve app.py` puts your agents behind an address, with keys, chats, jobs, approvals and streams, and
`surefoot docker app.py` writes the files that run it in containers:

```bash
surefoot docker app.py                                   # a server, two workers and Postgres
docker compose up -d --build                             # after you have put the key of your model into .env
docker compose exec server surefoot key add ani          # shows a key
curl localhost:8000/agents/assistant/runs -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" -d '{"input": "Hello", "chat": "1"}'
```

With `--domain agents.example.com` it also gets a certificate for HTTPS, and if an agent uses `Sandbox()`, there are containers
in which the code of the model runs, without network and without your data.

On GitHub, a test starts these containers for every change, tries to break out of the sandbox in 15 ways,
gets a certificate from the test server of Let's Encrypt and has it renewed, kills both workers in the middle of a job, and replaces the server
while somebody waits for an answer. The payment in it is made once. We also killed two servers 83 times at random moments while
12 people wrote 5,419 messages, each with a payment, with files and with Postgres: every message has one answer and one payment. Another 80 times, clients
asked without a chat, and the tool wrote into its own database: 10,111 requests, and as many payments.

All servers share limits, approvals, memory, the emergency stop and unfinished runs, and go on with the work of one that has
died. The [guide](src/surefoot/GUIDE.md#in-the-cloud-or-on-several-servers) says what to set, and how to use it inside of FastAPI.

## Do I need LangChain, or OpenAI?

No. surefoot stands on its own, and its only dependency is an HTTP client. `from_langchain()` is there for people who
already have tools written for LangChain and do not want to write them again. OpenAPI has nothing to do with OpenAI: it
is the common way to describe a web API, and `from_openapi()` turns such a description into tools.

## Which models are tested, and how

| How | What |
| --- | --- |
| Live, with a key | Gemini 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite and Gemini Embedding 2 |
| Live, on the servers of GitHub, every week | Qwen, Granite and Granite Vision through Ollama |
| Real recorded answers, compared with the official packages | Claude, OpenAI, Mistral, DeepSeek, Z.ai, Groq, OpenRouter, Hugging Face, Cloudflare, Azure, Bedrock, Snowflake, GitHub Copilot, Meta, Crusoe |
| Requests, checked against the types of the official packages | the formats of Claude and OpenAI, which all others use too |
| Not tested yet | xAI, Moonshot, Cerebras, Together, Fireworks. They speak the same format. |

The bots in Telegram and Slack were tried for real. **WhatsApp was not**: it is built from the documents of Meta and tested with
an imitation of their servers. If it works for you, or not, please open an issue.

The recordings come from the tests of [Pydantic AI](https://github.com/pydantic/pydantic-ai). A recording shows that
answers are read correctly. It cannot show whether a service accepts every request, so run
`python scripts/live_check.py <model>` once if you have a key.

## Light and fast

Measured on Linux with Python 3.13 and a model that answers at once, so only the framework counts. Every run calls one
tool. surefoot recorded every run, LangGraph recorded nothing.

| | surefoot 0.1 | LangChain 1.7 and LangGraph 1.3 |
| --- | --- | --- |
| Added time per run, median | 0.5 ms | 3 ms |
| Import | 0.07 s | 0.9 s |
| Installed | 8 packages, 3 MB | 56 packages, 96 MB, with Langfuse |
| [The same agent](benchmarks), lines of code | 22 | 59 |

The added time per run is small for both next to a real model, which takes seconds. You notice the rest: a quick start
of scripts and serverless functions, a small install, and less code. Repeat it with
`python benchmarks/overhead.py surefoot`.

What makes real runs faster: connections stay open between calls, lookups run at the same time, repeated context is
cached where the provider supports it, and the record is written in the background.

LangGraph has a large community, many integrations and JavaScript support. surefoot 0.1 has none of these.

## Your data

- Runs are stored in `.surefoot/runs.db` on your computer, with prompts and answers. The folder ignores itself in git.
- `record = "metadata"` keeps times, tokens and costs but no texts. `record = "off"` keeps nothing.
- `surefoot clear --older-than 30` deletes old runs.
- `surefoot dev` only listens on your own computer.
- Logins to MCP servers are encrypted. The key lies in the keychain of your system, or comes from a password that you set.
- `Agent(mask=True)` replaces e-mail addresses, phone, card and identity numbers and API keys before a text goes to the
  provider. Your tools and users get the real ones. `Mask(names=...)` adds names that you know, and pictures and PDFs are
  read on your computer first.
- Nothing is sent anywhere except to the model you choose and the tools you add.

## Limits of this version

- If a program dies in the middle of a tool, surefoot asks whether it was done, unless the tool can say so itself.
- Costs are estimates at standard list prices for current Claude, GPT and Gemini models, checked on 29 December 2026,
  with reads from and writes to the provider's cache. Your bill counts. A model without a known price shows "unknown",
  never zero. Set a price yourself under `[prices."model-name"]` in `surefoot.toml`.
- The same goes for images, video, sound and searches: `surefoot prices` shows what is known, checked on the same day.
- Your own tools run in your process with your rights. Only code that the model writes for `Sandbox` is locked away.
- `Mask(find=...)` finds names and addresses that are on no list, but not all: 92 of 100 in our test, and fewer if a name has only one word. Names in `Mask(names=...)` are found, unless they are misspelled.
- `CompanyLogin` is checked with a real login at Google and at GitHub, and with the real keys of Microsoft. To try your own
  account: `scripts/company_login.py`.
- No sound yet. Making pictures was tested with recorded answers of Gemini and OpenAI, and with an imitation of FLUX.
- MCP: tools only, no resources or prompts.
- Local models often have a small context. Set `context_limit` to match yours.

Planned next: webhooks, chat apps, evaluation, and generated documentation.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licensed.
