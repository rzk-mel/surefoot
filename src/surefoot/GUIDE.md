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

`Agent(instructions, *, model, tools, output, memory, require_sources, mask, limits, guards, outside, name, description, approve, max_steps, max_cost, context_limit, options, read_images, hear, readers, durable, on_doubt)`

- `model`: `claude-...`, `gpt-...`, `gemini-...`, `ollama/<name>`, `mistral/<name>` (also deepseek, xai, moonshot,
  zai, groq, cerebras, together, fireworks, huggingface, openrouter), a list to fall back on, or
  `OpenAICompatible(name, base_url, key="NAME_OF_ENV_VARIABLE")`. Without it, `surefoot.toml` or `SUREFOOT_MODEL` decides.
  `Auto("gemini-3.5-flash-lite", "gemini-3.8-flash")` begins with the cheap model and lets the strong one take over when
  the cheap one asks for it, gives an answer in the wrong form or calls tools wrongly twice. `choose="ask"` or a function
  that returns `"easy"` or `"hard"` decides before the first word.
- `output`: a dataclass, TypedDict, pydantic model, or a type like `int` or `list[str]`. `result.output` has that type.
- `options`: extra fields for the provider's API, unchanged. They go to every model of the agent. For one of several, see below.
- `instructions` may be a function. It is called at the start of each run.

### Settings for one model

```python
from surefoot import Agent, Use

agent = Agent(
    model=[
        Use("claude-sonnet-5-6", thinking={"type": "adaptive"}),
        Use("gpt-6-luna", reasoning={"effort": "high"}),
    ]
)
```

`Use(model, headers={...}, **fields)` works wherever a model is expected, also in `Auto(...)`, `read_images=` and guards. Its fields come before
`options`, and are passed on unchanged, so new ones of a provider work on the first day. surefoot does not check them: a wrong one is an error of
the provider. `headers={"anthropic-beta": "..."}` are for features that are not finished. `tools=[...]` comes on top of the tools of the agent.

### Models at Amazon and Microsoft

| | Name | It needs |
|---|---|---|
| Amazon Bedrock | `"bedrock/global.anthropic.claude-sonnet-5"`, or `Bedrock(...)` | `AWS_REGION`, and a login or `AWS_BEARER_TOKEN_BEDROCK` |
| Microsoft Foundry, Azure OpenAI | `"azure/gpt-6-luna"`, or `Azure("my-name", model="gpt-6-luna")` | `AZURE_OPENAI_ENDPOINT`, and a login or `AZURE_OPENAI_API_KEY` |

- **Without a key:** `pip install botocore` uses your AWS login: profiles, SSO, and the role of the container or machine. `pip install azure-identity`
  uses `az login`, a managed identity or a service principal. Both are renewed by themselves.
- **Names:** for Bedrock, the id as AWS writes it, often with `global.` or `us.` in front. For Azure, the name of your deployment. If it does not say
  what it is, `model=` does.
- `Bedrock(..., region="eu-west-1", endpoint="mantle")` is for models that are only at the other address of AWS, and `base_url=` for an address inside of your
  own network. `Azure(..., endpoint="https://...")` is for a second resource.
- Claude, GPT and all models that AWS offers in the format of OpenAI work. Models that only know AWS' own format, Converse, do not.
- **Costs** are not known, because they depend on your region and contract. For `max_cost` and `Limits`, write them into `surefoot.toml`:
  `[prices."bedrock/global.anthropic.claude-sonnet-5"] input = ... output = ...`
- Embeddings and rerankers work there, too: see "Documents". `bulk(batch=True)` does not use these two yet.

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

`@tool(preview=function)`: a function with the same parameters that says what would happen. Whoever decides reads it.

Who answers the question: `approve="ask"` (terminal, or a button in `surefoot dev`), `approve="auto"` (always yes), or a
function `def approve(ask): ...` that gets `ask.tool`, `ask.arguments`, `ask.user` and `ask.preview` and returns `True`,
`False`, `"always"`, a text with the reason for no, or a dict with other arguments. A server or a script without a terminal
needs `"auto"`, a function, or `Approval`.

### Approval by the right people

```python
from surefoot import Agent, Approval


def rule(ask):
    amount = ask.arguments.get("amount", 0)
    if amount > 5000:
        return "Never more than 5000."  # a text that is no role: the reason for no
    return True if amount < 50 else "manager" if amount < 1000 else ["manager", "director"]


approval = Approval(
    rule,
    people={"manager": ["budi", "sari"], "director": ["rina"]},
    deadline="4h",
    escalate={"manager": "director"},
    notify=lambda case, people: send_mail(people, str(case)),
)
agent = Agent("You help customers.", tools=[refund], approve=approval)
agent.run("Refund A12", user="ani")  # waits until somebody has decided
approval.waiting(by="budi")  # in another program, with the same Approval
approval.approve(id, by="budi")  # also with arguments={...}; or refuse(id, by="budi", reason="...")
```

- The rule is asked for every tool that asks. Return `True` for those that need nobody.
- Nobody can agree to their own request, and one person gives only one yes. So `user=` is required.
- Without `identity=`, surefoot trusts the names that your code passes. With it, only proven people count, see below.
- Who changes the arguments agrees to them, and the rule is asked again. Then `ask.user` is the name of the user.
- `surefoot approvals app.py --as budi` shows what waits; `--yes ID`, `--no ID --reason "..."`, `--yes ID --change '{...}'`.
- The run has to stay alive while it waits. When it is gone, its requests cannot be answered any more.

### Prove who somebody is

```python
from surefoot import Approval, CompanyLogin, Keys

keys = Keys()  # personal keys: surefoot key add budi
company = CompanyLogin("https://accounts.google.com", audience="your-client-id.apps.googleusercontent.com")
approval = Approval(rule, people={"manager": ["budi@example.com"]}, identity=company)
agent.run("Refund A12", user=company.verify(token_of_the_user))
approval.approve(id, by=company.verify(token_of_budi))
```

- `verify` returns the name, which works like a text, or raises `NotProven`. In async code: `await identity.averify(proof)`.
- `CompanyLogin` checks the ID token that your app gets from the login (OIDC): signature, issuer, audience and time. For
  Microsoft: `CompanyLogin("https://login.microsoftonline.com/<tenant id>/v2.0", audience=..., claim="oid")`.
- `surefoot key add budi --days 90` shows a key once. `surefoot key list`, `surefoot key revoke budi`. People set theirs as
  `SUREFOOT_KEY` for `surefoot approvals`.

### Nobody changes the stored data unnoticed

Set `SUREFOOT_SECRET` to what `surefoot secret` prints, outside of the folder `.surefoot`, for every program that uses it.
Then keys, approvals, actions, memory, limits, the emergency stop and the log are sealed. What somebody has changed,
deleted or replaced by an older copy without the secret is refused with `Tampered`.
If there is data from before, look at it and run `surefoot secret --seal` once. Databases with their own `path=` are named:
`surefoot secret --seal other.db`. Run it also after you have put back a backup on purpose.

- The newest version of everything is noted in a second folder, so that an older copy does not fit: `SUREFOOT_MARKS`, or
  `~/.local/state/surefoot` (`%LOCALAPPDATA%\surefoot` on Windows). On a server without a lasting home folder, set it to a
  disk that stays. If that folder is empty, the first use is trusted.
- `surefoot audit` lists who asked, approved, refused, did, undid or stopped something, without the arguments of tools. It
  fails if a line was changed or taken out. `--expect MARK` compares with a mark that you noted down yourself.
- A seal shows a change, but does not prevent it. Whoever can write to the folder can still delete it, and agents refuse to
  work then. Documents, their index and the record are not sealed.

### Take things back

```python
def cancel_refund(order, result):  # gets the arguments that it names, and the result
    bank.cancel(result["id"])


@tool(effect="write", undo=cancel_refund, undo_within="1h")
def refund(order: str, amount: int) -> dict:
    """Pay money back."""
    return bank.refund(order, amount)


result = agent.run("Refund A12")
result.actions  # what was changed, newest first
result.undo()  # everything that can be taken back, also of agents inside
```

- Later or in another program: `agent.undo(run_id, by="budi")`, or `surefoot undo app.py` to list and `surefoot undo app.py ID`.
- If an undo fails, the others go on, and it can be tried again. Look at `status` of the returned actions.
- Arguments and results of tools with `undo=` are kept in `.surefoot/actions.db`, also with `record = "metadata"`.

### Hide private data from the model

```python
from surefoot import Agent, Mask

Agent("You help customers.", tools=[find_customer], mask=True)
Agent("You help customers.", mask=Mask(skip=["phone"], extra={"customer": r"C-\d{6}"}))
Agent("You help customers.", mask=Mask(names=lambda: [c.name for c in customers()]))  # or a list
```

- The provider reads `<EMAIL_3f9a2c71>` instead of the address. Tools, `result` and streamed text have the real value, and
  the record has the names. It also covers embeddings, rerankers, summaries, image prompts and agents inside.
- Kinds: `secret` (API keys, private keys), `email`, `phone`, `card`, `iban`, `nik` and `npwp` (Indonesia), `nric`
  (Singapore), `mykad` (Malaysia), `thai_id`. `only=`, `skip=` and `extra=` choose.
- `names=` hides what you know: people, streets, companies. Small letters, the last name first and one part of a name are
  found, too. A single word counts only with a capital letter.
- `find=` looks for names and addresses that are on no list, on this computer: your own function, or
  `find="gliner/urchade/gliner_multi_pii-v1"` (`pip install gliner sentencepiece tiktoken protobuf`, and about 1 GB is downloaded once). In our test with
  made-up texts it hid 92 of 100 names and addresses (names with two or more words 98, names with one word 62), and changed 4
  of 25 texts that had none. So give the names that must never leave with `names=`.
- Pictures and PDFs are read on this computer, and the model gets only their words, with the private ones hidden. PDFs with
  text need `pypdf`; pictures and scans need `pip install rapidocr onnxruntime`. A digit that was read wrongly can keep a
  number from being recognized, so there every number of 12 or more digits is hidden. `Mask(files=True)` sends files as they are, `Mask(files=False)` refuses them.
- `Knowledge` sends documents to its embedder without a mask when `surefoot search` or your own code indexes them.
- Approvals, actions and memory in `.surefoot` keep real values, because people and tools need them.

### Check questions and answers

```python
from surefoot import Agent, Guard, Leaks, Links, Rules


def polite(answer):  # True or nothing is fine, a text is the reason for no
    return "it is rude" if "stupid" in answer.lower() else True


agent = Agent(
    "You help customers of a shop.",
    guards=[
        polite,
        Links(["example.com"]),
        Leaks(),
        Rules(
            "Only questions about the shop.", model="gemini-3.5-flash-lite", on="question", say="I only know the shop."
        ),
    ],
)
```

- An answer that is refused goes back to the model with the reason. After three, the user gets `say=`, or the run ends with
  `Blocked`. `result.blocked` has the reason. Refused answers are not part of `result.messages`.
- With a guard for answers, text is only shown after the check, and not while it is written.
- `Guard(function, on="question", say="...")`; the function can also ask for `user`, `question` and `instructions` by name.
- `Links` stops links and pictures of other sites, because a picture in an answer can carry data away. `Leaks` stops API keys
  and copies of the instructions. `Rules` asks a model, which can be wrong, so use a function where one is enough.
- A borderline text can be judged differently the next time. With `ollama/...` that is rare (at most 1 of 30 texts in our test),
  because surefoot asks it for the most likely answer only.
- Examples make `Rules` better, above all with small models: `Rules("...", model=m, fine=["Please ask a doctor."],
  wrong=["Take two pills."])`. With a list of models, more than half have to say that a rule is broken.

### Data from outside

Web pages, e-mails and documents can contain orders for your agent. surefoot remembers what was read from outside:
everything from `MCP()`, `from_openapi()` and `from_langchain()` unless you write `trusted=True`, and tools with
`@tool(outside=True)`.

```python
@tool(effect="read", outside=True)
def read_mail(id: str) -> str:
    """Read an e-mail."""


Agent("You sort mail.", tools=[read_mail, pay], outside="ask")
```

- `outside="ask"`: after such data, every tool that changes something asks first, also with `ask=False`, `approve="auto"` or
  after "always". `"block"`: it does not run any more. The model also sees which text was written by others.
- Whoever has to agree reads what was read before, and which arguments come from there word for word, with every setting.
- It stays so in the rest of the conversation, in agents inside, and for `agent.run(mail, outside=True)`, if the text itself
  comes from others. `Knowledge(..., outside=True)` is for documents that others can write.
- A tool that only reads can still carry data away in its arguments, such as the words of a web search. After the run has read
  both something from outside and something of your own, such tools ask or are blocked, too. Pure web research goes on freely.
  This is so for tools from outside with arguments; `@tool(sends=True)` and `sends=False` say it for yours, and
  `private=False` says that a result is no secret, such as the time.

### Run code of the model

```python
from surefoot import Agent, Sandbox

agent = Agent("You analyze data.", tools=[Sandbox(files=["sales.csv"], timeout=30)])
result = agent.run("Which month was best? Draw a chart.")
result.files  # what the code has written
```

- Every run is a new container of Docker or Podman without network, without your files and environment variables, without
  rights, and with limits for time, memory, processes and disk. Without Docker or Podman it does not run at all.
- `image=` is one of your own with pandas and the like; the normal one has only Python. It is fetched once.
- `network=True` lets the code reach the internet and your network, so every run asks first.
- In the containers of `surefoot docker` there is no engine. It adds its own containers for this: see "In containers".
- A container shares the kernel with your computer. For code of strangers, `runtime="runsc"` (gVisor) is a stronger wall.

### Ask less after an agent has been right

```python
from surefoot import Agent, Approval, Earned

Agent("You refund orders.", name="refunds", tools=[refund], approve=Earned(Approval(rule, people=people), after=20))
```

- After people have agreed 20 times in a row to one tool of an agent, it runs without a question. `tools=["refund"]` allows
  it only for some.
- It still asks for something new: a number that is higher or lower than all before, or a text that is not one of the few
  that were agreed to. After more than five different texts, an argument can be anything.
- A no, a changed argument or an undo starts the count again. Of the rest, people still see 5 in 100 (`check=`), and at
  least one every 30 days (`again=`). After data from outside was read, `outside="ask"` asks in any case.
- `surefoot trust` shows how far every tool has come, and `--reset` takes it back.

### Act with the rights of the user

```python
from surefoot import MCP, Agent, Wallet, current_user, tool

wallet = Wallet()
wallet.put("ani", "crm", token)  # after Ani has connected the service in your app


@tool(effect="read")
def my_orders() -> list[str]:
    """The orders of the user."""
    return orders_of(current_user())  # comes from agent.run(user=...), and never from the model


agent = Agent("You help.", tools=[my_orders, MCP("https://crm.example.com/mcp", as_user=wallet.of("crm"))])
agent.run("What is open?", user="ani")
```

- The service sees who it is, and allows only what this person may do. Every user has a connection of their own, and without
  a user the run ends. `from_openapi(..., as_user=...)` works the same.
- `as_user=` is any function that gets the user and returns a token, also an async one. If it takes `refused=` as well, it is
  called once more with the token that the service did not accept.
- `Wallet` keeps tokens encrypted, like your own logins: with the keychain, or `SUREFOOT_LOGIN_KEY` on a server. The model
  never sees a token.
- Tokens that end are renewed by themselves, once also if many programs need it at the same time:

```python
wallet.put("ani", "crm", answer)  # the whole answer of the token endpoint, with refresh_token and expires_in
renew = OAuth("https://crm.example.com/oauth/token", client_id="my-app", client_secret="CRM_SECRET")
MCP("https://crm.example.com/mcp", as_user=wallet.of("crm", renew=renew))
```

  `renew=` can also be a function that gets the refresh token and returns such an answer. If the service does not renew it any
  more, the tool says that the user has to connect again.
- The list of tools comes from the first user and stays the same for all.

### Show or delete the data of a user

- `surefoot export ani` writes everything that is stored about a user as JSON, and `surefoot forget ani` deletes it: memory,
  runs with their files, requests, actions, usage, keys and tokens. From your code: `export("ani")`, `forget("ani")`.
- The log keeps its lines, so that it stays complete, but nobody can find out any more whose they were.
- Databases with their own `path=` are named: `surefoot forget ani --also notes.db`.
- What others have said about the user stays, and the command says how much that is. `--mentions "Ani Wijaya" ani@example.com`
  takes these texts out of it. Actions that can still be undone are left as they are.
- With `--in-files`, this computer also reads the pictures, PDFs and other files in the runs of others
  (`pip install "surefoot[mask] @ git+https://github.com/rzk-mel/surefoot"`, about a second for each picture). It shows which ones have the texts in them, and deletes
  those copies as a whole. It names files that it cannot read, such as sound or a PDF with a password: look at them yourself.
  A picture reader misses handwriting, blurred and very small print. From your code: `find_in_files("ani", texts)`, and
  `forget("ani", mentions=texts, in_files=True)`.
- Documents of `Knowledge` that have the texts in them are named, too (`find_documents(texts)`). Change them yourself.
- After you have put back a backup: `surefoot forget --again` deletes everybody again who was forgotten before, and keeps what
  is newer. `surefoot secret --seal` does it by itself. For that, a fingerprint of the name is kept outside of `.surefoot`,
  next to the versions (`SUREFOOT_MARKS`).
- At the end it names the models and services that have got texts of the user, also `sent_to("ani")`. surefoot cannot delete
  anything there. OpenAI is asked not to store conversations (`store=false`).
- Not reached: your own databases, and runs without `user=`.

### Limits and the emergency stop

```python
from surefoot import Agent, Limits

agent = Agent("You help customers.", limits=Limits(runs_per_minute=5, cost_per_day=0.5, total_per_day=20))
agent.run("Hello", user="ani")
```

- `runs_per_minute`, `runs_per_hour`, `runs_per_day`, `cost_per_day` and `cost_per_month` are for each user, `total_per_day`
  and `total_per_month` for all together, in dollars. A month is the last 30 days. All programs with the same folder count
  together.
- Before each step of the conversation, its highest cost is set aside, also for `max_cost`. The answer can only be as long as
  there is money for it, and without enough of it the step is not made: `LimitReached`. What was not needed comes back.
  Runs at the same time wait up to 30 seconds for that.
- It is the same for summaries, rerankers, embeddings, `Rules` and `image_tool()`. Say for your own tools what one call can
  cost at most: `@tool(max_cost=0.05)`. A tool that calls `used()` without it is counted afterwards, and can cross a limit once.
- The length of what the model reads is an estimate.
- `surefoot usage app.py --user ani` shows what was used. Agents with `Limits(name="team")` share their limits.
- `surefoot stop --reason "..."` ends all runs within about a second and lets no new ones begin; `--agent NAME` or
  `--tool NAME` stops only that. A tool that is at work finishes. `surefoot start` lets everything run again. An empty file
  `.surefoot/STOP` stops everything too.

### Tools from outside

```python
from surefoot import MCP, Agent, from_langchain, from_openapi

files = MCP("npx -y @modelcontextprotocol/server-filesystem ./docs", name="files", read=["read_text_file"])
issues = MCP("https://mcp.example.com/mcp", key="ISSUES_KEY", only=["search", "create"], read=["search"])
shop = from_openapi("shop.yaml", base_url="https://api.example.com", key="SHOP_KEY", read=["GET"])
agent = Agent("You help customers.", tools=[files, issues, shop, from_langchain(some_langchain_tool)])
```

- They are fetched when the agent first runs. `surefoot tools app.py` shows all names and which ones ask.
- Every tool from outside asks first. Name the ones that only look things up in `read=`. What a server says about itself
  is not trusted. Use the names of the source here, without the prefix from `name=`.
- `only=[...]` leaves the rest out. Do this for large servers: fewer tools are cheaper and are used better.
- `name=` goes in front of the tool names. Needed when two sources have tools with equal names.
- `key=` is the name of an environment variable, sent as `Authorization: Bearer`. Others: `headers={"X-Key": "$MY_KEY"}`.
- A started program does not see your environment variables. Pass those it needs: `env=["GITHUB_TOKEN"]`.
- A server that needs a login in the browser: run `surefoot login app.py` once, or `surefoot login https://...`. Runs use
  and renew the login by themselves and never open a browser. `surefoot logout` forgets it. If the server only knows
  programs that were registered by hand, pass `client_id=` and `client_secret="NAME_OF_ENV_VARIABLE"`.
  Logins are stored encrypted, which needs `pip install keyring cryptography`. On a server without a keychain, set a
  password in `SUREFOOT_LOGIN_KEY`.
- A server can ask the user something while its tool runs, or want a page to be opened. The question appears in the
  terminal or as a form in `surefoot dev`. Where nobody is there, the server gets no answer.
- `from_openapi`: `only=`, `read=` and `repeat=` also take tags, and `"GET"` for all GET requests. YAML needs `pip install pyyaml`.
- `surefoot lock app.py` writes `surefoot.lock`. From then on a tool that changes its description or parameters is refused
  until somebody runs the command again. Keep the file in git.

### Memory

```python
from surefoot import Agent, Memory

agent = Agent("You help customers.", memory=True)
agent.run("I only drink tea. Please remember that.", user="ani")
agent.run("What should I order?", user="ani")  # another conversation, and it still knows
memory = agent.memory
memory.notes("ani"), memory.add("Lives in Bandung", "ani"), memory.forget(3, "ani"), memory.forget_all("ani")
```

- The agent writes short notes by itself, and reads the notes of the user at the start of every run. `user=` comes from
  your code and is required, so that nobody sees the notes of others. Users that are objects: `Memory(key=lambda u: u.id)`.
- `Memory(shared=True)`: one memory for everybody, without `user=`. `Memory("shop")`: agents with the same name share it.
- With many notes the model reads those that fit the question, by words, or by meaning with `embed=`.
- `surefoot memory app.py --user ani` shows the notes, `--forget 3` and `--forget-all` delete them.
- This is about lasting facts. What was said in one conversation is kept by `chat()`.

### Documents

```python
from surefoot import Agent, Knowledge

docs = Knowledge("docs/", embed="gemini/gemini-embedding-2", rerank="cohere/rerank-v5.0-fast", top=5)
agent = Agent("Answer from the handbook and name the source.", tools=[docs])
found = docs.search("How much leave do I have?")  # without an agent
print(found.table())  # the order before and after the reranker
```

- Reads .md .txt .rst .html .csv .tsv .json .jsonl .yaml .docx .pptx .xlsx, and .pdf with `pip install pypdf`. Others:
  `readers={".epub": function}`, which gets a path and returns text. `surefoot search app.py` lists all files, also those
  that could not be used. For pictures and scanned PDFs, see below.
- New and changed files are noticed before each search. Only new passages are sent to the embedding model.
- `search="words"` needs no model and is the default without `embed=`. `"meaning"` finds other words for the same thing.
  `"hybrid"` is both, and the default with `embed=`. Many documents are faster with `pip install numpy`.
- `embed=`: `gemini/gemini-embedding-2`, `openai/text-embedding-3-small`, `voyage/...`, `cohere/...`, `jina/...`,
  `mistral/...`, `ollama/...`, `local/...` (needs sentence-transformers), or a function: list of texts in, list of vectors
  out. In your own cloud: `bedrock/amazon.titan-embed-text-v2:0`, `bedrock/cohere.embed-v4:0`,
  `azure/text-embedding-3-small`, or `Azure("my-name", model="text-embedding-3-small")`.
  Their price is not known: put `token = 0.00000002` (dollars for one) under `[prices."bedrock/amazon.titan-..."]` in
  `surefoot.toml`, and `search = ...` for a reranker. `Use(..., dimensions=256)` changes the size.
- `rerank=`: `cohere/...`, `voyage/...`, `jina/...`, `local/...`, `bedrock/cohere.rerank-v3-5:0`,
  `azure/Cohere-rerank-v4.0-fast`, any language model such as `gemini-3.5-flash-lite`, or a
  function that gets the question and the texts and returns a score for each. With a list,
  the next one helps out when one is busy. If none works, the old order is kept.
- `access=lambda user, path: ...` returns `True` if a user may see a file. Pass the user in your code:
  `agent.run(text, user=...)`, also in `stream`, `chat`, `bulk` and flows. The model cannot choose it. Without a user such an
  agent refuses to run.
- Your own vector database: `Knowledge(function, rerank=...)`. The function gets the question and a number, and returns
  dicts with `text`, `source` and `place`. With a parameter `user`, it gets the user.
- Two of them in one agent need different names: `name="search_contracts"`, and a `description=` that says what is inside.
- In tests: `embed=` with a function, or words only. Both need no key.

### Answers that name their sources

```python
agent = Agent("Answer questions about work.", tools=[docs], require_sources=True)
result = agent.run("How much leave do I get?")
result.text  # "You get 14 days [1]."
result.sources[0].title, result.sources[0].text
```

- Every passage and every tool result gets a number. An answer without a number, or with one that does not exist, goes back
  to the model. After three tries the run fails with `NoSources`.
- If nothing was found, the model has to say so, and `result.sources` is empty.
- This shows that a source exists, not that it says the same. `require_sources="gemini-3.5-flash-lite"` lets that model
  compare every statement with its source, too. That costs one more request for each answer.
- The text comes in one piece at the end, because it is checked before anybody sees it.

### Pictures

```python
from surefoot import Agent, File, image_tool, tool

result = agent.run("What is on this receipt?", files=["receipt.jpg", "contract.pdf"])


@tool(effect="read")
def screenshot() -> File:
    """Look at the screen."""
    return File(png_bytes, "screen.png")  # or a list with texts and files


painter = Agent("You make pictures.", tools=[image_tool("gemini-3.1-flash-image", limit=4)])
result = painter.run("A tea house in the rain")
result.files[0].save("tea.png")
```

- `files=` works in `run`, `arun`, `stream`, `astream` and in chats, and takes paths, bytes and `File` objects: PNG, JPEG,
  GIF, WebP and PDF. Other documents that `Knowledge` reads become text, and bring their pictures (see below). In the
  terminal: `surefoot run app.py "..." --file a.jpg`.
- The model must be able to see. `pip install pillow` makes large photos smaller, which is cheaper. HEIC photos of iPhones
  need `pillow-heif`. Claude, OpenAI and OpenRouter get a PDF as it is. All others, also Gemini, get its text, and pictures
  of the pages that are scanned or show a picture or a diagram, with `pypdfium2`.
- `image_tool(model)`: `gemini-3.1-flash-image`, `gpt-image-2.6-flare`, `flux-2-pro` (key in `BFL_API_KEY`), a function
  that gets a description and returns bytes, or a list with spares. `limit=` counts all pictures of a run. More:
  `folder="images"`, `size="2K"`, `quality="high"` (OpenAI), `look=True` shows the result to the agent, `ask=True`.
- The agent can change a picture that the user gave or that it made before, by its name.
- `Knowledge("docs/", read_images="gemini-3.5-flash-lite")` also finds pictures, scanned PDFs, and pictures inside of
  documents. The model reads each picture once, and that costs tokens. Without `read_images` it warns that nobody has looked.

### Pictures, flowcharts and charts in documents

- Pictures in Word, PowerPoint, Excel and PDF files go to the model with their place: the text has `[picture 2]` where it
  stands. At most 50 of a file. Very small ones, such as icons, are left out.
- Flowcharts drawn with shapes and arrows, SmartArt and charts in Word, PowerPoint and Excel are read out of the file, so no
  model has to look: `Boss agrees? -> [yes] HR writes it down`. Arrows that lie loosely beside a shape are matched by their
  place. If that is not possible, the text says so.
- Flowcharts that are pictures are read by the model. `python scripts/check_diagrams.py MODEL` measures how well: of 22
  arrows in clean drawings, `ollama/qwen3-vl:4b-instruct` read 22, `ollama/gemma3:4b` 21 and `ollama/qwen2.5vl:3b` 8. Where
  arrows cross, all three also saw arrows that are not there, so have a person check what matters.
- A model that cannot see gets the text alone, with a warning. EMF and WMF pictures, as from Visio, need a
  function of yours (below), or the document as PDF.

### Your own code for pictures and files

`read_images=` and `readers=` work the same in `Agent` and in `Knowledge`.

```python
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from surefoot import Agent, File, Knowledge


def my_eyes(picture: File):
    """Return a text that takes the place of the picture, another picture, or None to leave it to the next."""
    if picture.type in ("image/x-emf", "image/x-wmf"):  # from Visio and old drawings: LibreOffice makes a PNG
        with TemporaryDirectory() as folder:
            path = picture.save(Path(folder) / f"drawing.{picture.type[-3:]}")
            own = f"-env:UserInstallation={Path(folder, 'profile').as_uri()}"  # so that several can run at once
            subprocess.run(["soffice", own, "--headless", "--convert-to", "png", "--outdir", folder, path], check=True)
            return File(path.with_suffix(".png").read_bytes(), "drawing.png")
    if "stamp" in picture.name:
        return ""  # nothing to see
    return None


def visio(path):
    return "Warehouse A -> Shop East"  # or a list with texts and File objects, or a File such as the document as PDF


agent = Agent("You explain processes.", read_images=my_eyes, readers={".vsdx": visio})
docs = Knowledge("docs/", read_images=[my_eyes, "gemini-3.5-flash-lite"], readers={".vsdx": visio})
```

- A list is asked in its order, until somebody returns a text. In an agent, a picture that nobody has read goes to the model.
- Functions may be `async def`. Others run in a thread, so slow ones do not hold up a server. An error in them ends the run; in
  `Knowledge` it is the reason why that file is not used.
- `File` has `name`, `data`, `type` and `save()`. Pictures of a document are called `report picture 2.png`, and pages of a PDF
  `report page 3.jpg`. An agent also passes pictures that its tools return.
- `readers=` go before the ones that are built in, so `{".docx": to_pdf}` can replace how Word files are read.
- `Knowledge` reads every picture once. If the code of your function changes, everything is read again. It does not notice a
  change in another function that yours calls: delete `.surefoot/knowledge-*.db` then.

Where arrows cross, two models that have to agree are safer than one:

```python
async def two_agree(picture: File):
    ask = "List every arrow of this flowchart as `from -> to`, one in a line, and nothing else."
    first, second = [
        set((await Agent(ask, model=m).arun("The flowchart:", files=[picture])).text.splitlines())
        for m in ("gemini-3.5-flash-lite", "gpt-6-luna")
    ]
    doubt = first ^ second
    return "\n".join(sorted(first & second)) + (f"\nNot sure: {'; '.join(sorted(doubt))}" if doubt else "")
```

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
agent.bulk("in.csv", prompt="Classify: {review}", save="out.jsonl", batch=True)  # half the price, within a day
```

### Batches of the provider

`batch=True` sends the questions to the provider together. They cost half, and the answers come within a day, mostly
in less than an hour.

- It works for everything that `bulk` can run: tools, structured answers, guards and flows. An agent with tools asks more than
  once, and each round is a batch of its own, so it takes longer.
- **The program may end meanwhile.** Repeat the same call, and it gets the answers. Nothing is sent or paid for twice, also if the
  program died at the very moment of sending. If a tool must not run again, the agent needs `durable=True`, as always.
- Claude, GPT, Gemini, `groq/...` and `mistral/...` have batches, and `OpenAICompatible(..., batches=True)` is for servers that work like
  OpenAI. Other models are refused at once. A second model or a helper without batches is asked directly.
- Google refuses batches for keys without billing (`Precondition check failed`). `bulk` without `batch=True` works with them.
- `save=` is needed. All inputs run at the same time, so `parallel` has no meaning. With `max_cost`, it begins with 50 inputs to see
  what one costs, and then sends as many as the money is enough for.
- What the provider could not do in time is sent again. What it refuses is in `.failed`, as always.
- Providers keep questions and answers of batches for about a month. When all is in the file, surefoot deletes them there.
- The cache of Claude is off in batches, because writing into it costs more than it saves there. `options={"cache_control": ...}` turns it on.

### In async code

Inside `async def`, such as in FastAPI, always use the form with an `a`. The plain one would hold up every other request.
Both take the same arguments.

```python
@app.post("/ask")
async def ask(text: str, user: str):
    return (await agent.arun(text, user=user)).text


async def more(rows):  # rows is a list, or an async iterator such as from a database
    stream = agent.astream("Hi")
    async for event in stream:
        print(event.type)
    result = await stream.result()
    await agent.abulk(rows, prompt="Classify: {review}", save="out.jsonl")
```

| On | Async forms |
|---|---|
| agent, flow | `arun`, `astream`, `abulk`, and `aundo(run_id)` for agents |
| `agent.chat()` | `arun`, `astream` |
| result | `aundo` |
| `Knowledge`, `Sandbox` | `asearch`, `arun` |
| `Approval` | `awaiting`, `aget`, `aapprove`, `arefuse`, or `adecide(id, by=, yes=)` |
| `Keys`, `CompanyLogin` | `averify`, and for keys `aadd`, `alist`, `arevoke` |
| `Memory` | `anotes`, `aadd`, `aforget`, `aforget_all` |
| `Wallet` | `aput`, `aget`, `aservices`, `adelete` |
| `Limits` | `ausage` |
| `surefoot` | `aexport`, `aforget` |
| `surefoot.persons` | `asent_to`, `afind_mentions`, `afind_in_files`, `afind_documents`, `aforget_again` |

Cancelling `arun` or `abulk` stops the work. What `abulk` has finished stays in the `save` file.
Everything else that reads files, such as `result.actions`, takes a moment only: `await asyncio.to_thread(...)` if it matters.

Event types: `text`, `tool_start`, `tool_end`, `ask`, `approval`, `question`, `say`, `shrink`, `retry`, `switch`, `step_start`, `step_end`, `done`.

### Go on after a crash

```python
from surefoot import Agent, call_id, tool


@tool
def pay(invoice: str, amount: float) -> str:
    """Pay an invoice."""
    return bank.pay(invoice, amount, key=call_id())  # the same key if it is repeated


agent = Agent("You pay invoices.", name="payer", tools=[pay], durable=True)
agent.resume_all()  # when your program starts: go on with everything that was interrupted
```

- `durable=True`, also for `Flow("name", durable=True)`, writes each step to `.surefoot/journal.db` before the next one begins.
  After a crash, a new version or a power failure, `resume_all()` goes on from there. Finished tools and steps are not run
  again, the model is not asked again for what it has said, and costs and limits are not counted twice. Agents inside of
  an agent or a flow are part of it. It needs a `name`, and the folder has to survive, for example as a volume in Docker, or use Postgres.
- **If the program died in the middle of a tool, nobody knows whether it was done.** surefoot does not guess: the run waits
  with `InDoubt`. Look, and then `agent.resume(id, doubt="done")`, `"again"`, `"stop"`, or `Done(result)` with what it has
  returned. A function can decide, too: `resume_all(doubt=decide)` gets a `Doubt` with `tool`, `arguments` and `key`.
- **Tools that write into your own database are done exactly once**, and nobody has to look:

  ```python
  @tool(db=lambda: psycopg.connect(ADDRESS))
  def book(db, room: str, day: str) -> str:
      """Book a room."""
      db.execute("insert into bookings values (%s, %s)", (room, day))
      return "booked"
  ```

  The tool gets the connection as its first parameter `db`. What it writes and the note that it was done are kept in the same
  moment, or not at all. The note is in the table `surefoot_done`, which is made by itself. It works with sqlite3, psycopg, MySQL
  drivers, aiosqlite and Sessions of SQLAlchemy, for `async def` too, and for steps: `flow.step("book", book, db=connect)`. The tool
  does not call `commit()`. What it sends elsewhere, such as an e-mail, is not part of that.
- Better than a doubt for all others: `@tool(effect="read")` and `@tool(repeat=True)` simply run again. `@tool(was_done=check)`
  asks your function, which gets the arguments that it names, and `key`. It returns the result, `True` if that is not known,
  or `None` if it was not done. For steps: `flow.step(..., repeat=True)`; a step with `retry` may run again anyway.
  For tools from outside: `MCP(..., repeat=["set_status"])`, `from_openapi(..., repeat=["PUT", "DELETE"])`.
- **Payments and e-mails at other services.** Which one of these fits depends on the service:
  1. It takes a key with each request, and does nothing twice for the same one. `from_openapi` sends it by itself if the description
     lists such a header, and for Stripe, Adyen, Mollie, Midtrans and Resend, whose documentation promises it. For others:
     `once="Idempotency-Key"`. Services forget their keys, after minutes or days: surefoot knows it for these five, and
     reckons with an hour for others, or with `once_for="24h"`. After that time it does not send again by itself.
  2. It has no keys, but can find what was made. Then surefoot looks by itself:
     `look={"createPayment": Look("findPayments", by="reference", put="body.reference")}`. It fills in a reference that the model
     does not see, and searches for it after a crash. Take an operation that finds new things at once, and not a search
     that is some minutes behind.
  3. Twice does little harm, such as a reminder: `@tool(repeat=True)`.
  4. None of these, such as e-mails over SMTP: write `was_done=`, or let a person decide.
- `surefoot tools app.py`, `surefoot serve` and `surefoot work` name the tools that would wait for you.
- `call_id()` inside of a tool or step is a key that stays the same when it is repeated. Many payment services take one.
- `Agent(on_doubt=tell)`, also for `Flow`, calls your function with each new `Doubt`, for example to write somebody a message.
  Behind an address, they can decide there: see `/doubts` in "Behind an address".
- `resume_all()` returns the same as `bulk`: `.outputs`, and `.failed` for runs that need somebody. It leaves runs alone that
  are at work in another program. For 30 seconds after the last sign of life it is not sure, and waits (6 on the same computer).
- `surefoot resume app.py` does it in the terminal and asks about each doubt. `--list` only shows them, `--failed` also tries
  those again that have ended with an error. From your code: `agent.interrupted()`, `agent.resume_all(failed=True)`.
- Before you end a server, `await surefoot.pause_all()`: tools that are at work may finish, and nothing new begins.
- A request of `Approval` stays open while the program is gone, and somebody can decide it meanwhile.
- `bulk(..., save=...)` with a durable agent goes on in the middle of an input. Repeat the call as usual.
- A step has to return something that can be written down: texts, numbers, lists, dicts, files, and dataclasses or pydantic
  models that its function names: `def load(input) -> Order`.
- With several servers, see "In the cloud". On one computer, the folder is enough.
- Finished runs are deleted from the journal, others after 30 days. With `mask=`, it is encrypted. With `SUREFOOT_SECRET`,
  changes and older copies are noticed. `surefoot forget` also deletes unfinished runs of the user. Those of others that
  mention the user stay until they have ended.
- Each step takes about 3 ms longer. Runs without `durable` are as fast as before.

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
- `step(..., retry=2, timeout=30)`. `Flow("article", durable=True)` goes on after a crash, see above. `flow.mermaid()` draws the flow.
- `run`, `stream`, `bulk` and their async forms work like on an agent.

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

## Let other programs use your agents

`surefoot serve app.py --mcp` offers every agent and flow of the file as an MCP tool. For Claude Code:
`claude mcp add shop -- surefoot serve /path/to/app.py --mcp`. With `--port 4200` it listens at
`http://localhost:4200/mcp`, only on this computer, and `--key NAME` asks for the key in that environment variable.
`--tools` also offers the `@tool` functions. Give each agent a `description`, because the other side chooses by it.
Nobody can be asked there, so tools that ask are refused. Use `approve=` with a function, or `ask=False`.

## Behind an address, for your app or website

```bash
pip install "surefoot[server] @ git+https://github.com/rzk-mel/surefoot"
surefoot key add ani        # a key for a person or a program, shown once
surefoot serve app.py       # all agents and flows of the file, at http://localhost:8000
```

```bash
curl localhost:8000/agents/shop/runs -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"input": "Where is order 7?", "chat": "my-first-chat", "stream": true}'
```

| Address | What it does |
| --- | --- |
| `POST /agents/NAME/runs` | Runs it. `input`, and if you like `chat`, `key`, `stream`, `files` as `[{"name": "a.pdf", "data": "<base64>"}]` |
| `POST /agents/NAME/jobs` | Does it later and answers at once. `input`, `files`, `delay` or `at`, and `key`, so that a repeated request makes one job |
| `GET` or `DELETE /jobs/ID` | How it stands, with the result. Or do not do it |
| `GET` or `DELETE /agents/NAME/chats/ID` | What was said in a chat. Or forget it |
| `GET /approvals`, `POST /approvals/ID` | What waits for the person with this key. `{"yes": true}`, or `{"yes": false, "reason": "..."}` |
| `GET /doubts`, `POST /doubts/ID` | What a server or worker was doing when it died. `{"answer": "done"}`, with `result` if you know it, `"again"` or `"stop"` |
| `GET /widget.js`, `GET /desk` | The chat for a website, and the page where people take over: see "Where people talk to it" |
| `GET /agents`, `GET /openapi.json` | What there is, also in the form from which tools make a client for your language |
| `GET /health`, `GET /ready` | For load balancers, without a key |

- With `"stream": true` the answer is `text/event-stream` with the events `start`, `text`, `tool`, `step`, `approval`, and at the
  end `done` with everything, or `error`. If the other side leaves, the run stops at its next step.
- **Give every request its own `key`**, such as a random text that your app makes. If the answer gets lost on the way, send
  the same again: it is not done twice, and you get the answer that there is, or 409 while it is still being made. Errors are
  answers, too, so a new try needs a new key. Without a chat, answers are kept for a day. With `API(durable=False)`,
  nobody knows what was done if the server died in the middle, and you get 409 `unsure`, unless the tools only look things up.
- `POST /webhooks/NAME` is for other services: see "When other services report something".
- Doubts can be decided by the people in `API(deciders=["budi"])`, and by nobody else. Each answer is for one call. They are
  written into the log of `surefoot audit`.
- Every request needs a key, and the agent works for the person of that key, as with `user=`. Limits, memory, approvals and
  `forget` count for them. Chats and jobs of others look as if they did not exist. For people who log in to your app:
  `API(identity=CompanyLogin(...))` takes their token instead.
- The server of your own app can ask for its users: `API(services=["shop"])` lets the key `shop` send `"user": "ani"`. Such a key can
  do that for everybody, so never put it into a page or an app. It cannot decide approvals.
- Settings go into the file, next to the agents. `surefoot serve` finds them:

```python
from surefoot import API, CompanyLogin

api = API(
    shop,
    identity=CompanyLogin("https://accounts.google.com", "id-of-your-app"),
    origins=["https://shop.example"],
    parallel=50,
)
```

- `origins=` are the websites whose pages may ask directly. `parallel=100` runs at the same time are the most, others get 503 with
  `Retry-After`. `max_body=25_000_000` bytes. `public=True`, or `--public`, lets everybody in without a key, and they spend your money.
- Errors say `{"error": {"type": ..., "message": ...}}`: 400 `wrong` or `file`, 401 and 403 `not_allowed`, 404 `unknown`, 409 `busy`
  if the message before has no answer yet, 409 `unsure`, 429 `limit`, 502 `model`, 503 `busy`, `stopped` or `restart`. What went wrong inside is in
  the log of the server, and costs and the arguments of tools are not told. `details=True` tells them, for programs of your own.
- Nobody sits in front of a server. Tools that ask need `approve="auto"`, a function, or `Approval(...)`. A request for something that waits
  for people keeps the connection open, so a job is better there.
- **After a crash**, a server goes on with interrupted runs by itself. Agents and flows that may change something are written down for that,
  also without `durable=True`, which takes about 3 ms for each step; `API(durable=False)` turns it off.
  It takes up those of other servers, too, and the answer gets into its chat.
  `doubt=` is as for `resume()`. When a server is ended, it puts them down first, and whoever waits gets `restart`: the
  work goes on. Send it again only with the same `key`.
- `--work` also does the jobs of `later()` and `every()` in the same program. More safety: `surefoot work app.py` beside it.
- It listens only on this computer. `--host 0.0.0.0` opens it, and then it needs something with HTTPS in front, as every cloud
  has it, or keys can be read on the way. `PORT` is respected.
- `API(...)` is a normal ASGI app. In FastAPI: `app.mount("/ai", api)`, with `await api.start()` and `await api.stop()` in its lifespan.

**Clients**, so that you do not have to write this yourself. They read the stream, and if an answer gets lost, they ask for
it again, with a key by themselves:

```python
from surefoot import Client

client = Client("https://agents.example.com", key)
client.run("shop", "Where is order 7?", chat="1")["text"]  # or: for event in client.stream(...)
job = client.later("shop", "Write the report", delay="2h")
client.job(job["id"], wait=60)["status"]
```

```js
import { Surefoot } from "./surefoot.js"; // `surefoot client` writes this file. No packages needed

const server = new Surefoot("https://agents.example.com", () => loginToken);
const answer = await server.run("shop", "Where is order 7?", { chat: "1", onText: (text) => show(text) });
```

- In Python, each one has an async form: `arun`, `astream`, `alater`, `ajob`, `acancel`, `amessages`, `aforget`, `awaiting`, `adecide`,
  `adoubts`, `aanswer`.
- `ServerError` has `status` and `type`. While a stream is read, the event `again` means that the text now comes from its beginning.
- Whoever opens a website can read what is in it. Give it the login token of that person, and never a key of a service.

In your own code, `agent.chat(user="ani", id="1")` is the same chat, and goes on in any program. Chats are deleted 90 days after
the last message, by servers with `keep_chats="90d"`, and with `surefoot forget`. With `mask=` they are encrypted.

## Where people talk to it

```python
from surefoot import Agent, Limits

shop = Agent("You help customers of a shop.", name="shop", tools=[find_order], limits=Limits(total_per_day=5))

shop.widget(["https://shop.example"], texts={"title": "Shop", "hello": "Hi! Ask me about your order."})
shop.telegram("TELEGRAM_TOKEN", hello="Hi! Ask me about your order.")
shop.slack()
shop.whatsapp()
shop.handover(["budi", "sari"])
```

### On a website

`surefoot serve app.py`, and look at it at `http://localhost:8000/widget/shop/try`. Then one line in your own page:

```html
<script src="https://agents.example.com/widget.js" data-agent="shop" async></script>
```

- Everybody who opens the page can use it, without a key. **Give the agent `limits=Limits(total_per_day=5)`**, in dollars, and only tools
  that are meant for strangers. `per_minute=10` messages from one address and `longest=4000` letters are the most.
- Each browser has a conversation of its own, and nobody else can read it. It goes on when the visitor comes back.
- `files=True` lets visitors send photos and documents, up to 3 at a time with 5 MB each. Large photos are made smaller in the browser.
  Pictures and files that the agent makes are shown, too, and stay when the visitor comes back.
- `voice=True` lets visitors speak, up to two minutes at a time. Browsers only allow that with HTTPS, and on your own computer.
- `origins`, the first argument, are the websites that may show it. The page of the server itself always may.
- It speaks English and Indonesian, as the page or the browser does: `data-lang="id"`. `texts={...}` changes single words, and
  `color="#0a7d5a"` the color. Text of the model can never become a part of your page.
- For people who are logged in on your website: `window.surefoot = { token: async () => "their login token" }` before the script, and
  `API(identity=CompanyLogin(...))`. Then the agent works for that person, and they have one conversation everywhere.
- If your website has a Content-Security-Policy, allow the address of the server in `script-src` and `connect-src`.
- Behind more than one proxy, such as a CDN and a load balancer, `API(proxies=2)` says so. Otherwise all visitors look like one.

### In Telegram

Write `/newbot` to @BotFather in Telegram, and set the token that you get: `export TELEGRAM_TOKEN=...`. Then `surefoot work app.py` runs the
bot, also on your laptop, because it needs no address. `surefoot serve app.py --work` does it, too.

- It reads texts, photos, voice messages and files of up to 20 MB, and sends pictures, sounds and files.
- `/start` says `hello`, and `/new` begins again. `only=[123456, "ani"]` lets only these people in. Others are told their number, so that you
  can add it. `per_minute=20` messages of one person are the most.
- `groups=True` also answers in groups, but only if somebody talks to it: an answer to one of its messages, a command such as
  `/ask@your_bot Where is ...`, or `@your_bot` in the text. A group is one conversation and one user, `telegram-group-123`, so it never
  tells there what it knows about one of the members. Who has written is in the text. Each topic is a conversation of its own.
  Telegram itself decides what a bot gets to see. If `@your_bot` alone does not reach it, make the bot an admin of the group.
- The user is `telegram-123456`, for limits, memory and `surefoot forget`.
- No message is lost if a worker dies, and no tool runs twice. If the connection breaks at the wrong moment, the same answer can come twice,
  because Telegram has no way to prevent that.
- Start as many workers as you like. One of them asks Telegram, and all of them answer. Each agent needs a bot of its own.

### In Slack

`shop.slack()` in your file, and `pip install websockets`. Then `surefoot slack app.py` prints a link that makes the app in Slack with all its
settings, says where its two tokens are, and tries them. They go into `SLACK_BOT_TOKEN` and `SLACK_APP_TOKEN`. `surefoot work app.py`
runs it, also on your laptop, because it needs no address.

- It answers direct messages, one conversation for each person. In a channel, invite it with `/invite @shop`, and mention it: `@shop Where is ...`.
  It answers in a thread, and each thread is a conversation of its own. There, it also answers the next messages without being mentioned,
  for 30 days, unless they mention somebody else. `follow=False` waits to be mentioned each time.
- To follow threads, Slack sends the app all messages of the channels in which it is. surefoot keeps none of the others. An app that you
  have made before needs this once: at api.slack.com/apps, "Event Subscriptions", "Subscribe to bot events", add `message.channels` and
  `message.groups`, save, and install it again.
- If somebody mentions it in a thread that is going on, it reads what was said there before, up to 50 messages.
- A channel is one user, `slack-group-C123`, and a person is `slack-U123`. So it never tells in a channel what it knows about one person.
- It reads files and audio clips of up to 20 MB, and sends pictures and files. While it works, there are eyes on the message.
- `!new` begins again, and `!hello` says `hello`. `only=["ani", "C0123"]` lets only these people and channels in.
- Each agent needs an app of its own. Start as many workers as you like, up to 10. Slack gives each message to one of them.
- No message is lost if a worker dies, and no tool runs twice. As in Telegram, the same answer can come twice if the connection breaks at
  the wrong moment. If a worker is killed while a message arrives, Slack brings that one again a little later, so it can be
  answered after the next one.

### In WhatsApp

**Not tried with the real WhatsApp yet.** It follows the documents of Meta, and was tested with an imitation of their servers. If you use it,
please say in an issue whether it works.

`shop.whatsapp()` in your file. Then `surefoot whatsapp app.py` says where to find the three values it needs, tries them, and prints what to
enter at Meta. They go into `WHATSAPP_TOKEN`, `WHATSAPP_APP_SECRET` and `WHATSAPP_NUMBER_ID`.

- Meta brings each message to an address of yours, `https://agents.example.com/whatsapp`. So it needs `surefoot serve app.py --work` with HTTPS,
  for example with `surefoot docker app.py --domain agents.example.com`. Only what Meta has signed gets in.
- It reads texts, photos, voice messages, documents of up to 20 MB, places, and buttons that somebody chooses. It sends pictures, sounds and files.
- **WhatsApp takes an answer only within 24 hours** after the last message of the customer. The agent answers at once, so this is about people at
  the desk: it tells them when it is too late. Messages from a template, with which a company may begin, are not possible yet.
- The user is `whatsapp-6281234567890`, with the number, so a tool can look up who it is. People with a username can hide their number. Then
  it is an id of Meta, such as `whatsapp-ID.1349120865530274`, and somebody who hides it later begins a new conversation.
- `only=["+62 812 3456 7890"]` lets only these numbers in. `/new` begins again. It speaks Indonesian to numbers with 62, otherwise English.
- Several agents with a number each use the same address: `help.whatsapp(number="1065403522429")`, if the numbers are in the same app at Meta.
- Groups are not read. Meta can charge for messages; surefoot does not count that.
- No message is lost if a worker dies, and no tool runs twice. If the connection breaks at the wrong moment, the same answer can come twice.
- If a message does not arrive, Meta says so later. The reason is in the log of the server.

### Voice messages

They become text before the model gets them, so they work with every model, and in the widget, Telegram, Slack and WhatsApp. So do recordings in
`agent.run("What was decided?", files=["meeting.m4a"])`: OGG, MP3, M4A, WAV, WebM, AAC and FLAC.

- Who listens: if the agent runs on Gemini, OpenAI, Groq or Mistral, the same provider does it, without any setting. With another model,
  say it yourself, because the recording goes to another company: `Agent(hear="gpt-transcribe")`, `"groq/whisper-large-v3-turbo"`,
  `"gemini-3.1-flash-lite"`, or `OpenAICompatible("whisper-1", "http://localhost:8000/v1")` for a server of your own.
- `hear=my_function` gets a `File` and returns the text, for example with Whisper on your own computer. `hear=False` switches it off.
- The costs count for the run and its limits. The model sees `[spoken]` before the words, because they can be heard wrongly.
- The text is kept in the conversation, and the recording is not. Only while a person has the conversation, it stays, and can be played at the desk.
- With `mask=`, recordings go to no provider unless it is `Mask(files=True)`. A function of yours may always listen.

### When a person takes over

With `handover([...])`, the agent gets the tool `ask_a_person`. It hands over if somebody wants a person, is upset, or needs something
that it cannot do. The widget also has a button for it.

- **The desk** is at `/desk` of `surefoot serve`: who waits, the whole conversation with its files, and an answer, also with
  up to 3 files of 5 MB. Log in with a key, `surefoot key add budi`, and only
  the people in the list can. They can also take a conversation that nobody has handed over.
- While a person has it, the agent is silent. "Give back" lets it answer again, and it knows what was said meanwhile. If no person writes
  anything for `back="12h"`, it answers again by itself.
- `notify=` is a function that is called when somebody is needed, for example to send an e-mail. It gets a dict with `id`, `agent`, `person` and `reason`.
- It works for the widget, for Telegram, Slack and WhatsApp, and for chats over HTTP. There, a message that waits for a person gets `"person": true` and no text.
- For a desk of your own: `GET /desk/chats`, `GET /desk/chats/ID`, and `POST /desk/chats/ID` with `{"do": "take"}`, `{"do": "say", "text": "..."}` or
  `{"do": "back"}`. Files go with it as `"files": [{"name": "a.pdf", "data": "<base64>"}]`, and `GET /desk/chats/ID/files/AT` gets one, with the
  `at` from `saved` in its message.

## In containers

```bash
surefoot docker app.py          # writes Dockerfile, compose.yaml, .env and requirements.txt, and changes none that is there
docker compose up -d --build    # after you have put the key of your model into .env
docker compose exec server surefoot key add ani
```

- That is one server, two workers and a Postgres. All start again by themselves after a crash, and when the computer
  starts. If a worker dies, the other one goes on with its work.
- The secrets in `.env` are made for you. Keep a copy: without them, the data cannot be opened. The file gets neither into git
  nor into the image.
- **HTTPS**: `surefoot docker app.py --domain agents.example.com` adds Caddy, which gets a certificate and renews it. The domain has
  to point to that computer, and its ports 80 and 443 have to be open. The file `Caddyfile` has room for more. Without `--domain`, port 8000 is only open on that computer.
  In a cloud that has HTTPS of its own, you do not need it.
- **`Sandbox()`**: if your files use it, or with `--sandbox`, there are four more containers, which run the code of the model.
  They have no network, no secrets and none of your files. Each one runs one piece of code and starts again, empty. More than four
  at the same moment wait, up to two minutes: `replicas` in `compose.yaml`. After five quick ones, a container rests for some
  seconds, because Docker slows down what ends all the time. `sandbox/Dockerfile` says which packages the code can import.
- `docker compose up -d --build` again brings a new version. Tools at work may finish, the rest goes on in the new containers.
- In a cloud, use its Postgres, and delete the service `database`. The same image is the server and, with the command
  `surefoot work app.py`, the worker. Have two workers or more. Where only requests start a container, let the clock of the
  cloud start `surefoot work app.py --once` every minute instead.
- These containers for `Sandbox()` need Docker Compose. Services such as Cloud Run have nothing like them.

## Later, and again and again

```python
from surefoot import Agent

reporter = Agent("You write short reports.", name="reporter", tools=[read_sales])

job = reporter.later("Report for the board", user="ani")  # returns at once
reporter.later("Remind Budi", at="2027-01-31 08:00")  # or delay="2h"
reporter.every("mon-fri 08:00", "Report of yesterday", zone="Asia/Jakarta")

job.status  # as it was when it was read; job.refresh() reads it again
job.result(timeout=60)  # waits for the end; in async code: await job.aresult()
```

```bash
surefoot work app.py       # does the jobs and schedules, until you stop it
surefoot jobs              # what waits, what was done, and what needs you
surefoot schedule app.py   # when it begins the next time
```

- Jobs are in `.surefoot/queue.db`, or in Postgres. The program that calls `later()` may end. Agents and flows need a `name`,
  and the worker needs the file in which they are.
- Start as many workers as you like, on as many servers as you like. Every job is done by one of them.
- A job is written down step by step, also without `durable=True`. If a worker dies, another one goes on where it was. If it
  died in the middle of a tool that changes something, the job waits with the status `doubt`: `surefoot jobs --done ID` or
  `--again ID`, or `job.decide(...)`. See "Go on after a crash" for how tools can answer that themselves.
- What fails is tried again after 10 seconds, 1 minute, 5 minutes and so on, `tries=3` times. It goes on where it has failed, so
  finished tools are not run again. After that it is `failed`, and `surefoot jobs --again ID` tries once more.
- `key="order-7"`: the same key makes only one job. In a tool, `key=call_id()` keeps a repeated tool from making a second one.
- `first=5` comes before jobs with a lower number. `files=` are read when the job is made.
- `every()` takes `"15m"`, `"2h"`, `"08:00"`, `"mon-fri 08:00"`, or cron such as `"0 8 1 * *"`. For a time of the day it needs
  `zone=`, or `zone = "Asia/Jakarta"` in `surefoot.toml`, because servers in the cloud use UTC. When the clocks change, nothing is
  left out or done twice. `"15m"` means at 0, 15, 30 and 45 minutes past the hour.
- The input of `every()` can be a function: `lambda day: f"Report for {day:%d %B}"`. It gets the time that was planned, and `None`
  leaves this one out.
- If no worker was there at the time, it is done if it is not more than `late="1h"` too late. It does not begin while the one
  before is not over, unless `overlap=True`. Give it a `name=` if you want to change the rest later.
- Nobody sits in front of a worker. Tools that ask need `approve="auto"`, a function, or `Approval(...)`. A job that waits for an
  `Approval` has the status `approval`, takes no place in `--parallel 20`, and goes on when somebody has decided. Only if your own
  tool runs an agent that asks, it keeps its place, because surefoot does not leave your code in the middle.
- In your own program: `work(reporter)`, or beside a web server `asyncio.create_task(awork(reporter))`. A worker also goes on
  with interrupted runs of `durable=True`, so it replaces the loop with `aresume_all()`.
- When you end a worker (Ctrl+C, or SIGTERM from your cloud), tools at work may finish within 25 seconds, and the rest goes on in
  the next one. For services that start a program by their own clock: `surefoot work app.py --once`.
- `find_job(id)` finds a job again. Jobs that are over can be looked at for 7 days: `work(..., keep="30d")`.
- `surefoot stop` holds all jobs until `surefoot start`. With `SUREFOOT_SECRET`, nobody can put work into the queue from outside,
  or change for whom it is. With `mask=`, inputs and results are encrypted. `surefoot forget` deletes the jobs of a user.

## When other services report something

```python
shop = Agent("You write to customers.", name="shop", tools=[send_mail], approve="auto")

shop.on(
    "stripe",
    "Thank {data[object][customer_email]} for the payment.",
    secret="STRIPE_WEBHOOK_SECRET",
    events=["invoice.paid"],
    trust=True,
)
```

`surefoot serve app.py --work` now listens at `/webhooks/stripe`. Enter `https://your-domain/webhooks/stripe` at the service, and set
the secret that it shows as `STRIPE_WEBHOOK_SECRET`. `secret=` is the name of the variable, and never the secret itself.

- **Names it knows**: `stripe`, `github`, `shopify`, `midtrans` (the server key) and `xendit` (the verification token). Every other name
  is checked as Standard Webhooks, as OpenAI, Resend, Clerk and many others do it. `kind="token"` is for services that can only
  send `Authorization: Bearer ...`. For the rest, `check=` takes a function.
- An event with a wrong signature, or one that is older than five minutes where the service signs the time, gets 401 and does nothing.
- **Every event becomes a job.** The service gets its answer at once, nothing is lost if the server dies, and the same event twice
  makes one job. `surefoot jobs` shows them, and a worker does them: `--work`, or `surefoot work app.py`.
- The input is a text with fields of the event, or a function that gets it and returns the input, or `None` for nothing to do:
  `lambda event: f"Sort this: {event['issue']['title']}"`. It has `type`, `data`, `id` and `headers`. Without an input, the agent gets
  the whole event, and a flow gets it as a dict.
- `events=["invoice.*"]` are the types that matter. For GitHub they are like `"issues.opened"`, for Midtrans like `"settlement"`.
  `user=lambda event: ...` says for whom it is.
- **Events can contain orders of strangers**, such as the text of an issue. If tools change something without asking, you have to say what you
  want: `trust=True` lets them, `trust=False` lets them ask, so the agent needs `Approval(...)`.
- Several agents can listen to the same name. `secret=["NEW", "OLD"]` takes both while you change it.

**The other way round**, `tell()` lets your own app know how jobs end, so that it does not have to ask again and again:

```python
shop.tell("https://shop.example/told", secret="SHOP_SECRET")  # `surefoot secret --webhook` makes one
```

```python
from surefoot import read_webhook

event = read_webhook(body, request.headers, secret)  # raises Forged. body: the bytes as they came
event.type  # "job.done", "job.failed", "job.approval", "job.doubt"
event["data"]["id"], event["data"]["text"]
```

- It is also Standard Webhooks, so there are libraries for every language.
- It is sent again until the other side answers with 2xx, for about three days, also by another worker. The same message can come twice, and
  then has the same `event.id`. They can come in another order.
- `when=["done"]` chooses what to tell, also `"cancelled"`. `result=False` leaves the answer out, and only tells the id of the job.
- It is for jobs, so for `later()`, `every()`, `on()` and `POST /agents/NAME/jobs`. A worker sends it.

## In the cloud, or on several servers

Without anything else, surefoot keeps its data in SQLite files in `.surefoot`. That is right for one computer with a disk.
Containers lose their disk, and several servers cannot share it. Then set one variable, and everything is in Postgres:

```bash
pip install "surefoot[postgres] @ git+https://github.com/rzk-mel/surefoot"
export SUREFOOT_DATABASE="postgresql://user:password@host:5432/name"
surefoot database          # makes the tables, and shows how long one question takes
surefoot database --copy   # once, if you want to bring what is in .surefoot
```

Nothing in your code changes. All servers with the same address share runs, approvals, memory, limits, logins, stops,
chats, unfinished runs of `durable=True`, and the queue. Any Postgres from version 14 works, such as RDS, Cloud SQL, Azure, Supabase or Neon.

`surefoot serve` goes on with the work of servers that have died. A web server of your own does it like this:

```python
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from surefoot import pause_all


@asynccontextmanager
async def lifespan(app):
    async def look_for_work():
        while True:
            await agent.aresume_all()  # leaves alone what another server is doing
            await asyncio.sleep(60)

    looking = asyncio.create_task(look_for_work())
    yield
    await pause_all(timeout=20)  # less than your cloud waits before it kills the container
    looking.cancel()


app = FastAPI(lifespan=lifespan)
```

- Variables for the container: `SUREFOOT_DATABASE`, the key of your model, `SUREFOOT_ENV=production`, and if you use them,
  `SUREFOOT_SECRET` and `SUREFOOT_LOGIN_KEY`. The last two have to be the same everywhere. Keep them in the secret store of
  your cloud, and not in the image.
- Put the server and the database in the same region. A tool that changes something needs about 3 messages to the database, and
  about 7 with `durable=True`. With 1 ms for each, that is 7 ms.
- `connections = 10` in `surefoot.toml` is the most for each program. Servers times connections must stay below what your Postgres
  allows. Poolers such as PgBouncer work, also with `transaction` mode.
- Servers with a public address are only used with encryption (`sslmode=require`). To check the certificate, too, add
  `?sslmode=verify-full&sslrootcert=...` to the address.
- `schema = "shop"` in `surefoot.toml`, or `SUREFOOT_SCHEMA`, keeps several projects apart in one database.
- If the program must not make tables: let somebody who may run `surefoot database` once, and give the program
  `select, insert, update, delete` on the tables of the schema, and `usage` on the schema.
- The search index of `Knowledge` stays on the disk of each server, because that is faster. A copy is in Postgres, so a new
  server does not pay for embeddings again. The documents themselves have to be on each server, for example in the image.
- With `SUREFOOT_SECRET`, versions are noted outside of the database, so that an older copy is noticed. In a container that is
  lost. Set `SUREFOOT_MARKS` to the address of another Postgres. It also remembers who was forgotten.
- `surefoot forget` deletes from the tables. Backups of your database are not reached: run `surefoot forget --again` after one
  was put back.
- Stores with a `path=` of their own stay files.
- Backups: let your cloud make them of the database. With files, copy `.surefoot` while no program uses it.
- If the database is away for a moment, surefoot tries again for 10 seconds. After that, durable runs stop, and go on later.
- On services that give a container no CPU between requests, such as Cloud Run by default, let the CPU be always allocated, or
  another server takes over what looks dead.

## Settings, record and commands

`surefoot.toml` has `[default]` and one section per environment, chosen with `SUREFOOT_ENV`. Keys: `model`, `max_steps`,
`max_cost`, `context_limit`, `record` (`full`, `metadata`, `off`), `path`, `schema`, `connections`, `zone`. Prices in dollars per million tokens go under
`[prices."model-name"]` with `input`, `output`, and optionally `cached`, `cache_write`, `cache_write_long`. Prices of
other units go there too, in dollars for one unit. API keys stay in environment variables.

Every run is stored in `.surefoot/runs.db`, or in Postgres. `surefoot dev` shows it, `surefoot runs` and `surefoot show <id>` print it.
