# Changelog

Versions follow [Semantic Versioning](https://semver.org). Before 1.0, minor versions may change the API.

## 0.1.0 - unreleased

First version.

- `used()` counts costs that are not tokens, such as seconds, characters and images. List prices of common services are built in.
- `surefoot prices` prints all known prices.
- Tools from outside: `MCP()`, `from_openapi()` and `from_langchain()`, with `surefoot tools` and `surefoot lock`.
- `surefoot login` for MCP servers that need a login in the browser, stored encrypted, and forms for servers that ask questions.
- `surefoot serve --mcp` lets other programs use your agents.
- Short names for Mistral, DeepSeek, xAI, Moonshot, Z.ai, Groq, Cerebras, Together, Fireworks, Hugging Face and OpenRouter.
- Thoughts of models such as DeepSeek and Kimi travel along with their tool calls, and structured answers work on servers without JSON schemas, also together with tools.
- Real recorded answers of 15 services are part of the tests, and a weekly check runs local models on GitHub.
- `Knowledge()` lets agents search your documents: by words, by meaning or both, with rerankers, rules about who may see what, and a view of the ranking.
- `user=` on every way to run says who an agent works for.
- `surefoot search` shows what a search finds and how it was ranked.
- Pictures and PDFs: `files=` for the agent, `File` from tools and MCP servers, and `read_images=` for pictures and scans in `Knowledge`.
- `image_tool()` makes and changes pictures with Gemini, OpenAI, FLUX or your own function, with a limit for each run.
- `Agent(memory=True)` remembers facts about each user, `surefoot memory` shows and deletes them.
- `Auto("cheap", "strong")` begins with a cheap model and changes to a strong one when it is needed.
- `Approval()`: rules about who has to agree, in steps, with deadlines, and nobody decides for themselves. `surefoot approvals` answers from another terminal.
- Whoever decides can change the arguments, and sees what would happen with `@tool(preview=...)`.
- `Keys()` and `CompanyLogin()` prove who asks and who approves. `surefoot key` makes personal keys.
- `@tool(undo=...)`, `result.undo()` and `surefoot undo` take back what an agent did.
- `Agent(require_sources=True)` only gives answers that name real sources, and can let a model compare them.
- `SUREFOOT_SECRET` seals keys, approvals, actions, memory, limits and stops, so that changes, deletions and older copies are noticed. `surefoot audit` shows who did what.
- `Agent(mask=True)` hides private data from the model provider, with known names, a local model for unknown ones, and pictures and PDFs that are read on your computer.
- `Agent(limits=Limits(...))` limits runs and costs of each user and of all together, sets money aside before each step, and `surefoot usage` shows what was used.
- `surefoot stop` ends all runs at once, and `surefoot start` lets them begin again.
- `Agent(guards=[...])` checks questions and answers: `Rules`, `Links`, `Leaks`, or your own function.
- `Agent(outside="ask")` asks before changes after data from outside was read, and shows which arguments come from there.
- `Sandbox()` runs Python code of the model in a closed container.
- `@tool(max_cost=...)` sets money aside before a tool runs.
- `as_user=` for `MCP` and `from_openapi`, `Wallet` and `current_user()`: agents act with the rights of their user.
- `Earned(...)` asks less after people have agreed often enough, and starts again after a no or an undo.
- `surefoot export` and `surefoot forget` show and delete everything about a user.
- With `outside=`, tools that send their arguments away ask, too, after your own data was read.
- `Rules` takes examples, and several models that vote.
- `Wallet` renews tokens with `OAuth(...)`, and `forget` reaches backups that were put back and what others have said.
- Everything that waits has an async form with the same arguments: `abulk`, `aundo`, `aexport`, `aforget`, and those of `Memory`, `Approval`, `Keys`, `Wallet` and `Limits`. `abulk` also takes an async iterator.
- Ctrl+C during `bulk` stops the runs, too, and not only the waiting.
- Verdicts of local models (`Rules`, source checks, reranking, `Auto`) depend much less on chance.
- `surefoot forget NAME --mentions TEXT --in-files` reads pictures, PDFs and other files in the runs of others, and deletes those that show the text. Documents of `Knowledge` with the text are named.
- `Mask(find="gliner/...")` hides single names in small letters and addresses with # or /, finds streets by their form, and leaves titles and jobs such as "Pak" or "our manager" alone.
- Pictures inside of Word, PowerPoint, Excel and PDF files are no longer lost: the model gets them with their place, and `Knowledge(read_images=...)` writes down what they show. Flowcharts drawn with shapes, SmartArt and charts are read out of the file without a model.
- Models that cannot see get the text of a document and a warning. Before, Ollama left pictures out without a word.
- `Agent(read_images=...)` and `Knowledge(read_images=...)` take functions of yours, models, or a list of both. A function returns a text, another picture, or None.
- `Agent(readers=...)` reads other kinds of files. Readers may also return a list with pictures, or another document such as a PDF, and may be async.
- Files given to an agent are read in a thread, and all documents can also be bytes.
- `Agent(durable=True)` and `Flow(durable=True)` go on after a crash: `resume_all()`, `resume()`, `interrupted()`, `pause_all()` and `surefoot resume`. What was finished is not done again.
- `@tool(repeat=True)`, `@tool(was_done=...)`, `call_id()` and `repeat=` for tools from outside say what may happen twice. Otherwise surefoot asks.
- `bulk(..., save=...)` with a durable agent goes on in the middle of an input.
- `SUREFOOT_DATABASE=postgresql://...` keeps everything in Postgres instead of in files, for containers and several servers. `surefoot database` makes the tables, and `--copy` brings the data of the files.
- Files stay open while runs are at work. Agents whose tools change something are about three times as fast.
- A durable run stops when nothing can be written down, instead of telling the model that a tool has failed.
- `agent.later(...)` puts work into a queue, `agent.every("mon-fri 08:00", ...)` does it again and again, and `surefoot work app.py` is the worker. `surefoot jobs` and `surefoot schedule` show what there is. The same for flows.
- `bulk(..., save=...)` with a durable agent also goes on if the program died between the end of a run and the note about it.
- Jobs that wait for an `Approval` make room for others. Hundreds can wait for days, and each one goes on when somebody has decided.
- `surefoot serve app.py` puts agents and flows behind an address: runs, streams, chats, jobs and approvals, each for the person of the key. `API(...)` sets it up, also inside of FastAPI and others.
- `agent.chat(user=..., id=...)` is kept, and goes on in another program, also if the first one died before the answer. Over HTTP, a message with a `key` can be sent again without being done twice.
- `surefoot docker app.py` writes the files for a server, two workers and Postgres in containers.
- Many requests with the same key at the same moment do not get into each other's way.
- `Client` for Python and `surefoot client` for JavaScript talk to `surefoot serve`, and send again what got lost, without doing it twice.
- `surefoot docker --domain ...` adds HTTPS, and `Sandbox()` works in those containers, each of which runs one piece of code and starts again empty.
- `from_openapi` sends an `Idempotency-Key` by itself where a service takes one, or with `once=`, so that nobody has to look after a crash. `surefoot tools`, `serve` and `work` name the tools that would wait for you.
- `@tool(db=connect)` and `flow.step(..., db=connect)`: what a tool writes into your own database is written exactly once, also after a crash.
- Requests without a chat can have a `key`, too, and the clients send every request again if its answer gets lost.
- `API(deciders=[...])`, `/doubts` and `client.doubts()`: people decide over HTTP what to do after a crash, one call at a time. `Agent(on_doubt=...)` tells them.
- Agents and flows behind `surefoot serve` that may change something go on after a crash by themselves. `API(durable=False)` turns it off.
- `from_openapi` knows that Stripe, Adyen, Mollie, Midtrans and Resend take a key for each request, and for how long. `look=` lets surefoot see by itself whether something was done at a service without such keys.
- `from_openapi` can send forms, as Stripe wants them.
- `bulk(..., batch=True)` sends the questions to Claude, OpenAI, Gemini, Groq or Mistral together, for half the price, also for agents with tools. The program may end meanwhile, and nothing is paid for twice.
- `agent.on("stripe", ...)` does something when another service reports something: Stripe, GitHub, Shopify, Midtrans, Xendit, and all with Standard Webhooks. Each event is checked and makes one job.
- `agent.tell("https://...")` lets another program know how jobs end, with signed webhooks that are sent again until they arrive. `read_webhook()` checks them.
- Fixed: a text with the letter U+2028 or U+0085 broke off a streamed answer, and made `bulk` lose a line of its `save` file.
