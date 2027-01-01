"""The surefoot command."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__
from .errors import SurefootError

if TYPE_CHECKING:
    from .agent import Agent
    from .journal import Doubt
    from .mcp import MCP

_APP = '''"""Start with: surefoot dev"""

from surefoot import Agent, tool


@tool(effect="read")
def count_letters(word: str) -> int:
    """Count the letters of a word."""
    return len(word)


assistant = Agent(
    "You are a friendly assistant. Keep answers short.",
    tools=[count_letters],
)
'''
_TOML = """# Used by every environment.
[default]
model = "claude-sonnet-5-6"   # or gpt-..., gemini-..., ollama/<name>

# Used when SUREFOOT_ENV=production.
[production]
record = "metadata"           # keep times and costs, but no texts
max_steps = 15
"""
_TEST = """from app import assistant
from surefoot.testing import Scripted, call


def test_it_uses_the_tool():
    model = Scripted(call("count_letters", word="tree"), "It has 4 letters.")
    result = assistant.copy(model=model).run("How long is the word tree?")
    assert result.text == "It has 4 letters."
    assert model.requests[1].messages[-1]["text"] == "4"
"""
_AGENTS = """# For coding agents

This project uses surefoot. Run `surefoot guide` and read it before you write or change agents.
Run `pytest` after every change. Tests use `surefoot.testing.Scripted`, so they need no key and cost nothing.
"""


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")  # Windows consoles cannot show every character
    parser = argparse.ArgumentParser(prog="surefoot", description="Build, run, watch and test AI agents.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", help="create a project")
    new.add_argument("name")
    dev = sub.add_parser("dev", help="open the playground and the traces in your browser")
    demo = sub.add_parser("demo", help="try the playground without a key")
    dev.add_argument("file", nargs="?", default="app.py")
    for p in (dev, demo):
        p.add_argument("--port", type=int, default=4100)
        p.add_argument("--no-browser", action="store_true")
    run = sub.add_parser("run", help="ask once in the terminal")
    run.add_argument("file")
    run.add_argument("text")
    run.add_argument("--name", help="which agent or flow, if the file has several")
    run.add_argument("--file", action="append", dest="files", help="a picture or document to go with it; repeatable")
    find = sub.add_parser("search", help="search the documents of your agents, and see how the passages were ranked")
    find.add_argument("file")
    find.add_argument("question", nargs="?", default="", help="without it: list the files and what was read")
    find.add_argument("--name", help="which Knowledge, if there are several")
    memory = sub.add_parser("memory", help="see or delete what your agents remember about a user")
    memory.add_argument("file", nargs="?", default="app.py")
    memory.add_argument("--forget", type=int, metavar="NUMBER", help="delete one note")
    memory.add_argument("--forget-all", action="store_true", help="delete everything about this user")
    cases = sub.add_parser("approvals", help="see and decide what waits for a yes")
    cases.add_argument("file", nargs="?", default="app.py")
    cases.add_argument("--as", dest="by", metavar="NAME", help="who you are; shows only what you can decide")
    cases.add_argument("--yes", metavar="ID", help="agree to a request; the beginning of the id is enough")
    cases.add_argument("--no", metavar="ID", help="refuse a request")
    cases.add_argument("--reason", default="", help="why not; the agent reads it")
    cases.add_argument("--change", metavar="JSON", help="with --yes: agree, but with these arguments")
    worker = sub.add_parser("work", help="do the jobs of later() and every(), until you stop it")
    worker.add_argument("file", nargs="?", default="app.py")
    worker.add_argument("--parallel", type=int, default=20, help="how many jobs at the same time")
    worker.add_argument("--once", action="store_true", help="end when nothing is left that can be done now")
    line = sub.add_parser("jobs", help="see what waits, what was done, and what needs you")
    line.add_argument("id", nargs="?", default="", help="show one with its result; the beginning is enough")
    line.add_argument("--status", default="", help="waiting, running, approval, done, failed, doubt or cancelled")
    line.add_argument("--limit", type=int, default=30)
    line.add_argument("--cancel", metavar="ID", help="do not do it, or stop it")
    line.add_argument("--again", metavar="ID", help="try a failed one again, or repeat what was interrupted")
    line.add_argument("--done", metavar="ID", help="what was interrupted was done, so go on after it")
    line.add_argument("--by", default="", help="who does it, for the log")
    clock = sub.add_parser("schedule", help="when the agents in a file begin by themselves")
    clock.add_argument("file", nargs="?", default="app.py")
    place = sub.add_parser("database", help="look at the Postgres of SUREFOOT_DATABASE, and make its tables")
    place.add_argument("--copy", action="store_true", help="bring the data from the files in .surefoot to it")
    again = sub.add_parser("resume", help="go on with runs of durable=True that were interrupted")
    again.add_argument("file", nargs="?", default="app.py")
    again.add_argument("id", nargs="?", default="", help="one run; the beginning is enough. Without it: all of them")
    again.add_argument("--list", action="store_true", help="only show what is unfinished")
    again.add_argument("--failed", action="store_true", help="also try those again that have ended with an error")
    undo = sub.add_parser("undo", help="take back what an agent did; without an id: list what was done")
    undo.add_argument("file", nargs="?", default="app.py")
    undo.add_argument("id", nargs="?", default="", help="an action, or a run for all of its actions")
    undo.add_argument("--by", default="", help="who takes it back, for the record")
    key = sub.add_parser("key", help="personal keys, so that people can prove who they are")
    key.add_argument("what", choices=["add", "list", "revoke"])
    key.add_argument("name", nargs="?", default="", help="a person; for revoke also the id of one key")
    key.add_argument("--days", type=float, default=365, help="how long a new key is valid")
    stop = sub.add_parser("stop", help="emergency stop: end all runs at once, and let no new ones begin")
    stop.add_argument("--agent", default="", help="only this agent or flow")
    stop.add_argument("--tool", default="", help="only this tool")
    stop.add_argument("--reason", default="", help="why; whoever wants to run something reads it")
    start = sub.add_parser("start", help="let everything run again after a stop")
    for p in (stop, start):
        p.add_argument("--by", default="", help="who does it, for the log")
    log = sub.add_parser("audit", help="show who did what, and check that nobody has changed the log")
    log.add_argument("--limit", type=int, default=20)
    log.add_argument(
        "--expect", default="", metavar="MARK", help="a mark you noted down; shows if later lines are gone"
    )
    secret = sub.add_parser(
        "secret", help="make a secret for SUREFOOT_SECRET, so that nobody can forge the stored data"
    )
    secret.add_argument("--webhook", action="store_true", help="make a secret for agent.tell() and agent.on()")
    secret.add_argument(
        "--seal", nargs="*", metavar="FILE", help="trust what is in .surefoot now, with the secret that is set"
    )
    usage = sub.add_parser("usage", help="what was used of the limits")
    usage.add_argument("file", nargs="?", default="app.py")
    for p in (run, find, memory, usage):
        p.add_argument("--user", help="who asks, for a memory and for documents with rules about access")
    trust = sub.add_parser("trust", help="what tools have earned with Earned(...), and how to take it back")
    trust.add_argument("--reset", action="store_true", help="count again from the beginning")
    trust.add_argument("--agent", default="", help="only this agent")
    trust.add_argument("--tool", default="", help="only this tool")
    out = sub.add_parser("export", help="write everything that is stored about a user, as JSON")
    gone = sub.add_parser("forget", help="delete everything that is stored about a user")
    for p in (out, gone):
        p.add_argument("user", nargs="?", default="")
        p.add_argument("--also", nargs="*", default=[], metavar="FILE", help="databases with a path= of their own")
    gone.add_argument("--yes", action="store_true", help="do not ask again")
    gone.add_argument("--by", default="", help="who does it, for the log")
    gone.add_argument("--mentions", nargs="*", default=[], metavar="TEXT",
                      help="also take these texts out of what is stored about others, such as a full name")  # fmt: skip
    gone.add_argument("--in-files", action="store_true",
                      help="with --mentions: also delete files in the runs of others with these texts")  # fmt: skip
    gone.add_argument("--again", action="store_true", help="after a backup was put back: everybody forgotten before")
    runs = sub.add_parser("runs", help="list recorded runs")
    runs.add_argument("--limit", type=int, default=20)
    show = sub.add_parser("show", help="show one recorded run")
    show.add_argument("id")
    log_in = sub.add_parser("login", help="log in to MCP servers in the browser")
    log_out = sub.add_parser("logout", help="forget the login of an MCP server")
    for p in (log_in, log_out):
        p.add_argument("target", nargs="?", default="app.py", help="the address of a server, or a file with agents")
    for name, about in (
        ("tools", "list the tools of the agents in a file, with those from outside"),
        ("lock", "remember what outside tools look like now, and refuse them when they change"),
    ):
        sub.add_parser(name, help=about).add_argument("file", nargs="?", default="app.py")
    serve = sub.add_parser("serve", help="put the agents in a file behind an address, for your app or website")
    serve.add_argument("file", nargs="?", default="app.py")
    serve.add_argument("--mcp", action="store_true", help="as an MCP server instead")
    serve.add_argument("--port", type=int, help="without it, PORT or 8000; with --mcp, standard streams without it")
    serve.add_argument("--host", default="127.0.0.1", help="0.0.0.0 in a container, or to be reached from outside")
    serve.add_argument("--public", action="store_true", help="let everybody use it without a key")
    serve.add_argument("--work", action="store_true", help="also do the jobs of later() and every()")
    serve.add_argument("--key", default="", metavar="VARIABLE", help="environment variable with a key to ask for")
    serve.add_argument("--tools", action="store_true", help="also offer the @tool functions of the file")
    docker = sub.add_parser("docker", help="write a Dockerfile and a compose.yaml with a server, workers and Postgres")
    docker.add_argument("file", nargs="?", default="app.py")
    docker.add_argument("--domain", default="", help="also HTTPS for this domain, with a certificate")
    docker.add_argument("--sandbox", action="store_true", help="also containers for Sandbox(), if they are not noticed")
    slack = sub.add_parser("slack", help="make the app in Slack for an agent, and try its tokens")
    slack.add_argument("file", nargs="?", default="app.py")
    whats = sub.add_parser("whatsapp", help="connect an agent with a number in WhatsApp, and try its token")
    whats.add_argument("file", nargs="?", default="app.py")
    sub.add_parser("client", help="write surefoot.js, with which a website or a Node program talks to `surefoot serve`")
    clear = sub.add_parser("clear", help="delete recorded runs")
    clear.add_argument("--older-than", type=float, default=0, metavar="DAYS")
    prices = sub.add_parser("prices", help="list the known prices")
    prices.add_argument("search", nargs="?", default="", help="part of a name, for example flux")
    sub.add_parser("guide", help="print the guide for coding agents")
    args = parser.parse_args(argv)
    try:
        return int(globals()[f"_{args.command}"](args) or 0)
    except SurefootError as error:
        print(f"surefoot: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:  # for example `surefoot runs | head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


def _new(args: argparse.Namespace) -> None:
    folder = Path(args.name)
    if folder.exists():
        raise SurefootError(f"{folder} already exists.")
    folder.mkdir(parents=True)
    contents = {
        "app.py": _APP,
        "surefoot.toml": _TOML,
        "test_app.py": _TEST,
        "AGENTS.md": _AGENTS,
        ".gitignore": ".surefoot/\n",
    }
    for name, text in contents.items():
        (folder / name).write_text(text, "utf-8")
    print(f"Created {folder}. Next:\n\n  cd {folder}\n  export ANTHROPIC_API_KEY=...\n  surefoot dev")


def _dev(args: argparse.Namespace) -> None:
    from .dev.server import serve

    try:
        serve(Path(args.file), args.port, not args.no_browser)
    except OSError as error:
        raise SurefootError(f"Port {args.port} cannot be used ({error}). Try --port {args.port + 1}.") from None


def _demo(args: argparse.Namespace) -> None:
    args.file = str(Path(__file__).parent / "demo" / "app.py")
    _dev(args)


def _run(args: argparse.Namespace) -> None:
    from .load import load

    found = load(Path(args.file))
    name = args.name or next(iter(found))
    if name not in found or (len(found) > 1 and not args.name):
        raise SurefootError(f"Choose one with --name: {', '.join(found)}.")
    extra: dict[str, Any] = {"files": args.files} if args.files else {}
    if args.user is None and os.environ.get("SUREFOOT_KEY"):
        # A proven name, for approvals that want one.
        identity = getattr(getattr(found[name], "approve", None), "identity", None)
        args.user = identity.verify(os.environ["SUREFOOT_KEY"]) if identity else None
    stream = found[name].stream(args.text, user=args.user, **extra)
    streamed = False
    for event in stream:
        if event.type == "text":
            print(event.text, end="", flush=True)
            streamed = True
        elif event.type == "tool_start":
            print(f"{chr(10) if streamed else ''}[{event.name}]", file=sys.stderr)
            streamed = False
    print("" if streamed else stream.result().text)
    for file in stream.result().files:
        print(f"[file {file.name}]", file=sys.stderr)


def _search(args: argparse.Namespace) -> None:
    from .loop import submit

    tools = {t.name: t for a in _agents(args.file) for t in a.tools.values()}
    found = {name: t.knowledge for name, t in tools.items() if hasattr(t, "knowledge")}
    if not found:
        raise SurefootError(f"The agents in {args.file} have no Knowledge in their tools.")
    name = args.name or next(iter(found))
    if name not in found or (len(found) > 1 and not args.name):
        raise SurefootError(f"Choose one with --name: {', '.join(found)}.")
    if args.question:
        print(found[name].search(args.question, user=args.user).table())
        return
    files = submit(found[name].overview()).result()
    for f in files:
        print(
            f"{f['passages']:>6} passages  {f['path']}"
            + (f"  ({'' if f['passages'] else 'not used: '}{f['problem']})" if f["problem"] else "")
        )
    print(f"{len(files)} files, {sum(f['passages'] for f in files)} passages")


def _approvals(args: argparse.Namespace) -> None:
    import json

    found = [a for a in dict.fromkeys(a.approval for a in _agents(args.file)) if a]
    if not found:
        raise SurefootError(f"The agents in {args.file} do not use Approval.")
    if not (args.yes or args.no):
        cases = {c.id: c for a in found for c in a.waiting(args.by)}
        for case in cases.values():
            print(case, *(f"    {line}" for line in case.preview.splitlines()), sep="\n")
        print(f"{len(cases)} waiting")
        return
    change = None
    if args.change:
        try:
            change = json.loads(args.change)
        except ValueError as error:
            raise SurefootError(f"--change is not JSON: {error}") from None
    wanted = args.yes or args.no
    for i, approval in enumerate(found):
        try:
            approval.get(wanted)
        except SurefootError:
            if i == len(found) - 1:
                raise
            continue
        by = args.by
        if approval.identity:  # a name on the command line proves nothing
            from getpass import getpass

            by = approval.identity.verify(os.environ.get("SUREFOOT_KEY") or getpass("Your key or login token: "))
        elif not by:
            raise SurefootError("Say who you are: --as NAME.")
        if args.no:
            print(approval.refuse(wanted, by=by, reason=args.reason))
        else:
            print(approval.approve(wanted, by=by, arguments=change))
        return


def _work(args: argparse.Namespace) -> int:
    from .load import load
    from .waiting import work

    apps = load(Path(args.file)).values()
    clocks = sum(len(a.schedules) for a in apps)
    if not args.once:
        names = ", ".join(a.name for a in apps)
        for kind, name in (("telegram", "Telegram"), ("slack", "Slack"), ("whatsapp", "WhatsApp")):
            if there := [a.name for a in apps if any(b.kind == kind for b in getattr(a, "bots", ()))]:
                print(f"In {name}: {', '.join(there)}.", flush=True)
        print(f"Works for {names}, with {clocks} schedules. Ctrl+C stops it in good order.", flush=True)
    _tell_waiting(list(apps))
    done, failed = work(*apps, parallel=args.parallel, once=args.once, tell=lambda text: print(text, flush=True))
    print(f"{done} done, {failed} failed or in doubt")
    return int(args.once and failed > 0)


def _tell_waiting(apps: list[Any]) -> None:
    """Better to hear it now than after a crash."""
    from .waiting import inside

    names = {t.name: 0 for app in apps for a in inside(app) for t in a.tools.values()
             if t.after_crash == "waits"}  # fmt: skip
    if names:
        print(f"If the program dies in the middle of {', '.join(names)}, nobody knows whether it was done, and the run "
              "waits for you. was_done= can look by itself: `surefoot guide`, \"Go on after a crash\".",
              file=sys.stderr)  # fmt: skip


def _jobs(args: argparse.Namespace) -> None:
    from .waiting import find, listed

    if wanted := args.cancel or args.again or args.done:
        job = find(wanted)
        if args.cancel:
            changed = job.cancel(by=args.by)
        elif args.done:
            changed = job.decide("done", by=args.by)
        else:
            changed = job.decide("again", by=args.by) or job.again(by=args.by)
        print(job.refresh())
        if not changed:
            raise SurefootError(f"Nothing was changed, because the job is {job.status}.")
        return
    if args.id:
        job = find(args.id)
        print(job)
        print(f"  tries {job.tries}, user {job.user or 'nobody'}, run {job.run or 'none yet'}")
        if job.text or job.output is not None:
            print(job.text or job.output)
        return
    found = listed(args.status, limit=args.limit)
    print(*found, f"{len(found)} jobs", sep="\n")


def _schedule(args: argparse.Namespace) -> None:
    from .load import load

    found = [s for a in load(Path(args.file)).values() for s in a.schedules]
    print(*sorted(found, key=lambda s: s.next), f"{len(found)} schedules", sep="\n")


def _database(args: argparse.Namespace) -> None:
    from .move import copy, prepare

    print(prepare())
    if args.copy:
        found = ", ".join(f"{n} {what}" for what, n in copy().items())
        print(f"Copied: {found or 'nothing'}. The files stay as they are. Delete them when everything works.")


def _resume(args: argparse.Namespace) -> int:
    from .load import load

    found = [a for a in load(Path(args.file)).values() if a.durable or (a.name and a.interrupted())]
    if not found:
        raise SurefootError(f"Nothing in {args.file} has durable=True, or waits for somebody.")
    waiting = [(a, run) for a in found for run in a.interrupted() if run.id.startswith(args.id)]
    if args.list:
        for _, run in waiting:
            print(run)
        print(f"{len(waiting)} unfinished")
        return 0
    if args.id:
        if len(waiting) != 1:
            raise SurefootError(f"No single unfinished run starts with {args.id!r}.")
        app, run = waiting[0]
        print(app.resume(run.id, doubt=_in_doubt).text)
        return 0
    wrong = 0
    for app in found:
        # One after the other, because each of them may have a question.
        for item in app.resume_all(doubt=_in_doubt, failed=args.failed, parallel=1):
            print(f"{item.run}  {item.error or str(item.output)[:200]}")
            wrong += bool(item.error)
    return int(wrong > 0)


def _in_doubt(doubt: Doubt) -> str | None:
    """Ask in the terminal. Without one, the run goes on waiting."""
    if not sys.stdin.isatty():
        return None
    print(f"\n{doubt}.\nLook whether it was done. The key it had was {doubt.key}.")
    answers = {"d": "done", "a": "again", "s": "stop", "l": None}
    while (said := input("[d]one, do it [a]gain, [s]top the run, or [l]ater? ").strip().lower()[:1]) not in answers:
        pass
    return answers[said]


def _undo(args: argparse.Namespace) -> None:
    from .actions import list_actions, undo_action, undo_run
    from .loop import submit

    if not args.id:
        done = list_actions()
        for action in done:
            print(f"{datetime.fromtimestamp(action.at):%Y-%m-%d %H:%M}  {action.agent or 'agent'}  {action}")
        print(f"{len(done)} actions")
        return
    tools: dict[str, Any] = {}
    for agent in _agents(args.file):
        submit(agent.load()).result()
        tools |= agent.tools
    if list_actions(args.id, 1):
        for action in submit(undo_run(args.id, tools, args.by)).result():
            print(action)
        return
    try:
        print(submit(undo_action(args.id, tools, args.by)).result())
    except SurefootError:
        raise
    except Exception as error:  # from the tool
        raise SurefootError(f"Undoing failed: {type(error).__name__}: {error}") from None


def _key(args: argparse.Namespace) -> None:
    from .identity import Keys

    keys = Keys()
    if args.what == "list":
        for k in keys.list():
            ends = "without end" if k["expires"] is None else f"until {datetime.fromtimestamp(k['expires']):%Y-%m-%d}"
            state = "revoked" if k["revoked"] else "used" if k["used"] else "never used"
            print(f"{k['id']}  {k['person']:<24} {ends:<18} {state}")
    elif not args.name:
        raise SurefootError(f"Whose key? surefoot key {args.what} NAME")
    elif args.what == "add":
        print(keys.add(args.name, days=args.days))
        print(f"This is the key of {args.name}. It is not shown again. They set it as SUREFOOT_KEY.", file=sys.stderr)
    else:
        print(f"Revoked {keys.revoke(args.name)} keys.")


def _stop(args: argparse.Namespace) -> None:
    from .switch import stop

    stop(agent=args.agent, tool=args.tool, reason=args.reason, by=args.by)
    print("Stopped. Tools that are at work now finish. `surefoot start` lets everything run again.")


def _start(args: argparse.Namespace) -> None:
    from .switch import resume

    print("Everything may run again." if resume(by=args.by) else "Nothing was stopped.")


def _audit(args: argparse.Namespace) -> None:
    from . import audit
    from .guard import SECRET

    for e in reversed(audit.entries(args.limit)):
        more = "  ".join(f"{k}={v}" for k, v in e.data.items() if v not in ("", None))
        print(f"{e.n:>6}  {datetime.fromtimestamp(e.at):%Y-%m-%d %H:%M:%S}  {e.what:<12} {e.who:<16} {more}")
    count, mark = audit.check(args.expect)
    print(f"{count} lines, none was changed. Mark: {mark[:16]}" if count else "Nothing has happened yet.")
    if not os.environ.get(SECRET):
        print(f"Without {SECRET}, somebody could write the whole log anew. See `surefoot secret`.", file=sys.stderr)


def _secret(args: argparse.Namespace) -> None:
    import secrets

    from .audit import reseal
    from .guard import SECRET

    if args.seal is not None:
        from .persons import forget_again

        print("Sealed " + ", ".join(f"{n} {what}" for what, n in reseal(args.seal).items()) + ".")
        if gone := forget_again(args.seal):  # a backup may have brought somebody back
            print(f"People who were forgotten before were in there. Deleted again: {gone}.")
        return
    if args.webhook:
        import base64

        print(f"whsec_{base64.b64encode(secrets.token_bytes(32)).decode()}")
        return
    print(secrets.token_urlsafe(32))
    print(f"Keep it outside of .surefoot, and set it as {SECRET} for every program that uses the folder. If there are "
          "keys and approvals already, run `surefoot secret --seal` once after that.", file=sys.stderr)  # fmt: skip


def _usage(args: argparse.Namespace) -> None:
    found = [a for a in _agents(args.file) if a.limits]
    if not found:
        raise SurefootError(f"The agents in {args.file} have no limits.")
    for agent in found:
        assert agent.limits is not None  # noqa: S101
        used = agent.limits.usage(args.user, agent.name)
        print(f"{agent.name or 'agent'}, {args.user or 'everybody'}")
        for span in ("day", "month"):
            print(f"  last {span:<6} {used[f'runs_{span}']:>6.0f} runs  ${used[f'cost_{span}']:.4f}")


def _memory(args: argparse.Namespace) -> None:
    found = {(m.name, str(m.path)): m for a in _agents(args.file) if (m := a.memory)}
    if not found:
        raise SurefootError(f"The agents in {args.file} have no memory. Give one memory=True.")
    for (name, _), m in found.items():
        title = f"{name}: " if name else ""
        if args.forget_all:
            print(f"{title}deleted {m.forget_all(args.user)} notes")
        elif args.forget is not None:
            print(title + ("deleted" if m.forget(args.forget, args.user) else f"there is no note {args.forget}"))
        else:
            notes = m.notes(args.user)
            print("\n".join([f"{title}{len(notes)} notes", *map(str, notes)]))


def _trust(args: argparse.Namespace) -> None:
    from .earned import lose, standings

    if args.reset:
        print(f"{lose(args.agent, args.tool, 'reset by hand')} tools have to begin again.")
        return
    found = [s for s in standings() if args.agent in ("", s.agent) and args.tool in ("", s.tool)]
    for s in found:
        print(f"{s.agent}  {s.tool}  {s.yes} times yes in a row, last {datetime.fromtimestamp(s.asked):%Y-%m-%d %H:%M}")
    if not found:
        print("Nothing yet.")


def _export(args: argparse.Namespace) -> None:
    import json

    from .persons import export

    if not args.user:
        raise SurefootError("Whom? surefoot export NAME")
    print(json.dumps(export(args.user, args.also), ensure_ascii=False, indent=2, default=str))


def _forget(args: argparse.Namespace) -> None:
    from .persons import export, find_documents, find_in_files, find_mentions, forget, forget_again

    if args.again:
        gone = forget_again(args.also)
        print(f"Deleted again: {', '.join(f'{n} {what}' for what, n in gone.items()) or 'nothing'}.")
        return
    if not args.user:
        raise SurefootError("Whom? surefoot forget NAME")
    stored = export(args.user, args.also)
    sent = stored.pop("sent_to")
    found = {k: len(v) for k, v in stored.items() if k != "user" and v}
    others = find_mentions(args.user, args.mentions, args.also)
    if args.in_files and not args.mentions:
        raise SurefootError("--in-files needs the texts to look for: --mentions NAME")
    if documents := find_documents(args.mentions, args.also) if args.mentions else []:
        print(f"These documents of your Knowledge have it in them. Change them yourself: {', '.join(documents)}")
    shown = None
    if args.in_files:
        print("Reading the files of others. That takes about a second for each picture.", flush=True)
        shown = find_in_files(args.user, args.mentions, args.also)
        for file in shown.found:
            print(f"  shows it: {file}")
        for file in shown.unread:
            print(f"  not read, so look yourself: {file}")
    if not found and not (others and args.mentions) and not (shown and shown.found):
        print(f"Nothing is stored about {args.user}.")
        return
    print(f"Stored about {args.user}: {', '.join(f'{n} {what}' for what, n in found.items()) or 'nothing'}.")
    if others:
        note = "They are cleared, too." if args.mentions else "To clear them, too: --mentions NAME."
        print(f"{others} places of other users mention this. {note}")
    if shown and shown.found:
        print(f"{len(shown.found)} files are deleted as a whole. The runs of the others stay, without these files.")
    if not args.yes and input("This cannot be undone. Write the name again to delete it: ").strip() != args.user:
        print("Nothing was deleted.")
        return
    gone = forget(args.user, args.also, by=args.by, mentions=args.mentions, in_files=shown or False)
    print(f"Deleted: {', '.join(f'{n} {what}' for what, n in gone.items())}. The log keeps its lines without the name.")
    if sent:
        print(f"Texts went to {', '.join(sent)}. What they have kept is up to your contract with them, so ask them.")


def _runs(args: argparse.Namespace) -> None:
    from .record import list_runs

    for r in list_runs(args.limit):
        when = datetime.fromtimestamp(r["started"]).strftime("%Y-%m-%d %H:%M:%S")
        took = f"{r['ended'] - r['started']:.1f}s" if r["ended"] else ""
        cost = "?" if r["cost"] is None else f"${r['cost']:.4f}"
        print(
            f"{r['id']}  {when}  {r['status']:<8} {took:>7} {cost:>9}  {r['name']:<14.14} {(r['input'] or '')[:50]!r}"
        )


def _show(args: argparse.Namespace) -> int:
    from .engine import amounts
    from .record import get_run

    run = get_run(args.id)
    if run is None:
        raise SurefootError(f"No single run starts with {args.id!r}. See `surefoot runs`.")

    def tree(r: dict, deep: int) -> None:  # type: ignore[type-arg]
        pad = "  " * deep
        print(f"{pad}{r['name'] or r['kind']}  {r['status']}  {r['input'] or ''!r:.80}")
        inside = [(e["at"], e) for e in r["events"]] + [(c["started"], c) for c in r["runs"]]
        for _, item in sorted(inside, key=lambda pair: pair[0]):
            if "events" in item:
                tree(item, deep + 1)
            elif item["kind"] not in ("tool_start", "step_start"):
                d = item["data"]
                text = d.get("result") or d.get("text") or d.get("output") or d.get("error") or d.get("answer") or ""
                if item["kind"] == "search":
                    text = f"{d.get('question', '')!r}, {sum(1 for c in d.get('candidates', ()) if c['after'])} used"
                if item["kind"] == "use":
                    cost = "cost unknown" if d["cost"] is None else f"${d['cost']:.4f}"
                    text = f"{amounts({d['unit']: d['quantity']})}, {cost}"
                if not text and d.get("calls"):
                    text = "calls " + ", ".join(c["name"] for c in d["calls"])
                text = " ".join(str(text).split())[:90]
                print(f"{pad}  {item['seconds']:7.2f}s  {item['kind']:<9} {item['name']:<24.24} {text}")
        if r["output"]:
            print(f"{pad}  => {r['output'][:300]}")

    tree(run, 0)
    return 0


def _agents(file: str) -> list[Agent]:
    from .agent import Agent
    from .load import load

    found: list[Any] = []
    for app in load(Path(file)).values():
        found += [app] if isinstance(app, Agent) else [s.work for s in getattr(app, "steps", {}).values()]
    return list(dict.fromkeys(a for a in found if isinstance(a, Agent)))


def _servers(target: str) -> list[MCP]:
    from .mcp import MCP

    if target.startswith(("https://", "http://")):
        return [MCP(target)]
    found = [s for a in _agents(target) for s in a.sources if isinstance(s, MCP) and s.url and not s.key]
    if not found:
        raise SurefootError(f"The agents in {target} use no MCP server with an address and without a key.")
    return list({s.url: s for s in found}.values())


def _login(args: argparse.Namespace) -> None:
    from .login import login
    from .loop import submit

    for server in _servers(args.target):
        done = submit(login(server)).result()
        print(f"Logged in to {server.label}." if done else f"{server.label} needs no login.")


def _logout(args: argparse.Namespace) -> None:
    from .login import forget

    for server in _servers(args.target):
        print(f"Forgot the login of {server.label}." if forget(server.url) else f"No login for {server.label}.")


def _tools(args: argparse.Namespace) -> None:
    from .loop import submit

    for agent in _agents(args.file):
        submit(agent.load()).result()
        print(agent.name or "agent")
        for t in agent.tools.values():
            where = f"  [{t.source}]" if t.source else ""
            about = " ".join(t.description.split())[:80]
            print(f"  {'asks first' if t.ask else 'runs freely':<12} {t.name:<32} {about}{where}")
        if waits := [t.name for t in agent.tools.values() if t.after_crash == "waits"]:
            print(f"  After a crash in the middle of these, a durable run waits for you: {', '.join(waits)}")


def _lock(args: argparse.Namespace) -> None:
    from .loop import submit
    from .outside import LOCK_FILE, lock

    changes = submit(lock(s for a in _agents(args.file) for s in a.sources)).result()
    if not changes:
        raise SurefootError(f"The agents in {args.file} use no tools from outside.")
    for label, lines in changes.items():
        print(f"{label}: {'no changes' if not lines else ''}")
        print("".join(f"  {line}\n" for line in lines), end="")
    print(f"Wrote {LOCK_FILE}. Look at the difference, then keep the file with your code.")


def _docker(args: argparse.Namespace) -> None:
    from .docker import write

    print("\n".join(write(Path(args.file), args.domain.lower(), args.sandbox)))
    print("\nNext: docker compose up -d --build")


def _slack(args: argparse.Namespace) -> None:
    import asyncio

    from .slack import Slack, look, make_app

    bots = [(a, b) for a in _agents(args.file) for b in a.bots if isinstance(b, Slack)]
    if not bots:
        raise SurefootError(f"No agent in {args.file} is in Slack. Add this below it: agent.slack()")
    for agent, bot in bots:
        try:
            bot.check()
        except SurefootError as error:
            print(f"""{agent.name}: {error}

1. Open this page, choose your workspace, and say yes to everything:

   {make_app(agent.name, agent.description or "")}

2. Under "Install App", install it. Copy the "Bot User OAuth Token":
   export {bot.bot_token}=xoxb-...
3. Under "Basic Information", "App-Level Tokens", make one with the scope connections:write:
   export {bot.app_token}=xapp-...
4. Run `surefoot slack {args.file}` again. It tries the tokens.
""")
            raise SystemExit(1) from None
        print(f"{agent.name}: {asyncio.run(look(bot))}")
    print(f"\nNext: surefoot work {args.file}")


def _whatsapp(args: argparse.Namespace) -> None:
    import asyncio

    from .whatsapp import WhatsApp, look

    bots = [(a, b) for a in _agents(args.file) for b in a.bots if isinstance(b, WhatsApp)]
    if not bots:
        raise SurefootError(f"No agent in {args.file} is in WhatsApp. Add this below it: agent.whatsapp()")
    for agent, bot in bots:
        try:
            bot.check()
        except SurefootError as error:
            number = "" if bot.number.isdigit() else f'\n   export {bot.number}=...   the "Phone number ID"'
            print(f"""{agent.name}: {error}

1. At developers.facebook.com/apps, make an app with WhatsApp. It gives you a number for tests.
2. Under "WhatsApp", "API Setup":{number}
   export {bot.token}=...   the access token. The one on that page is good for a day. For one that stays, make a
   system user in the business settings, with the rights whatsapp_business_messaging and whatsapp_business_management.
3. Under "App settings", "Basic":
   export {bot.secret}=...   the "App secret"
4. Run `surefoot whatsapp {args.file}` again. It tries the token, and says what to do next.
""")
            raise SystemExit(1) from None
        print(f"{agent.name}: it has the number {asyncio.run(look(bot))}, and the token works.")
        print(f"""
Next: surefoot serve {args.file} --work, at an address with HTTPS.
Then, in your app at Meta, "WhatsApp", "Configuration":
  Callback URL: https://YOUR-ADDRESS/whatsapp
  Verify token: {bot.proof()}
  Webhook fields: subscribe to "messages"
""")


def _client(args: argparse.Namespace) -> None:
    file = Path("surefoot.js")
    if file.exists():
        raise SurefootError(f"{file} is there already.")
    file.write_text(Path(__file__).with_name("client.js").read_text("utf-8"), "utf-8")
    print(f"Wrote {file}. It begins with an example.")


def _serve(args: argparse.Namespace) -> None:
    if args.mcp:
        _serve_mcp(args)
        return
    from .api import API, serve
    from .load import load

    if args.key or args.tools:
        raise SurefootError("--key and --tools are for --mcp. Keys for people: surefoot key add NAME.")
    apps = load(Path(args.file))
    own = [v for v in vars(sys.modules["surefoot_app"]).values() if isinstance(v, API)]
    if len(own) > 1:
        raise SurefootError(f"There are {len(own)} APIs in {args.file}. Keep one.")
    if own and args.public:
        raise SurefootError(f"{args.file} has an API(...) of its own. Write public=True there.")
    api = own[0] if own else API(public=args.public)
    api.work = api.work or args.work
    if not api.apps:
        api.add(*apps.values())
    if api.identity is None and args.host not in ("127.0.0.1", "localhost", "::1"):
        print("Everybody who can reach this server can use it, and spend your money.", file=sys.stderr)
    elif api.identity:
        print("Who wants to use it needs a key: surefoot key add NAME", file=sys.stderr)
    if names := sorted({w.name for a in api.apps.values() for w in a.webhooks}):
        print(f"Webhooks: {', '.join(f'/webhooks/{n}' for n in names)}. What they bring is done by "
              f"{'this program' if api.work else f'a worker: surefoot work {args.file}, or serve with --work'}.",
              file=sys.stderr)  # fmt: skip
    chats = [(n, a) for n, a in api.apps.items() if getattr(a, "site", None)]
    here = f"http://localhost:{args.port or int(os.environ.get('PORT') or 8000)}"
    for name, app in chats:
        print(f"Try the chat of {name}: {here}/widget/{name}/try", file=sys.stderr)
        limits = getattr(app, "limits", None)
        if not limits or not any(limits.totals.values()):
            print(f"Everybody can use it and spend your money. Give {name} limits=Limits(total_per_day=5), in dollars.",
                  file=sys.stderr)  # fmt: skip
    if any(getattr(a, "people", None) for a in api.apps.values()):
        print(f"People take over conversations at {here}/desk", file=sys.stderr)
    if not api.work and (bots := [a.name for a in api.apps.values() if getattr(a, "bots", ())]):
        print(f"The bots of {', '.join(bots)} need a worker: surefoot work {args.file}, or serve with --work.",
              file=sys.stderr)  # fmt: skip
    _tell_waiting([a for a in api.apps.values() if api.work or api.keeps(a)])
    serve(api, args.host, args.port or int(os.environ.get("PORT") or 8000))


def _serve_mcp(args: argparse.Namespace) -> None:
    from .load import load, load_tools
    from .outside import secret
    from .serve import Server, serve_http, serve_stdio

    if args.key and args.port is None:
        raise SurefootError("--key is for --port. Over standard streams there is nobody else.")
    printed, sys.stdout = sys.stdout, sys.stderr  # what the file prints must not get into the protocol
    try:
        server = Server(load(Path(args.file)), load_tools() if args.tools else [])
    finally:
        sys.stdout = printed
    if args.port is None:
        serve_stdio(server)
        return
    try:
        serve_http(server, args.port, secret(f"${args.key}") if args.key else "")
    except OSError as error:
        raise SurefootError(f"Port {args.port} cannot be used ({error}).") from None


def _prices(args: argparse.Namespace) -> None:
    from .models.prices import PRICES, find_price
    from .unit_prices import UNIT_PRICES, list_prices

    wanted = args.search.lower().replace("_", "-")
    for name in (n for n in PRICES if wanted in n):
        p = find_price(name)
        if p:
            print(f"{name:<30} ${p.input:g} in, ${p.output:g} out, ${p.cached:g} from cache, per million tokens")
    for name in (n for n in UNIT_PRICES if wanted in n):
        for unit, rate in list_prices(name).items():
            first, more = rate if isinstance(rate, tuple) else (rate, rate)
            each, shown = (1_000_000, f"million {unit}s") if first < 0.0001 else (1, unit)
            print(f"{name:<30} ${first * each:g} per {shown}" + (f", ${more:g} for each more" if more != first else ""))


def _clear(args: argparse.Namespace) -> None:
    from .record import clear

    print(f"Deleted {clear(args.older_than)} runs.")


def _guide(_: argparse.Namespace) -> None:
    print(files("surefoot").joinpath("GUIDE.md").read_text("utf-8"))
