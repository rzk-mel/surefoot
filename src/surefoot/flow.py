"""Flows: steps that you connect yourself, with branches, loops and parallel work."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import time
import traceback
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .agent import Agent, Emit, Runnable
from .engine import Result, Run, _money
from .engine import running as around
from .errors import LimitReached, SurefootError
from .journal import (
    Done,
    Doubt,
    Held,
    InDoubt,
    NotKept,
    Paused,
    Taken,
    ask_about,
    busy,
    dumps,
    job,
    keepable,
    kind_of,
    place,
    revive,
)
from .schema import to_text
from .switch import Stopped
from .tools import _threads

END = "END"


@dataclass
class FlowResult(Result):
    """The outcome of a flow. ``state`` holds the latest output of every step."""

    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Step:
    name: str
    work: Any
    after: list[str]
    prompt: Any
    retry: int
    timeout: float | None
    repeat: bool = False


@dataclass
class _Branch:
    choose: Callable[..., Any]
    to: dict[Any, str]


class Flow(Runnable):
    """Connect functions, agents and other flows.

    A step runs when everything in its ``after`` is done. Steps that do not
    wait for each other run at the same time.

    With ``durable=True``, every step is written down, and ``resume_all()`` goes on after the program has died.
    """

    def __init__(self, name: str = "", *, description: str = "", max_steps: int = 100, durable: bool = False,
                 on_doubt: Callable[[Doubt], Any] | None = None) -> None:  # fmt: skip
        self.name, self.description, self.max_steps, self.durable = name, description, max_steps, durable
        self.on_doubt = on_doubt
        self.steps: dict[str, _Step] = {}
        self.branches: dict[str, _Branch] = {}

    def __repr__(self) -> str:
        return f"Flow({self.name or 'unnamed'}, steps={list(self.steps)})"

    def step(
        self,
        name: str,
        work: Any,
        *,
        after: str | Iterable[str] = (),
        prompt: str | Callable[..., str] | None = None,
        retry: int = 0,
        timeout: float | None = None,
        repeat: bool = False,
        db: Callable[[], Any] | None = None,
    ) -> Flow:
        """Add a step.

        A function gets what it names: ``input`` is what the flow was given, ``state`` is everything, and any
        step name is the output of that step. An agent gets the input and the outputs of the steps before it,
        or what ``prompt`` says, for example ``prompt="Shorten this: {write}"``.

        ``repeat=True`` says that a function may run again if the program died in the middle of it. That is also so with
        ``retry``. Agents and flows go on where they were. With ``db``, a function that opens a connection to your own
        database, the function gets it as its first parameter ``db``, and what it writes there is written exactly once.
        """
        if name in self.steps:
            raise SurefootError(f"There already is a step called {name!r}.")
        if not name.isidentifier() or name in ("input", "state", END):
            raise SurefootError(f"{name!r} cannot be a step name. Use letters, digits and _, and not input or state.")
        if not isinstance(work, Runnable) and not callable(work):
            raise SurefootError(f"Step {name!r} needs a function, an Agent or a Flow, not {type(work).__name__}.")
        if prompt is not None and not isinstance(work, Agent):
            raise SurefootError(f"Step {name!r}: prompt only works with an agent.")
        if isinstance(work, Runnable) and not work.name:
            work.name = name  # so that the trace is readable
        if db is not None:
            if isinstance(work, Runnable):
                raise SurefootError(f"Step {name!r}: db= goes with a function.")
            from .exact import exactly_once

            work, repeat = exactly_once(work, db, timeout, "step"), True
        before = [after] if isinstance(after, str) else list(after)
        self.steps[name] = _Step(name, work, before, prompt, retry, timeout, repeat or bool(retry))
        return self

    def branch(self, step: str, choose: Callable[..., Any], to: Iterable[str] | dict[Any, str]) -> Flow:
        """Choose what comes after a step.

        ``choose`` works like a step function and returns the next step, a list of steps, or END. With a dict,
        it returns one of the keys: ``flow.branch("check", lambda check: check.ok, {True: END, False: "write"})``.
        """
        if step in self.branches:
            raise SurefootError(f"Step {step!r} already has a branch.")
        self.branches[step] = _Branch(choose, dict(to) if isinstance(to, dict) else {name: name for name in to})
        return self

    def check(self) -> None:
        """Find mistakes in the connections. Runs before every start."""
        if not self.steps:
            raise SurefootError("The flow has no steps yet. Add one with flow.step(name, work).")
        names = f"Steps: {', '.join(self.steps)}."
        for s in self.steps.values():
            for name in s.after:
                if name not in self.steps:
                    raise SurefootError(f"Step {s.name!r} comes after {name!r}, which does not exist. {names}")
            if not isinstance(s.work, Runnable):
                self._arguments(s.work, f"Step {s.name!r}")
        for name, b in self.branches.items():
            if name not in self.steps:
                raise SurefootError(f"There is a branch after {name!r}, which does not exist. {names}")
            for target in b.to.values():
                if target != END and target not in self.steps:
                    raise SurefootError(
                        f"The branch after {name!r} can go to {target!r}, which does not exist. {names}"
                    )
            self._arguments(b.choose, f"The branch after {name!r}")
        if not self._first():
            raise SurefootError("Every step waits for another one, so nothing can start. Give one step no `after`.")
        if unused := set(self.steps) - self._reach(self._first()):
            raise SurefootError(f"Nothing leads to step {sorted(unused)[0]!r}.")

    def _arguments(self, function: Callable[..., Any], where: str) -> list[str]:
        """The names a function asks for."""
        wanted = []
        for p in inspect.signature(function).parameters.values():
            if p.name in ("input", "state") or p.name in self.steps:
                wanted.append(p.name)
            elif p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                raise SurefootError(
                    f"{where} asks for {p.name!r}. It can use input, state, or a step name: {', '.join(self.steps)}."
                )
        return wanted

    def _first(self) -> list[str]:
        """Steps without `after`, except those that only a branch leads to."""
        free = [s.name for s in self.steps.values() if not s.after]
        chosen = {target for b in self.branches.values() for target in b.to.values()}
        first = [name for name in free if name not in chosen]
        for name in free:  # the start of a loop is also the target of a branch
            if name not in self._reach(first):
                first.append(name)
        return first

    def _next(self, name: str) -> list[str]:
        if name in self.branches:
            return [t for t in self.branches[name].to.values() if t != END]
        return [s.name for s in self.steps.values() if name in s.after]

    def _reach(self, start: Iterable[str]) -> set[str]:
        """Everything that may still run after these steps, including themselves."""
        seen, todo = set(), list(start)
        while todo:
            if (name := todo.pop()) not in seen:
                seen.add(name)
                todo += self._next(name)
        return seen

    def mermaid(self) -> str:
        """The flow as a Mermaid diagram, which GitHub can draw."""
        self.check()
        lines = ["flowchart TD", *(f"    start([input]) --> {name}" for name in self._first())]
        for s in self.steps.values():
            shape = f"[[{s.name}]]" if isinstance(s.work, Runnable) else f"[{s.name}]"
            lines.append(f"    {s.name}{shape}")
            if s.name in self.branches:
                for key, target in self.branches[s.name].to.items():
                    label = "" if key == target else f"|{key}|"
                    lines.append(f"    {s.name} -.->{label} {'finish([end])' if target == END else target}")
            else:
                lines += [f"    {s.name} --> {t}" for t in self._next(s.name)]
        return "\n".join(lines)

    # -- running -----------------------------------------------------------

    def _start(self, given: Any, emit: Emit | None, **extra: Any) -> tuple[Run, Awaitable[FlowResult]]:
        user, chat, durable = extra.pop("user", None), extra.pop("_chat", None), extra.pop("_durable", False)
        outside = extra.pop("outside", False)
        if extra:
            raise TypeError(f"unknown argument {next(iter(extra))!r}")
        run = Run("flow", self.name, "", given, emit, user)
        run.durable = durable
        if outside:
            run.origins.add("the request", to_text(given))
            run.outside = "ask" if outside == "ask" else run.outside
        if chat:
            chat.join(run)
        return run, self._begin(given, run)

    _what = "flow"

    def _revive(self, run: Run) -> Awaitable[FlowResult]:
        return self._begin(None, run)

    def _begin(self, given: Any, run: Run) -> Awaitable[FlowResult]:
        try:
            self.check()
        except SurefootError:
            if run.above:
                run.above.inside.remove(run)
            raise
        return self._go(given, run)

    async def _go(self, given: Any, run: Run) -> FlowResult:
        started = time.perf_counter()
        try:
            keeps = self.durable or run.durable or job.get() or (run.above and run.above.kept)
            question = dumps(given) if keeps else ""
        except (TypeError, ValueError):
            raise SurefootError(f"A durable flow cannot write down its input, a {type(given).__name__}.") from None
        if run.before:
            await run.before()
        async with around(run, self.durable or run.durable, question):
            state, output, stopped = await self._drive(given, run)
            if run.kept and (run.kept.where or run.kept.job):
                await run.kept.save(run.kept.state | {"numbers": run.numbers(), "over": True}, status="done")
            run.end("stopped" if stopped else "done", output)
            text = "" if output is None else to_text(output)
            if run.after:
                await run.after(FlowResult(output, text, run.id, stopped=stopped, files=run.files))
        seconds = time.perf_counter() - started
        log = [f"{self.name or 'flow'} ({seconds:.2f}s, {_money(run)})", *run.log]
        result = FlowResult(output, text, run.id, [], run.usage, run.cost, run.saved, seconds, stopped, "", log,
                            run.files, [], run.known.get, state)  # fmt: skip
        run.tell("done", text, data=result)
        return result

    async def _drive(self, given: Any, run: Run) -> tuple[dict[str, Any], Any, bool]:
        state: dict[str, Any] = {"input": given}
        arrived: dict[str, set[str]] = {}  # finished predecessors of steps that still wait
        running: dict[asyncio.Task[Any], str] = {}  # with the place, such as write#2 for the second time
        output, count, visits = None, 0, dict[str, int]()
        begin: list[str] = []

        def plan(name: str) -> None:
            nonlocal count
            count += 1
            if count > self.max_steps:
                raise LimitReached(
                    f"The flow ran {self.max_steps} steps without ending. Check the branches, or raise max_steps."
                )
            arrived.pop(name, None)
            visits[name] = visits.get(name, 0) + 1
            begin.append(f"{name}#{visits[name]}")

        async def write_down(calls: list[tuple[str, str, dict[str, Any]]]) -> None:
            if run.kept:
                run.kept.state = {
                    "numbers": run.numbers(), "arrived": {n: sorted(v) for n, v in arrived.items()}, "count": count,
                    "visits": dict(visits), "running": [*held, *running.values(), *begin], "last": last,
                }  # fmt: skip
                await run.kept.save(run.kept.state, calls=calls)

        def launch(doubts: dict[str, dict[str, Any]] | None = None) -> None:
            for where in begin:
                step, doubt = self.steps[_step_of(where)], (doubts or {}).get(where)
                running[asyncio.ensure_future(self._work(step, dict(state), run, where, doubt))] = where
            begin.clear()

        people, reasons = list[list[str]](), list[str]()  # for whom steps wait
        last, held = "", list[str]()  # held: steps for the program that goes on with this run
        try:
            if run.kept and run.kept.exists:
                kept = run.kept.state
                arrived = {n: set(v) for n, v in kept["arrived"].items()}
                count, visits, last = kept["count"], kept["visits"], kept["last"]
                given = state["input"] = run.kept.input["given"]
                if rule := run.kept.input.get("outside"):
                    run.outside = rule
                    run.origins.add("the request", to_text(given))
                for where, call in run.kept.calls.items():  # in the order in which they have ended
                    if call["status"] == "done":
                        state[_step_of(where)] = revive(call["value"], self._kind(_step_of(where)))
                output = state.get(_step_of(last))
                if gone := {_step_of(w) for w in [*kept["running"], *arrived]} - set(self.steps):
                    raise SurefootError(f"The run {run.id} waits for step {min(gone)!r}, which is not there now.")
                begin += kept["running"]
                doubts = {w: run.kept.calls[w] for w in begin
                          if run.kept.calls.get(w, {}).get("status") == "started" and self._careful(w)}  # fmt: skip
                await write_down([(w, "started", {}) for w in begin if w not in doubts])
                launch(doubts)
            else:
                if run.kept:
                    keepable(given, Any, "The input of the flow is")
                    run.kept.input = {"given": given} | ({"outside": run.outside} if run.origins.texts else {})
                for name in self._first():
                    plan(name)
                await write_down([(where, "started", {}) for where in begin])
                launch()
            while running:
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                calls: list[tuple[str, str, dict[str, Any]]] = []
                wrong: BaseException | None = None
                for task in sorted(done, key=lambda t: running[t]):
                    where = running.pop(task)
                    name = _step_of(where)
                    try:
                        output = state[name] = task.result()
                    except Paused as why:
                        held.append(where)
                        if isinstance(why, Held):
                            people += why.cases
                            reasons.append(str(why))
                        continue
                    except Exception as error:  # the others that have ended with it are written down first
                        held.append(where)
                        if not isinstance(error, InDoubt):
                            calls.append((where, "failed", {}))
                        wrong = wrong or error
                        continue
                    if run.kept:
                        last = where
                        kept_value = self._keepable(output, name, run)
                        calls.append((where, "done", {"value": kept_value}))
                    if run.halted and not run.paused:
                        continue
                    if name in self.branches:
                        for target in self._choose(name, state):
                            plan(target)
                    else:
                        for target in self._next(name):
                            arrived.setdefault(target, set()).add(name)
                if wrong:
                    held += begin
                    begin.clear()
                    if run.kept and not run.kept.journal.lost:
                        await write_down(calls)
                    raise wrong
                if run.halted and not run.paused:
                    if running:
                        await asyncio.wait(running)
                    return state, output, True
                for name in self._ready(arrived, {_step_of(w) for w in [*running.values(), *begin, *held]}):
                    plan(name)
                if run.paused:  # nothing new begins, but what runs may end
                    held += begin
                    begin.clear()
                else:
                    calls += [(where, "started", {}) for where in begin]
                await write_down(calls)
                launch()
            if held:
                run.put_down()
                raise Held(" ".join(reasons), people)
        finally:
            for task in running:
                task.cancel()
            if running:
                await asyncio.gather(*running, return_exceptions=True)
        return state, output, run.halted

    def _careful(self, where: str) -> bool:
        """Whether it could do harm to run this step a second time."""
        step = self.steps[_step_of(where)]
        return not isinstance(step.work, Runnable) and not step.repeat

    def _kind(self, name: str) -> Any:
        """The type of what a step returns."""
        work = self.steps[name].work if name in self.steps else None
        if isinstance(work, Agent):
            return work.output
        return Any if work is None or isinstance(work, Flow) else kind_of(work)

    def _ready(self, arrived: dict[str, set[str]], busy: set[str]) -> list[str]:
        """Waiting steps whose missing predecessors cannot run any more, because a branch went elsewhere."""
        ready = []
        for name, have in arrived.items():
            missing = set(self.steps[name].after) - have
            if not missing or not missing & self._reach(busy | (set(arrived) - {name})):
                ready.append(name)
        if not ready and not busy and arrived:  # steps that wait for each other
            ready.append(next(iter(arrived)))
        return ready

    def _choose(self, name: str, state: dict[str, Any]) -> list[str]:
        branch = self.branches[name]
        made = branch.choose(**self._pick(branch.choose, state))
        chosen = made if isinstance(made, list | tuple) else [made]
        targets = []
        for key in chosen:
            if key == END or (key is None and None not in branch.to):
                continue
            if key not in branch.to:
                allowed = ", ".join(repr(k) for k in branch.to)
                raise SurefootError(f"The branch after {name!r} returned {key!r}. Allowed: {allowed}, END.")
            if branch.to[key] != END:
                targets.append(branch.to[key])
        return targets

    def _pick(self, function: Callable[..., Any], state: dict[str, Any]) -> dict[str, Any]:
        return {n: state if n == "state" else state.get(n) for n in self._arguments(function, "A function")}

    def _keepable(self, output: Any, name: str, run: Run) -> str:
        try:
            return keepable(output, self._kind(name), f"Step {name!r} returned")
        except SurefootError as error:
            if self.durable or not run.durable:
                raise
            why = "The API writes down flows, so that they go on after a crash. API(durable=False) does not do that."
            raise SurefootError(f"{error} {why}") from None

    async def _work(self, step: _Step, state: dict[str, Any], run: Run, where: str, doubt: Any) -> Any:
        place.set(where)  # this is a task of its own
        busy.set(busy.get() or self._careful(where))
        if doubt:
            root = list(run.around())[-1]
            given = {n: state[n] for n in self._arguments(step.work, "A step") if n in state}
            question = Doubt(root.id, self.name, step.name, given, doubt["at"], f"{run.id}-{where}")
            answer = await ask_about(question)
            if isinstance(answer, Done):
                return answer.result
            if answer == "done":
                why = f'The next steps need what {step.name!r} has returned: doubt=Done(result), not only "done"'
                raise InDoubt(question, why)
            if answer == "stop":
                for r in run.around():
                    r.stop()
                return None
        run.tell("step_start", name=step.name)
        run.note("step_start", step.name)
        started = time.perf_counter()
        for attempt in range(step.retry + 1):
            try:
                async with asyncio.timeout(step.timeout):
                    value = await self._call(step, state)
                break
            except (InDoubt, NotKept, Paused, Stopped, Taken):
                raise
            except Exception as error:
                if isinstance(error, TimeoutError) and step.timeout:
                    error = TimeoutError(f"Step {step.name!r} took longer than {step.timeout:g} seconds.")
                if attempt == step.retry or run.halted:
                    run.note("error", step.name, {"error": str(error), "trace": traceback.format_exc()})
                    raise error
                run.note("retry", step.name, {"error": str(error)}, line=f"  {step.name}: {error} -> retry")
                await asyncio.sleep(0.5 * 2**attempt)
        seconds = time.perf_counter() - started
        shown = "" if value is None else to_text(value)
        run.note("step_end", step.name, {"output": shown}, seconds, f"  {seconds:6.2f}s  {step.name} -> {shown[:60]!r}")
        run.tell("step_end", shown, step.name, value)
        return value

    async def _call(self, step: _Step, state: dict[str, Any]) -> Any:
        if isinstance(step.work, Agent):
            return (await step.work.arun(self._prompt(step, state))).output
        if isinstance(step.work, Flow):
            given = state[step.after[0]] if len(step.after) == 1 else state["input"]
            return (await step.work.arun(given)).output
        arguments = self._pick(step.work, state)
        if inspect.iscoroutinefunction(step.work):
            return await step.work(**arguments)
        context = contextvars.copy_context()
        made = await asyncio.get_running_loop().run_in_executor(_threads, lambda: context.run(step.work, **arguments))
        return await made if inspect.isawaitable(made) else made

    def _prompt(self, step: _Step, state: dict[str, Any]) -> str:
        if callable(step.prompt):
            return to_text(step.prompt(**self._pick(step.prompt, state)))
        if step.prompt is not None:
            try:
                return str(step.prompt.format_map({k: to_text(v) for k, v in state.items()}))
            except KeyError as error:
                raise SurefootError(f"The prompt of step {step.name!r} uses {error}, which has no value yet.") from None
        before = [n for n in step.after if n in state]
        if not before:
            return to_text(state["input"])
        parts = [f"<{n}>\n{to_text(state[n])}\n</{n}>" for n in ["input", *before]]
        return "\n\n".join(parts)


def _step_of(where: str) -> str:
    """The step write for the place write#2."""
    return where.partition("#")[0]
