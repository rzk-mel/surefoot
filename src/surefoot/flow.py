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
from .engine import Result, Run, _money, current
from .errors import LimitReached, SurefootError
from .schema import to_text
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


@dataclass
class _Branch:
    choose: Callable[..., Any]
    to: dict[Any, str]


class Flow(Runnable):
    """Connect functions, agents and other flows.

    A step runs when everything in its ``after`` is done. Steps that do not
    wait for each other run at the same time.
    """

    def __init__(self, name: str = "", *, description: str = "", max_steps: int = 100) -> None:
        self.name, self.description, self.max_steps = name, description, max_steps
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
    ) -> Flow:
        """Add a step.

        A function gets what it names: ``input`` is what the flow was given, ``state`` is everything, and any
        step name is the output of that step. An agent gets the input and the outputs of the steps before it,
        or what ``prompt`` says, for example ``prompt="Shorten this: {write}"``.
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
        before = [after] if isinstance(after, str) else list(after)
        self.steps[name] = _Step(name, work, before, prompt, retry, timeout)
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
        user = extra.pop("user", None)
        if extra:
            raise TypeError(f"unknown argument {next(iter(extra))!r}")
        self.check()
        run = Run("flow", self.name, "", given, emit, user)
        return run, self._go(given, run)

    async def _go(self, given: Any, run: Run) -> FlowResult:
        token = current.set(run)
        run.begin()
        started = time.perf_counter()
        watch = asyncio.ensure_future(run.watch())
        try:
            await run.enter()
            state, output, stopped = await self._drive(given, run)
            run.end("stopped" if stopped else "done", output)
        except asyncio.CancelledError:
            run.end("stopped", error="cancelled")
            raise
        except BaseException as error:
            run.note("error", type(error).__name__, {"error": str(error), "trace": traceback.format_exc()})
            run.end("failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            watch.cancel()
            current.reset(token)
        seconds = time.perf_counter() - started
        log = [f"{self.name or 'flow'} ({seconds:.2f}s, {_money(run)})", *run.log]
        text = "" if output is None else to_text(output)
        result = FlowResult(output, text, run.id, [], run.usage, run.cost, run.saved, seconds, stopped, "", log,
                            run.files, [], run.known.get, state)  # fmt: skip
        run.tell("done", text, data=result)
        return result

    async def _drive(self, given: Any, run: Run) -> tuple[dict[str, Any], Any, bool]:
        state: dict[str, Any] = {"input": given}
        arrived: dict[str, set[str]] = {}  # finished predecessors of steps that still wait
        running: dict[asyncio.Task[Any], str] = {}
        output, count = None, 0

        def launch(name: str) -> None:
            nonlocal count
            count += 1
            if count > self.max_steps:
                raise LimitReached(
                    f"The flow ran {self.max_steps} steps without ending. Check the branches, or raise max_steps."
                )
            arrived.pop(name, None)
            running[asyncio.ensure_future(self._work(self.steps[name], dict(state), run))] = name

        try:
            for name in self._first():
                launch(name)
            while running:
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    name = running.pop(task)
                    output = state[name] = task.result()
                    if run.halted:
                        continue
                    if name in self.branches:
                        for target in self._choose(name, state):
                            launch(target)
                    else:
                        for target in self._next(name):
                            arrived.setdefault(target, set()).add(name)
                if run.halted:
                    if running:
                        await asyncio.wait(running)
                    return state, output, True
                for name in self._ready(arrived, set(running.values())):
                    launch(name)
        finally:
            for task in running:
                task.cancel()
            if running:
                await asyncio.gather(*running, return_exceptions=True)
        return state, output, run.halted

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

    async def _work(self, step: _Step, state: dict[str, Any], run: Run) -> Any:
        run.tell("step_start", name=step.name)
        run.note("step_start", step.name)
        started = time.perf_counter()
        for attempt in range(step.retry + 1):
            try:
                async with asyncio.timeout(step.timeout):
                    value = await self._call(step, state)
                break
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
