"""Run many inputs at the same time."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import sys
from collections.abc import AsyncIterable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import journal
from .errors import LimitReached, NeedsApproval, SurefootError
from .loop import check_outside, wait_for
from .schema import plain

if TYPE_CHECKING:
    from .agent import Runnable


@dataclass
class Item:
    """One input and what came out of it."""

    input: Any
    output: Any = None
    error: str = ""
    cost: float | None = None
    run: str = ""
    reused: bool = False  # read from the save file instead of run again

    @property
    def ok(self) -> bool:
        return not self.error


@dataclass
class BulkResult:
    """The items in the order of the inputs."""

    items: list[Item] = field(default_factory=list)

    def __iter__(self) -> Iterator[Item]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    @property
    def outputs(self) -> list[Any]:
        return [i.output for i in self.items]

    @property
    def failed(self) -> list[Item]:
        return [i for i in self.items if not i.ok]

    @property
    def cost(self) -> float | None:
        """Without items that were reused."""
        costs = [i.cost for i in self.items if not i.reused and i.ok]
        return None if None in costs else sum(c for c in costs if c is not None)

    def __repr__(self) -> str:
        return f"BulkResult({len(self) - len(self.failed)} done, {len(self.failed)} failed)"


def bulk(
    what: Runnable,
    inputs: Iterable[Any] | str | Path,
    *,
    prompt: str = "",
    parallel: int = 20,
    save: str | Path | None = None,
    max_cost: float | None = None,
    progress: bool | None = None,
    user: Any = None,
    doubt: Any = None,
) -> BulkResult:
    """Run many inputs. One failure does not stop the others.

    ``inputs`` is a list, or a .csv or .jsonl file. ``prompt`` turns a row into text, for example
    ``"Classify: {review}"``. With ``save``, results go to a .jsonl file as they arrive. Run the same call
    again to continue after a crash: finished inputs are skipped, and failed ones are tried again. An agent with
    ``durable=True`` also goes on in the middle of an input, and ``doubt`` is the same as for ``resume()``.
    """
    check_outside("bulk", "await agent.abulk(...)")
    given = inputs if isinstance(inputs, str | Path) else list(inputs)
    return wait_for(abulk(what, given, prompt=prompt, parallel=parallel, save=save, max_cost=max_cost,
                          progress=progress, user=user, doubt=doubt))  # fmt: skip


async def abulk(
    what: Runnable,
    inputs: Iterable[Any] | AsyncIterable[Any] | str | Path,
    *,
    prompt: str = "",
    parallel: int = 20,
    save: str | Path | None = None,
    max_cost: float | None = None,
    progress: bool | None = None,
    user: Any = None,
    doubt: Any = None,
) -> BulkResult:
    """bulk() for async code. ``inputs`` can also be an async iterator, such as the rows of a database.

    If it is cancelled, runs that are not finished are stopped. What was finished is in the ``save`` file.
    """
    if parallel < 1:
        raise SurefootError("parallel must be at least 1.")
    if isinstance(inputs, str | Path):
        rows = await asyncio.to_thread(_read, Path(inputs))
    elif isinstance(inputs, AsyncIterable):
        rows = [row async for row in inputs]
    else:
        rows = list(inputs)
    if prompt:
        rows = [_fill(prompt, r) for r in rows]
    await _nobody_to_ask(what)
    if progress is None:
        progress = sys.stderr.isatty()
    return await _all(what, rows, parallel, Path(save) if save else None, max_cost, progress, user, doubt)


async def _nobody_to_ask(what: Any) -> None:
    """Questions in the terminal make no sense for many runs at once, so refuse before spending money."""
    works = [s.work for s in getattr(what, "steps", {}).values()] or [what]
    for work in works:
        if getattr(work, "sources", ()):
            await work.load()
        _refuse_questions(work, "bulk")


def _refuse_questions(work: Any, who: str) -> None:
    asking = [t.name for t in getattr(work, "tools", {}).values() if t.ask]
    if asking and "ask" in (work.approve, getattr(work.approve, "approve", "")):
        raise NeedsApproval(
            f'{who} cannot ask about {asking[0]!r}. Declare it with @tool(effect="read") if it only looks things '
            'up, or give the agent approve="auto", an Approval(...) or your own function.'
        )


async def _all(
    what: Runnable,
    rows: list[Any],
    parallel: int,
    save: Path | None,
    max_cost: float | None,
    progress: bool,
    user: Any,
    doubt: Any,
) -> BulkResult:
    finished = await asyncio.to_thread(_load, save)
    safe = f"{await asyncio.to_thread(os.path.abspath, save)}#" if save and what.durable else ""
    begun = await asyncio.to_thread(journal.jobs, what.name, what._what) if safe else {}
    result = BulkResult([Item(r) for r in rows])
    waiting = iter(enumerate(rows))
    spent, done = 0.0, 0
    # Appending keeps earlier results if this process dies.
    out = save.open("a", encoding="utf-8") if save else None

    async def worker() -> None:
        nonlocal spent, done
        for index, row in waiting:
            item, key = result.items[index], _key(index, row)
            if key in finished:
                item.output, item.run, item.reused = finished[key]["output"], finished[key]["run"], True
            elif max_cost is not None and spent >= max_cost:
                item.error = f"not started: max_cost of ${max_cost:.2f} was reached"
            else:
                try:
                    if id := begun.get(safe + key):
                        made = await what.aresume(id, doubt=doubt)
                    else:
                        journal.job.set(safe and safe + key)
                        made = await what.arun(row, user=user)
                    item.output, item.cost, item.run = made.output, made.cost, made.id
                    if max_cost is not None and made.cost is None:
                        raise LimitReached("max_cost needs a known price. Add it under [prices] in surefoot.toml.")
                    spent += made.cost or 0
                except LimitReached as error:
                    if "known price" in str(error):
                        raise
                    item.error = str(error)
                except Exception as error:
                    item.error = f"{type(error).__name__}: {error}"
                if out:
                    line = {"key": key, "input": row, "output": item.output, "error": item.error, "run": item.run}
                    out.write(json.dumps(line, ensure_ascii=False, default=plain) + "\n")
                    out.flush()
                    if safe and item.ok:
                        await asyncio.to_thread(os.fsync, out.fileno())
                        await asyncio.to_thread(journal.delete, item.run)  # only now is nobody interested in it
            done += 1
            if progress:
                print(f"\r{done}/{len(rows)}  ${spent:.4f}", end="", file=sys.stderr, flush=True)

    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(min(parallel, len(rows))):
                group.create_task(worker())
    except* LimitReached as errors:
        raise errors.exceptions[0] from None
    finally:
        if out:
            out.close()
        if progress and rows:
            print(file=sys.stderr)
    return result


def _key(index: int, row: Any) -> str:
    text = json.dumps(row, sort_keys=True, default=plain)
    return f"{index}-{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def _load(save: Path | None) -> dict[str, dict[str, Any]]:
    if save is None or not save.is_file():
        return {}
    found = {}
    for line in save.read_text("utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue  # the last line of a run that was killed
        if not item["error"]:
            found[item["key"]] = item
    return found


def _read(path: Path) -> list[Any]:
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    raise SurefootError(f"{path.name}: use a .csv or .jsonl file, or pass a list.")


def _fill(prompt: str, row: Any) -> str:
    try:
        return prompt.format_map(row) if isinstance(row, dict) else prompt.format(row)
    except (KeyError, IndexError) as error:
        names = ", ".join(row) if isinstance(row, dict) else "{}"
        raise SurefootError(f"The prompt uses {error}, but a row has: {names}.") from None
