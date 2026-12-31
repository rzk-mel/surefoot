"""Let the right people decide what an agent may do: by amount, in steps, with deadlines, and never for themselves.

Every request is one row in an SQLite file, so that somebody can answer from another program while the run waits.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import sqlite3
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import audit, engine
from .database import begin, open_database
from .errors import SurefootError
from .guard import Tampered
from .identity import Identity, Person
from .journal import Held, busy, holds, place
from .loop import in_thread
from .record import new_id
from .settings import settings
from .tools import seconds_of

TABLES = """
create table if not exists cases (
  id text primary key, run text, agent text, tool text, arguments text, preview text, requester text, needed text,
  given text, status text, reason text, created real, deadline real, seen real, ended real, seal text);
create index if not exists cases_status on cases (status, created);
"""
_LOOK = 0.5  # seconds between two looks for an answer
_SOON = 5.0  # seconds in which a job waits for an answer before it makes room for others
_ALIVE = 30.0  # seconds without a look after which a run counts as gone
Rule = Callable[["engine.Ask"], Any]
People = Mapping[str, Sequence[str]] | Callable[[str, "engine.Ask"], Any]


@dataclass(slots=True)
class Case:
    """One request, as it stands now."""

    id: str
    run: str
    agent: str
    tool: str
    arguments: dict[str, Any]
    preview: str
    requester: str  # who the agent works for
    needed: list[str]  # the roles that still have to say yes, in this order
    given: list[dict[str, Any]] = field(default_factory=list)  # what happened: role, by, what, at
    status: str = "waiting"  # waiting, approved, refused, expired or cancelled
    reason: str = ""
    created: float = 0
    deadline: float = 0
    seen: float = 0
    ended: float | None = None

    @property
    def role(self) -> str:
        """Who has to decide next."""
        return self.needed[0] if self.needed else ""

    def __str__(self) -> str:
        what = f"{self.id}  {self.agent or 'agent'} for {self.requester}: {self.tool}({engine._short(self.arguments)})"
        if self.status != "waiting":
            return f"{what}  {self.status}{f' ({self.reason})' if self.reason else ''}"
        left = max(0, self.deadline - time.time())
        return f"{what}  waits for {self.role}, {left / 60:.0f} minutes left"


class Approval:
    """Rules about who has to agree. ``Agent(approve=Approval(rule, people=...))``

    Args:
        rule: Gets the question with ``tool``, ``arguments`` and ``user``. Returns ``True`` if nobody has to agree,
            ``False`` or a text with the reason if it is never allowed, a role such as ``"manager"``, or a list of roles
            that have to agree one after the other.
        people: The people of each role: ``{"manager": ["budi", "sari"]}``, or a function that gets the role and the
            question and returns them.
        deadline: How long each role has, in seconds or as ``"30m"``, ``"4h"``, ``"2d"``.
        escalate: Who decides instead when the time is over: ``{"manager": "director"}``. Without it the answer is no.
            If that role has to agree later in any case, its one yes counts for both.
        notify: A function that gets the case and the people who have to decide, for example to write them a message.
            It is called again for every step and when somebody else has to decide.
        identity: ``Keys()`` or ``CompanyLogin(...)``. Then only proven people count, for asking and for deciding:
            ``approval.approve(id, by=identity.verify(proof))``. Without it, surefoot trusts the names from your code.
        key: Gets the user and returns the name, if your users are not texts or numbers.
        path: Where the requests are kept, if not in .surefoot.
    """

    def __init__(
        self,
        rule: Rule,
        *,
        people: People,
        deadline: float | str = "1h",
        escalate: Mapping[str, str] | None = None,
        notify: Callable[[Case, list[str]], Any] | None = None,
        identity: Identity | None = None,
        key: Callable[[Any], str | int] | None = None,
        path: str | Path | None = None,
    ) -> None:
        self.rule, self.people, self.escalate = rule, people, dict(escalate or {})
        self.notify, self.identity, self.key, self.path = notify, identity, key, path
        self.seconds = seconds_of(deadline, "deadline")
        if not callable(people):
            for role, names in people.items():
                if isinstance(names, str) or not names:
                    raise SurefootError(f"people of {role!r} must be a list of names, and not an empty one.")
            for role in [*self.escalate, *self.escalate.values()]:
                if role not in people:
                    raise SurefootError(f"escalate names the role {role!r}, but people has no such role.")

    # -- names -------------------------------------------------------------

    def _name(self, user: Any) -> str:
        if user is None:
            raise SurefootError(
                "Approval must know who the agent works for, so that nobody agrees to their own request: "
                "agent.run(text, user=...)."
            )
        name = self.key(user) if self.key else user
        if self.identity and not isinstance(name, Person):
            raise SurefootError(
                "This Approval has identity=, so the user has to be proven: "
                "agent.run(text, user=identity.verify(proof))."
            )
        if isinstance(name, bool) or not isinstance(name, str | int) or not str(name).strip():
            raise SurefootError(
                f"Approval needs a text or a number for each user, not {type(name).__name__}. "
                "Approval(key=lambda user: user.id) says how to get one."
            )
        return str(name)

    def check(self, user: Any) -> None:
        """Raise before a run starts if it cannot work."""
        self._name(user)

    async def _roles(self, ask: engine.Ask) -> list[str] | bool | str:
        """What the rule says: roles, or True, or False, or the reason for no."""
        said = self.rule(ask)
        said = await said if inspect.isawaitable(said) else said
        if isinstance(said, bool):
            return said
        if isinstance(said, str):
            return [said] if callable(self.people) or said in self.people else said
        if isinstance(said, list | tuple) and said and all(isinstance(s, str) for s in said):
            return list(dict.fromkeys(said))
        raise SurefootError(f"An approval rule must return True, False, a role or a list of roles, not {said!r}.")

    async def _who(self, role: str, ask: engine.Ask) -> list[str]:
        """The people who may decide, without the one who asked."""
        if callable(self.people):
            found = self.people(role, ask)
            found = await found if inspect.isawaitable(found) else found
        elif role in self.people:
            found = self.people[role]
        else:
            raise SurefootError(f"The rule wants a yes from {role!r}, but people has no such role.")
        return [str(p) for p in found if _same(p) != _same(ask.requester)]

    # -- the run that waits ------------------------------------------------

    async def __call__(self, ask: engine.Ask) -> bool | str | dict[str, Any]:
        ask.requester = self._name(ask.user)
        run, told, shown = engine.current.get(), "", ask.arguments
        case = await self._asked_before(run)
        if case is None:
            roles = await self._roles(ask)
            if not isinstance(roles, list):
                return roles
            now = time.time()
            case = Case(new_id(), ask.run, ask.agent, ask.tool, ask.arguments, ask.preview, ask.requester, roles,
                    created=now, deadline=now + self.seconds, seen=now)  # fmt: skip
            await asyncio.to_thread(self._save, case)
            if run and run.kept:  # so that the same request goes on if this program dies
                await run.kept.save(calls=[(place.get(), "asking", {"case": case.id})])
        since, held = time.monotonic(), False
        try:
            while case.status == "waiting":
                if run:
                    run.put_down()
                if run and run.halted:
                    return "The run was stopped before anybody decided."
                if case.arguments != shown:
                    shown = case.arguments
                    await self._show_again(case, run)
                if (step := f"{len(case.given)} {case.role}") != told:
                    told, since = step, time.monotonic()
                    await self._announce(case, ask, run)
                if time.monotonic() - since > _SOON and self._can_go(run):
                    held = True
                    text = f"{ask.tool} waits for {case.role}, request {case.id}."
                    raise Held(text, [[case.id, str(self.path or ""), _stand(case.status, case.given, case.deadline)]])
                await asyncio.sleep(_LOOK)
                case = await asyncio.to_thread(self._look, case.id, True)
        finally:
            if case.status == "waiting" and not held and not (run and run.paused):
                await asyncio.shield(asyncio.to_thread(self._cancel, case.id))
        if run:
            data = {"case": case.id, "status": case.status, "reason": case.reason, "steps": case.given}
            run.note("approval", ask.tool, data, line=f"  {ask.tool}: {case.status}, {_story(case)}")
        if case.status == "approved":
            return case.arguments if case.arguments != ask.arguments else True
        if case.status == "expired":
            return f"Nobody decided in time ({_story(case)})."
        by = case.given[-1]["by"] if case.given else ""
        return f"{by} said no{f': {case.reason}' if case.reason else '.'}"

    @staticmethod
    def _can_go(run: engine.Run | None) -> bool:
        """Whether the run can be put down here and taken up later: it is a job, and no code of yours is around it."""
        if run is None or not run.kept or not run.kept.exists or busy.get():
            return False
        root = list(run.around())[-1]
        return root.kept is not None and root.kept.job.startswith("job:")

    async def _asked_before(self, run: engine.Run | None) -> Case | None:
        """The request that this call has made before its program died. Somebody may have decided meanwhile."""
        known = run.kept.calls.get(place.get(), {}) if run and run.kept else {}
        if known.get("status") != "asking":
            return None
        try:
            case = await asyncio.to_thread(self._look, known["case"], True)
        except Tampered:
            raise
        except SurefootError:  # it was deleted
            return None
        return None if case.status == "cancelled" else case

    async def _show_again(self, case: Case, run: engine.Run | None) -> None:
        """Whoever decides next must not read a preview of the old arguments."""
        try:
            case.preview = await run.show(case.arguments) if run and run.show else ""
        except Exception as error:
            case.preview = f"With these arguments it would fail: {error}"

        def write() -> None:
            with self._open() as db, db:
                begin(db)
                now = _read(db, case.id)
                if now.arguments == case.arguments:
                    now.preview = case.preview
                    _put(db, now)

        await asyncio.to_thread(write)

    async def _announce(self, case: Case, ask: engine.Ask, run: engine.Run | None) -> None:
        people = await self._free(case, ask)
        if run:
            line = f"  {ask.tool} waits for {case.role}: {', '.join(people) or 'nobody is left'}"
            data = {"case": case.id, "role": case.role, "people": people, "deadline": case.deadline}
            run.note("waiting", ask.tool, data, line=line)
            run.tell(
                "approval", case.role, ask.tool, {"case": case, "people": people, "proof": self.identity is not None}
            )
        if not people:  # waiting would be pointless, so it goes on to the next role, or ends
            await asyncio.to_thread(self._move_on, case.id, f"nobody else is {case.role}")
        elif self.notify:
            try:
                made = self.notify(case, people)
                if inspect.isawaitable(made):
                    await made
            except Exception as error:
                # The case is in the list all the same, so a broken mail server does not stop the run.
                if run:
                    run.note("error", "notify", {"error": f"{type(error).__name__}: {error}"})

    async def _free(self, case: Case, ask: engine.Ask) -> list[str]:
        """The people of the role who have not agreed to this in an earlier step."""
        ask.requester = case.requester
        before = set[str]()
        for g in case.given:
            if g["what"] == "changed":  # what was agreed before was something else
                before = {_same(g["by"])}
            elif g["what"] == "yes" and g["by"]:
                before.add(_same(g["by"]))
        return [p for p in await self._who(case.role, ask) if _same(p) not in before]

    # -- the people who decide ---------------------------------------------

    def waiting(self, by: str | None = None) -> list[Case]:
        """Requests that wait, oldest first. With ``by``, only those that this person can decide."""
        from .loop import check_outside, submit

        check_outside("waiting", "await approval.awaiting(...)")
        return submit(self.awaiting(by)).result()

    async def awaiting(self, by: str | None = None) -> list[Case]:
        """waiting() for async code."""
        found = await asyncio.to_thread(self._waiting)
        return found if by is None else [c for c in found if _same(by) in map(_same, await self._free(c, _ask(c)))]

    def _waiting(self) -> list[Case]:
        with self._open() as db:
            ids = [r[0] for r in db.execute("select id from cases where status = 'waiting' order by created")]
        found = []
        for id in ids:
            try:
                case = self._look(id, False)
            except Tampered as error:  # it must not hide the others
                warnings.warn(str(error), stacklevel=2)
                continue
            if case.status == "waiting" and self._alive(case):
                found.append(case)
        return found

    def get(self, id: str) -> Case:
        """One request, also a finished one. The beginning of the id is enough."""
        return self._look(self._find(id), False)

    aget = in_thread(get)

    def approve(self, id: str, *, by: str, arguments: dict[str, Any] | None = None) -> Case:
        """Say yes, or yes with other arguments. ``by`` must be somebody whom your program has recognized."""
        from .loop import check_outside, submit

        check_outside("approve", "await approval.aapprove(...)")
        return submit(self.aapprove(id, by=by, arguments=arguments)).result()

    async def aapprove(self, id: str, *, by: str, arguments: dict[str, Any] | None = None) -> Case:
        """approve() for async code."""
        return await self.adecide(id, by=by, yes=True, arguments=arguments)

    def refuse(self, id: str, *, by: str, reason: str = "") -> Case:
        """Say no. The agent reads the reason."""
        from .loop import check_outside, submit

        check_outside("refuse", "await approval.arefuse(...)")
        return submit(self.arefuse(id, by=by, reason=reason)).result()

    async def arefuse(self, id: str, *, by: str, reason: str = "") -> Case:
        """refuse() for async code."""
        return await self.adecide(id, by=by, yes=False, reason=reason)

    async def adecide(
        self, id: str, *, by: str, yes: bool, reason: str = "", arguments: dict[str, Any] | None = None
    ) -> Case:
        """Say yes or no, for async code that gets the answer as a value."""
        if self.identity and not isinstance(by, Person):
            raise SurefootError(
                "This Approval has identity=, so a name alone is not enough: by=identity.verify(proof)."
            )
        how = by.how if isinstance(by, Person) else "name only"
        by = str(by)
        case = await asyncio.to_thread(self.get, id)
        self._still_open(case)
        ask = _ask(case)
        if _same(by) == _same(case.requester):
            raise SurefootError(f"{by} asked for this, so somebody else has to decide.")
        if _same(by) not in map(_same, await self._free(case, ask)):
            agreed = _same(by) in map(_same, await self._who(case.role, ask))
            raise SurefootError(
                f"{by} has agreed already, and this step needs another person."
                if agreed
                else f"{by} is not {case.role}, and {case.role} has to decide now."
            )
        step: dict[str, Any] = {
            "role": case.role,
            "by": by,
            "what": "yes" if yes else "no",
            "at": time.time(),
            "proof": how,
        }
        needed, new, status = case.needed[1:], case.arguments, "waiting"
        if yes and arguments is not None and arguments != case.arguments:
            if not isinstance(arguments, dict):
                raise SurefootError("The changed arguments must be a dict.")
            step |= {"what": "changed", "before": case.arguments}
            # Earlier people agreed to something else, so the rule is asked again. Who changes it, agrees to it.
            ask.arguments = new = arguments
            again = await self._roles(ask)
            if not isinstance(again, list):
                if again is not True:
                    raise SurefootError(f"This change is not allowed{f': {again}' if again else '.'}")
                again = []
            needed = [r for r in again if r != case.role]
        if not yes:
            status = "refused"
        elif not needed:
            status = "approved"
        await asyncio.to_thread(self._decide, case, step, needed, new, status, reason)
        return await asyncio.to_thread(self._look, case.id, False)

    # -- the file ----------------------------------------------------------

    def _open(self) -> closing[sqlite3.Connection]:
        file = Path(self.path) if self.path else Path(settings().path) / "approvals.db"
        return closing(open_database(file, TABLES, {"cases": {"seal": "text"}}))

    def _save(self, c: Case) -> None:
        with self._open() as db, db:
            _put(db, c)
        audit.write("asked", c.requester, case=c.id, run=c.run, agent=c.agent, tool=c.tool, needs=c.needed)

    def _find(self, id: str) -> str:
        if not re.fullmatch(r"[0-9a-f]+", id):
            raise SurefootError(f"{id!r} is not the id of a request.")
        with self._open() as db:
            rows = db.execute("select id from cases where substr(id, 1, ?) = ? limit 2", (len(id), id)).fetchall()
        if len(rows) != 1:
            raise SurefootError(f"No single request starts with {id!r}.")
        return str(rows[0][0])

    def _look(self, id: str, from_run: bool) -> Case:
        """Read a request. If its time is over, the next role takes over."""
        with self._open() as db:
            if from_run:
                with db:
                    db.execute("update cases set seen = ? where id = ?", (time.time(), id))
            case = _read(db, id)
        if case.status == "waiting" and time.time() >= case.deadline:
            self._move_on(id, f"{case.role} did not decide in time", case.deadline)
            return self._look(id, from_run)
        return case

    def _move_on(self, id: str, why: str, deadline: float | None = None) -> None:
        with self._open() as db, db:
            begin(db)
            case = _read(db, id)
            if case.status != "waiting" or (deadline is not None and case.deadline != deadline):
                return  # somebody was faster
            now = time.time()
            case.given.append({"role": case.role, "by": "", "what": why, "at": now})
            tried = {g["role"] for g in case.given if not g["by"]}
            instead = self.escalate.get(case.role)
            if instead is None or instead in tried:
                case.status, case.reason, case.ended = "expired", why, now
            else:
                case.needed = [instead, *(r for r in case.needed[1:] if r != instead)]
                case.deadline = now + self.seconds
            _put(db, case)
        audit.write("expired" if case.status == "expired" else "passed on", case=id, why=why, to=instead or "")

    def _decide(
        self, seen: Case, step: dict[str, Any], needed: list[str], arguments: dict[str, Any], status: str, reason: str
    ) -> None:
        with self._open() as db, db:
            begin(db)
            case = _read(db, seen.id)
            self._still_open(case)
            if (case.needed, case.arguments, case.given) != (seen.needed, seen.arguments, seen.given):
                raise SurefootError("Somebody else has decided a moment ago. Look at the request again.")
            now = time.time()
            if arguments != case.arguments:
                case.preview = ""
            case.needed, case.arguments, case.given = needed, arguments, [*case.given, step]
            case.status, case.reason, case.deadline = status, reason, now + self.seconds
            case.ended = None if status == "waiting" else now
            _put(db, case)
        audit.write("decided", step["by"], case=case.id, said=step["what"], proof=step["proof"], status=status)

    def _cancel(self, id: str) -> None:
        with self._open() as db, db:
            begin(db)
            case = _read(db, id)
            if case.status != "waiting":
                return
            case.status, case.reason, case.ended = "cancelled", "the run was stopped", time.time()
            _put(db, case)
        audit.write("cancelled", case=id)

    @staticmethod
    def _alive(case: Case) -> bool:
        return time.time() - case.seen < _ALIVE or holds(case.run)  # a durable run comes back

    def _still_open(self, case: Case) -> None:
        if case.status != "waiting":
            raise SurefootError(f"This request is already {case.status}.")
        if not self._alive(case):
            raise SurefootError("The run that asked is not there any more, so a decision would change nothing.")


def standing(path: str) -> dict[str, str]:
    """How all open requests in a store stand, without those whose time is over. Only a look, without the seals."""
    file = Path(path) if path else Path(settings().path) / "approvals.db"
    with closing(open_database(file, TABLES, {"cases": {"seal": "text"}})) as db:
        query = "select id, status, given, deadline from cases where status = 'waiting' and deadline > ?"
        rows = db.execute(query, (time.time(),)).fetchall()
    return {id: _stand(status, json.loads(given), deadline) for id, status, given, deadline in rows}


def _stand(status: str, given: list[Any], deadline: float) -> str:
    """Something that changes whenever a run has to look at its request again."""
    return f"{status} {len(given)} {deadline}"


def _read(db: sqlite3.Connection, id: str) -> Case:
    row = db.execute("select * from cases where id = ?", (id,)).fetchone()
    if row is None:
        raise SurefootError(f"There is no request {id!r}.")
    audit.check_seal("cases", _sealed(row[:-1]), row[-1], f"The request {id}")
    c = Case(*row[:-1])
    c.arguments, c.needed, c.given = json.loads(row[4]), json.loads(row[7]), json.loads(row[8])
    return c


def _sealed(row: Sequence[Any]) -> tuple[Any, ...]:
    return (*row[:13], row[14])  # without ``seen``, which changes all the time


def _put(db: sqlite3.Connection, c: Case) -> None:
    values = (c.id, c.run, c.agent, c.tool, _dump(c.arguments), c.preview, c.requester, _dump(c.needed),
              _dump(c.given), c.status, c.reason, c.created, c.deadline, c.seen, c.ended)  # fmt: skip
    row = (*values, audit.seal("cases", _sealed(values)))
    db.execute(f"insert or replace into cases values ({','.join('?' * len(row))})", row)  # noqa: S608


def _ask(case: Case) -> engine.Ask:
    return engine.Ask(case.tool, case.arguments, case.agent, case.run, True, case.id, case.requester, case.preview,
                      case.requester)  # fmt: skip


def _story(case: Case) -> str:
    steps = [f"{g['role']}: {g['by'] and g['by'] + ' '}{g['what']}" for g in case.given]
    return "; ".join(steps) or "no steps"


def _same(name: Any) -> str:
    """Budi and budi are one person."""
    return str(name).strip().casefold()


def _dump(value: Any) -> str:
    from .schema import plain

    return json.dumps(value, ensure_ascii=False, default=plain)
