"""Show or delete everything that is stored about one user."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import warnings
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from . import actions, approvals, audit, channels, chats, identity, journal, limits, memory, waiting, wallet
from .database import begin, file_of, open_database, rows_of, tables_of
from .errors import SurefootError
from .guard import clean_marks, drop_part, guarded, remember_forgotten, when_forgotten
from .journal import dumps
from .loop import in_thread
from .record import flush
from .seek import FileMentions, documents_with, kept_files, look_into
from .settings import settings
from .wallet import name_of

GONE = "(deleted)"
_KEY = re.compile(r"[0-9a-f]{32}\.[a-z]{3}")


def _files(more: Iterable[str | Path]) -> dict[str, list[Path]]:
    """Every database by the tables that it has."""
    extra = [Path(m) for m in more]
    for file in extra:
        if not file.is_file():
            raise SurefootError(f"{file} does not exist.")
    return tables_of(extra)


def _rows(file: Path, query: str, values: tuple[Any, ...]) -> list[dict[str, Any]]:
    with closing(rows_of(file)) as db:
        return [{k: v for k, v in dict(r).items() if k != "seal"} for r in db.execute(query, values)]


def _kept(file: Path) -> list[dict[str, Any]]:
    """The unfinished runs. Their user is a text, a number, or a proven person with the proof."""
    found = _rows(file, "select id, name, user, status, started, error from kept where id = root order by id", ())
    for row in found:
        user = json.loads(row["user"] or "null")
        row["user"] = "" if user is None else str(user[0] if isinstance(user, list) else user)
    return found


def export(user: Any, files: Iterable[str | Path] = ()) -> dict[str, Any]:
    """Everything that is stored about a user, for a request to see it. Tokens and keys themselves are left out.

    ``files`` are databases outside of .surefoot, if you use ``path=``.
    """
    who = name_of(user)
    flush()
    have = _files(files)
    made: dict[str, Any] = {"user": who}

    def every(table: str, query: str, *values: Any) -> list[dict[str, Any]]:
        return [row for file in have.get(table, ()) for row in _rows(file, query, values)]

    made["notes"] = every("notes", "select id, space, text, changed from notes where user = ?", f"u:{who}")
    runs = every("runs", "select * from runs where user = ? order by id", who) if "runs" in have else []
    for run in runs:
        events = every("events", "select at, kind, name, data from events where run = ? order by id", run["id"])
        run["events"] = [{**e, "data": json.loads(e["data"])} for e in events]
    made["runs"] = runs
    made["requests"] = every("cases", "select * from cases where requester = ? order by id", who)
    made["actions"] = every("actions", "select * from actions where person = ? order by id", who)
    made["usage"] = every("used", "select space, at, runs, cost from used where user = ? order by at", f"u:{who}")
    made["keys"] = every("keys", "select id, created, expires, used, revoked from keys where person = ?", who)
    made["unfinished"] = [{k: r[k] for k in ("id", "name", "status", "started", "error")}
                          for file in have.get("kept", ()) for r in _kept(file) if r["user"] == who]  # fmt: skip
    made["chats"] = [{k: v for k, v in chat.items() if k != "answer"} for chat in chats.listed(who)]
    made["jobs"] = [vars(waiting._job(row)) for row in waiting.of_user(who)]
    made["connected"] = [r["service"] for r in every("wallet", "select service from wallet where user = ?", who)]
    made["sent_to"] = sent_to(who, files)
    made["log"] = [{"at": e.at, "what": e.what, "data": e.data} for e in audit.entries(1_000_000)
                   if who in (e.who, e.data.get("person"))]  # fmt: skip
    return made


def sent_to(user: Any, files: Iterable[str | Path] = ()) -> list[str]:
    """The models and services outside of this computer that have got texts of a user, as far as it was recorded."""
    flush()
    query = "select e.name, e.kind, e.data from events e join runs r on r.id = e.run where r.user = ?"
    names = set[str]()
    for file in _files(files).get("runs", ()):
        for row in _rows(file, query, (name_of(user),)):
            data = json.loads(row["data"])
            if isinstance(data, dict) and (
                data.get("model") is not None or (row["kind"] == "use" and data.get("cost") != 0)
            ):
                names.add(row["name"])
    return sorted(n for n in names if n and not n.startswith(("ollama/", "local/")))


def forget(
    user: Any,
    files: Iterable[str | Path] = (),
    *,
    by: str = "",
    mentions: Iterable[str] = (),
    in_files: bool | FileMentions = False,
) -> dict[str, int]:
    """Delete everything about a user. In the log, only the name is taken away, so that it stays complete.

    ``mentions`` are texts such as a full name or an address that are also taken out of what is stored about others. See
    ``find_mentions()``. With ``in_files``, pictures, PDFs and other files in the runs of others that show one of these
    texts are deleted, too, as a whole. It is ``True``, or what ``find_in_files()`` has found.

    Your own databases and what a model provider has kept are not reached: ``sent_to(user)``, asked before, says who
    that is. After a backup was put back, ``forget_again()`` deletes what came back with it.
    """
    who, mentions = name_of(user), mentions if isinstance(mentions, str) else list(mentions)
    words = _pattern(mentions)
    if in_files and not words:
        raise SurefootError("in_files needs mentions=, the texts to look for.")
    flush()
    query = "select id from cases where requester = ? and status = 'waiting' and seen > ?"
    if any(_rows(f, query, (who, time.time() - 30)) for f in _files(files).get("cases", ())):
        raise SurefootError(f"An agent of {who} waits for an approval right now. Stop it first, or wait for its end.")
    # Reading comes first: if it fails, nothing is half deleted.
    shown = find_in_files(who, mentions, files) if in_files is True else in_files or None
    counts = _forget(who, files, float("inf"), None)
    if shown:
        counts["files"] = _drop_files(shown, files)
    if words:
        counts["mentions"] = _mentions(files, words, who, write=True)[0]
    audit.write("forgotten", by)
    _clean(files)
    return {k: v for k, v in counts.items() if v}


def forget_again(files: Iterable[str | Path] = ()) -> dict[str, int]:
    """After a backup was put back: delete everybody again who was forgotten before. Newer data of them stays."""
    flush()
    names = set[str]()
    for table, column in (("runs", "user"), ("cases", "requester"), ("actions", "person"), ("keys", "person"),
                          ("wallet", "user"), ("people", "name")):  # fmt: skip
        for file in _files(files).get(table, ()):
            query = f"select distinct {column} as name from {table} where {column} is not null"  # noqa: S608
            names |= {r["name"] for r in _rows(file, query, ())}
    for table in ("notes", "used"):
        for file in _files(files).get(table, ()):
            query = f"select distinct user as name from {table} where user like 'u:%'"  # noqa: S608
            names |= {r["name"][2:] for r in _rows(file, query, ())}
    for file in _files(files).get("kept", ()):
        names |= {r["user"] for r in _kept(file) if r["user"]}
    names |= {c["person"] for c in chats.listed() if c["person"]}
    names |= {str(j.user) for j in waiting.listed(limit=1_000_000) if j.user is not None}
    total = dict[str, int]()
    found = when_forgotten(Path(settings().path), sorted(names))
    for who, (at, marks) in found.items():
        for what, count in _forget(who, files, at, marks).items():
            total[what] = total.get(what, 0) + count
    if any(total.values()):
        audit.write("forgotten again", people=len(found))
        _clean(files)
    return {k: v for k, v in total.items() if v}


def _forget(who: str, files: Iterable[str | Path], before: float, marks: list[str] | None) -> dict[str, int]:
    have, counts = _files(files), dict[str, int]()

    def add(what: str, count: int) -> None:
        counts[what] = counts.get(what, 0) + count

    for file in have.get("notes", ()):
        add("notes", _drop(file, "notes", "changed", memory.TABLES, f"u:{who}", before))
    for file in have.get("used", ()):
        add("usage", _drop(file, "used", "at", limits.TABLES, f"u:{who}", before))
    for file in have.get("runs", ()):
        add("runs", _drop_runs(file, who, before))
    for file in have.get("cases", ()):
        add("requests", _drop_cases(file, who, before))
    for file in have.get("actions", ()):
        add("actions", _drop_actions(file, who, before))
    for file in have.get("keys", ()):
        with guarded(file, identity.TABLES, ("keys",), write=True, wipe=True) as db:
            query = "delete from keys where person = ? and created < ?"
            add("keys", db.execute(query, (who, before)).rowcount)
    for chat in chats.listed(who):
        if chat["made"] < before:
            chats._delete(chat["id"])
            add("chats", 1)
    add("messages", channels.forget(who))
    for row in waiting.of_user(who):
        if row["made"] < before:  # one that is at work stops at its next step, because its run is gone, too
            waiting.delete(row["id"], row["name"], row["kind"])
            drop_part(waiting._file(), ("jobs", row["id"]))
            add("jobs", 1)
    for file in have.get("kept", ()):  # a program that works on one of them right now stops
        for row in _kept(file):
            if row["user"] == who and row["started"] < before:
                journal.delete(row["id"])
                add("unfinished", 1)
    for file in have.get("wallet", ()):
        with _wiped(file, wallet.TABLES) as db, db:
            query = "delete from wallet where user = ? and changed < ?"
            add("connected", db.execute(query, (who, before)).rowcount)
    lines, gone = audit.forget_name(who, marks)
    add("log", lines)
    if marks is None:
        remember_forgotten(Path(settings().path), who, gone)
    return counts


def _clean(files: Iterable[str | Path]) -> None:
    """Write every file anew, because old versions of a row can still lie between the others."""
    for file in {f for files_of in _files(files).values() for f in files_of}:
        with closing(open_database(file, "")) as db:
            db.execute("vacuum")
            db.execute("pragma wal_checkpoint(truncate)")
    clean_marks()


def _drop(file: Path, table: str, time_of: str, tables: str, who: str, before: float) -> int:
    """Take a user out of a sealed table, together with the seal, which has the name in it."""
    spaces = _rows(file, f"select distinct space from {table} where user = ?", (who,))  # noqa: S608
    count = 0
    for space in spaces:
        part = (table, space["space"], who)
        with guarded(file, tables, part, write=True, wipe=True) as db:
            mine = "space = ? and user = ?"
            count += db.execute(f"delete from {table} where {mine} and {time_of} < ?", (*part[1:], before)).rowcount  # noqa: S608
            left = db.execute(f"select 1 from {table} where {mine} limit 1", part[1:]).fetchone()  # noqa: S608
        if not left:
            drop_part(file, part)
    return count


def _wiped(file: Path, tables: str) -> closing[sqlite3.Connection]:
    db = open_database(file, tables)
    db.execute("pragma secure_delete=on")
    return closing(db)


def _drop_runs(file: Path, who: str, before: float) -> int:
    with _wiped(file, "") as db:
        mine = "select id from runs where user = ? and started < ?"
        used = {k for (data,) in db.execute(f"select data from events where run in ({mine})", (who, before))  # noqa: S608
                for k in _KEY.findall(data)}  # fmt: skip
        with db:
            db.execute(f"delete from events where run in ({mine})", (who, before))  # noqa: S608
            count = db.execute("delete from runs where user = ? and started < ?", (who, before)).rowcount
            # Who was asked and has decided for others is also in their runs.
            name = json.dumps(who, ensure_ascii=False)
            db.execute("update events set data = replace(data, ?, ?) where kind in ('approval', 'waiting', 'answer') "
                       "and at < ? and instr(data, ?)", (name, json.dumps(GONE), before, name))  # fmt: skip
        for key in used:  # the same picture can belong to somebody else, too
            if not db.execute("select 1 from events where instr(data, ?) limit 1", (key,)).fetchone():
                file_of(file, key).unlink(missing_ok=True)
    return count


def _drop_cases(file: Path, who: str, before: float) -> int:
    with _wiped(file, approvals.TABLES) as db, db:
        begin(db)
        count = db.execute("delete from cases where requester = ? and created < ?", (who, before)).rowcount
        # What this person has decided for others stays, without the name.
        name = json.dumps(who, ensure_ascii=False)
        for (id,) in db.execute("select id from cases where instr(given, ?)", (name,)).fetchall():
            case = approvals._read(db, id)
            for step in case.given:
                if step.get("by") == who and step.get("at", 0) < before:
                    step["by"] = GONE
            approvals._put(db, case)
    return count


def _drop_actions(file: Path, who: str, before: float) -> int:
    with _wiped(file, actions.TABLES) as db, db:
        begin(db)
        count = db.execute("delete from actions where person = ? and at < ?", (who, before)).rowcount
        query = "select * from actions where by = ? and coalesce(undone, at) < ?"
        for row in db.execute(query, (who, before)).fetchall():
            actions._read(row)  # raises if it was changed from outside
            actions._put(db, (*row[:13], GONE))
    return count


# -- what is stored about others, but mentions this person -----------------


def _pattern(texts: Iterable[str]) -> re.Pattern[str] | None:
    if isinstance(texts, str):
        raise SurefootError("mentions= takes a list of texts.")
    found = [" ".join(t.split()) for t in texts]
    if short := next((t for t in found if len(t) < 3), None):
        raise SurefootError(f"{short!r} is too short to look for. It would hit too much.")
    # Names of files have _ in the place of a space.
    parts = [r"[\s_]+".join(map(re.escape, t.split())) for t in sorted(found, key=len, reverse=True)]
    return re.compile(rf"(?<![^\W_])(?:{'|'.join(parts)})(?![^\W_])", re.IGNORECASE) if parts else None


def find_mentions(user: Any, texts: Iterable[str] = (), files: Iterable[str | Path] = ()) -> int:
    """In how many places, stored about others, the name of a user or one of these texts is."""
    who = name_of(user)
    words = _pattern([t for t in (who, *texts) if len(t.strip()) > 2])
    flush()
    return sum(_mentions(files, words, who, write=False)) if words else 0


def find_in_files(user: Any, texts: Iterable[str], files: Iterable[str | Path] = ()) -> FileMentions:
    """Read the pictures, PDFs and other files in the runs of others, and say which show one of these texts.

    It happens on this computer and takes about a second for each picture: pip install rapidocr onnxruntime pillow
    pypdf pypdfium2.
    """
    flush()
    return look_into(kept_files(_files(files).get("runs", ()), name_of(user)), texts)


def find_documents(texts: Iterable[str], files: Iterable[str | Path] = ()) -> list[str]:
    """The documents of ``Knowledge`` that have one of these texts in them. Change them yourself, the index follows."""
    return documents_with(_files(files).get("passages", ()), texts)


def _drop_files(shown: FileMentions, files: Iterable[str | Path]) -> int:
    """Delete the copies, and their names in the runs."""
    keys = {f.path.name for f in shown.found}

    def nameless(value: Any) -> Any:
        if isinstance(value, dict):
            new = {k: nameless(v) for k, v in value.items()}
            return new | {"name": GONE} if value.get("key") in keys and "name" in value else new
        return [nameless(v) for v in value] if isinstance(value, list) else value

    for database in _files(files).get("runs", ()) if keys else ():
        with _wiped(database, "") as db, db:
            for id, data in db.execute("select id, data from events").fetchall():
                if keys.intersection(_KEY.findall(data)):
                    new = json.dumps(nameless(json.loads(data)), ensure_ascii=False)
                    db.execute("update events set data = ? where id = ?", (new, id))
    for file in shown.found:
        file.path.unlink(missing_ok=True)
    return len(shown.found)


def _replace(value: Any, words: re.Pattern[str]) -> Any:
    if isinstance(value, str):
        return words.sub(GONE, value)
    if isinstance(value, dict):
        return {k: _replace(v, words) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace(v, words) for v in value]
    return value


def _in_json(text: str | None, words: re.Pattern[str]) -> str | None:
    if text is None or not words.search(text):
        return text
    try:
        return json.dumps(_replace(json.loads(text), words), ensure_ascii=False)
    except ValueError:
        return words.sub(GONE, text)


def _mentions(files: Iterable[str | Path], words: re.Pattern[str], who: str, write: bool) -> tuple[int, int]:
    """How many places were cleared, and how many had to stay, because an action could not be undone without them."""
    have, found, left = _files(files), 0, 0
    for file in have.get("runs", ()):
        with _wiped(file, "") as db, db:
            query = "select id, input, output, error from runs where user is not ?"
            for id, *old in db.execute(query, (who,)).fetchall():
                new = [_in_json(t, words) for t in old]
                if new != old:
                    found += 1
                    if write:
                        db.execute("update runs set input = ?, output = ?, error = ? where id = ?", (*new, id))
            query = "select id, data from events where run not in (select id from runs where user = ?)"
            for id, data in db.execute(query, (who,)).fetchall():
                if (now := _in_json(data, words)) != data:
                    found += 1
                    if write:
                        db.execute("update events set data = ? where id = ?", (now, id))
    for file in have.get("notes", ()):
        parts = _rows(file, "select distinct space, user from notes where user != ?", (f"u:{who}",))
        for part in parts:
            query = "select id, text from notes where space = ? and user = ?"
            hits = [r for r in _rows(file, query, (part["space"], part["user"])) if words.search(r["text"])]
            found += len(hits)
            if write and hits:
                with guarded(file, memory.TABLES, ("notes", part["space"], part["user"]), write=True, wipe=True) as db:
                    for r in hits:
                        db.execute("update notes set text = ? where id = ?", (words.sub(GONE, r["text"]), r["id"]))
    for file in have.get("cases", ()):
        with _wiped(file, approvals.TABLES) as db, db:
            begin(db)
            for (id,) in db.execute("select id from cases where requester != ?", (who,)).fetchall():
                case = approvals._read(db, id)
                old = [case.arguments, case.preview, case.reason, case.given]
                new = _replace(old, words)
                if new != old and case.status == "waiting":
                    left += 1
                elif new != old:
                    found += 1
                    case.arguments, case.preview, case.reason, case.given = new
                    if write:
                        approvals._put(db, case)
    for file in have.get("actions", ()):
        with _wiped(file, actions.TABLES) as db, db:
            begin(db)
            for row in db.execute("select * from actions where person != ?", (who,)).fetchall():
                action = actions._read(row)
                new = [_in_json(row[5], words), _in_json(row[6], words), words.sub(GONE, row[11] or "")]
                if new == [row[5], row[6], row[11] or ""]:
                    continue
                if action.can_undo or action.status == "undoing":
                    left += 1
                    continue
                found += 1
                if write:
                    actions._put(db, (*row[:5], *new[:2], *row[7:11], new[2], *row[12:14]))
    for file in have.get("kept", ()):  # a run that somebody goes on with must find what it has written
        for row in _kept(file):
            left += row["user"] != who and any(words.search(t) for t in journal.texts(file, row["id"]))
    for chat in chats.listed():
        if chat["person"] != who and words.search(dumps(chat["messages"]) + chat["answer"]):
            found += 1
            if write:
                chats.rewrite(chat["id"], lambda text: _in_json(text, words) or "")
    for job in waiting.listed(limit=1_000_000):
        if str(job.user or "") == who or not words.search(dumps([job.input, job.output, job.text, job.error])):
            continue
        if job.over:  # its result was there to be fetched, and the record has it, too
            found += 1
            if write:
                waiting.delete(job.id, job.name, job.kind)
        else:
            left += 1
    if write and left:
        why = "an open request, an unfinished run, a job or an undo needs them"
        warnings.warn(f"{left} places still have it, because {why}.", stacklevel=3)
    return found, left


aexport, asent_to = in_thread(export), in_thread(sent_to)
aforget, aforget_again, afind_mentions = in_thread(forget), in_thread(forget_again), in_thread(find_mentions)
afind_in_files, afind_documents = in_thread(find_in_files), in_thread(find_documents)
