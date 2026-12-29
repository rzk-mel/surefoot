"""The emergency stop: one command ends all runs of all programs that share the folder, and lets no new ones begin."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import audit
from .errors import SurefootError
from .record import new_id
from .settings import settings

LOOK = 1.0  # seconds between two looks while a run is waiting for something


class Stopped(SurefootError):
    """Somebody has pressed the emergency stop."""


def rules() -> list[dict[str, Any]]:
    """What is stopped now, oldest first."""
    found = []
    try:
        names = sorted(n for n in os.listdir(settings().path) if n == "STOP" or n.startswith("STOP-"))
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as error:  # nobody can know whether there is a stop
        why = f"{settings().path} cannot be read ({error})"
        return [{"agent": "", "tool": "", "reason": why, "by": "", "file": "STOP"}]
    for name in names:
        rule = {"agent": "", "tool": "", "reason": "", "by": "", "file": name}
        try:
            given = json.loads((Path(settings().path) / name).read_text("utf-8"))
            rule |= {k: str(given[k]) for k in ("agent", "tool", "reason", "by")}
        except FileNotFoundError:
            continue  # taken away a moment ago
        except (OSError, ValueError, KeyError, TypeError):
            pass  # somebody has made an empty file in a hurry, and that has to stop everything
        found.append(rule)
    return found


def stopped(agent: str = "", tool: str = "") -> str:
    """Why this agent, or this tool of it, must not run now. Empty if it may."""
    for r in rules():
        if r["agent"] in ("", agent) and r["tool"] in ("", tool):
            what = f"{r['tool']} was" if r["tool"] else f"{r['agent']} was" if r["agent"] else "everything was"
            by, why = f" by {r['by']}" if r["by"] else "", f": {r['reason']}" if r["reason"] else ""
            return f"{what} stopped{by}{why}"
    return ""


def stop(*, agent: str = "", tool: str = "", reason: str = "", by: str = "") -> None:
    """Stop everything, one agent, or one tool, at once and until ``resume()``."""
    folder = Path(settings().path)
    folder.mkdir(parents=True, exist_ok=True)
    new = folder / f"new-stop-{new_id()}"
    new.write_text(json.dumps({"agent": agent, "tool": tool, "reason": reason, "by": by}, ensure_ascii=False), "utf-8")
    new.replace(folder / f"STOP-{new.name[9:]}")
    audit.write("stop", by, agent=agent, tool=tool, reason=reason)


def resume(*, by: str = "") -> int:
    """Let everything run again. Returns how many stops were taken away."""
    found = rules()
    for r in found:
        (Path(settings().path) / r["file"]).unlink(missing_ok=True)
    if found:
        audit.write("resume", by)
    return len(found)
