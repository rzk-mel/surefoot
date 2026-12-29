"""Find the agents and flows in a Python file."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from .agent import Runnable
from .errors import SurefootError
from .tools import Tool


def load(file: Path) -> dict[str, Runnable]:
    """Run the file and return its agents and flows by name."""
    if not file.is_file():
        raise SurefootError(f"There is no file {file}. Create a project with `surefoot new <name>`.")
    folder = file.resolve().parent
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    for name, module in list(sys.modules.items()):  # also read changes in files next to it
        origin = getattr(module, "__file__", None)
        if origin and name != "__main__" and not name.startswith("surefoot.") and Path(origin).parent == folder:
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location("surefoot_app", file)
    if spec is None or spec.loader is None:
        raise SurefootError(f"{file} is not a Python file.")
    module = importlib.util.module_from_spec(spec)
    sys.modules["surefoot_app"] = module
    # Not through the loader: its cache misses a change of equal length within one second.
    exec(compile(file.read_bytes(), str(file), "exec"), module.__dict__)  # noqa: S102
    found: dict[str, Runnable] = {}
    for variable, value in vars(module).items():
        if isinstance(value, Runnable) and value not in found.values():
            value.name = value.name or variable
            found[value.name] = value
    if not found:
        raise SurefootError(f"{file} has no agent or flow. Add one at the top level: assistant = Agent(...)")
    return found


def load_tools() -> list[Tool]:
    """The tools that the file read by load() defines."""
    return [v for v in vars(sys.modules["surefoot_app"]).values() if isinstance(v, Tool)]
