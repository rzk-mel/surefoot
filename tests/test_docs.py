"""The names in the guide and the README have to exist."""

import inspect
import re
from pathlib import Path

import surefoot
from surefoot import Agent, Flow, engine
from surefoot.bulk import bulk

ROOT = Path(__file__).parent.parent
GUIDE = Path(surefoot.__file__).with_name("GUIDE.md").read_text("utf-8")


def test_the_guide_lists_the_real_parameters():
    listed = re.search(r"`Agent\((.*?)\)`", GUIDE)[1].replace("*, ", "").split(", ")
    assert listed == list(inspect.signature(Agent).parameters)
    for name in ("parallel", "prompt", "save", "max_cost"):
        assert name in inspect.signature(bulk).parameters
    for name in ("retry", "timeout", "prompt", "after"):
        assert name in inspect.signature(Flow.step).parameters


def test_the_guide_lists_the_real_events():
    listed = re.search(r"Event types: (.*?)\.\n", GUIDE)[1]
    source = inspect.getsource(engine) + inspect.getsource(inspect.getmodule(Flow))
    for name in re.findall(r"`(\w+)`", listed):
        assert f'"{name}"' in source


def test_python_blocks_are_valid():
    texts = [GUIDE]
    if (ROOT / "README.md").is_file():
        texts.append((ROOT / "README.md").read_text("utf-8"))
    for block in re.findall(r"```python\n(.*?)```", "\n".join(texts), re.S):
        compile(block, "example", "exec")
