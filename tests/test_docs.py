"""The names in the guide and the README have to exist."""

import inspect
import re
import textwrap
from pathlib import Path

import surefoot
from surefoot import MCP, Agent, Flow, Knowledge, approvals, engine, from_openapi
from surefoot.bulk import bulk
from surefoot.documents import READERS

ROOT = Path(__file__).parent.parent
GUIDE = Path(surefoot.__file__).with_name("GUIDE.md").read_text("utf-8")


def test_the_guide_lists_the_real_parameters():
    listed = re.search(r"`Agent\((.*?)\)`", GUIDE)[1].replace("*, ", "").split(", ")
    assert listed == list(inspect.signature(Agent).parameters)
    for name in ("parallel", "prompt", "save", "max_cost"):
        assert name in inspect.signature(bulk).parameters
    for name in ("retry", "timeout", "prompt", "after"):
        assert name in inspect.signature(Flow.step).parameters


def test_the_guide_uses_real_parameters_for_outside_tools():
    text = GUIDE.partition("### Tools from outside")[2].partition("###")[0]
    for name in ("name", "read", "only", "key", "headers"):
        assert f"{name}=" in text
        assert name in inspect.signature(MCP).parameters
        assert name in inspect.signature(from_openapi).parameters
    assert "env" in inspect.signature(MCP).parameters


def test_the_guide_lists_the_real_events():
    listed = re.search(r"Event types: (.*?)\.\n", GUIDE)[1]
    source = "".join(inspect.getsource(m) for m in (engine, approvals, inspect.getmodule(Flow), inspect.getmodule(MCP)))
    for name in re.findall(r"`(\w+)`", listed):
        assert f'"{name}"' in source


def test_python_blocks_are_valid():
    texts = [GUIDE]
    if (ROOT / "README.md").is_file():
        texts.append((ROOT / "README.md").read_text("utf-8"))
    for block in re.findall(r"^ *```python\n(.*?)```", "\n".join(texts), re.S | re.M):
        compile(textwrap.dedent(block), "example", "exec")


def test_the_guide_uses_real_parameters_for_documents():
    text = GUIDE.partition("### Documents")[2].partition("\n###")[0]
    for name in ("embed", "rerank", "readers", "search", "access", "name", "description"):
        assert f"{name}=" in text
        assert name in inspect.signature(Knowledge).parameters
    for ending in set(READERS) - {".markdown", ".yml", ".htm"}:
        assert ending in text


def test_the_guide_uses_real_parameters_for_the_api():
    text = GUIDE.partition("## Behind an address")[2].partition("\n## ")[0]
    real = inspect.signature(surefoot.API).parameters
    for name in (
        "identity",
        "services",
        "origins",
        "parallel",
        "max_body",
        "public",
        "details",
        "doubt",
        "keep_chats",
        "deciders",
    ):
        assert f"{name}=" in text
        assert name in real
    server = inspect.getsource(inspect.getmodule(surefoot.API))
    for name in ("wrong", "file", "not_allowed", "unknown", "busy", "unsure", "limit", "model", "stopped", "restart"):
        assert f'"{name}"' in server
        assert f"`{name}`" in text
