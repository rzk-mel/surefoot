"""surefoot: build, run, watch and test AI agents in one light framework."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

if TYPE_CHECKING:
    from .agent import Agent as Agent
    from .agent import Chat as Chat
    from .api import API as API
    from .approvals import Approval as Approval
    from .auto import Auto as Auto
    from .chats import ChatBusy as ChatBusy
    from .client import Client as Client
    from .client import ServerError as ServerError
    from .earned import Earned as Earned
    from .engine import Ask as Ask
    from .engine import Event as Event
    from .engine import Result as Result
    from .errors import ModelError as ModelError
    from .errors import SurefootError as SurefootError
    from .files import File as File
    from .flow import END as END
    from .flow import Flow as Flow
    from .guards import Blocked as Blocked
    from .guards import Guard as Guard
    from .guards import Leaks as Leaks
    from .guards import Links as Links
    from .guards import Rules as Rules
    from .identity import CompanyLogin as CompanyLogin
    from .identity import Keys as Keys
    from .images import image_tool as image_tool
    from .journal import Done as Done
    from .journal import Doubt as Doubt
    from .journal import InDoubt as InDoubt
    from .journal import call_id as call_id
    from .journal import pause_all as pause_all
    from .knowledge import Knowledge as Knowledge
    from .knowledge import Passage as Passage
    from .langchain import from_langchain as from_langchain
    from .limits import Limits as Limits
    from .mask import Mask as Mask
    from .mcp import MCP as MCP
    from .memory import Memory as Memory
    from .models import OpenAICompatible as OpenAICompatible
    from .models import Use as Use
    from .models.clouds import Azure as Azure
    from .models.clouds import Bedrock as Bedrock
    from .openapi import Look as Look
    from .openapi import from_openapi as from_openapi
    from .persons import aexport as aexport
    from .persons import aforget as aforget
    from .persons import export as export
    from .persons import find_documents as find_documents
    from .persons import find_in_files as find_in_files
    from .persons import find_mentions as find_mentions
    from .persons import forget as forget
    from .persons import forget_again as forget_again
    from .persons import sent_to as sent_to
    from .sandbox import Sandbox as Sandbox
    from .sources import NoSources as NoSources
    from .tools import tool as tool
    from .units import used as used
    from .waiting import Job as Job
    from .waiting import afind_job as afind_job
    from .waiting import awork as awork
    from .waiting import find_job as find_job
    from .waiting import work as work
    from .wallet import OAuth as OAuth
    from .wallet import Wallet as Wallet
    from .wallet import current_user as current_user
    from .webhooks import Forged as Forged
    from .webhooks import Incoming as Incoming
    from .webhooks import read_webhook as read_webhook

# Loaded on first use, so that `import surefoot` stays fast.
_HOME = {
    "Agent": "agent",
    "Approval": "approvals",
    "Chat": "agent",
    "Ask": "engine",
    "Auto": "auto",
    "CompanyLogin": "identity",
    "Event": "engine",
    "Result": "engine",
    "ModelError": "errors",
    "SurefootError": "errors",
    "END": "flow",
    "File": "files",
    "Flow": "flow",
    "API": "api",
    "ChatBusy": "chats",
    "Client": "client",
    "ServerError": "client",
    "Job": "waiting",
    "awork": "waiting",
    "work": "waiting",
    "find_job": "waiting",
    "afind_job": "waiting",
    "Done": "journal",
    "Doubt": "journal",
    "InDoubt": "journal",
    "call_id": "journal",
    "pause_all": "journal",
    "Keys": "identity",
    "Knowledge": "knowledge",
    "Blocked": "guards",
    "Earned": "earned",
    "OAuth": "wallet",
    "Wallet": "wallet",
    "current_user": "wallet",
    "aexport": "persons",
    "aforget": "persons",
    "export": "persons",
    "find_mentions": "persons",
    "find_documents": "persons",
    "find_in_files": "persons",
    "forget": "persons",
    "forget_again": "persons",
    "sent_to": "persons",
    "Guard": "guards",
    "Leaks": "guards",
    "Links": "guards",
    "Rules": "guards",
    "Sandbox": "sandbox",
    "Limits": "limits",
    "MCP": "mcp",
    "Mask": "mask",
    "Memory": "memory",
    "NoSources": "sources",
    "OpenAICompatible": "models",
    "Use": "models",
    "Azure": "models.clouds",
    "Bedrock": "models.clouds",
    "Passage": "knowledge",
    "from_langchain": "langchain",
    "from_openapi": "openapi",
    "Look": "openapi",
    "image_tool": "images",
    "tool": "tools",
    "used": "units",
    "read_webhook": "webhooks",
    "Incoming": "webhooks",
    "Forged": "webhooks",
}
__all__ = [*_HOME, "__version__"]


def __getattr__(name: str) -> Any:
    if name not in _HOME:
        raise AttributeError(f"module 'surefoot' has no attribute {name!r}")
    value = getattr(import_module(f".{_HOME[name]}", __name__), name)
    globals()[name] = value
    return value
