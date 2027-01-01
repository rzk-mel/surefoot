"""Agents: a model with instructions and tools."""

from __future__ import annotations

import asyncio
import datetime as dt
import inspect
import queue
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

from .actions import Action, undo_run
from .approvals import Approval
from .auto import Auto
from .chats import Kept as Conversation
from .chats import finish
from .earned import Earned
from .ears import find_ears
from .engine import Answer, Ask, Event, Result, Run, run_agent
from .errors import SurefootError
from .eyes import find_eyes
from .guards import Guard
from .journal import Doubt, InDoubt, Journal, Kept, Taken, Unfinished, _unpack_user, deciding, unfinished
from .limits import Limits
from .loop import check_outside, in_thread, submit, wait_for
from .mask import Mask
from .memory import Memory
from .models import Message, Model, bill, find
from .models.base import Usage
from .origins import ORDER, Outside
from .outside import Source
from .schema import schema_of
from .settings import settings
from .tools import Tool, as_tools
from .vault import _packages

if TYPE_CHECKING:
    from .bulk import BulkResult
    from .channels import Bot
    from .desk import Handover
    from .letters import Target
    from .slack import Slack
    from .telegram import Telegram
    from .waiting import Job, Schedule
    from .webhooks import Webhook
    from .whatsapp import WhatsApp
    from .widget import Widget

Approve = Literal["ask", "auto"] | Earned | Callable[[Ask], Answer | Awaitable[Answer]]
Emit = Callable[[Event], None]


class Runnable:
    """The ways to run something. Agents and flows share them."""

    name: str

    def _start(self, given: Any, emit: Emit | None, **extra: Any) -> tuple[Run, Awaitable[Any]]:
        raise NotImplementedError

    def run(self, given: Any, **extra: Any) -> Any:
        """Run to the end and return the result."""
        return self.stream(given, _watch=False, **extra).result()

    async def arun(self, given: Any, **extra: Any) -> Any:
        """Like run, for async code."""
        return await self._start(given, None, **extra)[1]

    def stream(self, given: Any, _watch: bool = True, **extra: Any) -> Stream:
        """Start running and get events while it happens."""
        return Stream(self, given, _watch, extra)

    def astream(self, given: Any, **extra: Any) -> AsyncStream:
        """Like stream, for async code."""
        return AsyncStream(self, given, extra)

    # -- after the program has died ----------------------------------------

    durable: bool = False
    on_doubt: Callable[[Doubt], Any] | None = None
    _what = "agent"

    def _revive(self, run: Run) -> Awaitable[Any]:
        raise NotImplementedError

    def interrupted(self) -> list[Unfinished]:
        """Runs of ``durable=True`` that have not come to their end, also those that are at work right now."""
        return unfinished(self.name, self._what)

    ainterrupted = in_thread(interrupted)

    def resume(self, run: str, *, doubt: Any = None) -> Any:
        """Go on with one run where it was, and return its result.

        ``doubt`` says what to do if the program died in the middle of something that must not happen twice: ``"done"``,
        ``"again"``, ``"stop"``, ``Done(result)``, or a function that gets a ``Doubt`` and returns one of these.
        """
        check_outside("resume", "await agent.aresume(...)")
        return wait_for(self.aresume(run, doubt=doubt))

    async def aresume(self, run: str, *, doubt: Any = None) -> Any:
        """resume() for async code."""
        return await self._go_on(run, doubt)

    async def _go_on(self, run: str, doubt: Any, sure: bool = False) -> Any:
        """``sure`` if it is known already that no program works on it."""
        journal, row = await asyncio.to_thread(Journal.claim, run, self.name, self._what, sure)
        try:
            made = Run(self._what, self.name, "", "", None, _unpack_user(row["user"]))
            made.id = made.root = row["id"]
            made.started = row["started"]
            made.kept = Kept(journal, made, job=row["place"])
            await asyncio.to_thread(made.kept.load, row)
            made.input = made.kept.input.get("question", made.kept.input.get("given"))
            made.after = in_thread(partial(finish, made.id))  # a chat may wait for it
            token = deciding.set(doubt)
            try:
                return await self._revive(made)
            finally:
                deciding.reset(token)
        except BaseException as error:
            if isinstance(error, InDoubt) and self.on_doubt:
                await _tell(self.on_doubt, error.doubt)
            # What was wrong before it could begin must not leave the run without anybody who may go on with it.
            await asyncio.to_thread(journal.release, f"{type(error).__name__}: {error}")
            raise

    def resume_all(self, *, doubt: Any = None, parallel: int = 20, failed: bool = False) -> BulkResult:
        """Go on with every run that was interrupted. Call it when your program starts.

        It leaves runs alone that another program works on, and with ``failed=True`` it also tries those again that have
        ended with an error. Look at ``.failed`` for runs that need somebody, for example because of a doubt.
        """
        check_outside("resume_all", "await agent.aresume_all(...)")
        return wait_for(self.aresume_all(doubt=doubt, parallel=parallel, failed=failed))

    async def aresume_all(self, *, doubt: Any = None, parallel: int = 20, failed: bool = False) -> BulkResult:
        """resume_all() for async code."""
        from .bulk import BulkResult, Item

        wanted = {"running", "paused", "doubt", *(["failed"] if failed else [])}
        slots = asyncio.Semaphore(parallel)

        async def one(run: Unfinished) -> Item | None:
            async with slots:
                item = Item(None, run=run.id)
                try:
                    made = await self.aresume(run.id, doubt=doubt)
                    item.output, item.cost = made.output, made.cost
                except Taken:
                    return None
                except Exception as error:
                    item.error = f"{type(error).__name__}: {error}"
                return item

        # Those that seem to be at work are looked at together, because that takes a while.
        found = [r for r in await self.ainterrupted() if r.status in wanted]
        return BulkResult([i for i in await asyncio.gather(*map(one, found)) if i])

    # -- later -------------------------------------------------------------

    @property
    def schedules(self) -> list[Schedule]:
        """What ``every()`` has added."""
        found: list[Schedule] = self.__dict__.setdefault("_schedules", [])
        return found

    def later(self, given: Any, *, user: Any = None, delay: float | str | None = None,
              at: dt.datetime | str | None = None, key: str = "", first: int = 0, tries: int = 3, files: Any = None,
              history: Any = None) -> Job:  # fmt: skip
        """Put it into the queue and return at once. ``surefoot work app.py`` does it, also if this program has ended.

        Args:
            user: Who it is for, as with ``run()``.
            delay: Seconds to wait, or a text such as "2h".
            at: When, as a datetime or a text such as "2027-01-31 08:00".
            key: The same key twice makes one job, as long as the first one is kept. For example the number of an order.
            first: Jobs with a higher number come first.
            tries: How often it is tried if it fails, with longer and longer waits. It goes on where it has failed.
            files: As with ``run()``. They are read now.
            history: As with ``run()``.
        """
        from .waiting import add

        return add(self, given, user=user, delay=delay, at=at, key=key, first=first, tries=tries, files=files,
                   history=history)  # fmt: skip

    alater = in_thread(later)

    def every(self, when: str, given: Any, *, zone: str = "", user: Any = None, name: str = "",
              late: float | str = "1h", overlap: bool = False, tries: int = 3) -> Schedule:  # fmt: skip
        """Do it again and again, while ``surefoot work app.py`` runs. Any number of workers make one job each time.

        Args:
            when: "15m", "2h", "08:00", "mon-fri 08:00", or cron such as "0 8 1 * *".
            given: The input, or a function that gets the time as a datetime and returns it, or None for not this time.
            zone: The clock that is meant, such as "Asia/Jakarta". Also ``zone`` in surefoot.toml.
            user: Who it is for.
            name: So that you can change the rest without making a new schedule.
            late: If no worker was there at that time, it is still done if it is not later than this.
            overlap: Also begin if the one before is not over yet.
            tries: As with ``later()``.
        """
        from .waiting import schedule

        made = schedule(self, when, given, zone=zone, user=user, name=name, late=late, overlap=overlap, tries=tries)
        self.schedules.append(made)
        return made

    # -- other services ----------------------------------------------------

    @property
    def webhooks(self) -> list[Webhook]:
        """What ``on()`` has added."""
        found: list[Webhook] = self.__dict__.setdefault("_webhooks", [])
        return found

    @property
    def targets(self) -> list[Target]:
        """What ``tell()`` has added."""
        found: list[Target] = self.__dict__.setdefault("_targets", [])
        return found

    def on(self, name: str, given: Any = None, *, secret: str | Iterable[str], events: Iterable[str] = (),
           user: Any = None, kind: str = "", check: Any = None, trust: bool | None = None,
           tries: int = 3) -> Webhook:  # fmt: skip
        """Do something when another service says that something has happened. ``surefoot serve`` listens for it at
        ``/webhooks/NAME``, and a worker does it.

        Args:
            name: "stripe", "github", "shopify", "midtrans", "xendit", or any other name.
            given: The input: a text with fields of the event, such as ``"Thank {data[object][customer_email]}"``, or a
                function that gets the event and returns the input, or None for nothing to do. By default all of it.
            secret: The name of the environment variable with the secret that the service shows. A list while you
                change it.
            events: Only these types, such as ``["invoice.paid", "customer.*"]``.
            user: Who it is for, or a function that gets the event and returns it.
            kind: How the service proves who it is, if the name does not say it: "standard" for Standard Webhooks, as
                OpenAI, Resend, Clerk and many others do it, "token" for ``Authorization: Bearer``, or one of the names.
            check: A function for any other service. It gets the headers, the body as bytes and the secret, and
                returns an id of the event that is part of what was signed, True, or None if it is forged.
            trust: True if tools may change something without asking because of these events. They can contain orders of
                a stranger, such as the text of an issue or the name of a customer. With False, such tools ask first, as
                with ``Agent(outside="ask")``.
            tries: As with ``later()``.
        """
        from .webhooks import webhook

        made = webhook(self, name, given, secret=secret, kind=kind, check=check, events=events, user=user, trust=trust,
                       tries=tries)  # fmt: skip
        self.webhooks.append(made)
        return made

    def tell(self, address: str, *, secret: str, when: Iterable[str] = ("done", "failed", "approval", "doubt"),
             result: bool = True) -> Target:  # fmt: skip
        """Tell another program how the jobs of this agent end, with signed webhooks. A worker does it.

        Args:
            address: Where to, with https.
            secret: The name of an environment variable. `surefoot secret --webhook` makes a secret, and the other side
                needs it, too: ``read_webhook()``, or any library for Standard Webhooks.
            when: Some of "done", "failed", "cancelled", "approval" and "doubt".
            result: Also what came out of it. Otherwise only the id of the job.
        """
        from .letters import target

        made = target(address, secret, when, result)
        self.targets.append(made)
        return made

    def bulk(self, inputs: Any, **options: Any) -> Any:
        """Run many inputs at the same time. See surefoot.bulk."""
        from .bulk import bulk

        return bulk(self, inputs, **options)

    async def abulk(self, inputs: Any, **options: Any) -> Any:
        """Like bulk, for async code."""
        from .bulk import abulk

        return await abulk(self, inputs, **options)


class Agent(Runnable):
    """A model with instructions and tools.

    Args:
        instructions: What the agent is and how it should behave. A function is called at the start of each run.
        model: A name such as ``claude-sonnet-5-6`` or ``ollama/qwen3``, a list to fall back on, or
            ``Auto("cheap model", "strong model")``.
        tools: Functions, tools, other agents, or sources of tools such as ``MCP(...)``.
        output: The type of the answer. Text by default.
        memory: Remember things about each user for later conversations. ``True``, or ``Memory(...)`` with settings.
        require_sources: Every answer has to name its sources with numbers, which are checked. Give a model, and it
            also compares every statement with them. ``result.sources`` has what the numbers stand for.
        mask: Hide e-mail addresses, card and identity numbers, phone numbers and keys from the model provider.
            Your tools and users get the real ones. ``True``, or ``Mask(...)`` with settings.
        guards: Checks of questions and answers: ``Rules(...)``, ``Links(...)``, ``Leaks()``, ``Guard(function)``, or
            just a function that gets the answer. Then text is only shown after it was checked.
        outside: What happens after a tool has read data that others can write, such as web pages, e-mails or MCP
            servers.
            ``"ask"`` asks before every tool that changes something, also with ``approve="auto"``, ``"block"`` does not
            allow them any more, and ``"trust"`` changes nothing.
        limits: ``Limits(cost_per_day=1, runs_per_minute=5)`` for each user, and for all together.
        approve: ``"ask"`` asks in the terminal before a tool changes something, ``"auto"`` never asks, and a
            function decides itself. It returns True, False, ``"always"``, a text with the reason for no, or a dict
            with other arguments. ``Approval(...)`` asks the right people, one after the other, and
            ``Earned(...)`` asks less and less.
        options: Extra fields for the model's API, passed on unchanged.
        read_images: Who sees pictures before the model does, also those inside of documents and from tools: functions
            of yours and models that can see, in a list that is asked in its order. A function gets a ``File`` and
            returns a text that takes its place, another picture, or None to leave it as it is.
        hear: Who writes down voice messages and recordings, before the model gets them: the name of a model, such as
            ``"gpt-transcribe"`` or ``"groq/whisper-large-v3-turbo"``, or a function of yours that gets a ``File`` and
            returns the text. By default, the provider of ``model`` does it if it can: Gemini, OpenAI, Groq and
            Mistral. ``False`` is for nobody.
        durable: Write every step down, so that ``resume_all()`` goes on after the program has died, without doing
            anything twice. The agent needs a name for that.
        readers: Your own functions for files, by ending, as in ``Knowledge``: ``{".vsdx": read_visio}``.
    """

    def __init__(
        self,
        instructions: str | Callable[[], str] = "",
        *,
        model: str | Model | Auto | list[str | Model] = "",
        tools: Iterable[Any] = (),
        output: Any = str,
        memory: bool | Memory = False,
        require_sources: bool | str | Model = False,
        mask: bool | Mask = False,
        limits: Limits | None = None,
        guards: Iterable[Guard | Callable[..., Any]] = (),
        outside: Outside = "trust",
        name: str = "",
        description: str = "",
        approve: Approve = "ask",
        max_steps: int | None = None,
        max_cost: float | None = None,
        context_limit: int | None = None,
        options: dict[str, Any] | None = None,
        read_images: Any = None,
        hear: Any = None,
        readers: Mapping[str, Callable[[Path], Any]] | None = None,
        durable: bool = False,
        on_doubt: Callable[[Doubt], Any] | None = None,
    ) -> None:
        s = settings()
        chosen = model or s.model
        if not chosen:
            raise SurefootError(
                'Which model? Pass model="claude-sonnet-5-6" (or gpt-..., gemini-..., ollama/<name>), '
                "or set SUREFOOT_MODEL. To try surefoot without a key, run `surefoot demo`."
            )
        self.auto = chosen if isinstance(chosen, Auto) else None
        if isinstance(chosen, Auto):
            chosen = [*chosen.easy, *chosen.hard]
        self.models = [find(m) for m in (chosen if isinstance(chosen, list) else [chosen])]
        self.instructions, self.output = instructions, output
        self.name, self.description = name, description
        given = list(tools)
        self.sources = [t for t in given if isinstance(t, Source)]  # their tools are added by load()
        self.tools: dict[str, Tool] = as_tools(t for t in given if not isinstance(t, Source))
        self._own, self._loaded = list(self.tools.values()), not self.sources
        self.memory = Memory() if memory is True else memory or None
        self._extra = self.memory.tools() if self.memory else []  # not in _own, because copy() makes them again
        self.tools = as_tools([*self._own, *self._extra])
        if approve not in ("ask", "auto") and not callable(approve) and not isinstance(approve, Earned):
            raise SurefootError('approve must be "ask", "auto" or a function.')
        self.approve = approve
        if isinstance(approve, Earned) and not name:
            raise SurefootError("Earned counts for each agent by its name, so this one needs Agent(name=...).")
        inner = approve.approve if isinstance(approve, Earned) else approve
        self.approval = inner if isinstance(inner, Approval) else None
        self.require_sources = require_sources if isinstance(require_sources, bool) else find(require_sources)
        self.mask, self.limits = Mask() if mask is True else mask or None, limits
        if limits is not None and not isinstance(limits, Limits):
            raise SurefootError("limits must be Limits(...), for example Limits(cost_per_day=1).")
        self.guards = [g if isinstance(g, Guard) else Guard(g) for g in guards]
        if outside not in ORDER:
            raise SurefootError('outside must be "trust", "ask" or "block".')
        self.outside: Outside = outside
        if require_sources and output is not str:
            raise SurefootError("require_sources works with text answers, not with output=.")
        self.max_steps = max_steps or s.max_steps
        self.max_cost = s.max_cost if max_cost is None else max_cost
        self.context_limit = context_limit or s.context_limit
        self.options = options or {}
        self.eyes = find_eyes(read_images)
        self._hear, self.ears = hear, find_ears(hear, self.models)
        self.durable = durable
        if durable and not name:
            raise SurefootError("A durable agent needs a name, so that its runs can be found again: Agent(name=...).")
        if durable and self.mask:
            _packages()  # what is hidden from the model must not lie around here in clear text
        self.readers = {f".{k.lower().lstrip('.')}": v for k, v in (readers or {}).items()}
        if output is not str:
            schema_of(output)  # report an unsupported type now, not during a run
        if (what := "max_cost" if self.max_cost is not None else "") or (limits and limits.about_cost):
            for m in self.models:
                if bill(m.name, Usage())[0] is None:
                    raise SurefootError(
                        f"{what or 'Limits'} needs the price of {m.name}. Add it to surefoot.toml in dollars per "
                        f'million tokens: [prices."{m.name}"] input = ... output = ...'
                    )

    # -- where people talk to it -------------------------------------------

    people: Handover | None = None
    site: Widget | None = None

    @property
    def bots(self) -> list[Bot]:
        """What ``telegram()``, ``slack()`` and ``whatsapp()`` have added."""
        found: list[Bot] = self.__dict__.setdefault("_bots", [])
        return found

    def handover(self, people: Iterable[str], *, notify: Any = None, back: float | str = "12h") -> Handover:
        """Let people take over conversations, at ``/desk`` of ``surefoot serve``.

        The agent gets a tool to hand over by itself, for example if somebody asks for a person.

        Args:
            people: Who may read and answer them: names as in ``surefoot key add NAME``.
            notify: A function that is called when somebody is needed. It gets a dict with ``id``, ``agent``, ``person``
                and ``reason``.
            back: If no person writes anything for so long, the agent answers again.
        """
        from .desk import AskPerson, handover

        self.people = handover(self, people, notify, back)
        if not any(isinstance(t, AskPerson) for t in self._extra):
            self._extra.append(AskPerson(self))
            self.tools = as_tools([*self._own, *self._extra])
            self._loaded = not self.sources
        return self.people

    def widget(self, origins: Iterable[str] = (), *, color: str = "#1f6feb", texts: dict[str, str] | None = None,
               per_minute: int = 10, longest: int = 4000, files: bool = False,
               voice: bool = False) -> Widget:  # fmt: skip
        """A chat for a website. ``surefoot serve`` has it, and shows it at ``/widget/NAME/try``.

        Everybody who opens the page can use it, without a key. So the agent should have
        ``limits=Limits(total_per_day=...)``, and only tools that are meant for strangers.

        Args:
            origins: The websites that may show it, such as ``["https://shop.example"]``.
            color: Of the button and of what the visitor says.
            texts: Other words, such as ``{"title": "Shop", "hello": "Hi! Ask me about your order."}``. It speaks
                English and Indonesian by itself.
            per_minute: Messages from one address.
            longest: Letters of one message.
            files: Visitors can send photos and documents, up to 3 at a time with 5 MB each.
            voice: Visitors can speak, up to two minutes at a time. ``Agent(hear=...)`` says who listens.
        """
        from .widget import widget

        self.site = widget(self, origins, color, dict(texts or {}), per_minute, longest, files, voice)
        return self.site

    def telegram(self, token: str, *, hello: str = "", only: Iterable[int | str] = (), per_minute: int = 20,
                 groups: bool = False, api: str = "https://api.telegram.org") -> Telegram:  # fmt: skip
        """Be a bot in Telegram. ``surefoot work app.py`` runs it, and it needs no address of its own.

        Args:
            token: The name of the environment variable with the token of @BotFather, and not the token itself.
            hello: The answer to /start.
            only: Numbers or names of the people who may use it. Everybody by default.
            per_minute: Messages of one person, or of one group.
            groups: Also answer in groups, if somebody talks to it there. A group is one conversation and one user.
            api: The address of a Bot API server of your own.
        """
        from .telegram import bot

        made = bot(self, token, hello, only, per_minute, api, groups)
        self.bots[:] = [*(b for b in self.bots if b.kind != made.kind), made]
        return made

    def slack(self, bot_token: str = "SLACK_BOT_TOKEN", app_token: str = "SLACK_APP_TOKEN", *,  # noqa: S107
              hello: str = "",
              only: Iterable[str] = (), per_minute: int = 20, follow: bool = True,
              api: str = "https://slack.com/api") -> Slack:  # fmt: skip
        """Be an app in Slack. ``surefoot slack app.py`` says how to make it, and ``surefoot work app.py`` runs it.

        It answers direct messages, and in channels whoever mentions it, in a thread.

        Args:
            bot_token: The name of the environment variable with the token that begins with xoxb-.
            app_token: The name of the one with the token that begins with xapp-.
            hello: The answer to "!hello".
            only: Ids or names of the people, or ids of the channels, that may use it. Everybody in Slack by default.
            per_minute: Messages of one person, or of one channel.
            follow: In a thread in which somebody has mentioned it, it also answers the next messages without that,
                unless they mention somebody else. ``False`` waits to be mentioned each time.
            api: Another address, for tests.
        """
        from .slack import slack

        made = slack(self, bot_token, app_token, hello, only, per_minute, follow, api)
        self.bots[:] = [*(b for b in self.bots if b.kind != made.kind), made]
        return made

    def whatsapp(self, token: str = "WHATSAPP_TOKEN", secret: str = "WHATSAPP_APP_SECRET",  # noqa: S107
                 number: str = "WHATSAPP_NUMBER_ID", *, hello: str = "", only: Iterable[int | str] = (),
                 per_minute: int = 20, api: str = "https://graph.facebook.com/v27.0") -> WhatsApp:  # fmt: skip
        """Answer a number in WhatsApp. ``surefoot whatsapp app.py`` says how to connect it.

        ``surefoot serve app.py --work`` runs it, at an address with HTTPS, because Meta brings the messages there.
        It was built from the documents of Meta and has not been tried with a real number yet.

        Args:
            token: The name of the environment variable with the access token.
            secret: The name of the one with the app secret.
            number: The name of the one with the "Phone number ID", or this id itself.
            hello: The answer to /start.
            only: Numbers, such as ``"+62 812 3456 7890"``, or names of the people who may use it. Everybody by default.
            per_minute: Messages of one person.
            api: Another version of the API of Meta.
        """
        from .whatsapp import whatsapp

        made = whatsapp(self, token, secret, number, hello, only, per_minute, api)
        self.bots[:] = [*(b for b in self.bots if b.kind != made.kind), made]
        return made

    async def load(self) -> None:
        """Get the tools of all sources. A run does this by itself the first time."""
        if not self._loaded:
            found = await asyncio.gather(*(s.tools() for s in self.sources))
            self.tools = as_tools([*self._own, *self._extra, *(t for tools in found for t in tools)])
            self._loaded = True

    def __repr__(self) -> str:
        return f"Agent({self.name or 'unnamed'}, model={self.models[0].name}, tools={list(self.tools)})"

    def undo(self, run: str, *, by: str = "") -> list[Action]:
        """Take back what an earlier run did. ``result.undo()`` is the same right after a run."""
        check_outside("undo", "await agent.aundo(...)")
        return submit(self.aundo(run, by=by)).result()

    async def aundo(self, run: str, *, by: str = "") -> list[Action]:
        """undo() for async code."""
        return await undo_run(run, self.tools, by)

    def _start(self, given: Any, emit: Emit | None, **extra: Any) -> tuple[Run, Awaitable[Result]]:
        history: list[Message] | None = extra.pop("history", None)
        user, files = extra.pop("user", None), extra.pop("files", None)
        from_outside, chat = extra.pop("outside", False), extra.pop("_chat", None)
        durable = extra.pop("_durable", False)
        if extra:
            raise TypeError(f"unknown argument {next(iter(extra))!r}")
        if not isinstance(given, str):
            raise SurefootError(f"An agent takes text, not {type(given).__name__}.")
        for m in self.models:
            m.check()
        if isinstance(self.require_sources, Model):
            self.require_sources.check()
        run = Run("agent", self.name, self.models[0].name, given, emit, user)
        message: Message = {"role": "user", "text": given}
        if from_outside:
            message["origin"] = "the request"
        if from_outside == "ask":  # a webhook: the rule counts also if the agent itself trusts everything
            run.outside = "ask"
        run.durable = durable
        self._ready(run)
        if chat:
            chat.join(run)
        return run, run_agent(self, message, list(history or ()), run, files)

    def _ready(self, run: Run) -> None:
        """Give a run the settings of this agent, and find out early what would not work."""
        try:
            self._prepare(run)
        except BaseException:
            if run.above:
                run.above.inside.remove(run)
            raise

    def _prepare(self, run: Run) -> None:
        for eye in self.eyes:
            if isinstance(eye, Model):
                eye.check()
        run.max_cost = self.max_cost
        run.outside = max(run.outside, self.outside, key=ORDER.index)
        for g in self.guards:
            g.ready()
        if self.mask:
            run.masking = self.mask.start(run.masking)
        above = run.above
        while above and above.limits is not self.limits:
            above = above.above
        if self.limits and not above:  # otherwise it is counted there already
            self.limits.check(run.user)
            run.limits = self.limits
        for t in self.tools.values():
            t.check(run.user)
        if self.approval:
            self.approval.check(run.user)

    def _revive(self, run: Run) -> Awaitable[Result]:
        for m in self.models:
            m.check()
        self._ready(run)
        return run_agent(self, {"role": "user", "text": ""}, [], run)

    def chat(self, messages: list[Message] | None = None, *, user: Any = None, id: str = "") -> Chat:
        """A conversation that remembers what was said.

        With an ``id`` it is kept in .surefoot or Postgres, and goes on in another program with the same user and id.
        """
        return Chat(self, messages, user, id)

    def copy(self, **changes: Any) -> Agent:
        """The same agent with some settings changed."""
        now: dict[str, Any] = {
            "instructions": self.instructions, "model": self.auto or self.models, "tools": [*self._own, *self.sources],
            "output": self.output, "memory": self.memory or False,
            "require_sources": self.require_sources, "mask": self.mask or False,
            "limits": self.limits, "guards": self.guards, "outside": self.outside,
            "name": self.name, "description": self.description,
            "approve": self.approve, "max_steps": self.max_steps,
            "max_cost": self.max_cost, "context_limit": self.context_limit, "options": self.options,
            "read_images": self.eyes, "hear": self._hear,
            "readers": self.readers, "durable": self.durable, "on_doubt": self.on_doubt,
        }  # fmt: skip
        return Agent(**(now | changes))

    def as_tool(self) -> Tool:
        """Let another agent hand work to this one."""
        if not self.name or not self.description:
            raise SurefootError("An agent that is used as a tool needs a name and a description of what it is good at.")

        async def ask(task: str) -> Any:
            return (await self.arun(task)).output

        # Its own tools still ask, so the hand-over itself does not have to.
        made = Tool(ask, name=self.name, description=self.description, effect="write", ask=False)
        made.hands_over = made.quiet = True  # its own actions are written down, not the hand-over
        return made


_told = set[str]()  # doubts, because a server may look at them again and again


async def _tell(on_doubt: Callable[[Doubt], Any], doubt: Doubt) -> None:
    if doubt.key in _told:
        return
    _told.add(doubt.key)
    try:
        if inspect.iscoroutinefunction(on_doubt):
            await on_doubt(doubt)
        else:
            await asyncio.to_thread(on_doubt, doubt)
    except Exception as error:
        warnings.warn(f"on_doubt failed: {type(error).__name__}: {error}", stacklevel=2)


class Chat:
    """A conversation with an agent. ``messages`` can be saved as JSON and passed back later."""

    def __init__(self, agent: Agent, messages: list[Message] | None = None, user: Any = None, id: str = "") -> None:
        self.agent, self.messages, self.user, self.kept = agent, list(messages or ()), user, None
        if id:
            if messages:
                raise SurefootError("A chat with an id has its own messages.")
            self.kept = Conversation(agent, user, id)
            self.messages = self.kept.read()

    def run(self, text: str, files: Any = None) -> Result:
        result: Result = self.stream(text, files).result()
        return result

    async def arun(self, text: str, files: Any = None) -> Result:
        await asyncio.to_thread(self._begin)
        try:
            return self._keep(await self.agent.arun(text, **self._with(files)))
        finally:
            await asyncio.shield(asyncio.to_thread(self._end))

    def stream(self, text: str, files: Any = None) -> Stream:
        self._begin()
        try:
            made = self.agent.stream(text, **self._with(files))
        except BaseException:
            self._end()
            raise
        made.then = self._keep
        made._future.add_done_callback(self._end)
        return made

    def astream(self, text: str, files: Any = None) -> AsyncStream:
        self._begin()
        try:
            made = self.agent.astream(text, **self._with(files))
        except BaseException:
            self._end()
            raise
        made.then = self._keep
        made._task.add_done_callback(self._end)
        return made

    def _with(self, files: Any) -> dict[str, Any]:
        return {"history": self.messages, "user": self.user, "files": files, "_chat": self.kept}

    def _begin(self) -> None:
        """Another program may have gone on with this chat, and only one message can be answered at a time."""
        if self.kept:
            self.messages = self.kept.take()

    def _keep(self, result: Result) -> Result:
        self.messages = result.messages
        return result

    def _end(self, _: Any = None) -> None:
        if self.kept:
            self.kept.let()


class _Live:
    """A run that is going on."""

    active: Run
    then: Callable[[Any], Any] | None = None

    def stop(self) -> None:
        """Stop early. Text so far is kept, and a tool that has started is allowed to finish."""
        self.active.stop()

    def say(self, text: str) -> None:
        """Add a message while the agent works."""
        self.active.say(text)

    def _finish(self, result: Any) -> Any:
        return self.then(result) if self.then else result


class Stream(_Live):
    """Events of a run, for normal code. Loop over it, then call ``result()``."""

    def __init__(self, what: Runnable, given: Any, watch: bool, extra: dict[str, Any]) -> None:
        check_outside()
        self._events: queue.SimpleQueue[Event | None] = queue.SimpleQueue()
        self.active, work = what._start(given, self._events.put if watch else None, **extra)
        self._future = submit(_await(work))
        self._future.add_done_callback(lambda _: self._events.put(None))
        self._over, self._result = False, None

    def __iter__(self) -> Iterator[Event]:
        try:
            while (event := self._events.get()) is not None:
                yield event
            self._over = True
        finally:
            if not self._over:  # the caller left the loop early
                self.stop()
        self.result()  # raise what went wrong

    def result(self) -> Any:
        """Wait for the end and return the result."""
        if self._result is None:
            try:
                self._result = self._finish(self._future.result())
            except KeyboardInterrupt:
                self.stop()
                raise
        return self._result


async def _await(work: Awaitable[Any]) -> Any:
    return await work


class AsyncStream(_Live):
    """Events of a run, for async code."""

    def __init__(self, what: Runnable, given: Any, extra: dict[str, Any]) -> None:
        self._events: asyncio.Queue[Event | None] = asyncio.Queue()
        self._loop = asyncio.get_running_loop()
        self.active, work = what._start(given, self._emit, **extra)
        self._task = asyncio.ensure_future(work)
        self._task.add_done_callback(lambda _: self._events.put_nowait(None))
        self._result: Any = None

    def _emit(self, event: Event) -> None:
        # A tool in a thread may run another agent, whose events come from outside this loop.
        try:
            here = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            here = False
        if here:
            self._events.put_nowait(event)
        else:
            self._loop.call_soon_threadsafe(self._events.put_nowait, event)

    async def __aiter__(self) -> AsyncIterator[Event]:
        over = False
        try:
            while (event := await self._events.get()) is not None:
                yield event
            over = True
        finally:
            if not over:
                self.stop()
        await self.result()

    async def result(self) -> Any:
        """Wait for the end and return the result."""
        if self._result is None:
            self._result = self._finish(await self._task)
        return self._result

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        if not self._task.done():
            self.stop()
            await asyncio.wait([self._task])
