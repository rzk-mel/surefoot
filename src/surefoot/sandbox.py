"""Run Python code that a model has written, locked away in a container."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import os
import re
import secrets
import shutil
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .box import INSIDE
from .errors import SurefootError
from .files import File, Handed, open_file
from .tools import Tool, seconds_of

_START = 20  # seconds that the container itself may need
_PATIENCE = 120  # seconds to wait for a free container, if there is a fixed number of them
BOXES = "SUREFOOT_SANDBOX"  # the folder in which they can be found
_told = False


@dataclass(slots=True)
class Ran:
    """What came out of it. ``ended`` is 0 if all went well, and None if the time was over."""

    text: str
    ended: int | None
    files: list[File] = field(default_factory=list)
    seconds: float = 0


class Sandbox:
    """A place for code that nobody has read. ``Agent(tools=[Sandbox()])`` lets the model write and run Python.

    Every run gets a new container without network, without your files and environment variables, as a user without
    rights, and with limits for time, memory, processes and disk. It needs Docker or Podman. In the containers of
    `surefoot docker` it uses those that are made for it there, and then ``compose.yaml`` sets the image and the limits.

    Args:
        image: What is installed in it. Make your own with the packages that you need.
        files: Copies of these files are there. New files come back in ``result.files``.
        network: True lets the code reach the internet and your network. Then every run asks first.
        runtime: ``"runsc"`` uses gVisor, a stronger wall, if it is installed.
        engine: ``"docker"`` or ``"podman"``. Without it, the one that is there.
    """

    def __init__(
        self,
        image: str = "python:3.13-slim",
        *,
        files: Iterable[Any] = (),
        timeout: float | str = 60,
        memory: str = "512m",
        cpus: float = 1,
        disk: str = "64m",
        network: bool = False,
        runtime: str = "",
        engine: str = "",
        most: int = 20_000,
        name: str = "run_python",
    ) -> None:
        for what, value in (("memory", memory), ("disk", disk)):
            if not re.fullmatch(r"[1-9]\d*[kmg]", value):
                raise SurefootError(f'{what} must look like "512m" or "2g", not {value!r}.')
        for what, text in (("image", image), ("runtime", runtime), ("engine", engine)):
            if text.startswith("-") or not re.fullmatch(r"[\w./:@-]*", text):
                raise SurefootError(f"{text!r} is not the name of an {what}.")
        if engine not in ("", "docker", "podman"):
            raise SurefootError('engine must be "docker" or "podman".')
        self.image, self.memory, self.cpus, self.disk = image, memory, cpus, disk
        self.network, self.runtime, self.engine, self.most, self.name = network, runtime, engine, most, name
        self.timeout = seconds_of(timeout, "timeout")
        self.files = [open_file(f) for f in ([files] if isinstance(files, str | bytes | Path | File) else files)]
        self._ready = False

    # -- running -----------------------------------------------------------

    def _program(self) -> str:
        for name in [self.engine] if self.engine else ["docker", "podman"]:
            if found := shutil.which(name):
                return found
        raise SurefootError(
            "Sandbox needs Docker or Podman, and there is none here. Code of a model does not run without a wall."
        )

    def command(self, name: str) -> list[str]:
        """How the container is started. Everything that is not needed is taken away."""
        return [
            self._program(), "run", "--rm", "-i", "--name", name, "--pull", "never",
            "--network", "bridge" if self.network else "none",
            "--read-only", "--tmpfs", f"/work:rw,nosuid,nodev,size={self.disk},mode=1777",
            "--tmpfs", f"/tmp:rw,nosuid,nodev,noexec,size={self.disk},mode=1777",  # noqa: S108  in the container
            "--memory", self.memory, "--memory-swap", self.memory, "--cpus", str(self.cpus), "--pids-limit", "128",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--ipc", "none", "--ulimit", "nofile=1024:1024", "--log-driver", "none", "--workdir", "/work",
            "--env", "HOME=/work", "--env", "PYTHONDONTWRITEBYTECODE=1",
            *(["--runtime", self.runtime] if self.runtime else []),
            "--entrypoint", "python", self.image, "-c", INSIDE,
        ]  # fmt: skip

    async def _do(self, *args: str, seconds: float) -> tuple[int, str]:
        """One command of the engine itself."""
        process = await asyncio.create_subprocess_exec(
            self._program(), *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=_environment()
        )
        try:
            said, _ = await asyncio.wait_for(process.communicate(), seconds)
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise
        return process.returncode or 0, said.decode("utf-8", "replace").strip()

    async def _get_ready(self) -> None:
        """Make sure that the engine works and the image is there."""
        if self._ready:
            return
        try:
            code, said = await self._do("image", "inspect", "--format", "ok", self.image, seconds=30)
            if code:
                code, said = await self._do("pull", "--quiet", self.image, seconds=600)
        except TimeoutError:
            code, said = 1, "it does not answer"
        if code:
            raise SurefootError(f"The sandbox cannot get the image {self.image}: {said[-300:]}")
        self._ready = True

    async def arun(self, code: str, files: Iterable[File] = ()) -> Ran:
        """run() for async code."""
        inside = {Path(f.name).name: base64.b64encode(f.data).decode() for f in [*self.files, *files]}
        room = 20_000_000
        given = {"code": code, "files": inside, "seconds": self.timeout, "most": self.most, "room": room}
        if boxes := os.environ.get(BOXES):
            return await self._in_box(Path(boxes), given)
        await self._get_ready()
        name = f"surefoot-{secrets.token_hex(8)}"
        started = time.perf_counter()
        process = await asyncio.create_subprocess_exec(
            *self.command(name), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, env=_environment(),
        )  # fmt: skip
        try:
            # The code can write to the output by itself, so no more is read than there can be.
            said, wrong = await asyncio.wait_for(
                _talk(process, json.dumps(given).encode(), 2 * room + 8 * self.most), self.timeout + _START
            )
        except TimeoutError:
            return Ran("", None, [], time.perf_counter() - started)
        finally:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await asyncio.shield(self._remove(name))
                await process.wait()
        return self._read(said, process.returncode or 0, wrong, time.perf_counter() - started)

    def _read(self, said: bytes, code: int, wrong: bytes, seconds: float) -> Ran:
        try:
            got = json.loads(said)
            made = [File(base64.b64decode(data), Path(str(n)).name) for n, data in got["files"].items()]
            return Ran(str(got["said"]), None if got["ended"] is None else int(got["ended"]), made, seconds)
        except (ValueError, KeyError, TypeError, AttributeError):
            if code == 137:
                return Ran(f"[it needed more than {self.memory} of memory]", 137, [], seconds)
            if code in (125, 126, 127):
                raise SurefootError(f"The sandbox could not start: {wrong.decode('utf-8', 'replace')[-300:]}") from None
            return Ran("[it broke off without a result]", code or 1, [], seconds)

    # -- containers that are there already ---------------------------------

    async def _in_box(self, folder: Path, given: dict[str, Any]) -> Ran:
        """Use one of the containers of `surefoot docker`. Each one takes one request, and is new after that."""
        global _told
        if self.network:
            raise SurefootError("The sandbox containers have no network, so Sandbox(network=True) does not work here.")
        usual = inspect.signature(Sandbox).parameters
        other = [n for n in ("image", "memory", "cpus", "disk", "runtime") if getattr(self, n) != usual[n].default]
        if other and not _told:
            _told = True
            warnings.warn(f"{', '.join(other)} of Sandbox comes from compose.yaml and the folder sandbox here.",
                          stacklevel=2)  # fmt: skip
        body = json.dumps(given).encode()
        until = time.monotonic() + _PATIENCE
        while (talk := await _find_box(folder)) is None:
            if time.monotonic() > until:
                raise SurefootError("No sandbox container is free. More of them: replicas in compose.yaml.")
            await asyncio.sleep(0.1)
        reader, writer = talk
        started = time.perf_counter()
        try:
            writer.write(f"{len(body)}\n".encode() + body)
            head, rest = b"", b""
            async with asyncio.timeout(self.timeout + _START):
                await writer.drain()
                head = await reader.readline()
                rest = await reader.read(2 * given["room"] + 8 * self.most)
                while part := await reader.read(1_000_000):
                    rest += part
            seconds = time.perf_counter() - started
            ended = json.loads(head)["ended"] if head else -9  # the whole container was ended
        except TimeoutError:
            return Ran("", None, [], time.perf_counter() - started)
        except (ConnectionError, ValueError, KeyError, TypeError):
            return Ran("[it broke off without a result]", 1, [], time.perf_counter() - started)
        finally:
            writer.close()
        if ended == -9:
            return Ran("[it was ended, maybe because it needed more memory than there is]", 137, [], seconds)
        return Ran("", None, [], seconds) if ended is None else self._read(rest, int(ended), b"", seconds)

    async def _remove(self, name: str) -> None:
        with contextlib.suppress(OSError, TimeoutError):
            await self._do("rm", "--force", name, seconds=30)

    def run(self, code: str, files: Iterable[File] = ()) -> Ran:
        """Run code from your own program."""
        from .loop import check_outside, submit

        check_outside("run", "await sandbox.arun(...)")
        return submit(self.arun(code, files)).result()

    # -- for the agent -----------------------------------------------------

    def as_tool(self) -> Tool:
        async def run_python(code: str) -> Any:
            """Run Python code and read what it prints.

            Args:
                code: A complete program. Print what you want to know. It starts anew every time.
            """
            ran = await self.arun(code)
            text = ran.text[: self.most] + ("\n[cut]" if len(ran.text) > self.most else "")
            if ran.ended is None:
                text += f"\n[stopped: it was not done after {self.timeout:g} seconds]"
            elif ran.ended:
                text += f"\n[it ended with the error {ran.ended}]"
            names = ", ".join(f.name for f in ran.files)
            return Handed(
                (text.strip() or "[it printed nothing]") + (f"\n[new files: {names}]" if names else ""), ran.files
            )

        about = "Run Python code in a closed container. It has "
        about += "the internet." if self.network else "no internet."
        if self.files:
            about += f" These files are there: {', '.join(f.name for f in self.files)}."
        about += " Files that it writes into the current folder are given to the user."
        made = Tool(run_python, name=self.name, description=about, effect=None if self.network else "read")
        made.outside = self.network
        return made


async def _find_box(folder: Path) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
    """One that has nothing to do. The first word comes from it, because two may knock at the same door."""
    free = await asyncio.to_thread(lambda: sorted(folder.glob("*.sock"), key=lambda _: secrets.randbits(16)))
    for path in free:
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(path), 5)
        except ConnectionRefusedError:  # its container was killed
            path.unlink(missing_ok=True)
            continue
        except (OSError, TimeoutError):
            continue
        with contextlib.suppress(OSError, TimeoutError):
            if await asyncio.wait_for(reader.readline(), 5) == b"ready\n":
                return reader, writer
        writer.close()
    return None


async def _talk(process: asyncio.subprocess.Process, given: bytes, most: int) -> tuple[bytes, bytes]:
    assert process.stdin and process.stdout and process.stderr  # noqa: S101, PT018

    async def tell(pipe: asyncio.StreamWriter) -> None:
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            pipe.write(given)
            await pipe.drain()
            pipe.close()

    async def read(pipe: asyncio.StreamReader, limit: int) -> bytes:
        parts, size = [], 0
        while part := await pipe.read(65_536):
            if size < limit:
                parts.append(part[: limit - size])
            size += len(part)
        return b"".join(parts)

    _, said, wrong = await asyncio.gather(
        tell(process.stdin), read(process.stdout, most), read(process.stderr, 100_000)
    )
    await process.wait()
    return said, wrong


def _environment() -> dict[str, str]:
    """What the engine needs to find itself. Keys of your program are not among it."""
    wanted = ("PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "TEMP", "TMP",
              "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME")  # fmt: skip
    return {k: v for k, v in os.environ.items() if k.upper() in wanted or k.startswith(("DOCKER_", "CONTAINER"))}
