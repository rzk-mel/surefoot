"""Models that you rent from Amazon or Microsoft. They speak the formats of their makers, at other addresses."""

from __future__ import annotations

import asyncio
import os
import re
import threading
import time
from importlib.util import find_spec
from typing import Any
from urllib.parse import urlsplit

from ..errors import ModelError, SurefootError
from .anthropic import Anthropic
from .base import HttpModel, Request
from .openai import OpenAI, OpenAICompatible

_AWS_KEY, _AZURE_KEY = "AWS_BEARER_TOKEN_BEDROCK", "AZURE_OPENAI_API_KEY"
SCOPE = "https://ai.azure.com/.default"


def Bedrock(model: str, *, region: str = "", endpoint: str = "runtime", base_url: str = "") -> HttpModel:
    """A model in Amazon Bedrock, such as ``Bedrock("global.anthropic.claude-sonnet-5")``.

    It uses the key in AWS_BEARER_TOKEN_BEDROCK, or else your usual AWS login: variables, profiles, SSO, and the role of
    the container or machine. That needs ``pip install botocore``.

    Args:
        model: The id of a model or an inference profile, as AWS writes it.
        region: Such as ``"us-east-1"``. Otherwise AWS_REGION or your AWS settings decide.
        endpoint: ``"runtime"``, or ``"mantle"`` for models that are only there. Their ids differ.
        base_url: Another address, for example a VPC endpoint: all of it before ``/messages``, ``/responses`` or
            ``/chat/completions``.
    """
    if endpoint not in ("runtime", "mantle"):
        raise SurefootError('endpoint must be "runtime" or "mantle".')
    claude = "anthropic." in model
    responses = bool(re.search(r"(^|\.)openai\.(?!gpt-oss)", model))
    made: HttpModel
    if claude:
        made = _BedrockClaude(model, base_url)
        path = "/anthropic/v1"
    elif responses:
        made = _BedrockOpenAI(model, base_url)
        path = "/openai/v1"
    else:
        made = _BedrockOther(model, base_url, key=_AWS_KEY, provider="Bedrock")
        path = "/openai/v1" if endpoint == "runtime" else "/v1"
    made.__dict__.update(
        name=f"bedrock/{model}",
        key_name=_AWS_KEY,
        login=_Aws(region, endpoint, path),
        base_url=base_url.rstrip("/"),
        what=model.lower(),
    )
    return made


def Azure(deployment: str, *, model: str = "", endpoint: str = "", scope: str = SCOPE) -> HttpModel:
    """A model in Microsoft Foundry or Azure OpenAI, such as ``Azure("my-gpt", model="gpt-6-luna")``.

    It uses the key in AZURE_OPENAI_API_KEY, or else your login at Entra: ``az login``, a managed identity, or a service
    principal. That needs ``pip install azure-identity``.

    Args:
        deployment: The name that you have given to it.
        model: What it is, if the deployment has another name. It decides in which format surefoot asks.
        endpoint: Such as ``"https://my-resource.openai.azure.com"``. Otherwise AZURE_OPENAI_ENDPOINT decides.
        scope: What the login is for. Clouds for governments have their own.
    """
    what = (model or deployment).lower()
    address = (endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT", "")).strip().rstrip("/")
    if address and not (urlsplit(address).scheme and urlsplit(address).netloc):
        raise SurefootError(f'The address of Azure is like "https://my-resource.openai.azure.com", not {address!r}.')
    root = re.sub(r"(?<=\w)/.*$", "", address)  # only the server, if somebody has copied more of it
    made: HttpModel
    if "claude" in what:
        # The same resource has another name for these.
        root = at_foundry(root)
        made = _AzureClaude(deployment, f"{root}/anthropic/v1")
    elif re.search(r"gpt-(?!oss)|^o\d|codex", what):
        made = _AzureOpenAI(deployment, f"{root}/openai/v1")
    else:
        made = _AzureOther(deployment, f"{root}/openai/v1", key=_AZURE_KEY, provider="Azure")
    made.__dict__.update(name=f"azure/{deployment}", key_name=_AZURE_KEY, login=_Entra(scope, bool(root)), what=what)
    return made


def at_foundry(root: str) -> str:
    """The name of a resource of Azure for the models of other makers."""
    return re.sub(r"\.(openai|cognitiveservices)\.azure\.", ".services.ai.azure.", root)


def _is_there(package: str) -> bool:
    """Loading it takes a moment, so that waits for the first request."""
    try:
        return find_spec(package) is not None
    except (ImportError, ValueError):
        return False


# -- Amazon ----------------------------------------------------------------


class _Aws:
    """Signs requests, or uses the key. Whoever signs has to do it for each request."""

    def __init__(self, region: str, endpoint: str, path: str) -> None:
        self._region, self.endpoint, self.path = region, endpoint, path
        self.lock = threading.Lock()
        self.session: Any = None

    @property
    def region(self) -> str:
        found = self._region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        if not found:
            try:
                found = self._session().get_config_variable("region")
            except SurefootError:
                found = ""
        if not found:
            raise SurefootError(
                'Which region of AWS? Bedrock(..., region="us-east-1"), or export AWS_REGION=us-east-1.'
            )
        return str(found)

    def address(self) -> str:
        if self.endpoint == "mantle":
            return f"https://bedrock-mantle.{self.region}.api.aws{self.path}"
        return f"https://bedrock-runtime.{self.region}.amazonaws.com{self.path}"

    def _session(self) -> Any:
        with self.lock:
            if self.session is None:
                try:
                    from botocore.session import Session
                except ImportError:
                    raise SurefootError(
                        f"Bedrock needs a key in {_AWS_KEY}, or one more package for your AWS login: "
                        "pip install botocore"
                    ) from None
                self.session = Session()
            return self.session

    def check(self) -> None:
        if not (os.environ.get(_AWS_KEY) or _is_there("botocore")):
            self._session()  # says what is missing
        _ = self.region

    def sign(self, method: str, address: str, raw: bytes, headers: dict[str, str]) -> dict[str, str]:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
        from botocore.exceptions import BotoCoreError

        try:
            found = self._session().get_credentials()  # it renews them by itself
            if found is None:
                raise ModelError(
                    f"There is no AWS login here. Run `aws configure` or `aws sso login`, or set {_AWS_KEY}."
                )
            request = AWSRequest(method, address, data=raw, headers=headers)
            service = "bedrock-mantle" if self.endpoint == "mantle" else "bedrock"
            SigV4Auth(found.get_frozen_credentials(), service, self.region).add_auth(request)
        except BotoCoreError as error:
            raise ModelError(f"The AWS login does not work: {error}") from None
        return dict(request.headers.items())


class Rented(HttpModel):
    """A model in a cloud. ``rank.py`` asks those that do not write, such as embeddings, through the same login."""

    what = ""  # which model it is, in small letters, also if the deployment has another name

    def root(self) -> str:
        """The server, without the path for one format."""
        return re.sub(r"(/anthropic|/openai)?/v1$", "", self.base_url)


class _OnAws(Rented):
    provider = "Bedrock"
    login: _Aws

    def batches(self) -> Any:
        return None

    def check(self) -> None:
        self.login.check()
        self._find()

    def proof(self) -> str:
        return self.key_name if self.key() else "your AWS login, and whether it may use this model"

    def root(self) -> str:
        self._find()
        if self.login.endpoint == "mantle" and "bedrock-mantle." in self.base_url:
            raise SurefootError(f'{self.name}: embeddings and rerankers are at endpoint="runtime".')
        return super().root()

    def _find(self) -> None:
        self.base_url = self.base_url or self.login.address()

    async def dress(self, method: str, address: str, raw: bytes, headers: dict[str, str]) -> dict[str, str]:
        if key := self.key():
            return headers | {"Authorization": f"Bearer {key}"}
        return await asyncio.to_thread(self.login.sign, method, address, raw, headers)

    def stream(self, request: Request) -> Any:
        self._find()
        return super().stream(request)


class _BedrockClaude(_OnAws, Anthropic):
    def headers(self) -> dict[str, str]:
        return {"anthropic-version": "2023-06-01"}

    def body(self, request: Request) -> dict[str, Any]:
        """Bedrock refuses the field that lets Claude choose what to keep in the cache. So the places are marked."""
        body = super().body(request)
        if mark := body.pop("cache_control", None):
            if "system" in body and isinstance(body["system"], str):
                body["system"] = [{"type": "text", "text": body["system"], "cache_control": mark}]
            for m in reversed(body["messages"]):
                blocks = m["content"] if isinstance(m["content"], list) else []
                at = next((i for i in range(len(blocks) - 1, -1, -1) if _can_be_kept(blocks[i])), None)
                if at is not None:  # a copy, because the conversation itself stays as it is
                    m["content"] = [*blocks[:at], blocks[at] | {"cache_control": mark}, *blocks[at + 1 :]]
                    break
        return body


def _can_be_kept(block: dict[str, Any]) -> bool:
    return "thinking" not in block["type"] and (block["type"] != "text" or bool(block["text"].strip()))


class _BedrockOpenAI(_OnAws, OpenAI):
    def headers(self) -> dict[str, str]:
        return {}


class _BedrockOther(_OnAws, OpenAICompatible):
    def headers(self) -> dict[str, str]:
        return {}


# -- Microsoft -------------------------------------------------------------


class _Entra:
    """Gets a token for the login, and a new one before it ends."""

    def __init__(self, scope: str, has_address: bool) -> None:
        self.scope, self.has_address = scope, has_address
        self.lock = threading.Lock()
        self.who: Any = None
        self.token, self.until = "", 0.0

    def _find(self) -> Any:
        if self.who is None:
            try:
                from azure.identity import DefaultAzureCredential
            except ImportError:
                raise SurefootError(
                    f"Azure needs a key in {_AZURE_KEY}, or one more package for your login at Entra: "
                    "pip install azure-identity"
                ) from None
            self.who = DefaultAzureCredential()
        return self.who

    def check(self) -> None:
        if not self.has_address:
            raise SurefootError(
                "Where is your Azure? export AZURE_OPENAI_ENDPOINT=https://my-resource.openai.azure.com, or "
                "Azure(..., endpoint=...)."
            )
        if not (os.environ.get(_AZURE_KEY) or _is_there("azure.identity")):
            self._find()

    def get(self) -> str:
        with self.lock:
            if time.time() > self.until - 300:
                try:
                    made = self._find().get_token(self.scope)
                except SurefootError:
                    raise
                except Exception as error:  # its own classes, and those of every way to log in
                    about = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
                    raise ModelError(
                        f"The login at Azure does not work. Run `az login`, or set {_AZURE_KEY}. ({about[:300]})"
                    ) from None
                self.token, self.until = made.token, float(made.expires_on)
            return self.token


class _OnAzure(Rented):
    provider = "Azure"
    login: _Entra

    def batches(self) -> Any:
        return None

    def check(self) -> None:
        self.login.check()

    def proof(self) -> str:
        return self.key_name if self.key() else "whether your login has a role for this resource, such as Foundry User"

    async def dress(self, method: str, address: str, raw: bytes, headers: dict[str, str]) -> dict[str, str]:
        if key := self.key():
            # Claude is asked with the header of Anthropic, and all others with the one of OpenAI.
            return headers | ({"x-api-key": key} if isinstance(self, Anthropic) else {"Authorization": f"Bearer {key}"})
        return headers | {"Authorization": f"Bearer {await asyncio.to_thread(self.login.get)}"}


class _AzureClaude(_OnAzure, Anthropic):
    def headers(self) -> dict[str, str]:
        return {"anthropic-version": "2023-06-01"}


class _AzureOpenAI(_OnAzure, OpenAI):
    def headers(self) -> dict[str, str]:
        return {}


class _AzureOther(_OnAzure, OpenAICompatible):
    def headers(self) -> dict[str, str]:
        return {}
