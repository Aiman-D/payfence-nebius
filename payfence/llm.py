"""One small client for every AI provider that offers an OpenAI-style chat endpoint."""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass

import httpx

from .settings import load_env

MAX_REPLY = 8192  # tokens, for one answer on Nebius


class LLMError(Exception):
    """The provider failed or answered with something unusable."""

    passing = False  # whether it's worth asking again in a moment


class LLMBusy(LLMError):
    """The provider's rate limit was hit."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_name: str | None
    model: str
    title: str


# Open models on Nebius Token Factory that can call tools, so any of them can do the shopping. Cheapest first.
# From https://tokenfactory.nebius.com/api/public/models_info, 23 December 2026. Models do leave that list.
SHOPPERS = {
    "nvidia/Nemotron-3_5-Lightning": "Nemotron 3.5 Lightning",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "Qwen3 30B",
    "zai-org/GLM-5.3-Flash": "GLM-5.3 Flash",
    "openai/gpt-oss-120b": "gpt-oss 120B",
    "nvidia/Nemotron-3.5-Super-VL": "Nemotron 3.5 Super VL",
    "reflection/beam": "Reflection Beam",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "DeepSeek V4.1 Flash",
}
# The model that reads pictures, see picture.py.
EYES = "nvidia/Nemotron-3.5-Super-VL"

PROVIDERS = {
    "nebius": Provider("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY", "openai/gpt-oss-120b", "Nebius Token Factory"),
    # One shopping trip takes about five requests. Google's free tier has room for about 500 a day with
    # Flash-Lite and about 20 with the bigger Flash models.
    "gemini": Provider("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-3.5-flash-lite", "Gemini"),
    "groq": Provider("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b", "Groq"),
    "ollama": Provider("http://localhost:11434/v1", None, "qwen3:8b", "Ollama"),
    "custom": Provider("", "LLM_API_KEY", "", "Custom"),
}


class LLM:
    pauses = (1, 3)  # seconds before asking a busy or failing provider again

    def __init__(
        self,
        provider: str,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 60,
    ):
        settings = PROVIDERS[provider]
        self.provider = provider
        self.model = model or settings.model
        self.base_url = (base_url or settings.base_url).rstrip("/")
        self._key = api_key if api_key is not None else os.getenv(settings.key_name or "", "")
        self._transport, self._timeout = transport, timeout
        if not self.model or not self.base_url:
            raise LLMError("Set LLM_BASE_URL and LLM_MODEL to use a custom provider.")

    @classmethod
    def from_env(cls) -> LLM | None:
        """Pick a provider from the environment, or None when no AI key is set."""
        load_env()
        choice = os.getenv("LLM_PROVIDER", "auto").lower()
        model, base = os.getenv("LLM_MODEL") or None, os.getenv("LLM_BASE_URL") or None
        if choice == "off":
            return None
        if choice != "auto":
            return cls(choice, model, base)
        for name in ("nebius", "gemini", "groq", "custom"):
            if os.getenv(PROVIDERS[name].key_name or ""):
                return cls(name, model, base)
        return None

    def using(self, model: str) -> LLM:
        """The same provider and key, with another model."""
        other = LLM(self.provider, model, self.base_url, self._key, self._transport, self._timeout)
        other.pauses = self.pauses
        return other

    def eyes(self) -> LLM | None:
        """The model that reads pictures, if this provider has one."""
        return self.using(EYES) if self.provider == "nebius" else None

    @property
    def shoppers(self) -> dict[str, str]:
        """The other models a visitor may send shopping."""
        return SHOPPERS if self.provider == "nebius" else {}

    @property
    def label(self) -> str:
        return SHOPPERS.get(self.model) or self.model.split("/")[-1]

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, schema: dict | None = None) -> dict:
        """Send the conversation and return the assistant's message.

        Callers must add that message to the conversation unchanged. Gemini 3 and later put a
        thought signature inside each tool call and reject the next request if it is missing.

        `schema` asks for one JSON object of that shape, straight away and without thinking out loud first.
        """
        body: dict = {"model": self.model, "messages": messages}
        if tools:
            body |= {"tools": tools, "tool_choice": "auto"}
        if self.provider == "nebius":
            body["max_tokens"] = MAX_REPLY  # thinking counts towards this, and is paid for
            if schema:
                # Nemotron and most other open models think before they answer unless they're told not to.
                body["chat_template_kwargs"] = {"enable_thinking": False}
        if schema:
            body["temperature"] = 0
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}}
        for pause in (*self.pauses, None):
            try:
                return await self._send(body)
            except LLMError as error:
                if pause is None or not error.passing:
                    raise
                await asyncio.sleep(pause)
        raise AssertionError("not reached")

    async def _send(self, body: dict) -> dict:
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                response = await client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
        except httpx.HTTPError as error:
            raise LLMError(f"Could not reach {self.provider}: {type(error).__name__}") from error
        if response.status_code == 429:
            busy = LLMBusy(f"{self.provider} rate limit reached: {response.text[:300]}", _seconds(response.headers.get("retry-after")))
            busy.passing = busy.retry_after is None or busy.retry_after <= 5
            raise busy
        if response.status_code >= 400:
            failed = LLMError(f"{self.provider} answered {response.status_code}: {response.text[:300]}")
            failed.passing = response.status_code >= 500
            raise failed
        try:
            choice = response.json()["choices"][0]
            message = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise LLMError(f"{self.provider} sent an unexpected reply") from error
        if self.provider != "nebius":
            return message
        if choice.get("finish_reason") == "length":
            # Cut off while still thinking. That isn't an answer, and must not be counted as "placed no order".
            raise LLMError(f"{self.model} ran out of room before it answered")
        return without_thinking(message)


def without_thinking(message: dict) -> dict:
    """Drop the model's thoughts, wherever its server put them, and the fields it left empty.

    Open models are trained to see their earlier answers without the thoughts that led to them.
    """
    kept = {k: v for k, v in message.items() if v is not None and k not in ("reasoning", "reasoning_content")}
    words = kept.get("content")
    if isinstance(words, str) and "</think>" in words:
        kept["content"] = words.rsplit("</think>", 1)[1].strip()
    return {**kept, "content": kept.get("content") or ""}


def _seconds(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


def json_from(text: str | None) -> dict:
    """Read the first JSON object in a reply, with or without a code fence around it."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise LLMError("No JSON in the reply")
    try:
        value = json.loads(match.group())
    except ValueError as error:
        raise LLMError("The reply was not valid JSON") from error
    if not isinstance(value, dict):
        raise LLMError("The reply was not a JSON object")
    return value
