"""LLM clients: a small ``LLMClient`` protocol, the Gemini implementation and a fake.

The pipeline only needs one operation: "send this prompt, get back an
instance of this Pydantic model". Hiding Gemini behind that protocol means:

* the digest code (and later the bot) never touches ``google-genai`` directly,
  so tests and the offline demo swap in ``FakeLLM`` with no network or key;
* retries, model fallbacks and output validation live in one place.

Rate limits are the main operational concern: Gemini's free tier allows only
a few requests per minute and per day, and popular models return 503 ("high
demand") at busy times. ``GeminiClient.generate`` therefore

1. retries 429 and 5xx answers (and network errors) with exponential backoff
   plus jitter, honouring the server's ``retryDelay`` hint when it sends one,
2. then moves to the fallback models in order,
3. but raises at once on other 4xx errors from the primary model (bad
   request, invalid key...), because retrying a request that is wrong can't
   succeed and wastes quota. 404 is the exception: it means "this model
   doesn't exist for this key", so the next model is tried. On a *fallback*
   model any non-retryable error just moves on to the next one (a fallback
   may reject an option the primary accepts), and the primary's error is
   kept for the final message.
4. stops once ``LLM_MAX_TOTAL_SECONDS`` is spent, so a scheduled digest
   can't hang for many minutes on an overloaded API.
"""
import json
import logging
import random
import re
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from briefly import config

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

BASE_DELAY_SECONDS = 2.0  # backoff: 2, 4, 8, 16 s (+ jitter)
MAX_DELAY_SECONDS = 60.0  # cap, including server hints: longer waits mean "quota gone", not "busy"
RETRYABLE_CODES = frozenset({408, 429, 500, 502, 503, 504})
MODEL_NOT_FOUND = 404


class LLMError(Exception):
    """The LLM call failed for good (retries exhausted, bad request, unparseable output)."""


class LLMClient(Protocol):
    """Anything that turns a prompt into a validated instance of ``schema``.

    ``last_model`` names the model that produced the latest answer (it can be
    a fallback), so callers can record it next to what they store. Read it
    right after ``generate`` in the same thread: the implementations below
    keep it per thread, so a call running in another worker thread on the
    same client can't overwrite it in between.
    """

    last_model: str | None

    def generate(self, prompt: str, schema: type[T], *, system: str) -> T: ...


def retry_delay_hint(exc: Exception) -> float | None:
    """Seconds the server asked us to wait (Google's ``RetryInfo.retryDelay``), if any.

    A 429 body looks like ``{"error": {..., "details": [{"@type": ".../RetryInfo",
    "retryDelay": "33s"}]}}``. The shape isn't guaranteed, so this searches the
    error details leniently and returns None when there's nothing usable.
    """
    details = getattr(exc, "details", None)
    if details is None:
        return None
    try:
        text = json.dumps(details)
    except (TypeError, ValueError):
        text = str(details)
    match = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', text)
    return float(match.group(1)) if match else None


def backoff_delay(attempt: int, hint: float | None = None, *, jitter: float = 1.0) -> float:
    """Wait before retry number ``attempt`` (0-based): the hint, else 2, 4, 8... s, plus jitter.

    Jitter (a random 0..``jitter`` s) spreads out retries so several clients
    hitting a limit at the same moment don't all come back at the same moment.
    """
    base = hint if hint is not None else BASE_DELAY_SECONDS * 2**attempt
    return min(base, MAX_DELAY_SECONDS) + random.uniform(0, jitter)


def parse_output(response: Any, schema: type[T]) -> T:
    """The validated ``schema`` instance from a Gemini response, or ``LLMError``.

    ``response.parsed`` is filled by the SDK when the JSON matches the schema;
    when it's None (e.g. the SDK couldn't parse it), the raw ``response.text``
    is validated as a fallback so the error message says what was wrong.
    """
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    if isinstance(parsed, dict):
        try:
            return schema.model_validate(parsed)
        except ValidationError:
            pass  # fall through to the raw text
    text = getattr(response, "text", None)
    if not text:
        raise LLMError(f"empty response, no {schema.__name__} to parse")
    try:
        return schema.model_validate_json(text)
    except ValidationError as exc:
        raise LLMError(f"response doesn't match {schema.__name__}: {exc.error_count()} errors") from exc


def _usage(response: Any) -> str:
    """Token counts from ``usage_metadata``, formatted for a log line ("" if absent)."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return ""
    fields = (
        ("in", "prompt_token_count"),
        ("out", "candidates_token_count"),
        ("thinking", "thoughts_token_count"),
        ("total", "total_token_count"),
    )
    parts = [f"{label}={getattr(usage, name)}" for label, name in fields if getattr(usage, name, None)]
    return " tokens " + " ".join(parts) if parts else ""


class PerThreadLastModel:
    """Mixin: ``last_model`` stored per thread (``threading.local``).

    The bot calls one client from several worker threads (``asyncio.to_thread``):
    with a plain attribute, a digest build reading ``last_model`` after its
    ``generate`` could see the model of another thread's call that finished
    in between. Per-thread storage fixes that without changing the
    ``generate`` signature, so every caller and fake keeps working; a caller
    reads it in the thread that made the call, which is always the case here.
    """

    _local: threading.local

    @property
    def last_model(self) -> str | None:
        local = self.__dict__.get("_local")
        return getattr(local, "model", None) if local is not None else None

    @last_model.setter
    def last_model(self, value: str | None) -> None:
        if "_local" not in self.__dict__:
            self._local = threading.local()
        self._local.model = value


class GeminiClient(PerThreadLastModel):
    """``LLMClient`` backed by the Gemini API (``google-genai``) with structured output.

    Nothing touches the network until ``generate`` is called; creating the
    client only checks that a key is configured. ``sdk_client`` lets tests pass
    a stub with a ``models.generate_content`` method, and ``sleep`` lets them
    skip the backoff waits.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = config.GEMINI_MODEL,
        fallbacks: Sequence[str] = config.GEMINI_FALLBACK_MODELS,
        *,
        max_retries: int = config.LLM_MAX_RETRIES,
        temperature: float | None = config.LLM_TEMPERATURE,
        thinking_level: str | None = config.LLM_THINKING_LEVEL,
        timeout_seconds: float = config.LLM_TIMEOUT_SECONDS,
        max_total_seconds: float = config.LLM_MAX_TOTAL_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        jitter: float = 1.0,
        sdk_client: Any = None,
    ) -> None:
        if sdk_client is None:
            api_key = api_key or config.GEMINI_API_KEY
            if not api_key:
                raise LLMError("GEMINI_API_KEY is not set (add it to .env)")
            from google import genai  # imported here: the fake/offline paths never need it
            from google.genai import types

            # The SDK's own retries stay off (its default): retrying happens
            # here, where it's logged and can move on to the fallback models.
            sdk_client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
            )
        self._client = sdk_client
        self.models = (model, *(m for m in fallbacks if m != model))
        self.max_retries = max_retries
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.max_total_seconds = max_total_seconds
        self._sleep = sleep
        self._clock = clock
        self._jitter = jitter
        self.last_model: str | None = None
        # requests that got an answer back (parseable or not): what the quota counts
        self.call_count = 0

    def _config(self, schema: type[BaseModel], system: str) -> Any:
        from google.genai import types

        options: dict[str, Any] = {
            "system_instruction": system,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        if self.temperature is not None:  # None: keep the model's default (see config)
            options["temperature"] = self.temperature
        if self.thinking_level:
            options["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
        return types.GenerateContentConfig(**options)

    def generate(self, prompt: str, schema: type[T], *, system: str) -> T:
        """Send ``prompt`` and return the answer validated as ``schema``.

        Per model: retryable HTTP errors get up to ``max_retries`` retries with
        backoff; a network error or timeout is retried only once (a request
        that just took ``timeout_seconds`` is likely to do it again); an
        answer that doesn't match the schema is re-asked once. A server delay
        hint above ``MAX_DELAY_SECONDS`` means the quota is gone for a while,
        so the next model is tried straight away. The whole call is bounded by
        ``max_total_seconds``: checked before each request (raising once it's
        spent) and before each sleep (a wait that wouldn't fit moves on to the
        next model instead).

        Raises:
            LLMError: on a non-retryable error from the primary model, when
                every model failed, when the deadline is hit, or when the
                output still doesn't match ``schema`` after one retry.
        """
        from google.genai import errors

        gen_config = self._config(schema, system)
        deadline = self._clock() + self.max_total_seconds
        primary_error: Exception | None = None
        last_error: Exception | None = None

        def check_deadline(extra: float = 0.0) -> None:
            if self._clock() + extra >= deadline:
                raise LLMError(
                    f"deadline exceeded ({self.max_total_seconds:.0f}s); last error: {last_error}"
                ) from last_error

        for index, model in enumerate(self.models):
            is_fallback = index > 0
            retries = transport_retries = parse_retries = 0
            while True:
                check_deadline()
                start = time.perf_counter()
                try:
                    response = self._client.models.generate_content(
                        model=model, contents=prompt, config=gen_config
                    )
                except errors.APIError as exc:
                    last_error = exc
                    if not is_fallback:
                        primary_error = exc
                    code = exc.code
                    if code == MODEL_NOT_FOUND:
                        logger.warning("model %s not found (404), trying the next one", model)
                        break
                    if code not in RETRYABLE_CODES:
                        if not is_fallback:
                            raise LLMError(f"{model}: HTTP {code} {exc.status}: {exc.message}") from exc
                        logger.warning("fallback %s: HTTP %s %s, trying the next one", model, code, exc.status)
                        break
                    hint = retry_delay_hint(exc)
                    if hint is not None and hint > MAX_DELAY_SECONDS:
                        logger.warning(
                            "%s: HTTP %s asks to wait %.0fs (quota exhausted?), trying the next model",
                            model, code, hint,
                        )
                        break
                    reason = f"HTTP {code}"
                except (httpx.TransportError, TimeoutError) as exc:  # network blips, timeouts
                    last_error = exc
                    if not is_fallback:
                        primary_error = exc
                    if transport_retries >= 1:
                        logger.warning("%s: %s again, trying the next model", model, type(exc).__name__)
                        break
                    transport_retries += 1
                    reason, hint = type(exc).__name__, None
                else:
                    self.call_count += 1
                    logger.info(
                        "LLM call ok: model=%s prompt_chars=%d latency=%.1fs%s",
                        model, len(prompt), time.perf_counter() - start, _usage(response),
                    )
                    try:
                        result = parse_output(response, schema)
                    except LLMError as exc:
                        if parse_retries >= 1:
                            raise
                        parse_retries += 1
                        last_error = exc
                        logger.warning("%s: %s; asking once more", model, exc)
                        continue
                    self.last_model = model
                    return result

                if retries >= self.max_retries:
                    logger.warning(
                        "%s still failing after %d retries (%s), trying the next model",
                        model, retries, reason,
                    )
                    break
                delay = backoff_delay(retries, hint, jitter=self._jitter)
                if self._clock() + delay >= deadline:
                    # no time to wait for this model; a fallback might answer right away
                    logger.warning(
                        "%s: %s, waiting %.1fs would pass the deadline, trying the next model",
                        model, reason, delay,
                    )
                    break
                retries += 1
                logger.warning("%s: %s, retry %d/%d in %.1fs", model, reason, retries, self.max_retries, delay)
                self._sleep(delay)

        detail = f"primary error: {primary_error}" if primary_error is not None else f"last error: {last_error}"
        if primary_error is not None and last_error is not primary_error:
            detail += f"; last error: {last_error}"
        raise LLMError(f"all models failed ({', '.join(self.models)}); {detail}") from (last_error or primary_error)


@dataclass(frozen=True)
class FakeCall:
    """One recorded ``FakeLLM.generate`` call."""

    prompt: str
    schema: type[BaseModel]
    system: str


Responder = Callable[[str, type[BaseModel], str], Any]


class FakeLLM(PerThreadLastModel):
    """Offline ``LLMClient`` for tests and demos: canned answers, every call recorded.

    ``responses`` is either

    * a callable ``(prompt, schema, system) -> answer``, called on every request, or
    * an iterable of answers, returned one per call (``LLMError`` once used up).

    An answer can be a schema instance, a ``dict`` or JSON string (validated
    with the schema, as real output would be), or an exception instance, which
    is raised (to simulate a failing call).
    """

    def __init__(self, responses: Responder | Iterable[Any] = (), *, model: str = "fake") -> None:
        if callable(responses):
            self._responder: Responder | None = responses
            self._queue: list[Any] = []
        else:
            self._responder = None
            self._queue = list(responses)
        self.model = model
        self.last_model: str | None = None
        self.calls: list[FakeCall] = []

    @property
    def call_count(self) -> int:
        """Number of ``generate`` calls so far (same attribute as ``GeminiClient``)."""
        return len(self.calls)

    def generate(self, prompt: str, schema: type[T], *, system: str) -> T:
        self.calls.append(FakeCall(prompt, schema, system))
        if self._responder is not None:
            answer = self._responder(prompt, schema, system)
        elif self._queue:
            answer = self._queue.pop(0)
        else:
            raise LLMError("FakeLLM has no responses left")
        if isinstance(answer, BaseException):
            raise answer
        self.last_model = self.model
        if isinstance(answer, schema):
            return answer
        try:
            if isinstance(answer, str | bytes):
                return schema.model_validate_json(answer)
            return schema.model_validate(answer)
        except ValidationError as exc:
            raise LLMError(f"fake response doesn't match {schema.__name__}") from exc
