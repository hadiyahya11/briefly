"""Tests for briefly.llm.client: a stub SDK client, a fake clock and no network, ever."""
import logging
from types import SimpleNamespace

import httpx
import pytest
from google import genai
from google.genai import errors
from pydantic import BaseModel, ValidationError

from briefly import config
from briefly.llm import client as llm_client
from briefly.llm.client import (
    MAX_DELAY_SECONDS,
    FakeLLM,
    GeminiClient,
    LLMError,
    backoff_delay,
    parse_output,
    retry_delay_hint,
)
from briefly.llm.schemas import StorySummary, TopicDigest

FAKE_KEY = "AIzaFAKE-test-key-0123456789"


class Answer(BaseModel):
    value: int


class Other(BaseModel):
    name: str


# --- helpers -----------------------------------------------------------------


class FakeClock:
    """A monotonic clock that only moves when ``sleep`` (or ``advance``) is called."""

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


class StubModels:
    """Stands in for ``genai.Client().models``: each call consumes the next scripted outcome.

    An outcome is an exception (raised) or a response object (returned). An
    optional ``latency`` advances the fake clock on every call.
    """

    def __init__(self, outcomes, clock=None, latency=0.0):
        self.outcomes = list(outcomes)
        self.calls = []
        self.clock = clock
        self.latency = latency

    def generate_content(self, *, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, contents=contents, config=config))
        if self.clock is not None:
            self.clock.advance(self.latency)
        if not self.outcomes:
            raise AssertionError("stub SDK called more times than scripted")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    @property
    def models_called(self):
        return [c.model for c in self.calls]


def stub_sdk(outcomes, clock=None, latency=0.0):
    return SimpleNamespace(models=StubModels(outcomes, clock, latency))


def ok(value=1, *, parsed="instance", text=None, usage=None):
    """A response like the SDK's: ``parsed`` set (instance or dict) or only ``text``."""
    if parsed == "instance":
        parsed = Answer(value=value)
    elif parsed == "dict":
        parsed = {"value": value}
    if text is None and parsed is None:
        text = f'{{"value": {value}}}'
    return SimpleNamespace(parsed=parsed, text=text, usage_metadata=usage)


def api_error(code, *, status="UNAVAILABLE", message="busy", retry_delay=None):
    error = {"code": code, "message": message, "status": status}
    if retry_delay is not None:
        error["details"] = [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        ]
    return errors.APIError(code, {"error": error})


def make_client(outcomes, *, clock=None, latency=0.0, fallbacks=("m2", "m3"), **kwargs):
    clock = clock or FakeClock()
    sdk = stub_sdk(outcomes, clock, latency)
    options = dict(
        model="m1",
        fallbacks=fallbacks,
        max_retries=4,
        temperature=None,
        thinking_level="low",
        max_total_seconds=1000,
        sleep=clock.sleep,
        clock=clock,
        jitter=0.0,
        sdk_client=sdk,
    )
    options.update(kwargs)
    return GeminiClient(**options), sdk.models, clock


def generate(client, prompt="Summarise this."):
    return client.generate(prompt, Answer, system="You are a test.")


@pytest.fixture(autouse=True)
def no_real_genai_client(monkeypatch):
    """Make sure no test can build a real google-genai client (and so reach the network)."""

    def refuse(*args, **kwargs):
        raise AssertionError("a real genai.Client must never be created in tests")

    monkeypatch.setattr(genai, "Client", refuse)


# --- retry_delay_hint ----------------------------------------------------------


@pytest.mark.parametrize("delay, expected", [("33s", 33.0), ("1.5s", 1.5), ("0s", 0.0)])
def test_retry_delay_hint_reads_retry_info(delay, expected):
    assert retry_delay_hint(api_error(429, retry_delay=delay)) == expected


def test_retry_delay_hint_none_without_retry_info():
    assert retry_delay_hint(api_error(503)) is None


def test_retry_delay_hint_none_for_exception_without_details():
    assert retry_delay_hint(ValueError("boom")) is None


def test_retry_delay_hint_none_when_details_is_none():
    exc = ValueError("boom")
    exc.details = None

    assert retry_delay_hint(exc) is None


def test_retry_delay_hint_finds_delay_nested_anywhere():
    exc = ValueError("boom")
    exc.details = [{"deep": {"list": [{"retryDelay": "7s"}]}}]

    assert retry_delay_hint(exc) == 7.0


def test_retry_delay_hint_non_json_details_does_not_raise():
    exc = ValueError("boom")
    exc.details = {"obj": object()}

    assert retry_delay_hint(exc) is None


def test_retry_delay_hint_ignores_malformed_delay():
    assert retry_delay_hint(api_error(429, retry_delay="soon")) is None


# --- backoff_delay -------------------------------------------------------------


@pytest.mark.parametrize("attempt, expected", [(0, 2.0), (1, 4.0), (2, 8.0), (3, 16.0)])
def test_backoff_delay_doubles_from_two_seconds(attempt, expected):
    assert backoff_delay(attempt, jitter=0) == expected


def test_backoff_delay_capped_at_max():
    assert backoff_delay(10, jitter=0) == MAX_DELAY_SECONDS


def test_backoff_delay_uses_hint_instead_of_exponential():
    assert backoff_delay(3, 5.0, jitter=0) == 5.0


def test_backoff_delay_caps_hint():
    assert backoff_delay(0, 500.0, jitter=0) == MAX_DELAY_SECONDS


def test_backoff_delay_zero_hint_is_respected():
    assert backoff_delay(2, 0.0, jitter=0) == 0.0


def test_backoff_delay_adds_jitter_on_top(monkeypatch):
    monkeypatch.setattr(llm_client.random, "uniform", lambda a, b: b)

    assert backoff_delay(0, jitter=1.0) == 3.0


def test_backoff_delay_jitter_stays_in_range():
    delays = [backoff_delay(1, jitter=1.0) for _ in range(50)]

    assert all(4.0 <= d <= 5.0 for d in delays)


# --- parse_output --------------------------------------------------------------


def test_parse_output_returns_parsed_instance_as_is():
    instance = Answer(value=3)

    assert parse_output(SimpleNamespace(parsed=instance, text=None), Answer) is instance


def test_parse_output_validates_parsed_dict():
    assert parse_output(SimpleNamespace(parsed={"value": 4}, text=None), Answer) == Answer(value=4)


def test_parse_output_falls_back_to_text_when_parsed_none():
    assert parse_output(SimpleNamespace(parsed=None, text='{"value": 5}'), Answer) == Answer(value=5)


def test_parse_output_invalid_dict_falls_back_to_text():
    response = SimpleNamespace(parsed={"value": "nope"}, text='{"value": 6}')

    assert parse_output(response, Answer) == Answer(value=6)


def test_parse_output_parsed_of_other_model_falls_back_to_text():
    response = SimpleNamespace(parsed=Other(name="x"), text='{"value": 7}')

    assert parse_output(response, Answer) == Answer(value=7)


def test_parse_output_works_without_attributes():
    with pytest.raises(LLMError, match="empty response"):
        parse_output(object(), Answer)


@pytest.mark.parametrize("text", [None, ""])
def test_parse_output_empty_text_raises(text):
    with pytest.raises(LLMError, match="empty response, no Answer"):
        parse_output(SimpleNamespace(parsed=None, text=text), Answer)


@pytest.mark.parametrize("text", ["not json", '{"value": "x"}', '{"other": 1}'])
def test_parse_output_bad_text_raises_llm_error(text):
    with pytest.raises(LLMError, match="doesn't match Answer") as exc:
        parse_output(SimpleNamespace(parsed=None, text=text), Answer)

    assert isinstance(exc.value.__cause__, ValidationError)


# --- GeminiClient: construction ----------------------------------------------


def test_missing_api_key_raises_llm_error(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    with pytest.raises(LLMError, match="GEMINI_API_KEY is not set"):
        GeminiClient()


def test_empty_api_key_raises_llm_error(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiClient(api_key="")


def test_api_key_and_timeout_passed_to_sdk(monkeypatch):
    created = {}

    def fake_client(**kwargs):
        created.update(kwargs)
        return stub_sdk([])

    monkeypatch.setattr(genai, "Client", fake_client)

    GeminiClient(api_key=FAKE_KEY, timeout_seconds=90)

    assert created["api_key"] == FAKE_KEY
    assert created["http_options"].timeout == 90_000  # milliseconds


def test_api_key_defaults_to_config(monkeypatch):
    created = {}
    monkeypatch.setattr(config, "GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setattr(genai, "Client", lambda **kwargs: created.update(kwargs) or stub_sdk([]))

    GeminiClient()

    assert created["api_key"] == FAKE_KEY


def test_sdk_client_given_needs_no_key(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    client = GeminiClient(sdk_client=stub_sdk([]))

    assert client.last_model is None
    assert client.call_count == 0


def test_primary_model_not_repeated_in_fallbacks():
    client, _, _ = make_client([], fallbacks=("m2", "m1", "m3"))

    assert client.models == ("m1", "m2", "m3")


# --- GeminiClient: success and config ------------------------------------------


@pytest.mark.parametrize("parsed", ["instance", "dict", None])
def test_generate_success_returns_schema_instance(parsed):
    client, stub, clock = make_client([ok(9, parsed=parsed)])

    result = generate(client)

    assert result == Answer(value=9)
    assert stub.models_called == ["m1"]
    assert clock.sleeps == []


def test_generate_success_sets_last_model_and_call_count():
    client, _, _ = make_client([ok()])

    generate(client)

    assert client.last_model == "m1"
    assert client.call_count == 1


def test_generate_sends_prompt_and_model():
    client, stub, _ = make_client([ok()])

    generate(client, "the prompt")

    (call,) = stub.calls
    assert call.model == "m1"
    assert call.contents == "the prompt"


def test_generate_config_has_schema_system_and_json_mime():
    client, stub, _ = make_client([ok()])

    generate(client)

    cfg = stub.calls[0].config
    assert cfg.response_schema is Answer
    assert cfg.response_mime_type == "application/json"
    assert cfg.system_instruction == "You are a test."


def test_generate_config_omits_temperature_when_none():
    client, stub, _ = make_client([ok()], temperature=None)

    generate(client)

    cfg = stub.calls[0].config
    assert cfg.temperature is None
    assert "temperature" not in cfg.model_dump(exclude_none=True)


def test_generate_config_sends_temperature_when_set():
    client, stub, _ = make_client([ok()], temperature=0.3)

    generate(client)

    assert stub.calls[0].config.temperature == 0.3


def test_generate_config_passes_thinking_level():
    client, stub, _ = make_client([ok()], thinking_level="low")

    generate(client)

    level = stub.calls[0].config.thinking_config.thinking_level
    assert str(getattr(level, "value", level)).lower() == "low"


def test_generate_config_no_thinking_config_when_level_none():
    client, stub, _ = make_client([ok()], thinking_level=None)

    generate(client)

    assert stub.calls[0].config.thinking_config is None


def test_generate_logs_usage_tokens(caplog):
    usage = SimpleNamespace(
        prompt_token_count=100, candidates_token_count=20, thoughts_token_count=None, total_token_count=120
    )
    client, _, _ = make_client([ok(usage=usage)])

    with caplog.at_level(logging.INFO, logger="briefly.llm.client"):
        generate(client)

    assert "tokens in=100 out=20 total=120" in caplog.text
    assert "thinking" not in caplog.text


# --- GeminiClient: retries ---------------------------------------------------


@pytest.mark.parametrize("code", [408, 429, 500, 502, 503, 504])
def test_retryable_codes_are_retried_on_same_model(code):
    client, stub, clock = make_client([api_error(code), ok()])

    assert generate(client) == Answer(value=1)
    assert stub.models_called == ["m1", "m1"]
    assert clock.sleeps == [2.0]


def test_retries_follow_exponential_backoff():
    client, stub, clock = make_client([api_error(503)] * 4 + [ok()])

    generate(client)

    assert clock.sleeps == [2.0, 4.0, 8.0, 16.0]
    assert stub.models_called == ["m1"] * 5
    assert client.last_model == "m1"


def test_backoff_includes_jitter(monkeypatch):
    monkeypatch.setattr(llm_client.random, "uniform", lambda a, b: b)
    client, _, clock = make_client([api_error(503), ok()], jitter=0.5)

    generate(client)

    assert clock.sleeps == [2.5]


def test_retry_honours_retry_delay_hint():
    client, _, clock = make_client([api_error(429, retry_delay="33s"), ok()])

    generate(client)

    assert clock.sleeps == [33.0]


def test_retry_delay_hint_at_cap_is_still_waited():
    client, stub, clock = make_client([api_error(429, retry_delay="60s"), ok()])

    generate(client)

    assert clock.sleeps == [60.0]
    assert stub.models_called == ["m1", "m1"]


def test_retry_delay_hint_above_cap_skips_to_next_model():
    client, stub, clock = make_client([api_error(429, retry_delay="3600s"), ok()])

    generate(client)

    assert clock.sleeps == []
    assert stub.models_called == ["m1", "m2"]
    assert client.last_model == "m2"


def test_exhausted_retries_move_to_next_model():
    client, stub, clock = make_client([api_error(503)] * 3 + [ok()], max_retries=2)

    generate(client)

    assert stub.models_called == ["m1", "m1", "m1", "m2"]
    assert clock.sleeps == [2.0, 4.0]
    assert client.last_model == "m2"


def test_retry_counter_resets_for_each_model():
    client, stub, clock = make_client([api_error(503)] * 4 + [ok()], max_retries=1)

    generate(client)

    assert stub.models_called == ["m1", "m1", "m2", "m2", "m3"]
    assert clock.sleeps == [2.0, 2.0]


def test_max_retries_zero_moves_on_without_sleeping():
    client, stub, clock = make_client([api_error(503), ok()], max_retries=0)

    generate(client)

    assert stub.models_called == ["m1", "m2"]
    assert clock.sleeps == []


@pytest.mark.parametrize(
    "exc",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), TimeoutError("slow")],
    ids=["connect", "read-timeout", "timeout"],
)
def test_transport_error_retried_once_then_succeeds(exc):
    client, stub, clock = make_client([exc, ok()])

    generate(client)

    assert stub.models_called == ["m1", "m1"]
    assert clock.sleeps == [2.0]


def test_transport_error_twice_moves_to_next_model():
    client, stub, clock = make_client([httpx.ConnectError("x"), httpx.ConnectError("x"), ok()])

    generate(client)

    assert stub.models_called == ["m1", "m1", "m2"]
    assert clock.sleeps == [2.0]
    assert client.last_model == "m2"


def test_transport_retry_budget_is_per_model():
    outcomes = [httpx.ConnectError("x")] * 2 + [TimeoutError("t"), ok()]
    client, stub, _ = make_client(outcomes)

    generate(client)

    assert stub.models_called == ["m1", "m1", "m2", "m2"]


def test_other_exceptions_are_not_caught():
    client, stub, _ = make_client([KeyError("sdk bug")])

    with pytest.raises(KeyError):
        generate(client)
    assert stub.models_called == ["m1"]


# --- GeminiClient: non-retryable errors and fallbacks --------------------------


def test_model_not_found_moves_to_next_model_without_sleeping():
    client, stub, clock = make_client([api_error(404, status="NOT_FOUND"), ok()])

    generate(client)

    assert stub.models_called == ["m1", "m2"]
    assert clock.sleeps == []
    assert client.last_model == "m2"


@pytest.mark.parametrize("code", [400, 401, 403, 422])
def test_non_retryable_error_on_primary_raises_immediately(code):
    client, stub, clock = make_client(
        [api_error(code, status="INVALID_ARGUMENT", message="bad request")]
    )

    with pytest.raises(LLMError, match=f"m1: HTTP {code} INVALID_ARGUMENT: bad request") as exc:
        generate(client)

    assert stub.models_called == ["m1"]
    assert clock.sleeps == []
    assert isinstance(exc.value.__cause__, errors.APIError)


def test_non_retryable_error_on_fallback_is_skipped():
    outcomes = [api_error(503), api_error(400, status="INVALID_ARGUMENT"), ok()]
    client, stub, _ = make_client(outcomes, max_retries=0)

    generate(client)

    assert stub.models_called == ["m1", "m2", "m3"]
    assert client.last_model == "m3"


def test_all_models_failed_message_names_primary_and_last_error():
    outcomes = [
        api_error(503, message="primary overloaded"),
        api_error(400, status="INVALID_ARGUMENT", message="m2 rejects option"),
        api_error(404, status="NOT_FOUND", message="m3 missing"),
    ]
    client, _, _ = make_client(outcomes, max_retries=0)

    with pytest.raises(LLMError) as exc:
        generate(client)

    message = str(exc.value)
    assert message.startswith("all models failed (m1, m2, m3); primary error: 503")
    assert "primary overloaded" in message
    assert "; last error: 404" in message
    assert "m3 missing" in message


def test_all_models_failed_with_single_model_names_primary_once():
    client, _, _ = make_client([api_error(503, message="overloaded")], fallbacks=(), max_retries=0)

    with pytest.raises(LLMError) as exc:
        generate(client)

    message = str(exc.value)
    assert message.startswith("all models failed (m1); primary error: 503")
    assert "last error" not in message


def test_all_models_failed_chains_last_error():
    last = api_error(503, message="m3 overloaded")
    client, _, _ = make_client([api_error(503), api_error(503), last], max_retries=0)

    with pytest.raises(LLMError) as exc:
        generate(client)

    assert exc.value.__cause__ is last


def test_all_models_failed_after_transport_errors_names_them():
    client, _, _ = make_client([httpx.ConnectError("no route")] * 2, fallbacks=())

    with pytest.raises(LLMError, match="primary error: no route"):
        generate(client)


def test_last_model_unchanged_on_failure():
    client, _, _ = make_client([ok(), api_error(400, status="INVALID_ARGUMENT")])
    generate(client)

    with pytest.raises(LLMError):
        generate(client)

    assert client.last_model == "m1"


# --- GeminiClient: deadline --------------------------------------------------------


def test_sleep_that_would_pass_deadline_moves_to_next_model():
    client, stub, clock = make_client(
        [api_error(429, retry_delay="20s"), ok()], max_total_seconds=10
    )

    generate(client)

    assert clock.sleeps == []
    assert stub.models_called == ["m1", "m2"]
    assert client.last_model == "m2"


def test_past_deadline_at_top_of_loop_raises_deadline_exceeded():
    client, stub, _ = make_client([api_error(503, message="slow")], latency=11, max_total_seconds=10)

    with pytest.raises(LLMError, match=r"deadline exceeded \(10s\); last error: 503") as exc:
        generate(client)

    assert stub.models_called == ["m1"]
    assert isinstance(exc.value.__cause__, errors.APIError)


def test_deadline_counts_time_slept():
    """Calls take 2 s: t=2 sleep 2, t=6 sleep 4, t=12 can't sleep 8 -> m2, but t=12 >= deadline 11."""
    client, stub, clock = make_client([api_error(503)] * 3, latency=2, max_total_seconds=11)

    with pytest.raises(LLMError, match="deadline exceeded"):
        generate(client)

    assert stub.models_called == ["m1", "m1", "m1"]
    assert clock.sleeps == [2.0, 4.0]


def test_deadline_restarts_on_each_generate_call():
    clock = FakeClock()
    client, _, _ = make_client([ok(), ok()], clock=clock, max_total_seconds=10)
    generate(client)
    clock.advance(100)

    assert generate(client) == Answer(value=1)


# --- GeminiClient: parse failures and call counting ---------------------------------


def bad_response(text="not json"):
    return SimpleNamespace(parsed=None, text=text, usage_metadata=None)


def test_parse_failure_is_asked_once_more():
    client, stub, clock = make_client([bad_response(), ok(2)])

    assert generate(client) == Answer(value=2)
    assert stub.models_called == ["m1", "m1"]
    assert clock.sleeps == []
    assert client.call_count == 2


def test_parse_failure_twice_raises_without_fallback():
    client, stub, _ = make_client([bad_response(), bad_response("")])

    with pytest.raises(LLMError, match="empty response"):
        generate(client)

    assert stub.models_called == ["m1", "m1"]
    assert client.call_count == 2
    assert client.last_model is None


def test_call_count_counts_responses_not_errors():
    client, _, _ = make_client([api_error(503), bad_response(), ok()])

    generate(client)

    assert client.call_count == 2


def test_call_count_accumulates_across_calls():
    client, _, _ = make_client([ok(), ok(), ok()])

    for _ in range(3):
        generate(client)

    assert client.call_count == 3


# --- GeminiClient: secrets --------------------------------------------------------


def test_api_key_never_logged_or_raised(monkeypatch, caplog):
    outcomes = [
        api_error(503),
        httpx.ConnectError("refused"),
        bad_response(),
        api_error(404, status="NOT_FOUND"),
        api_error(429, retry_delay="999s"),
        api_error(400, status="INVALID_ARGUMENT"),
    ]
    sdk = stub_sdk(outcomes)
    monkeypatch.setattr(genai, "Client", lambda **kwargs: sdk)
    clock = FakeClock()
    client = GeminiClient(
        api_key=FAKE_KEY, model="m1", fallbacks=("m2", "m3"), sleep=clock.sleep, clock=clock, jitter=0
    )

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMError) as exc:
            generate(client)

    assert caplog.records  # the retries were logged
    assert all(FAKE_KEY not in record.getMessage() for record in caplog.records)
    chain, error = [], exc.value
    while error is not None:
        chain.append(error)
        error = error.__cause__ or error.__context__
    assert all(FAKE_KEY not in str(e) and FAKE_KEY not in repr(e) for e in chain)


def test_missing_key_error_does_not_leak_anything_secret(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    with pytest.raises(LLMError) as exc:
        GeminiClient()

    assert "AIza" not in str(exc.value)


# --- FakeLLM ------------------------------------------------------------------------


def test_fake_llm_list_mode_returns_answers_in_order():
    fake = FakeLLM([Answer(value=1), {"value": 2}, '{"value": 3}', b'{"value": 4}'])

    results = [fake.generate("p", Answer, system="s") for _ in range(4)]

    assert results == [Answer(value=1), Answer(value=2), Answer(value=3), Answer(value=4)]


def test_fake_llm_list_mode_exhausted_raises():
    fake = FakeLLM([{"value": 1}])
    fake.generate("p", Answer, system="s")

    with pytest.raises(LLMError, match="no responses left"):
        fake.generate("p", Answer, system="s")


def test_fake_llm_default_has_no_responses():
    with pytest.raises(LLMError):
        FakeLLM().generate("p", Answer, system="s")


def test_fake_llm_exception_in_list_is_raised_and_recorded():
    fake = FakeLLM([LLMError("quota"), {"value": 1}])

    with pytest.raises(LLMError, match="quota"):
        fake.generate("p1", Answer, system="s")

    assert fake.generate("p2", Answer, system="s") == Answer(value=1)
    assert [c.prompt for c in fake.calls] == ["p1", "p2"]
    assert fake.call_count == 2


def test_fake_llm_failed_call_leaves_last_model_unset():
    fake = FakeLLM([RuntimeError("down")])

    with pytest.raises(RuntimeError):
        fake.generate("p", Answer, system="s")

    assert fake.last_model is None


def test_fake_llm_callable_mode_gets_prompt_schema_system():
    seen = []

    def responder(prompt, schema, system):
        seen.append((prompt, schema, system))
        return {"value": len(prompt)}

    fake = FakeLLM(responder)

    assert fake.generate("abc", Answer, system="sys") == Answer(value=3)
    assert fake.generate("abcde", Answer, system="sys") == Answer(value=5)
    assert seen == [("abc", Answer, "sys"), ("abcde", Answer, "sys")]


def test_fake_llm_callable_can_raise_by_returning_exception():
    fake = FakeLLM(lambda p, s, sys: LLMError("nope"))

    with pytest.raises(LLMError, match="nope"):
        fake.generate("p", Answer, system="s")


def test_fake_llm_records_calls():
    fake = FakeLLM([{"value": 1}])

    fake.generate("the prompt", Answer, system="the system")

    (call,) = fake.calls
    assert (call.prompt, call.schema, call.system) == ("the prompt", Answer, "the system")


def test_fake_llm_sets_last_model():
    fake = FakeLLM([{"value": 1}], model="fake-x")

    fake.generate("p", Answer, system="s")

    assert fake.last_model == "fake-x"


@pytest.mark.parametrize("answer", [{"value": "x"}, "not json", {"nothing": 1}])
def test_fake_llm_invalid_answer_raises_llm_error(answer):
    fake = FakeLLM([answer])

    with pytest.raises(LLMError, match="doesn't match Answer"):
        fake.generate("p", Answer, system="s")


def test_fake_llm_returns_instance_as_is():
    instance = Answer(value=1)

    assert FakeLLM([instance]).generate("p", Answer, system="s") is instance


# --- schemas --------------------------------------------------------------------


def story_fields(**overrides):
    fields = dict(story_n=1, headline="H", summary="S", source_ids=[1])
    fields.update(overrides)
    return fields


def test_story_summary_requires_story_n():
    fields = story_fields()
    del fields["story_n"]

    with pytest.raises(ValidationError, match="story_n"):
        StorySummary(**fields)


def test_story_summary_requires_source_ids():
    fields = story_fields()
    del fields["source_ids"]

    with pytest.raises(ValidationError, match="source_ids"):
        StorySummary(**fields)


def test_story_summary_agreements_and_differences_default_empty():
    story = StorySummary(**story_fields())

    assert story.agreements == []
    assert story.differences == []


def test_story_summary_rejects_null_story_n():
    with pytest.raises(ValidationError):
        StorySummary(**story_fields(story_n=None))


@pytest.mark.parametrize("model", [StorySummary, TopicDigest])
def test_every_schema_field_has_a_description(model):
    """Descriptions are sent to Gemini with the schema: they're part of the prompt."""
    properties = model.model_json_schema()["properties"]

    assert properties
    assert all(prop.get("description") for prop in properties.values())


def test_topic_digest_validates_from_json():
    digest = TopicDigest.model_validate_json(
        '{"stories": [{"story_n": 1, "headline": "H", "summary": "S", "source_ids": [3]}]}'
    )

    assert digest.stories[0].source_ids == [3]


def test_story_n_description_mentions_story_block():
    assert "<story>" in StorySummary.model_fields["story_n"].description


def test_story_summary_required_fields_in_json_schema():
    required = set(StorySummary.model_json_schema()["required"])

    assert {"story_n", "headline", "summary", "source_ids"} <= required
    assert "agreements" not in required



# --- config defaults: fallback order and retries (M4 step 2) ---------------------------


def test_fallback_models_from_config_in_order(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    client = GeminiClient(sdk_client=stub_sdk([]))

    assert client.models == (config.GEMINI_MODEL, *config.GEMINI_FALLBACK_MODELS)
    assert client.models[:2] == ("gemini-3.5-flash", "gemini-3.5-flash-lite")


def test_default_max_retries_is_config_two():
    assert config.LLM_MAX_RETRIES == 2
    clock = FakeClock()
    client = GeminiClient(model="m1", fallbacks=("m2",), sleep=clock.sleep, clock=clock, jitter=0.0,
                          sdk_client=stub_sdk([api_error(503)] * 3 + [ok()], clock))

    generate(client)

    assert client._client.models.models_called == ["m1", "m1", "m1", "m2"]  # 3 attempts, then fallback
    assert clock.sleeps == [2.0, 4.0]
    assert client.last_model == "m2"


# --- chat_gemini_client ------------------------------------------------------------------


def test_chat_gemini_client_uses_chat_settings(monkeypatch):
    from briefly.bot import app

    created = {}
    monkeypatch.setattr(config, "GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setattr(genai, "Client", lambda **kwargs: created.update(kwargs) or stub_sdk([]))

    client = app.chat_gemini_client()

    assert isinstance(client, GeminiClient)
    assert client.max_retries == config.CHAT_LLM_MAX_RETRIES == 1
    assert client.max_total_seconds == config.CHAT_LLM_MAX_TOTAL_SECONDS == 60
    assert created["http_options"].timeout == config.CHAT_LLM_TIMEOUT_SECONDS * 1000 == 20_000
    assert client.models == (config.CHAT_GEMINI_MODEL, *config.CHAT_GEMINI_FALLBACK_MODELS)


def test_chat_settings_give_up_sooner_than_the_digest_client():
    assert config.CHAT_LLM_MAX_RETRIES < config.LLM_MAX_RETRIES
    assert config.CHAT_LLM_TIMEOUT_SECONDS < config.LLM_TIMEOUT_SECONDS
    assert config.CHAT_LLM_MAX_TOTAL_SECONDS < config.LLM_MAX_TOTAL_SECONDS


# --- PerThreadLastModel ----------------------------------------------------------------


import threading  # noqa: E402


def run_in_threads(*targets):
    threads = [threading.Thread(target=t) for t in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert not any(t.is_alive() for t in threads)


class ThreadRoutedModels:
    """SDK stand-in: the thread named "fallback" gets a 404 on m1 (so its answer comes from m2)."""

    def __init__(self, barrier):
        self.barrier = barrier

    def generate_content(self, *, model, contents, config):
        if threading.current_thread().name == "fallback" and model == "m1":
            raise api_error(404, status="NOT_FOUND")
        return ok()


def test_gemini_last_model_is_per_thread():
    barrier = threading.Barrier(2, timeout=5)
    client, _, _ = make_client([], sdk_client=SimpleNamespace(models=ThreadRoutedModels(barrier)))
    seen = {}

    def worker():
        generate(client)
        barrier.wait()  # both calls done before either reads last_model
        seen[threading.current_thread().name] = client.last_model

    threads = [threading.Thread(target=worker, name=name) for name in ("primary", "fallback")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)

    assert seen == {"primary": "m1", "fallback": "m2"}
    assert client.last_model is None  # the main thread made no call


def test_fake_llm_last_model_is_per_thread():
    fake = FakeLLM(lambda prompt, schema, system: {"value": 1}, model="fake-x")
    barrier = threading.Barrier(2, timeout=5)
    seen = {}

    def caller():
        fake.generate("p", Answer, system="s")
        barrier.wait()
        seen["caller"] = fake.last_model

    def other():
        barrier.wait()
        seen["other"] = fake.last_model

    run_in_threads(caller, other)

    assert seen == {"caller": "fake-x", "other": None}
    assert fake.last_model is None


def test_last_model_setter_is_per_thread_on_the_mixin():
    class Holder(llm_client.PerThreadLastModel):
        pass

    holder = Holder()
    assert holder.last_model is None  # no storage yet
    barrier = threading.Barrier(2, timeout=5)
    seen = {}

    def setter(name):
        def target():
            holder.last_model = name
            barrier.wait()
            seen[name] = holder.last_model
        return target

    run_in_threads(setter("a"), setter("b"))

    assert seen == {"a": "a", "b": "b"}
    holder.last_model = "main"
    assert holder.last_model == "main"
