"""Tests for ``python -m briefly.bot``: config checks, exit codes and token redaction.

Config values are monkeypatched (the tests never depend on .env), and
``build_application`` / ``run_polling`` are replaced, so nothing connects.
"""
import io
import logging
import sys
from contextlib import contextmanager

import pytest
from telegram.error import InvalidToken

from briefly import config
from briefly.bot import __main__ as cli
from briefly.bot.app import RedactingFormatter
from bot_helpers import TOKEN


@pytest.fixture
def configured(monkeypatch):
    """A complete fake configuration; tests unset what they need."""
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setattr(config, "ACCESS_MODE", "allowlist")
    monkeypatch.setattr(config, "ALLOWED_CHAT_IDS", frozenset({42}))
    monkeypatch.setattr(config, "ADMIN_CHAT_IDS", frozenset({42}))
    monkeypatch.setattr(config, "GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(sys, "argv", ["briefly.bot"])
    monkeypatch.setattr(cli, "setup_logging", lambda verbose, token: None)  # leave pytest's logging alone


@pytest.fixture
def fake_runs(monkeypatch):
    """Replace building and running the bot; return the recorded calls."""
    calls = []
    monkeypatch.setattr(cli, "build_application", lambda token, **kw: calls.append(("app", token, kw)) or "APP")
    monkeypatch.setattr(cli, "build_setup_application", lambda token: calls.append(("setup", token)) or "SETUP")
    monkeypatch.setattr(cli, "run", lambda application, parser: calls.append(("run", application)))
    return calls


class FakeApplication:
    def __init__(self, error):
        self.error = error
        self.allowed_updates = None

    def run_polling(self, allowed_updates=None):
        self.allowed_updates = allowed_updates
        if self.error is not None:
            raise self.error


def parser():
    import argparse

    return argparse.ArgumentParser(prog="python -m briefly.bot")


# --- configuration checks -----------------------------------------------------------


@pytest.mark.parametrize("argv", [["briefly.bot"], ["briefly.bot", "--allow-any"]])
@pytest.mark.parametrize("token", [None, ""])
def test_missing_token_exits_1(configured, fake_runs, monkeypatch, capsys, argv, token):
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert "TELEGRAM_BOT_TOKEN is not set" in capsys.readouterr().err
    assert fake_runs == []


def test_empty_allowlist_exits_1_with_setup_hint(configured, fake_runs, monkeypatch, capsys):
    monkeypatch.setattr(config, "ALLOWED_CHAT_IDS", frozenset())
    monkeypatch.setattr(config, "ADMIN_CHAT_IDS", frozenset())

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "ALLOWED_CHAT_IDS is empty" in err
    assert "--allow-any" in err
    assert fake_runs == []


@pytest.mark.parametrize("key", [None, ""])
def test_missing_gemini_key_exits_1(configured, fake_runs, monkeypatch, capsys, key):
    monkeypatch.setattr(config, "GEMINI_API_KEY", key)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().err
    assert fake_runs == []


def test_full_config_builds_and_runs_the_bot(configured, fake_runs, capsys):
    cli.main()

    assert fake_runs == [
        ("app", TOKEN, {"access_mode": "allowlist", "admin_chat_ids": frozenset({42}),
                        "allowed_chat_ids": frozenset({42})}),
        ("run", "APP"),
    ]
    out = capsys.readouterr().out
    assert "1 chat(s)" in out
    assert TOKEN not in out


def test_allow_any_needs_neither_allowlist_nor_gemini_key(configured, fake_runs, monkeypatch, capsys):
    monkeypatch.setattr(config, "ALLOWED_CHAT_IDS", frozenset())
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(sys, "argv", ["briefly.bot", "--allow-any"])

    cli.main()

    assert fake_runs == [("setup", TOKEN), ("run", "SETUP")]
    assert "Setup mode" in capsys.readouterr().out


# --- access modes (M6) ----------------------------------------------------------------


@pytest.mark.parametrize("mode", ["closed", "", "Open"])
def test_invalid_access_mode_exits_1(configured, fake_runs, monkeypatch, capsys, mode):
    """config lowercases ACCESS_MODE; a value that reaches main() unnormalized is refused too."""
    monkeypatch.setattr(config, "ACCESS_MODE", mode)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert "ACCESS_MODE must be one of: open, allowlist" in capsys.readouterr().err
    assert fake_runs == []


def test_open_mode_with_empty_allowlist_and_no_admins_starts(configured, fake_runs, monkeypatch, capsys):
    monkeypatch.setattr(config, "ACCESS_MODE", "open")
    monkeypatch.setattr(config, "ALLOWED_CHAT_IDS", frozenset())
    monkeypatch.setattr(config, "ADMIN_CHAT_IDS", frozenset())

    cli.main()

    assert fake_runs == [
        ("app", TOKEN, {"access_mode": "open", "admin_chat_ids": frozenset(), "allowed_chat_ids": frozenset()}),
        ("run", "APP"),
    ]
    out = capsys.readouterr().out
    assert f"open to up to {config.MAX_USERS} users" in out
    assert "0 admin(s)" in out


def test_allowlist_mode_with_only_admins_starts(configured, fake_runs, monkeypatch, capsys):
    monkeypatch.setattr(config, "ALLOWED_CHAT_IDS", frozenset())
    monkeypatch.setattr(config, "ADMIN_CHAT_IDS", frozenset({7}))

    cli.main()

    assert fake_runs[0][2]["admin_chat_ids"] == frozenset({7})
    assert "allowlist: 1 chat(s)" in capsys.readouterr().out


def test_allowlist_mode_counts_allowed_and_admin_chats_once(configured, fake_runs, monkeypatch, capsys):
    monkeypatch.setattr(config, "ALLOWED_CHAT_IDS", frozenset({42, 43}))
    monkeypatch.setattr(config, "ADMIN_CHAT_IDS", frozenset({42, 7}))

    cli.main()

    assert "allowlist: 3 chat(s), 2 admin(s)" in capsys.readouterr().out


def test_open_mode_still_needs_the_gemini_key(configured, fake_runs, monkeypatch, capsys):
    monkeypatch.setattr(config, "ACCESS_MODE", "open")
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().err


def test_allow_any_skips_the_access_mode_check(configured, fake_runs, monkeypatch):
    monkeypatch.setattr(config, "ACCESS_MODE", "closed")
    monkeypatch.setattr(sys, "argv", ["briefly.bot", "--allow-any"])

    cli.main()

    assert fake_runs == [("setup", TOKEN), ("run", "SETUP")]


# --- run: failures become exit 1, with the token never printed ---------------------------


def test_run_polls_messages_and_button_taps():
    application = FakeApplication(None)

    cli.run(application, parser())

    assert application.allowed_updates == ["message", "callback_query"]


def test_run_invalid_token_exits_1_without_printing_token(capsys, caplog):
    error = InvalidToken(f"The token `{TOKEN}` was rejected by the server.")

    with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as exc:
        cli.run(FakeApplication(error), parser())

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "Telegram rejected TELEGRAM_BOT_TOKEN" in captured.err
    assert TOKEN not in captured.out + captured.err
    assert TOKEN not in caplog.text


def test_run_qdrant_folder_in_use_exits_1_with_message(capsys):
    error = RuntimeError("Storage folder data/qdrant_storage is already accessed by another instance")

    with pytest.raises(SystemExit) as exc:
        cli.run(FakeApplication(error), parser())

    assert exc.value.code == 1
    assert "Qdrant storage is in use" in capsys.readouterr().err


@pytest.fixture
def redacted_log(monkeypatch):
    """Route the CLI logger through a RedactingFormatter into a string buffer."""
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(RedactingFormatter(cli.LOG_FORMAT, TOKEN))
    logger = logging.getLogger("briefly.bot")
    logger.addHandler(handler)
    yield buffer
    logger.removeHandler(handler)


@pytest.mark.parametrize(
    "error",
    [
        ValueError(f"POST https://api.telegram.org/bot{TOKEN}/getUpdates failed"),
        RuntimeError(f"unexpected for https://api.telegram.org/bot{TOKEN.replace(':', '%3A')}/getMe"),
    ],
)
def test_run_other_errors_are_logged_redacted_and_exit_1(redacted_log, capsys, error):
    with pytest.raises(SystemExit) as exc:
        cli.run(FakeApplication(error), parser())

    assert exc.value.code == 1
    text = redacted_log.getvalue()
    assert "the bot stopped on an error" in text
    assert type(error).__name__ in text  # the traceback is there...
    assert "<TOKEN>" in text  # ...with the token masked
    assert TOKEN not in text
    assert TOKEN.replace(":", "%3A") not in text
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err


# --- setup_logging -----------------------------------------------------------------------


@contextmanager
def clean_root_logging():
    """An empty root logger for the block, then pytest's handlers and levels restored.

    A context manager rather than a fixture: pytest attaches its capture
    handlers to the root logger at the start of each test phase, so the root
    must be emptied inside the test body for ``basicConfig`` to act.
    """
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    names = ("httpx", "httpcore", "apscheduler", "trafilatura", "huggingface_hub", "google_genai")
    saved_levels = {name: logging.getLogger(name).level for name in names}
    root.handlers = []
    try:
        yield root
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        for name, level in saved_levels.items():
            logging.getLogger(name).setLevel(level)


def test_setup_logging_redacts_and_quiets_noisy_loggers():
    with clean_root_logging() as root:
        cli.setup_logging(False, TOKEN)

        assert root.handlers and all(isinstance(h.formatter, RedactingFormatter) for h in root.handlers)
        assert root.level == logging.INFO
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("apscheduler").level == logging.WARNING
        assert logging.getLogger("trafilatura").level == logging.ERROR


def test_setup_logging_verbose_is_debug():
    with clean_root_logging() as root:
        cli.setup_logging(True, TOKEN)

        assert root.level == logging.DEBUG


def test_setup_logging_handler_masks_token():
    buffer = io.StringIO()
    with clean_root_logging() as root:
        cli.setup_logging(False, TOKEN)
        root.handlers[0].setStream(buffer)

        logging.getLogger("briefly.bot").warning("calling https://api.telegram.org/bot%s/getMe", TOKEN)

    assert "bot<TOKEN>/getMe" in buffer.getvalue()
    assert TOKEN not in buffer.getvalue()
