"""Tests for briefly.config: chat id lists and the access settings read from the environment.

``config.py`` is executed in a fresh namespace (``runpy``) with ``load_dotenv``
replaced by a no-op, so the real ``.env`` is never read and the imported
``briefly.config`` module is left untouched.
"""
import runpy

import dotenv
import pytest

from briefly import config


@pytest.mark.parametrize(
    "value, expected",
    [
        ("1,2", {1, 2}),
        ("1, 2", {1, 2}),
        (" 5 ", {5}),
        ("1,,2,", {1, 2}),
        ("-1001234", {-1001234}),
        ("3,3", {3}),
        ("", set()),
        (" , ", set()),
        (None, set()),
    ],
)
def test_chat_ids_parsing(value, expected):
    result = config._chat_ids(value)

    assert result == frozenset(expected)
    assert isinstance(result, frozenset)


@pytest.mark.parametrize("value", ["abc", "1;2", "1.5"])
def test_chat_ids_rejects_non_integers(value):
    with pytest.raises(ValueError):
        config._chat_ids(value)


@pytest.fixture
def load_config(monkeypatch):
    """Run config.py with the given environment variables (None = unset); return its globals."""
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)

    def _load(**env):
        for name in ("ACCESS_MODE", "ADMIN_CHAT_IDS", "ALLOWED_CHAT_IDS"):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            if value is not None:
                monkeypatch.setenv(name, value)
        return runpy.run_path(config.__file__)

    return _load


def test_admins_fall_back_to_the_allowlist(load_config):
    loaded = load_config(ALLOWED_CHAT_IDS="1,2")

    assert loaded["ADMIN_CHAT_IDS"] == frozenset({1, 2})


@pytest.mark.parametrize("admins", [None, ""])
def test_admins_fall_back_to_the_allowlist_when_empty_or_unset(load_config, admins):
    loaded = load_config(ADMIN_CHAT_IDS=admins, ALLOWED_CHAT_IDS="1")

    assert loaded["ADMIN_CHAT_IDS"] == frozenset({1})


def test_explicit_admins_win_over_the_allowlist(load_config):
    loaded = load_config(ADMIN_CHAT_IDS="9", ALLOWED_CHAT_IDS="1,2")

    assert loaded["ADMIN_CHAT_IDS"] == frozenset({9})
    assert loaded["ALLOWED_CHAT_IDS"] == frozenset({1, 2})


def test_no_ids_at_all_means_no_admins(load_config):
    assert load_config()["ADMIN_CHAT_IDS"] == frozenset()


@pytest.mark.parametrize(
    "value, expected",
    [(None, "open"), ("", "open"), ("  ", "open"), ("allowlist", "allowlist"), (" AllowList ", "allowlist"),
     ("closed", "closed")],  # an unknown mode is kept: the CLI refuses it at start
)
def test_access_mode_is_normalized(load_config, value, expected):
    assert load_config(ACCESS_MODE=value)["ACCESS_MODE"] == expected
