"""Load and validate the topic -> feed configuration from ``sources.yaml``.

The YAML file is the only place where topics and outlets are defined; the rest
of the pipeline works with the typed ``Topic`` / ``Feed`` objects returned by
``load_sources()``, so a typo in the YAML fails loudly here instead of
surfacing later as a missing story.

Example:
    >>> topics = load_sources()
    >>> [t.key for t in topics]
    ['ai', 'science', 'sports']
"""
from dataclasses import dataclass
from pathlib import Path

import yaml

from briefly import config


@dataclass(frozen=True)
class Feed:
    """One RSS/Atom feed. ``name`` is the outlet displayed as a story's source."""

    name: str
    url: str


@dataclass(frozen=True)
class Topic:
    """A news topic: an id used in the DB and bot, a display label, and its feeds."""

    key: str
    label: str
    feeds: tuple[Feed, ...]


def load_sources(path: Path = config.SOURCES_FILE) -> list[Topic]:
    """Parse ``sources.yaml`` into a list of topics, in file order.

    Args:
        path: YAML file to read. Defaults to the packaged ``sources.yaml``;
            tests can pass their own file.

    Raises:
        ValueError: if the file is structurally invalid (missing ``topics``,
            a topic without feeds, a feed without ``name``/``url``, or a
            non-http URL). The message says which entry is wrong.
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}  # safe_load: never executes YAML tags

    raw_topics = data.get("topics")
    if not isinstance(raw_topics, dict) or not raw_topics:
        raise ValueError(f"{path}: expected a non-empty 'topics' mapping")

    topics = []
    for key, spec in raw_topics.items():
        spec = spec or {}
        raw_feeds = spec.get("feeds") or []
        if not raw_feeds:
            raise ValueError(f"{path}: topic '{key}' has no feeds")

        feeds = []
        for i, feed in enumerate(raw_feeds):
            name, url = (feed or {}).get("name"), (feed or {}).get("url")
            if not name or not url:
                raise ValueError(f"{path}: topic '{key}', feed #{i + 1} needs both 'name' and 'url'")
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"{path}: topic '{key}', feed '{name}' has a non-http URL: {url}")
            feeds.append(Feed(name=name, url=url))

        # fall back to the id ("ai" -> "Ai") so a missing label isn't fatal
        topics.append(Topic(key=key, label=spec.get("label") or key.title(), feeds=tuple(feeds)))
    return topics
