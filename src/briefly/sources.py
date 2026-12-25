"""Load and validate the topic -> feed configuration from ``sources.yaml``.

The YAML file is the only place where topics and outlets are defined; the rest
of the pipeline works with the typed ``Topic`` / ``Feed`` objects returned by
``load_sources()``, so a typo in the YAML fails loudly here instead of
surfacing later as a missing story.

Example:
    >>> topics = load_sources()
    >>> [t.key for t in topics]
    ['ai', 'science', 'sports', 'business', 'world', 'climate']
"""
from dataclasses import dataclass
from pathlib import Path

import yaml

from briefly import config


@dataclass(frozen=True)
class Feed:
    """One RSS/Atom feed. ``name`` is the outlet displayed as a story's source.

    ``full_text`` is False for outlets whose pages can't be fetched (they block
    bots or are paywalled): their articles keep only the feed summary.
    """

    name: str
    url: str
    full_text: bool = True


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

    # Check each value's type before using it, so a mistyped YAML file raises
    # a ValueError naming the bad entry instead of an AttributeError/TypeError.
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    raw_topics = data.get("topics")
    if not isinstance(raw_topics, dict) or not raw_topics:
        raise ValueError(f"{path}: expected a non-empty 'topics' mapping")

    topics = []
    for key, spec in raw_topics.items():
        if not isinstance(key, str):
            raise ValueError(f"{path}: topic id {key!r} must be a string")
        spec = spec or {}
        if not isinstance(spec, dict):
            raise ValueError(f"{path}: topic '{key}' must be a mapping with 'label' and 'feeds'")
        raw_feeds = spec.get("feeds") or []
        if not isinstance(raw_feeds, list):
            raise ValueError(f"{path}: topic '{key}': 'feeds' must be a list")
        if not raw_feeds:
            raise ValueError(f"{path}: topic '{key}' has no feeds")

        feeds = []
        for i, feed in enumerate(raw_feeds):
            feed = feed or {}
            if not isinstance(feed, dict):
                raise ValueError(f"{path}: topic '{key}', feed #{i + 1} must be a mapping with 'name' and 'url'")
            name, url = feed.get("name"), feed.get("url")
            if not name or not url:
                raise ValueError(f"{path}: topic '{key}', feed #{i + 1} needs both 'name' and 'url'")
            if not isinstance(name, str) or not isinstance(url, str):
                raise ValueError(f"{path}: topic '{key}', feed #{i + 1}: 'name' and 'url' must be strings")
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"{path}: topic '{key}', feed '{name}' has a non-http URL: {url}")
            full_text = feed.get("full_text", True)
            if not isinstance(full_text, bool):
                raise ValueError(f"{path}: topic '{key}', feed '{name}': 'full_text' must be true or false")
            feeds.append(Feed(name=name, url=url, full_text=full_text))

        label = spec.get("label") or key.title()  # "ai" -> "Ai" so a missing label isn't fatal
        if not isinstance(label, str):
            raise ValueError(f"{path}: topic '{key}': 'label' must be a string")
        topics.append(Topic(key=key, label=label, feeds=tuple(feeds)))
    return topics
