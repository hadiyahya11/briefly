"""Plain helpers shared by the tests of briefly.bot: seeded digests, a stub bot, fake updates.

Nothing here touches the network: the stub bot only records calls, and PTB
objects are built offline with ``Update.de_json``.
"""
import itertools
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from telegram import Update

from briefly import db
from briefly.cluster import Cluster
from briefly.digest import digest as dg
from briefly.sources import Feed, Topic

NOW = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)  # 11:00 in Paris, a Monday
TOKEN = "123456789:AAFakeTokenForTestsOnly_xyz"

AI = Topic(key="ai", label="AI & Tech", feeds=(Feed("BBC", "https://bbc.example/rss"), Feed("Verge", "https://verge.example/rss")))
SCIENCE = Topic(key="science", label="Science", feeds=(Feed("Nature", "https://nature.example/rss"),))


def add_article(conn, n, *, source="Outlet", topic="ai", url=None, hours_ago=1):
    """Insert article ``n`` (committed) and return its id."""
    url = url or f"https://example.com/{topic}/{n}"
    with conn:
        db.insert_article(
            conn, url=url, content_hash=f"hash-{topic}-{n}", topic=topic, source=source,
            title=f"Story {n}", published_at=NOW - timedelta(hours=hours_ago), text=f"Body of story {n}.",
        )
    return conn.execute("SELECT id FROM articles WHERE url = ?", (url,)).fetchone()["id"]


def seed_digest(conn, *, topic="ai", created_at=NOW, stories=((("BBC", True), ("Verge", False)),)):
    """Save a digest whose stories each have the given ``(source, cited)`` articles; return its id.

    Story ``k`` (1-based) gets headline ``"Headline k"``.
    """
    counter = itertools.count(conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0] + 1)
    with conn:
        digest_id = db.insert_digest(conn, topic=topic, created_at=created_at, model="fake")
    for rank, articles in enumerate(stories, start=1):
        ids, cited = [], []
        for source, is_cited in articles:
            article_id = add_article(conn, next(counter), source=source, topic=topic)
            ids.append(article_id)
            if is_cited:
                cited.append(article_id)
        with conn:
            db.insert_digest_story(
                conn, digest_id=digest_id, rank=rank, headline=f"Headline {rank}", summary=f"Summary {rank}.",
                agreements=["Both agree."], differences=[], article_ids=ids, cited_ids=cited,
            )
    return digest_id


def patch_clusters(monkeypatch, clusters_by_topic):
    """Replace the digest's clustering with a lookup; return the list of topics asked for."""
    calls = []

    def fake_cluster_topic(conn, client, topic, *, now=None, **kwargs):
        calls.append(topic)
        return list(clusters_by_topic.get(topic, []))

    monkeypatch.setattr(dg, "cluster_topic", fake_cluster_topic)
    return calls


def cluster(ids, sources, topic="ai"):
    return Cluster(topic=topic, article_ids=tuple(ids), sources=frozenset(sources), latest=NOW)


def seed_clusters(conn, monkeypatch, n_stories=2, topic="ai"):
    """Articles for ``n_stories`` two-source clusters of ``topic``, wired into the patched clustering."""
    clusters = []
    for k in range(n_stories):
        a = add_article(conn, 100 + 2 * k, source="BBC", topic=topic)
        b = add_article(conn, 101 + 2 * k, source="Verge", topic=topic)
        clusters.append(cluster((a, b), ("BBC", "Verge"), topic=topic))
    return patch_clusters(monkeypatch, {topic: clusters})


class StubBot:
    """Records ``send_message`` / ``set_my_commands`` / ``send_chat_action`` / ``edit_message_text`` /
    ``answer_callback_query`` / ``edit_message_reply_markup`` calls; message ids count up from 1000.

    ``fail_for`` maps a chat id to an exception raised for every message to it
    (``send_attempts`` still records the chat id of every ``send_message`` call, failed or not).
    ``username`` is left unset unless given (like a bot before ``initialize``).
    ``edit_error`` / ``action_error`` / ``answer_error`` / ``markup_error``: raised by
    ``edit_message_text`` / ``send_chat_action`` / ``answer_callback_query`` / ``edit_message_reply_markup``.
    """

    def __init__(self, *, username=None, fail_for=None, set_commands_error=None, edit_error=None,
                 action_error=None, answer_error=None, markup_error=None):
        self.sent = []  # (chat_id, text, kwargs)
        self.send_attempts = []  # chat id of every send_message call, including failed ones
        self.answers = []  # (callback_query_id, text, show_alert)
        self.markups = []  # (chat_id, message_id, reply_markup)
        self.answer_error = answer_error
        self.markup_error = markup_error
        self.messages = []  # what send_message returned, in order
        self.actions = []  # (chat_id, action)
        self.edits = []  # (text, kwargs)
        self.edit_error = edit_error
        self.action_error = action_error
        self.commands = None
        self._ids = itertools.count(1000)
        self._fail_for = fail_for or {}
        self._set_commands_error = set_commands_error
        if username is not None:
            self.username = username

    async def send_message(self, chat_id=None, text=None, **kwargs):
        self.send_attempts.append(chat_id)
        if chat_id in self._fail_for:
            raise self._fail_for[chat_id]
        message = SimpleNamespace(message_id=next(self._ids), chat_id=chat_id, text=text)
        self.sent.append((chat_id, text, kwargs))
        self.messages.append(message)
        return message

    async def send_chat_action(self, chat_id=None, action=None, **kwargs):
        self.actions.append((chat_id, action))
        if self.action_error is not None:
            raise self.action_error
        return True

    async def edit_message_text(self, text=None, **kwargs):
        self.edits.append((text, kwargs))
        if self.edit_error is not None:
            raise self.edit_error
        return True

    async def answer_callback_query(self, callback_query_id=None, text=None, show_alert=None, **kwargs):
        self.answers.append((callback_query_id, text, show_alert))
        if self.answer_error is not None:
            raise self.answer_error
        return True

    async def edit_message_reply_markup(self, chat_id=None, message_id=None, reply_markup=None, **kwargs):
        self.markups.append((chat_id, message_id, reply_markup))
        if self.markup_error is not None:
            raise self.markup_error
        return True

    async def set_my_commands(self, commands, **kwargs):
        if self._set_commands_error is not None:
            raise self._set_commands_error
        self.commands = list(commands)
        return True

    def texts(self, chat_id=None):
        return [text for chat, text, _ in self.sent if chat_id is None or chat == chat_id]

    def message_ids(self, chat_id):
        return [m.message_id for m in self.messages if m.chat_id == chat_id]


def make_update(bot, text="hello", *, chat_id=42, chat_type="private", reply_to=None, update_id=1):
    """An offline ``Update`` holding one text message (optionally a reply to message ``reply_to``)."""
    message = {
        "message_id": 500 + update_id,
        "date": 0,
        "chat": {"id": chat_id, "type": chat_type, **({"title": "Group"} if chat_type != "private" else {})},
        "from": {"id": chat_id if chat_type == "private" else 7, "is_bot": False, "first_name": "Ann"},
        "text": text,
    }
    if text.startswith("/"):
        message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    if reply_to is not None:
        message["reply_to_message"] = {"message_id": reply_to, "date": 0, "chat": message["chat"], "text": "story"}
    return Update.de_json({"update_id": update_id, "message": message}, bot)


def make_callback(bot, data, *, chat_id=42, chat_type="private", update_id=1, message_id=900):
    """An offline ``Update`` holding a button tap (callback query) with ``data`` on message ``message_id``.

    The message date is non-zero: PTB reads ``date == 0`` as an inaccessible message, which can't be edited.
    """
    chat = {"id": chat_id, "type": chat_type, **({"title": "Group"} if chat_type != "private" else {})}
    query = {
        "id": f"cb{update_id}",
        "from": {"id": chat_id if chat_type == "private" else 7, "is_bot": False, "first_name": "Ann"},
        "chat_instance": "ci",
        "data": data,
        "message": {"message_id": message_id, "date": 1, "chat": chat, "text": "picker"},
    }
    return Update.de_json({"update_id": update_id, "callback_query": query}, bot)


def make_context(bot, state, *, args=None, error=None, job=None):
    from briefly.bot.app import STATE_KEY

    return SimpleNamespace(bot=bot, bot_data={STATE_KEY: state}, args=args or [], error=error, job=job)
