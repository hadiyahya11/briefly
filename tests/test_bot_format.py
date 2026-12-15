"""Tests for briefly.bot.format: pure functions, no I/O."""
import re
from datetime import date

import pytest

from briefly import config
from briefly.bot.format import (
    ELLIPSIS,
    REPLY_HINT,
    SOURCE_LABELS,
    WEB_SEARCH_NOTE,
    format_chat_answer,
    format_digest_header,
    format_story,
    source_links,
    split_message,
    truncate,
)
from briefly.db import StoredStory


def story(**overrides):
    fields = dict(
        id=1, rank=1, headline="Headline", summary="Summary.", agreements=(), differences=(),
        article_ids=(1, 2), cited_ids=(1,),
    )
    fields.update(overrides)
    return StoredStory(**fields)


def article(id, source, url=None):
    """A dict standing in for an sqlite3.Row."""
    return {"id": id, "source": source, "url": url or f"https://{source.lower()}.example/{id}"}


def hrefs(html_text):
    return re.findall(r'<a href="([^"]*)">', html_text)


def outlets(links):
    return [re.search(r">(.*)</a>", link).group(1) for link in links]


# --- truncate ---------------------------------------------------------------


def test_truncate_keeps_short_text_stripped():
    assert truncate("  short text  ", 50) == "short text"


def test_truncate_cuts_at_word_boundary_with_ellipsis():
    out = truncate("alpha beta gamma delta epsilon", 15)

    assert len(out) <= 15
    assert out.endswith(ELLIPSIS)
    assert out[:-1] in {"alpha beta", "alpha"}  # whole words only


def test_truncate_single_long_word_is_cut_hard():
    out = truncate("x" * 50, 10)

    assert out == "x" * 9 + ELLIPSIS


def test_truncate_drops_trailing_punctuation_before_ellipsis():
    out = truncate("one two, three four five six", 10)

    assert not out[:-1].endswith((",", " "))


# --- format_story: escaping ---------------------------------------------------


def test_format_story_escapes_html_in_headline_summary_and_bullets():
    s = story(
        headline="<script>alert(1)</script> & co",
        summary="A <b>bold</b> claim & more",
        agreements=("x < y",),
        differences=("a & b",),
    )

    text = format_story(s, [], rank=1, topic_label="AI & Tech")

    assert "<script>" not in text
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; co" in text
    assert "A &lt;b&gt;bold&lt;/b&gt; claim &amp; more" in text
    assert "x &lt; y" in text
    assert "a &amp; b" in text
    assert "AI &amp; Tech" in text


def test_format_story_escapes_quotes_and_ampersands_in_url():
    url = 'https://e.com/a?q="x"&b=1'
    s = story(article_ids=(1,), cited_ids=(1,))

    text = format_story(s, [article(1, "BBC", url)], rank=1, topic_label="AI")

    assert hrefs(text) == ["https://e.com/a?q=&quot;x&quot;&amp;b=1"]


def test_format_story_escapes_source_name():
    s = story(article_ids=(1,), cited_ids=(1,))

    text = format_story(s, [article(1, "A&B <News>", "https://ab.example/1")], rank=1, topic_label="AI")

    assert ">A&amp;B &lt;News&gt;</a>" in text


def test_format_story_layout_rank_headline_and_footer():
    text = format_story(story(headline="Big news"), [], rank=3, topic_label="Science")

    assert text.startswith("<b>3. Big news</b>")
    assert text.endswith(f"<i>Science · {REPLY_HINT}</i>")


# --- source links -----------------------------------------------------------------


@pytest.mark.parametrize("url", ["javascript:alert(1)", "ftp://e.com/a", "/relative/path", "data:text/html,x"])
def test_source_links_skip_non_http_urls(url):
    s = story(article_ids=(1,), cited_ids=(1,))

    assert source_links(s, [article(1, "BBC", url)]) == []


def test_source_links_accept_uppercase_https_scheme():
    s = story(article_ids=(1,), cited_ids=(1,))

    assert len(source_links(s, [article(1, "BBC", "HTTPS://bbc.example/x")])) == 1


def test_source_links_skipped_bad_url_lets_same_outlet_link_later():
    s = story(article_ids=(1, 2), cited_ids=(1, 2))
    rows = [article(1, "BBC", "javascript:x"), article(2, "BBC", "https://bbc.example/2")]

    assert hrefs(" ".join(source_links(s, rows))) == ["https://bbc.example/2"]


def test_source_links_one_per_outlet():
    s = story(article_ids=(1, 2, 3), cited_ids=(1, 2, 3))
    rows = [article(1, "BBC"), article(2, "BBC"), article(3, "Verge")]

    assert outlets(source_links(s, rows)) == ["BBC", "Verge"]


def test_source_links_cited_first_then_cluster_order():
    s = story(article_ids=(1, 2, 3, 4), cited_ids=(3, 1))
    rows = [article(i, name) for i, name in [(1, "A"), (2, "B"), (3, "C"), (4, "D")]]

    assert outlets(source_links(s, rows)) == ["A", "C", "B", "D"]


def test_source_links_cited_article_of_outlet_wins_over_uncited():
    s = story(article_ids=(1, 2), cited_ids=(2,))
    rows = [article(1, "BBC", "https://bbc.example/uncited"), article(2, "BBC", "https://bbc.example/cited")]

    assert hrefs(" ".join(source_links(s, rows))) == ["https://bbc.example/cited"]


def test_source_links_cited_id_missing_from_article_ids_still_linked():
    s = story(article_ids=(1,), cited_ids=(1, 9))

    assert outlets(source_links(s, [article(1, "A"), article(9, "Z")])) == ["A", "Z"]


def test_source_links_ignores_missing_and_extra_rows():
    s = story(article_ids=(1, 2), cited_ids=(1,))

    assert outlets(source_links(s, [article(2, "B"), article(77, "Extra")])) == ["B"]


def test_source_links_respect_limit():
    s = story(article_ids=tuple(range(1, 11)), cited_ids=())
    rows = [article(i, f"Outlet{i}") for i in range(1, 11)]

    assert len(source_links(s, rows, limit=3)) == 3
    assert len(source_links(s, rows)) == config.STORY_MAX_SOURCE_LINKS


def test_format_story_without_links_has_no_sources_line():
    text = format_story(story(), [], rank=1, topic_label="AI")

    assert "Sources:" not in text


def test_format_story_sources_line_joins_links():
    s = story(article_ids=(1, 2), cited_ids=(1, 2))

    text = format_story(s, [article(1, "BBC"), article(2, "Verge")], rank=1, topic_label="AI")

    assert re.search(r"Sources: <a [^>]+>BBC</a> · <a [^>]+>Verge</a>", text)


# --- truncation in format_story ----------------------------------------------------


def visible(text):
    """The text Telegram shows: tags removed (entities kept as-is; the tests use none)."""
    return re.sub(r"<[^>]+>", "", text)


def test_format_story_truncates_headline():
    text = format_story(story(headline="word " * 200), [], rank=1, topic_label="AI")

    first_line = visible(text.split("\n")[0])
    assert first_line.endswith(ELLIPSIS)
    assert len(first_line) <= len("1. ") + config.STORY_MAX_HEADLINE_CHARS


def test_format_story_truncates_summary():
    text = format_story(story(summary="lorem " * 1000), [], rank=1, topic_label="AI")

    summary = text.split("\n\n")[1]
    assert summary.endswith(ELLIPSIS)
    assert len(summary) <= config.STORY_MAX_SUMMARY_CHARS


def test_format_story_truncates_each_bullet_and_caps_their_number():
    bullets = tuple(f"point{i} " + "blah " * 100 for i in range(config.STORY_MAX_BULLETS + 3))

    text = format_story(story(agreements=bullets), [], rank=1, topic_label="AI")

    lines = [line for line in text.split("\n") if line.startswith("• ")]
    assert len(lines) == config.STORY_MAX_BULLETS
    assert all(len(line) <= len("• ") + config.STORY_MAX_BULLET_CHARS for line in lines)
    assert all(line.endswith(ELLIPSIS) for line in lines)


def test_format_story_truncates_before_escaping_so_entities_stay_whole():
    text = format_story(story(headline="&" * 500), [], rank=1, topic_label="AI")

    first_line = text.split("\n")[0]
    assert re.fullmatch(r"<b>1\. (&amp;)+…</b>", first_line)


def test_format_story_at_every_cap_still_splits_into_valid_messages():
    """At every cap at once the story is ~4.1k visible chars, over Telegram's limit: split_message must cope."""
    s = story(
        headline="h " * 500, summary="s " * 5000,
        agreements=tuple("a " * 500 for _ in range(10)), differences=tuple("d " * 500 for _ in range(10)),
        article_ids=tuple(range(1, 20)), cited_ids=tuple(range(1, 20)),
    )
    rows = [article(i, f"Outlet {i}", f"https://outlet{i}.example/" + "p" * 200) for i in range(1, 20)]

    chunks = split_message(format_story(s, rows, rank=1, topic_label="AI"))

    assert all(len(c) <= config.TELEGRAM_MAX_MESSAGE_CHARS for c in chunks)
    for chunk in chunks:
        assert_balanced(chunk)


# --- agree / differ ----------------------------------------------------------------


def test_format_story_without_bullets_has_no_agree_or_differ():
    text = format_story(story(), [], rank=1, topic_label="AI")

    assert "Agree" not in text
    assert "Differ" not in text


def test_format_story_only_agreements():
    text = format_story(story(agreements=("same date",)), [], rank=1, topic_label="AI")

    assert "<b>Agree</b>\n• same date" in text
    assert "Differ" not in text


def test_format_story_only_differences():
    text = format_story(story(differences=("numbers differ",)), [], rank=1, topic_label="AI")

    assert "<b>Differ</b>\n• numbers differ" in text
    assert "Agree" not in text


def test_format_story_agree_before_differ():
    text = format_story(story(agreements=("a",), differences=("d",)), [], rank=1, topic_label="AI")

    assert text.index("<b>Agree</b>") < text.index("<b>Differ</b>")


# --- format_digest_header -------------------------------------------------------------


def test_format_digest_header_with_stories():
    text = format_digest_header("AI & Tech", date(2026, 12, 14), 3)

    assert text.startswith("<b>AI &amp; Tech</b> · Monday 14 December 2026")
    assert "Top 3 stories" in text


def test_format_digest_header_singular():
    assert "Top 1 story." in format_digest_header("AI", date(2026, 12, 14), 1)


def test_format_digest_header_empty_topic_says_so():
    text = format_digest_header("Science", date(2026, 12, 1), 0, window_hours=36)

    assert text == "<b>Science</b> · Tuesday 1 December 2026\nNo stories in the last 36 h."


def test_format_digest_header_empty_uses_config_window_by_default():
    text = format_digest_header("Science", date(2026, 12, 1), 0)

    assert f"No stories in the last {config.CLUSTER_WINDOW_HOURS:g} h." in text


def test_format_digest_header_fractional_window():
    assert "last 1.5 h" in format_digest_header("S", date(2026, 12, 1), 0, window_hours=1.5)


# --- split_message ------------------------------------------------------------------


TAG_RE = re.compile(r"<(/?)(\w+)[^>]*>")


def assert_balanced(chunk):
    """Every tag in ``chunk`` is closed, in order, inside the chunk."""
    stack = []
    for closing, name in TAG_RE.findall(chunk):
        if closing:
            assert stack and stack[-1] == name, chunk
            stack.pop()
        else:
            stack.append(name)
    assert stack == [], chunk


def assert_no_split_entity(chunk):
    for match in re.finditer("&", chunk):
        assert re.match(r"&#?\w+;", chunk[match.start():]), chunk


def squash(text):
    return re.sub(r"\s+", "", text)


def long_digest_text():
    rows = [article(i, f"Outlet & Co {i}", f"https://outlet{i}.example/a?x=1&y=2") for i in range(1, 6)]
    stories = [
        format_story(
            story(
                id=k, rank=k, headline=f"Story <{k}> & friends", summary="Summary text & more. " * 15,
                agreements=("they agree & concur",) * 2, differences=("they differ on <numbers>",),
                article_ids=(1, 2, 3, 4, 5), cited_ids=(1, 2),
            ),
            rows, rank=k, topic_label="AI & Tech",
        )
        for k in range(1, 6)
    ]
    return "\n\n".join(stories)


@pytest.mark.parametrize("limit", [150, 300, 700, 2000])
def test_split_message_properties_on_realistic_text(limit):
    text = long_digest_text()

    chunks = split_message(text, limit)

    assert len(chunks) > 1
    for chunk in chunks:
        assert 0 < len(chunk) <= limit
        assert chunk == chunk.strip()
        assert_balanced(chunk)
        assert_no_split_entity(chunk)
    assert squash("".join(chunks)) == squash(text)  # nothing lost or duplicated


def test_split_message_short_text_is_one_stripped_chunk():
    assert split_message("  <b>hi</b>  ", 100) == ["<b>hi</b>"]


@pytest.mark.parametrize("text", ["", "   \n\n  "])
def test_split_message_empty_text_gives_no_chunks(text):
    assert split_message(text, 100) == []


def test_split_message_default_limit_is_telegrams():
    text = "word " * 2000

    chunks = split_message(text)

    assert all(len(c) <= config.TELEGRAM_MAX_MESSAGE_CHARS for c in chunks)
    assert len(chunks) == 3


def test_split_message_prefers_paragraph_breaks():
    para1, para2 = "a " * 20 + "end1.", "b " * 20 + "end2."

    chunks = split_message(f"{para1}\n\n{para2}", 60)

    assert chunks == [para1, para2]


def test_split_message_prefers_line_break_over_space():
    line1, line2 = "x " * 10 + "eol", "y " * 10 + "eol"

    chunks = split_message(f"{line1}\n{line2} tail", 40)

    assert chunks[0] == line1


def test_split_message_never_cuts_inside_an_element():
    text = "intro " * 5 + "<b>" + "bold words " * 4 + "</b>" + " outro" * 5

    for chunk in split_message(text, 60):
        assert len(chunk) <= 60
        assert_balanced(chunk)
    assert "<b>" + "bold words " * 4 + "</b>" in split_message(text, 60)[1]


def test_split_message_element_longer_than_limit_drops_markup():
    text = "<b>" + "bold " * 40 + "</b>\n\n" + '<a href="https://e.com">link text</a>'

    chunks = split_message(text, 50)

    assert all(len(c) <= 50 for c in chunks)
    assert all("<" not in c for c in chunks)  # markup dropped from there on
    assert squash("".join(chunks)) == squash(re.sub(r"<[^>]+>", "", text))


def test_split_message_keeps_markup_before_an_oversized_element():
    text = "<i>small part</i>\n\n<b>" + "bold " * 40 + "</b>"

    chunks = split_message(text, 50)

    assert chunks[0] == "<i>small part</i>"
    assert all("<" not in c for c in chunks[1:])


def test_split_message_word_longer_than_limit_is_cut():
    text = "a" * 250 + " end"

    chunks = split_message(text, 60)

    assert all(0 < len(c) <= 60 for c in chunks)
    assert squash("".join(chunks)) == squash(text)


@pytest.mark.parametrize("limit", [1, 2, 3, 5])
def test_split_message_tiny_limits_terminate_and_fit(limit):
    text = "abc defgh <b>ij</b> k"

    chunks = split_message(text, limit)

    assert all(0 < len(c) <= limit for c in chunks)
    assert squash("".join(chunks)) == squash(re.sub(r"<[^>]+>", "", text))


# --- format_chat_answer ------------------------------------------------------


def test_format_chat_answer_escapes_html():
    text = format_chat_answer('Use <b>x</b> & "y" > z', [])

    assert text == 'Use &lt;b&gt;x&lt;/b&gt; &amp; "y" &gt; z'


def test_format_chat_answer_keeps_paragraphs_and_collapses_blank_lines():
    text = format_chat_answer("First para.\n\n\n\nSecond para.\n  \n\t\nThird.", [])

    assert text == "First para.\n\nSecond para.\n\nThird."


def test_format_chat_answer_keeps_single_line_breaks_inside_a_paragraph():
    assert format_chat_answer("line one\nline two", []) == "line one\nline two"


def test_format_chat_answer_strips_paragraph_whitespace():
    assert format_chat_answer("\n\n  Only one.  \n\n", []) == "Only one."


def test_format_chat_answer_sources_line_one_link_per_outlet_in_citation_order():
    cited = [article(3, "Verge"), article(1, "BBC"), article(4, "Verge")]

    text = format_chat_answer("Answer.", cited)

    body, sources = text.split("\n\n")
    assert body == "Answer."
    assert sources.startswith("<i>Sources:</i> ")
    assert hrefs(sources) == ["https://verge.example/3", "https://bbc.example/1"]
    assert " · " in sources


def test_format_chat_answer_without_citations_has_no_sources_line():
    assert "Sources" not in format_chat_answer("The articles don't say.", [])


def test_format_chat_answer_only_unlinkable_citations_has_no_sources_line():
    text = format_chat_answer("Answer.", [article(1, "BBC", url="javascript:alert(1)"), article(2, "X", url="ftp://x")])

    assert text == "Answer."


def test_format_chat_answer_escapes_source_name_and_url():
    text = format_chat_answer("A.", [article(1, "A&B <News>", url='https://x.example/?a=1&b="2"')])

    assert "A&amp;B &lt;News&gt;" in text
    assert "<News>" not in text
    assert 'href="https://x.example/?a=1&amp;b=&quot;2&quot;"' in text


def test_format_chat_answer_caps_answer_before_escaping():
    text = format_chat_answer("&" * 50 + " tail words here", [], max_chars=30)

    assert text.endswith(ELLIPSIS)
    assert text.count("&amp;") <= 30
    assert not re.search(r"&(?!amp;)", text)  # no entity cut in half


def test_format_chat_answer_default_cap_is_config():
    text = format_chat_answer("word " * 2000, [])

    assert len(text) <= config.CHAT_MAX_ANSWER_CHARS
    assert text.endswith(ELLIPSIS)


def test_format_chat_answer_long_answer_with_sources_splits_into_valid_messages():
    paragraphs = "\n\n".join("<tag> & " * 60 for _ in range(10))
    text = format_chat_answer(paragraphs, [article(1, "BBC")], max_chars=10_000)

    chunks = split_message(text, 1000)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 1000
        assert_balanced(chunk)
        assert_no_split_entity(chunk)


# --- format_chat_answer: provenance label and web-search note --------------------------------


@pytest.mark.parametrize("source", ["articles", "general", "mixed"])
def test_format_chat_answer_label_is_bold_first_block(source):
    text = format_chat_answer("Answer.", [], source=source)

    first, rest = text.split("\n\n", 1)
    assert first == f"<b>{SOURCE_LABELS[source]}</b>"
    assert rest == "Answer."


def test_format_chat_answer_label_is_escaped(monkeypatch):
    monkeypatch.setitem(SOURCE_LABELS, "articles", "A & <B>")

    text = format_chat_answer("Answer.", [], source="articles")

    assert text.startswith("<b>A &amp; &lt;B&gt;</b>\n\n")


@pytest.mark.parametrize("source", [None, "unknown", ""])
def test_format_chat_answer_no_label_without_known_source(source):
    assert format_chat_answer("Answer.", [], source=source) == "Answer."


def test_format_chat_answer_web_note_is_last_italic_block():
    text = format_chat_answer("Answer.", [article(1, "BBC")], source="mixed", needs_web_search=True)

    blocks = text.split("\n\n")
    assert blocks[-1] == f"<i>{WEB_SEARCH_NOTE}</i>"
    assert blocks[-2].startswith("<i>Sources:</i> ")


def test_format_chat_answer_no_web_note_by_default():
    assert WEB_SEARCH_NOTE not in format_chat_answer("Answer.", [], source="general")


def test_format_chat_answer_label_answer_sources_order():
    text = format_chat_answer("First.\n\nSecond.", [article(1, "BBC")], source="articles")

    blocks = text.split("\n\n")
    assert blocks[0] == f"<b>{SOURCE_LABELS['articles']}</b>"
    assert blocks[1:3] == ["First.", "Second."]
    assert blocks[3].startswith("<i>Sources:</i> ")
    assert len(blocks) == 4


def test_format_chat_answer_near_limit_with_label_splits_within_telegram_limit():
    """A max-length answer of escape-heavy text, plus label, links and note, still fits Telegram parts."""
    answer = "\n\n".join("<x> & " * 50 for _ in range(20))  # well over the cap before escaping
    cited = [article(i, f"Outlet {i}") for i in range(1, 8)]
    text = format_chat_answer(answer, cited, source="mixed", needs_web_search=True)

    chunks = split_message(text, config.TELEGRAM_MAX_MESSAGE_CHARS)

    assert len(chunks) > 1
    assert chunks[0].startswith(f"<b>{SOURCE_LABELS['mixed']}</b>")
    assert chunks[-1].endswith(f"<i>{WEB_SEARCH_NOTE}</i>")
    for chunk in chunks:
        assert len(chunk) <= config.TELEGRAM_MAX_MESSAGE_CHARS
        assert_balanced(chunk)
        assert_no_split_entity(chunk)


# --- web search: labels, "Web:" links and notes (M5 step 4) -------------------------------

from briefly.bot.format import (  # noqa: E402
    CHAT_MAX_WEB_LINKS,
    MIXED_WEB_LABEL,
    WEB_SEARCH_NOTHING_NOTE,
    chat_label,
    web_links,
)
from briefly.web.search import WebResult  # noqa: E402


def web_result(url, title="Title", content="Text."):
    return WebResult(url=url, title=title, content=content)


def test_web_label_exists():
    assert SOURCE_LABELS["web"] == "🌐 From the web"


@pytest.mark.parametrize(
    "source, with_web, expected",
    [
        ("mixed", True, MIXED_WEB_LABEL),
        ("mixed", False, SOURCE_LABELS["mixed"]),
        ("web", True, SOURCE_LABELS["web"]),
        ("articles", True, SOURCE_LABELS["articles"]),
        ("general", False, SOURCE_LABELS["general"]),
        (None, True, None),
        ("unknown", True, None),
    ],
)
def test_chat_label(source, with_web, expected):
    assert chat_label(source, with_web=with_web) == expected


def test_web_links_link_text_is_the_domain_not_the_title():
    (link,) = web_links([web_result("https://www.bbc.co.uk/news/1", title="Click <here>")])

    assert link == '<a href="https://www.bbc.co.uk/news/1">bbc.co.uk</a>'


def test_web_links_escape_the_url():
    (link,) = web_links([web_result('https://x.example/?a=1&b="2"<')])

    assert 'href="https://x.example/?a=1&amp;b=&quot;2&quot;&lt;"' in link


def test_web_links_one_per_domain_in_order():
    links = web_links([
        web_result("https://a.example/1"), web_result("https://www.a.example/2"),
        web_result("https://b.example/3"),
    ])

    assert hrefs(" ".join(links)) == ["https://a.example/1", "https://b.example/3"]


@pytest.mark.parametrize("url", ["javascript:alert(1)", "ftp://x.example/f", "http://[abc/x", "https://", "/rel"])
def test_web_links_skip_non_http_and_malformed(url):
    assert web_links([web_result(url), web_result("https://ok.example/")]) == ['<a href="https://ok.example/">ok.example</a>']


def test_web_links_respect_limit():
    results = [web_result(f"https://s{i}.example/") for i in range(10)]

    assert len(web_links(results)) == CHAT_MAX_WEB_LINKS == config.WEB_SEARCH_MAX_RESULTS
    assert len(web_links(results, limit=2)) == 2


def test_web_links_empty():
    assert web_links([]) == []


def test_format_chat_answer_web_line_after_sources_in_one_block():
    text = format_chat_answer(
        "Answer.", [article(1, "BBC")], source="mixed", web_results=[web_result("https://one.example/a")],
    )

    blocks = text.split("\n\n")
    assert blocks[0] == f"<b>{MIXED_WEB_LABEL}</b>"
    assert blocks[-1] == (
        '<i>Sources:</i> <a href="https://bbc.example/1">BBC</a>\n'
        '<i>Web:</i> <a href="https://one.example/a">one.example</a>'
    )


def test_format_chat_answer_web_only_has_web_line_without_sources_line():
    text = format_chat_answer("Answer.", [], source="web",
                              web_results=[web_result("https://one.example/a"), web_result("https://two.example/b")])

    blocks = text.split("\n\n")
    assert blocks == [
        f"<b>{SOURCE_LABELS['web']}</b>",
        "Answer.",
        '<i>Web:</i> <a href="https://one.example/a">one.example</a> · <a href="https://two.example/b">two.example</a>',
    ]


def test_format_chat_answer_mixed_with_only_unlinkable_web_keeps_general_label():
    text = format_chat_answer("A.", [], source="mixed", web_results=[web_result("javascript:x")])

    assert text.startswith(f"<b>{SOURCE_LABELS['mixed']}</b>")
    assert "Web:" not in text


def test_format_chat_answer_found_nothing_note():
    text = format_chat_answer("Answer.", [], source="general", web_found_nothing=True)

    assert text.split("\n\n")[-1] == f"<i>{WEB_SEARCH_NOTHING_NOTE}</i>"


def test_format_chat_answer_both_notes_requested_shows_only_unavailable():
    text = format_chat_answer("Answer.", [], needs_web_search=True, web_found_nothing=True)

    assert WEB_SEARCH_NOTE in text
    assert WEB_SEARCH_NOTHING_NOTE not in text


def test_format_chat_answer_no_notes_by_default():
    text = format_chat_answer("Answer.", [], source="web", web_results=[web_result("https://a.example/")])

    assert WEB_SEARCH_NOTE not in text and WEB_SEARCH_NOTHING_NOTE not in text


def test_web_notes_text():
    assert WEB_SEARCH_NOTE == "🌐 A web search could tell more, but it isn't available right now."
    assert WEB_SEARCH_NOTHING_NOTE == "🌐 Searched the web, but found nothing relevant."


def test_format_chat_answer_near_limit_with_web_line_splits_within_telegram_limit():
    answer = "\n\n".join("<x> & " * 50 for _ in range(20))
    cited = [article(i, f"Outlet {i}") for i in range(1, 8)]
    web = [web_result(f"https://site{i}.example/{'p' * 200}?q=a&b=c") for i in range(3)]
    text = format_chat_answer(answer, cited, source="mixed", web_results=web, web_found_nothing=True)

    chunks = split_message(text, config.TELEGRAM_MAX_MESSAGE_CHARS)

    assert len(chunks) > 1
    assert chunks[0].startswith(f"<b>{MIXED_WEB_LABEL}</b>")
    assert chunks[-1].endswith(f"<i>{WEB_SEARCH_NOTHING_NOTE}</i>")
    assert "<i>Web:</i>" in "".join(chunks)
    assert len(hrefs("".join(chunks))) == config.STORY_MAX_SOURCE_LINKS + 3  # no link lost or cut
    for chunk in chunks:
        assert len(chunk) <= config.TELEGRAM_MAX_MESSAGE_CHARS
        assert_balanced(chunk)
        assert_no_split_entity(chunk)
