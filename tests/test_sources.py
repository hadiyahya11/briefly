import textwrap

import pytest

from briefly.sources import Feed, Topic, load_sources


def write_yaml(tmp_path, content: str):
    path = tmp_path / "sources.yaml"
    path.write_text(textwrap.dedent(content), encoding="utf-8")
    return path


def test_load_sources_returns_topics_and_feeds_in_file_order(tmp_path):
    path = write_yaml(tmp_path, """
        topics:
          science:
            label: Science
            feeds:
              - name: Outlet B
                url: https://b.example.com/rss
              - name: Outlet A
                url: http://a.example.com/rss
          ai:
            label: AI & Tech
            feeds:
              - name: Outlet C
                url: https://c.example.com/feed
    """)

    topics = load_sources(path)

    assert topics == [
        Topic(
            key="science",
            label="Science",
            feeds=(
                Feed(name="Outlet B", url="https://b.example.com/rss"),
                Feed(name="Outlet A", url="http://a.example.com/rss"),
            ),
        ),
        Topic(key="ai", label="AI & Tech", feeds=(Feed(name="Outlet C", url="https://c.example.com/feed"),)),
    ]


def test_load_sources_label_falls_back_to_titled_key(tmp_path):
    path = write_yaml(tmp_path, """
        topics:
          sports:
            feeds:
              - name: Outlet
                url: https://example.com/rss
    """)

    assert load_sources(path)[0].label == "Sports"


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("", id="empty-file"),
        pytest.param("other: 1\n", id="no-topics-key"),
        pytest.param("topics: {}\n", id="empty-topics"),
        pytest.param("topics:\n  - ai\n", id="topics-is-a-list"),
    ],
)
def test_load_sources_rejects_missing_topics(tmp_path, content):
    with pytest.raises(ValueError, match="topics"):
        load_sources(write_yaml(tmp_path, content))


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("topics:\n  ai:\n    label: AI\n", id="no-feeds-key"),
        pytest.param("topics:\n  ai:\n    feeds: []\n", id="empty-feeds"),
        pytest.param("topics:\n  ai:\n", id="null-topic"),
    ],
)
def test_load_sources_rejects_topic_without_feeds(tmp_path, content):
    with pytest.raises(ValueError, match="no feeds"):
        load_sources(write_yaml(tmp_path, content))


@pytest.mark.parametrize(
    "feed_yaml",
    [
        pytest.param("- url: https://example.com/rss", id="missing-name"),
        pytest.param("- name: Outlet", id="missing-url"),
        pytest.param("- name: ''\n        url: https://example.com/rss", id="empty-name"),
        pytest.param("- null", id="null-feed"),
    ],
)
def test_load_sources_rejects_feed_without_name_or_url(tmp_path, feed_yaml):
    path = write_yaml(tmp_path, f"""
        topics:
          ai:
            feeds:
              {feed_yaml}
    """)

    with pytest.raises(ValueError, match="needs both 'name' and 'url'"):
        load_sources(path)


@pytest.mark.parametrize("url", ["ftp://example.com/rss", "example.com/rss", "file:///etc/rss.xml"])
def test_load_sources_rejects_non_http_url(tmp_path, url):
    path = write_yaml(tmp_path, f"""
        topics:
          ai:
            feeds:
              - name: Outlet
                url: {url}
    """)

    with pytest.raises(ValueError, match="non-http URL"):
        load_sources(path)


def test_load_sources_rejects_non_string_url(tmp_path):
    path = write_yaml(tmp_path, """
        topics:
          ai:
            feeds:
              - name: Outlet
                url: 12345
    """)

    with pytest.raises(ValueError, match="must be strings"):
        load_sources(path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        pytest.param("- a\n- b\n", "mapping at the top level", id="top-level-list"),
        pytest.param(
            "topics:\n  1:\n    feeds:\n      - name: Outlet\n        url: https://example.com/rss\n",
            "must be a string", id="int-topic-id",
        ),
        pytest.param("topics:\n  ai:\n    - Outlet\n", "must be a mapping", id="topic-is-a-list"),
        pytest.param(
            "topics:\n  ai:\n    feeds:\n      name: Outlet\n      url: https://example.com/rss\n",
            "'feeds' must be a list", id="feeds-is-a-mapping",
        ),
        pytest.param(
            "topics:\n  ai:\n    feeds:\n      - https://example.com/rss\n",
            "feed #1 must be a mapping", id="feed-is-a-string",
        ),
        pytest.param(
            "topics:\n  ai:\n    feeds:\n      - name: 42\n        url: https://example.com/rss\n",
            "must be strings", id="int-name",
        ),
        pytest.param(
            "topics:\n  ai:\n    label: 5\n    feeds:\n      - name: Outlet\n        url: https://example.com/rss\n",
            "'label' must be a string", id="int-label",
        ),
    ],
)
def test_load_sources_rejects_wrong_types(tmp_path, content, message):
    with pytest.raises(ValueError, match=message):
        load_sources(write_yaml(tmp_path, content))


def test_packaged_sources_yaml_loads():
    topics = load_sources()

    assert topics, "packaged sources.yaml has no topics"
    assert all(topic.feeds for topic in topics)
    assert len({topic.key for topic in topics}) == len(topics)


# ---------------------------------------------------------------- full_text

def test_load_sources_full_text_defaults_to_true(tmp_path):
    path = write_yaml(tmp_path, """
        topics:
          ai:
            feeds:
              - name: Outlet
                url: https://example.com/rss
    """)

    assert load_sources(path)[0].feeds[0].full_text is True


@pytest.mark.parametrize("value", [True, False])
def test_load_sources_reads_full_text_flag(tmp_path, value):
    path = write_yaml(tmp_path, f"""
        topics:
          ai:
            feeds:
              - name: Outlet
                url: https://example.com/rss
                full_text: {str(value).lower()}
    """)

    assert load_sources(path)[0].feeds[0].full_text is value


def test_load_sources_full_text_is_per_feed(tmp_path):
    path = write_yaml(tmp_path, """
        topics:
          ai:
            feeds:
              - name: Blocked
                url: https://blocked.example.com/rss
                full_text: false
              - name: Open
                url: https://open.example.com/rss
    """)

    feeds = load_sources(path)[0].feeds

    assert [(f.name, f.full_text) for f in feeds] == [("Blocked", False), ("Open", True)]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param('"no"', id="quoted-string"),
        pytest.param('"false"', id="quoted-false"),
        pytest.param("0", id="zero"),
        pytest.param("1", id="one"),
        pytest.param("null", id="null"),
        pytest.param("[]", id="list"),
    ],
)
def test_load_sources_rejects_non_bool_full_text(tmp_path, value):
    path = write_yaml(tmp_path, f"""
        topics:
          ai:
            feeds:
              - name: Outlet
                url: https://example.com/rss
                full_text: {value}
    """)

    with pytest.raises(ValueError, match="'full_text' must be true or false"):
        load_sources(path)


SUMMARY_ONLY_FEEDS = {"Phys.org", "Inside Climate News", "CleanTechnica"}


def test_packaged_sources_yaml_summary_only_feeds():
    feeds = [feed for topic in load_sources() for feed in topic.feeds]

    assert {feed.name for feed in feeds if not feed.full_text} == SUMMARY_ONLY_FEEDS
    assert all(feed.full_text is True for feed in feeds if feed.name not in SUMMARY_ONLY_FEEDS)


def test_packaged_sources_yaml_has_the_six_topics_in_order():
    assert [(t.key, t.label) for t in load_sources()] == [
        ("ai", "AI & Tech"),
        ("science", "Science"),
        ("sports", "Sports"),
        ("business", "Business"),
        ("world", "World"),
        ("climate", "Climate & Energy"),
    ]


def test_packaged_sources_yaml_new_topics_have_at_least_four_feeds():
    """Cross-source clustering needs several outlets covering the same events."""
    new = {"business", "world", "climate"}
    counts = {t.key: len(t.feeds) for t in load_sources() if t.key in new}

    assert set(counts) == new
    assert all(n >= 4 for n in counts.values()), counts


def test_packaged_sources_yaml_no_feed_url_repeats_across_topics():
    urls = [feed.url for topic in load_sources() for feed in topic.feeds]

    assert len(urls) == len(set(urls))
