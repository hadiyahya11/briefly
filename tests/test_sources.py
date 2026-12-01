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
