"""Tests for briefly.eval.pairs: buckets, allocation, window rebuild and seeded stratified sampling."""
import logging
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import pytest

from briefly import config
from briefly.eval.pairs import (
    BUCKETS,
    Pair,
    Window,
    allocate,
    bucket_of,
    distance_matrix,
    load_window,
    sample_pairs,
    window_pairs,
)
from eval_helpers import NOW, add_article, at_angle, upsert, vec

# --- bucket_of ---------------------------------------------------------------


@pytest.mark.parametrize(
    "distance, bucket",
    [
        (0.0, "close"),
        (0.1799, "close"),
        (0.18, "borderline"),  # the lower edge is borderline (close is strictly below)
        (0.25, "borderline"),
        (0.30, "borderline"),  # the upper edge is borderline (far is strictly above)
        (0.3001, "far"),
        (1.5, "far"),
    ],
)
def test_bucket_of_edges(distance, bucket):
    assert bucket_of(distance) == bucket


def test_bucket_of_custom_edges():
    assert bucket_of(0.5, edges=(0.4, 0.6)) == "borderline"
    assert bucket_of(0.3, edges=(0.4, 0.6)) == "close"


def test_pair_bucket_follows_distance():
    assert Pair(a_id=1, b_id=2, topic="ai", distance=0.05).bucket == "close"
    assert Pair(a_id=1, b_id=2, topic="ai", distance=0.5).bucket == "far"


# --- allocate ----------------------------------------------------------------


def test_allocate_even_split_when_all_have_enough():
    assert allocate(9, {"ai": 10, "science": 10, "sports": 10}) == {"ai": 3, "science": 3, "sports": 3}


def test_allocate_leftover_goes_to_sorted_keys_first():
    assert allocate(10, {"sports": 10, "ai": 10, "science": 10}) == {"ai": 4, "science": 3, "sports": 3}


def test_allocate_redistributes_what_a_short_topic_cannot_give():
    quota = allocate(30, {"ai": 2, "science": 50, "sports": 50})

    assert quota == {"ai": 2, "science": 14, "sports": 14}


def test_allocate_uneven_availability_water_fills_in_rounds():
    quota = allocate(30, {"ai": 2, "science": 7, "sports": 100})

    assert quota == {"ai": 2, "science": 7, "sports": 21}


def test_allocate_n_larger_than_everything_takes_all():
    available = {"ai": 3, "science": 5, "sports": 1}

    assert allocate(100, available) == available


def test_allocate_zero_availability_topic_gets_zero_and_others_share():
    quota = allocate(10, {"ai": 0, "science": 20, "sports": 20})

    assert quota == {"ai": 0, "science": 5, "sports": 5}


def test_allocate_all_zero_gives_all_zero():
    assert allocate(10, {"ai": 0, "science": 0}) == {"ai": 0, "science": 0}


def test_allocate_zero_requested():
    assert allocate(0, {"ai": 5}) == {"ai": 0}


@pytest.mark.parametrize("n", [0, 1, 5, 13, 40, 200])
def test_allocate_never_exceeds_availability_and_sums_to_min(n):
    available = {"a": 4, "b": 0, "c": 17, "d": 9}

    quota = allocate(n, available)

    assert all(quota[k] <= available[k] for k in available)
    assert sum(quota.values()) == min(n, sum(available.values()))


# --- distance_matrix / window_pairs -----------------------------------------


def test_distance_matrix_symmetric_with_zero_diagonal():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(6, 16)).astype(np.float32)

    dist = distance_matrix(vectors)

    assert dist.shape == (6, 6)
    assert np.allclose(dist, dist.T, atol=1e-6)
    assert np.allclose(np.diag(dist), 0.0, atol=1e-6)


def test_distance_matrix_is_cosine_distance_and_scale_invariant():
    vectors = np.stack([vec(1, 0), vec(0, 5), vec(-2, 0), vec(3, 3)])

    dist = distance_matrix(vectors)

    assert dist[0, 1] == pytest.approx(1.0)
    assert dist[0, 2] == pytest.approx(2.0)
    assert dist[0, 3] == pytest.approx(1 - np.sqrt(0.5))


def test_window_pairs_every_pair_once_with_ordered_ids():
    window = Window(topic="ai", end=NOW, ids=(30, 10, 20), vectors=np.stack([vec(1), vec(0, 1), vec(1, 1)]))

    pairs = window_pairs(window)

    assert [(p.a_id, p.b_id) for p in pairs] == [(10, 20), (10, 30), (20, 30)]
    assert all(p.topic == "ai" for p in pairs)
    by_key = {(p.a_id, p.b_id): p.distance for p in pairs}
    assert by_key[(10, 30)] == pytest.approx(1.0)  # ids 30 and 10 are orthogonal


@pytest.mark.parametrize("n", [0, 1])
def test_window_pairs_fewer_than_two_articles_is_empty(n):
    window = Window(topic="ai", end=NOW, ids=tuple(range(n)), vectors=np.zeros((n, config.DENSE_DIM)))

    assert window_pairs(window) == []


# --- load_window -------------------------------------------------------------


def test_load_window_excludes_articles_fetched_after_end(conn, qdrant):
    kept = add_article(conn, 1, hours_ago=5)
    late = add_article(conn, 2, hours_ago=4, fetched_at=NOW + timedelta(hours=2))
    upsert(qdrant, {kept: vec(1), late: vec(0, 1)})

    window = load_window(conn, qdrant, "ai", end=NOW)

    assert window.ids == (kept,)


def test_load_window_includes_article_fetched_exactly_at_end(conn, qdrant):
    a = add_article(conn, 1, hours_ago=5, fetched_at=NOW)
    upsert(qdrant, {a: vec(1)})

    assert load_window(conn, qdrant, "ai", end=NOW).ids == (a,)


def test_load_window_respects_window_hours_and_topic(conn, qdrant):
    inside = add_article(conn, 1, hours_ago=10)
    too_old = add_article(conn, 2, hours_ago=40)
    other_topic = add_article(conn, 3, hours_ago=1, topic="science")
    upsert(qdrant, {inside: vec(1), too_old: vec(0, 1), other_topic: vec(1, 1)})

    assert load_window(conn, qdrant, "ai", end=NOW, window_hours=36).ids == (inside,)


def test_load_window_oldest_first_with_matching_vector_rows(conn, qdrant):
    newer = add_article(conn, 1, hours_ago=1)
    older = add_article(conn, 2, hours_ago=3)
    upsert(qdrant, {newer: vec(0, 1), older: vec(1, 0)})

    window = load_window(conn, qdrant, "ai", end=NOW)

    assert window.ids == (older, newer)
    assert window.vectors.shape == (2, config.DENSE_DIM)
    assert window.vectors[0][0] == pytest.approx(1.0)  # row 0 is ``older``'s vector
    assert window.vectors[1][1] == pytest.approx(1.0)
    assert window.size == 2
    assert window.end == NOW


def test_load_window_drops_articles_without_vector_and_warns(conn, qdrant, caplog):
    with_vec = add_article(conn, 1, hours_ago=2)
    add_article(conn, 2, hours_ago=1)
    upsert(qdrant, {with_vec: vec(1)})

    with caplog.at_level(logging.WARNING, logger="briefly.eval.pairs"):
        window = load_window(conn, qdrant, "ai", end=NOW)

    assert window.ids == (with_vec,)
    assert "1 of 2 window articles have no vector" in caplog.text


def test_load_window_empty_has_zero_by_dim_matrix(conn, qdrant):
    window = load_window(conn, qdrant, "ai", end=NOW)

    assert window.ids == ()
    assert window.vectors.shape == (0, config.DENSE_DIM)


def test_load_window_rejects_naive_end(conn, qdrant):
    with pytest.raises(ValueError, match="timezone-aware"):
        load_window(conn, qdrant, "ai", end=datetime(2026, 12, 8, 12, 0))


# --- sample_pairs ------------------------------------------------------------

# 10 "ai" articles at 0, 15, ..., 135 degrees. Angle differences of 15/30 degrees
# are close (d = 0.034 / 0.134), 45 is borderline (0.293), 60+ is far.
# -> close 17 pairs, borderline 7, far 21.
AI_ANGLES = [15 * k for k in range(10)]
AI_AVAILABLE = {"close": 17, "borderline": 7, "far": 21}
# 3 "science" articles at 0, 15, 30 degrees: 3 close pairs, nothing else.
SCIENCE_ANGLES = [0, 15, 30]


@pytest.fixture
def windows_seeded(conn, qdrant):
    vectors = {}
    for k, angle in enumerate(AI_ANGLES):
        vectors[add_article(conn, k, hours_ago=1 + k, topic="ai")] = at_angle(angle)
    for k, angle in enumerate(SCIENCE_ANGLES):
        vectors[add_article(conn, k, hours_ago=1 + k, topic="science")] = at_angle(angle)
    upsert(qdrant, vectors)
    return conn, qdrant


def sample(env, *, quotas, seed=7, topics=("ai", "science")):
    conn, qdrant = env
    return sample_pairs(conn, qdrant, topics=list(topics), now=NOW, n_per_bucket=quotas, seed=seed)


def test_sample_window_fixture_has_expected_bucket_counts(windows_seeded):
    conn, qdrant = windows_seeded
    window = load_window(conn, qdrant, "ai", end=NOW)

    assert Counter(p.bucket for p in window_pairs(window)) == AI_AVAILABLE


def test_sample_pairs_respects_bucket_quotas(windows_seeded):
    pairs, _ = sample(windows_seeded, quotas={"close": 6, "borderline": 3, "far": 5})

    assert Counter(p.bucket for p in pairs) == {"close": 6, "borderline": 3, "far": 5}
    for p in pairs:
        assert p.bucket == bucket_of(p.distance)


def test_sample_pairs_splits_quota_between_topics(windows_seeded):
    pairs, _ = sample(windows_seeded, quotas={"close": 6, "borderline": 0, "far": 0})

    assert Counter(p.topic for p in pairs) == {"ai": 3, "science": 3}


def test_sample_pairs_topic_with_no_pairs_in_bucket_leaves_quota_to_others(windows_seeded):
    """Science has no borderline pair, so all 5 borderline pairs come from ai."""
    pairs, _ = sample(windows_seeded, quotas={"close": 0, "borderline": 5, "far": 0})

    assert Counter(p.topic for p in pairs) == {"ai": 5}


def test_sample_pairs_bucket_short_of_quota_gives_all_and_logs(windows_seeded, caplog):
    with caplog.at_level(logging.INFO, logger="briefly.eval.pairs"):
        pairs, _ = sample(windows_seeded, quotas={"close": 0, "borderline": 50, "far": 0})

    assert len(pairs) == AI_AVAILABLE["borderline"]
    assert "50 pairs asked, only 7 exist" in caplog.text


def test_sample_pairs_missing_bucket_in_quotas_samples_none(windows_seeded):
    pairs, _ = sample(windows_seeded, quotas={"close": 4})

    assert {p.bucket for p in pairs} == {"close"}


def test_sample_pairs_no_duplicates_and_ordered_ids(windows_seeded):
    pairs, _ = sample(windows_seeded, quotas={"close": 20, "borderline": 7, "far": 21})

    keys = [(p.topic, p.a_id, p.b_id) for p in pairs]
    assert len(keys) == len(set(keys))
    assert all(p.a_id < p.b_id for p in pairs)


def test_sample_pairs_same_seed_same_pairs_and_order(windows_seeded):
    quotas = {"close": 6, "borderline": 3, "far": 5}

    first, _ = sample(windows_seeded, quotas=quotas, seed=11)
    second, _ = sample(windows_seeded, quotas=quotas, seed=11)

    assert first == second


def test_sample_pairs_different_seed_different_sample(windows_seeded):
    quotas = {"close": 6, "borderline": 3, "far": 5}

    first, _ = sample(windows_seeded, quotas=quotas, seed=1)
    second, _ = sample(windows_seeded, quotas=quotas, seed=2)

    assert first != second
    assert Counter(p.bucket for p in first) == Counter(p.bucket for p in second)


def test_sample_pairs_adding_a_topic_does_not_change_other_topic_draws(windows_seeded):
    """Each (bucket, topic) has its own RNG: ai's far draw only depends on ai's quota."""
    only_ai, _ = sample(windows_seeded, quotas={"far": 5}, topics=("ai",))
    with_science, _ = sample(windows_seeded, quotas={"far": 5}, topics=("ai", "science"))

    assert set(only_ai) == set(with_science)  # science has no far pair, so ai keeps the full quota


def test_sample_pairs_returns_a_window_per_topic(windows_seeded):
    _, windows = sample(windows_seeded, quotas={"close": 1})

    assert set(windows) == {"ai", "science"}
    assert windows["ai"].size == len(AI_ANGLES)
    assert windows["science"].size == len(SCIENCE_ANGLES)
    assert windows["ai"].end == NOW


def test_sample_pairs_empty_windows_give_no_pairs(conn, qdrant):
    pairs, windows = sample_pairs(conn, qdrant, topics=["ai"], now=NOW, n_per_bucket={"close": 5})

    assert pairs == []
    assert windows["ai"].size == 0


def test_sample_pairs_rejects_naive_now(conn, qdrant):
    with pytest.raises(ValueError, match="timezone-aware"):
        sample_pairs(conn, qdrant, topics=["ai"], now=datetime(2026, 12, 8))


def test_buckets_constant_order():
    assert BUCKETS == ("close", "borderline", "far")
