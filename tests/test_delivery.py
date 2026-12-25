"""Tests for briefly.bot.delivery: pure helpers, fixed clocks, no I/O."""
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from briefly import db
from briefly.bot import delivery

PARIS = ZoneInfo("Europe/Paris")
TOKYO = ZoneInfo("Asia/Tokyo")
NEW_YORK = ZoneInfo("America/New_York")
EIGHT = time(8, 0)
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def user(**overrides):
    fields = dict(chat_id=1, created_at=T0, last_seen_at=T0, topics=None, active=True, is_admin=False)
    fields.update(overrides)
    return db.User(**fields)


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def due(u, now, default_time=EIGHT, default_tz=PARIS):
    return delivery.is_due(u, now, default_time=default_time, default_tz=default_tz)


# --- parse_hhmm / format_hhmm ------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        ("07:30", time(7, 30)),
        ("7:30", time(7, 30)),
        ("6:05", time(6, 5)),
        ("00:00", time(0, 0)),
        ("23:59", time(23, 59)),
        (" 08:15 ", time(8, 15)),
    ],
)
def test_parse_hhmm_accepts_24_hour_times(value, expected):
    assert delivery.parse_hhmm(value) == expected


@pytest.mark.parametrize(
    "value", ["25:00", "24:00", "7:60", "7:5", "7h30", "0730", "", "07:30:00", "-1:00", "7:30pm", "007:30", "ab:cd"]
)
def test_parse_hhmm_rejects_everything_else(value):
    assert delivery.parse_hhmm(value) is None


@pytest.mark.parametrize("value, expected", [(time(7, 5), "07:05"), (time(0, 0), "00:00"), (time(23, 45), "23:45")])
def test_format_hhmm_pads_with_zeros(value, expected):
    assert delivery.format_hhmm(value) == expected


# --- resolve_timezone ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        ("Europe/London", "Europe/London"),
        ("europe/london", "Europe/London"),
        ("  ASIA/TOKYO ", "Asia/Tokyo"),
        ("america/new_york", "America/New_York"),
        ("UTC", "UTC"),
    ],
)
def test_resolve_timezone_is_case_insensitive_and_canonical(value, expected):
    assert delivery.resolve_timezone(value) == expected


@pytest.mark.parametrize(
    "value", ["Mars/Olympus", "", "Paris", "../../etc/passwd", "/usr/share/zoneinfo/UTC", "Factory", "factory"]
)
def test_resolve_timezone_rejects_unknown_names_paths_and_factory(value):
    assert delivery.resolve_timezone(value) is None


# --- user_zone / user_send_time / local_today ---------------------------------------------


def test_user_zone_defaults_when_unset():
    assert delivery.user_zone(user(), PARIS) is PARIS


def test_user_zone_uses_the_users_timezone():
    assert delivery.user_zone(user(timezone="Asia/Tokyo"), PARIS) == TOKYO


@pytest.mark.parametrize("name", ["Not/AZone", "../etc/passwd"])
def test_user_zone_unknown_name_falls_back_to_the_default(name):
    assert delivery.user_zone(user(timezone=name), PARIS) is PARIS


@pytest.mark.parametrize("stored, expected", [(None, EIGHT), ("07:30", time(7, 30)), ("garbage", EIGHT), ("25:00", EIGHT)])
def test_user_send_time_falls_back_on_unset_or_unreadable(stored, expected):
    assert delivery.user_send_time(user(digest_time=stored), EIGHT) == expected


def test_local_today_is_the_users_calendar_date():
    now = utc(2026, 12, 14, 23, 30)  # 00:30 in Paris, 08:30 in Tokyo, 18:30 in New York (all Dec 15/15/14)

    assert delivery.local_today(user(), now, PARIS) == date(2026, 12, 15)
    assert delivery.local_today(user(timezone="Asia/Tokyo"), now, PARIS) == date(2026, 12, 15)
    assert delivery.local_today(user(timezone="America/New_York"), now, PARIS) == date(2026, 12, 14)


# --- effective_time / last_tick --------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (time(7, 5), time(7, 15)),
        (time(7, 0), time(7, 0)),
        (time(7, 30), time(7, 30)),
        (time(7, 31), time(7, 45)),
        (time(7, 46), time(8, 0)),
        (time(0, 0), time(0, 0)),
        (time(0, 1), time(0, 15)),
        (time(23, 45), time(23, 45)),
        (time(23, 46), time(23, 45)),
        (time(23, 50), time(23, 45)),
        (time(23, 59), time(23, 45)),
    ],
)
def test_effective_time_rounds_up_to_the_tick_and_caps_at_the_last_one(value, expected):
    assert delivery.effective_time(value, 15) == expected


def test_last_tick():
    assert delivery.last_tick(15) == time(23, 45)
    assert delivery.last_tick(30) == time(23, 30)


# --- next_tick --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "now, expected",
    [
        (utc(2026, 12, 15, 10, 0), utc(2026, 12, 15, 10, 15)),  # strictly after, even on a tick
        (utc(2026, 12, 15, 10, 14, 59, 999999), utc(2026, 12, 15, 10, 15)),
        (utc(2026, 12, 15, 10, 15), utc(2026, 12, 15, 10, 30)),
        (utc(2026, 12, 15, 10, 1), utc(2026, 12, 15, 10, 15)),
        (utc(2026, 12, 15, 23, 50), utc(2026, 12, 16, 0, 0)),  # across midnight
    ],
)
def test_next_tick_is_the_next_quarter_hour(now, expected):
    assert delivery.next_tick(now, 15) == expected


def test_next_tick_is_in_utc_whatever_the_input_zone():
    kolkata = datetime(2026, 12, 15, 11, 20, tzinfo=ZoneInfo("Asia/Kolkata"))  # 05:50 UTC (+05:30)

    result = delivery.next_tick(kolkata, 15)

    assert result == utc(2026, 12, 15, 6, 0)
    assert result.utcoffset() == timedelta(0)


# --- is_due -----------------------------------------------------------------------------------


def test_is_due_rejects_a_naive_now():
    with pytest.raises(ValueError):
        due(user(), datetime(2026, 12, 15, 9, 0))


def test_is_due_converts_an_aware_now_from_any_zone():
    """08:00 Paris given as 02:00 in New York: the same instant."""
    assert due(user(), datetime(2026, 12, 15, 2, 0, tzinfo=NEW_YORK))
    assert not due(user(), datetime(2026, 12, 15, 1, 45, tzinfo=NEW_YORK))


@pytest.mark.parametrize(
    "now, expected",
    [
        (utc(2026, 12, 15, 6, 45), False),  # 07:45 Paris
        (utc(2026, 12, 15, 7, 0), True),  # 08:00 Paris: on time
        (utc(2026, 12, 15, 22, 45), True),  # 23:45 Paris: catch-up within the day
    ],
)
def test_is_due_default_time_in_paris(now, expected):
    assert due(user(), now) is expected


def test_is_due_not_twice_on_the_same_local_day():
    assert not due(user(last_digest_on=date(2026, 12, 15)), utc(2026, 12, 15, 9, 0))


def test_is_due_again_after_yesterdays_delivery():
    assert due(user(last_digest_on=date(2026, 12, 14)), utc(2026, 12, 15, 9, 0))


def test_is_due_paris_after_midnight_is_a_new_day_before_its_time():
    """00:15 Paris on Dec 16: yesterday was delivered, today's 08:00 hasn't come."""
    assert not due(user(last_digest_on=date(2026, 12, 15)), utc(2026, 12, 15, 23, 15))


def test_is_due_tokyo_morning_is_still_the_previous_utc_day():
    tokyo = user(timezone="Asia/Tokyo", last_digest_on=date(2026, 12, 14))

    assert not due(tokyo, utc(2026, 12, 14, 22, 45))  # 07:45 JST Dec 15
    assert due(tokyo, utc(2026, 12, 14, 23, 0))  # 08:00 JST Dec 15


def test_is_due_tokyo_already_served_today_in_local_terms():
    tokyo = user(timezone="Asia/Tokyo", last_digest_on=date(2026, 12, 15))

    assert not due(tokyo, utc(2026, 12, 15, 3, 0))  # 12:00 JST Dec 15


def test_is_due_new_york_evening_is_still_yesterday():
    """22:00 in New York on Dec 14 is Dec 15 in UTC and Paris: a Dec 14 delivery still counts."""
    ny = user(timezone="America/New_York", last_digest_on=date(2026, 12, 14))

    assert not due(ny, utc(2026, 12, 15, 3, 0))
    assert not due(ny, utc(2026, 12, 15, 12, 45))  # 07:45 New York, Dec 15
    assert due(ny, utc(2026, 12, 15, 13, 0))  # 08:00 New York


def test_is_due_lost_day_when_the_whole_window_is_missed():
    """A 23:45 time and a first tick after local midnight: that day isn't sent late."""
    late = user(digest_time="23:45", last_digest_on=date(2026, 12, 14))

    assert not due(late, utc(2026, 12, 15, 23, 15))  # 00:15 Paris on Dec 16


def test_is_due_time_after_the_last_tick_is_served_at_23_45():
    late = user(digest_time="23:50")

    assert not due(late, utc(2026, 12, 15, 22, 30))  # 23:30 Paris
    assert due(late, utc(2026, 12, 15, 22, 45))  # 23:45 Paris: the last tick of the day


def test_is_due_time_between_ticks_is_served_at_the_next_tick():
    u = user(digest_time="07:05")

    assert not due(u, utc(2026, 12, 15, 6, 0))  # 07:00 Paris
    assert due(u, utc(2026, 12, 15, 6, 15))  # 07:15 Paris


@pytest.mark.parametrize("field", [{"active": False}, {"paused": True}])
def test_is_due_never_for_inactive_or_paused_users(field):
    assert not due(user(**field), utc(2026, 12, 15, 12, 0))


@pytest.mark.parametrize(
    "now, expected",
    [
        (utc(2027, 3, 28, 5, 45), False),  # 07:45 CEST on the spring-forward day
        (utc(2027, 3, 28, 6, 0), True),  # 08:00 CEST (it was 07:00 UTC the day before)
    ],
)
def test_is_due_spring_forward_day_normal_time_uses_the_new_offset(now, expected):
    assert due(user(last_digest_on=date(2027, 3, 27)), now) is expected


@pytest.mark.parametrize(
    "now, expected",
    [
        (utc(2026, 10, 25, 6, 45), False),  # 07:45 CET on the fall-back day
        (utc(2026, 10, 25, 7, 0), True),  # 08:00 CET (it was 06:00 UTC the day before)
    ],
)
def test_is_due_fall_back_day_normal_time_uses_the_new_offset(now, expected):
    assert due(user(last_digest_on=date(2026, 10, 24)), now) is expected


def test_is_due_spring_forward_nonexistent_time_fires_an_hour_later_in_wall_time():
    """02:30 doesn't exist in Paris on 2027-03-28: read as 02:30 CET = 01:30 UTC = 03:30 CEST."""
    u = user(digest_time="02:30")

    assert not due(u, utc(2027, 3, 28, 1, 15))  # 03:15 CEST
    assert due(u, utc(2027, 3, 28, 1, 30))  # 03:30 CEST


def test_is_due_fall_back_ambiguous_time_fires_at_its_first_occurrence():
    """02:30 happens twice in Paris on 2026-10-25: the first one (CEST, 00:30 UTC) counts."""
    u = user(digest_time="02:30")

    assert not due(u, utc(2026, 10, 25, 0, 15))
    assert due(u, utc(2026, 10, 25, 0, 30))


def test_is_due_fall_back_day_once_only():
    """After the first 02:30, the second 02:30 (01:30 UTC) doesn't send again."""
    assert not due(user(digest_time="02:30", last_digest_on=date(2026, 10, 25)), utc(2026, 10, 25, 1, 30))


def test_is_due_new_york_dst_day_follows_local_time():
    """US spring-forward 2027-03-14: 08:00 EDT is 12:00 UTC (not 13:00 as in winter)."""
    ny = user(timezone="America/New_York")

    assert not due(ny, utc(2027, 3, 14, 11, 45))
    assert due(ny, utc(2027, 3, 14, 12, 0))


# --- send_moment -------------------------------------------------------------------------------


def test_send_moment_is_aware_in_the_users_zone():
    moment = delivery.send_moment(user(timezone="Asia/Tokyo", digest_time="07:30"), utc(2026, 12, 15, 0, 0), EIGHT, PARIS)

    assert moment == datetime(2026, 12, 15, 7, 30, tzinfo=TOKYO)
    assert moment.tzinfo == TOKYO


# --- skip_today_for_new_user -------------------------------------------------------------------


@pytest.mark.parametrize(
    "now, expected",
    [
        (utc(2026, 12, 15, 6, 59), None),  # 07:59 Paris: today's still comes
        (utc(2026, 12, 15, 7, 0), date(2026, 12, 15)),  # 08:00: passed
        (utc(2026, 12, 15, 14, 0), date(2026, 12, 15)),
        (utc(2026, 12, 15, 23, 30), None),  # 00:30 Dec 16 in Paris: before that day's time
    ],
)
def test_skip_today_for_new_user(now, expected):
    assert delivery.skip_today_for_new_user(now, EIGHT, PARIS) == expected


# --- carried_over_day ----------------------------------------------------------------------------


def test_carried_over_day_moving_east_after_delivery_carries_to_the_new_day():
    """20:00 Paris Dec 15 is 04:00 Dec 16 in Tokyo: Dec 16 counts as delivered."""
    u = user(last_digest_on=date(2026, 12, 15))

    assert delivery.carried_over_day(u, utc(2026, 12, 15, 19, 0), PARIS, TOKYO) == date(2026, 12, 16)


def test_carried_over_day_moving_east_without_todays_delivery_leaves_it():
    u = user(last_digest_on=date(2026, 12, 14))

    assert delivery.carried_over_day(u, utc(2026, 12, 15, 19, 0), PARIS, TOKYO) is None


def test_carried_over_day_never_delivered_leaves_it():
    assert delivery.carried_over_day(user(), utc(2026, 12, 15, 19, 0), PARIS, TOKYO) is None


def test_carried_over_day_same_local_day_leaves_it():
    u = user(last_digest_on=date(2026, 12, 15))

    assert delivery.carried_over_day(u, utc(2026, 12, 15, 9, 0), PARIS, TOKYO) is None  # 18:00 JST, same date


def test_carried_over_day_moving_west_leaves_it():
    u = user(last_digest_on=date(2026, 12, 15))

    assert delivery.carried_over_day(u, utc(2026, 12, 15, 9, 0), PARIS, NEW_YORK) is None


# --- delivery_status ------------------------------------------------------------------------------


def status(u, now):
    return delivery.delivery_status(u, now, default_time=EIGHT, default_tz=PARIS, tick_minutes=15)


def test_delivery_status_paused():
    assert status(user(paused=True), utc(2026, 12, 15, 6, 0)) == "paused (send /resume to restart it)"


def test_delivery_status_due_now():
    assert status(user(), utc(2026, 12, 15, 9, 0)) == "today's digest arrives within 15 minutes"


def test_delivery_status_later_today():
    assert status(user(digest_time="18:30"), utc(2026, 12, 15, 9, 0)) == "next one today at 18:30"


def test_delivery_status_already_delivered_today():
    assert status(user(last_digest_on=date(2026, 12, 15)), utc(2026, 12, 15, 9, 0)) == "next one tomorrow at 08:00"


def test_delivery_status_delivered_before_todays_time():
    """/digest at 07:00 recorded today: the 08:00 one is tomorrow's."""
    u = user(last_digest_on=date(2026, 12, 15))

    assert status(u, utc(2026, 12, 15, 6, 0)) == "next one tomorrow at 08:00"


def test_delivery_status_inactive_after_the_time_is_tomorrow():
    assert status(user(active=False), utc(2026, 12, 15, 9, 0)) == "next one tomorrow at 08:00"


# --- user_stories --------------------------------------------------------------------------


def test_user_stories_no_user_is_the_default():
    assert delivery.user_stories(None, default=5) == 5


@pytest.mark.parametrize(
    "stored, expected",
    [(None, 5), (3, 3), (5, 5), (1, 1), (0, 5), (-2, 5), (7, 5)],
)
def test_user_stories_keeps_a_valid_choice_else_the_default(stored, expected):
    assert delivery.user_stories(user(stories=stored), default=5) == expected


def test_user_stories_default_is_stories_per_topic():
    from briefly import config

    assert delivery.user_stories(None) == config.STORIES_PER_TOPIC
