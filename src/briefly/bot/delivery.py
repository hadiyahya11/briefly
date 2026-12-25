"""Per-user delivery times: pure helpers (no I/O) for the digest tick and the settings commands.

How a scheduled delivery works (M6):

* A job runs every ``DIGEST_TICK_MINUTES`` (on the quarter hour). A user is
  **due** when they're active and not paused, their local time (their
  ``timezone``, else ``DIGEST_TIMEZONE``) has reached their ``digest_time``
  (else ``DIGEST_SEND_TIME``) today, and ``last_digest_on`` is before their
  local today. Delivered users get ``last_digest_on = local today``, so a
  restart neither sends twice nor skips the day: a tick after downtime
  catches up with everyone still due, as long as it's still their local
  day (a day whose whole window falls in the downtime is lost).
* Why a tick rather than one ``run_daily`` job per user: one job is simple
  to reason about, survives settings changes without rescheduling anything,
  and naturally catches up after downtime. The cost is granularity (07:05 is
  delivered at 07:15) and a cheap ``SELECT`` every 15 minutes.
* The **digest** is still one per topic and *server* day (Paris): users in
  other timezones get the same shared digest, never one built for their own
  day. See ``config.DIGEST_EARLIEST_BUILD_TIME`` for what users whose time
  falls in the Paris night receive.

Everything here takes ``now`` (an aware datetime) so tests can fix the clock.
"""
import functools
import re
import zoneinfo
from datetime import date, datetime, time, timedelta, timezone, tzinfo

from briefly import config, db

_HHMM = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


def parse_hhmm(value: str) -> time | None:
    """``"7:30"`` / ``"07:30"`` -> ``time(7, 30)``; anything else (``"24:00"``, ``"7h30"``) -> None."""
    match = _HHMM.match(value.strip())
    if match is None:
        return None
    return time(int(match.group(1)), int(match.group(2)))


def format_hhmm(value: time) -> str:
    return f"{value.hour:02d}:{value.minute:02d}"


@functools.lru_cache(maxsize=1)
def _zone_names() -> dict[str, str]:
    """Lower-case name -> canonical IANA name, built once (~600 names).

    ``Factory`` is a placeholder zone ("-00"), not a place: left out.
    """
    return {name.lower(): name for name in zoneinfo.available_timezones() if name != "Factory"}


def resolve_timezone(value: str) -> str | None:
    """A user-typed timezone -> its canonical IANA name (``"europe/london"`` -> ``"Europe/London"``), or None.

    Matched against ``zoneinfo.available_timezones()`` case-insensitively,
    never passed to ``ZoneInfo`` raw: arbitrary strings can be file paths
    to the tz database loader.
    """
    return _zone_names().get(value.strip().lower())


@functools.lru_cache(maxsize=256)
def _zone(name: str) -> zoneinfo.ZoneInfo | None:
    try:
        return zoneinfo.ZoneInfo(name)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError):
        return None


def user_zone(user: db.User, default: tzinfo) -> tzinfo:
    """The user's timezone; ``default`` if unset or unknown (a hand-edited or since-removed name)."""
    if user.timezone:
        zone = _zone(user.timezone)
        if zone is not None:
            return zone
    return default


def user_send_time(user: db.User, default: time) -> time:
    """The user's delivery time; ``default`` if unset or unreadable."""
    if user.digest_time:
        parsed = parse_hhmm(user.digest_time)
        if parsed is not None:
            return parsed
    return default


def user_stories(user: db.User | None, default: int = config.STORIES_PER_TOPIC) -> int:
    """How many stories per topic ``user`` gets: their /stories choice, else ``default``.

    A value outside ``1..default`` (a hand edit, or a choice that no longer
    exists after ``STORIES_PER_TOPIC`` shrank) falls back to ``default``
    rather than sending nothing or more than a digest holds.
    """
    n = user.stories if user is not None else None
    if n is not None and 1 <= n <= default:
        return n
    return default


def local_today(user: db.User, now: datetime, default_tz: tzinfo) -> date:
    """The user's calendar date at ``now``."""
    return now.astimezone(user_zone(user, default_tz)).date()


def last_tick(tick_minutes: int = config.DIGEST_TICK_MINUTES) -> time:
    """The day's last tick (23:45 with 15-minute ticks)."""
    minutes = 24 * 60 - tick_minutes
    return time(minutes // 60, minutes % 60)


def send_moment(
    user: db.User, now: datetime, default_time: time, default_tz: tzinfo,
    tick_minutes: int = config.DIGEST_TICK_MINUTES,
) -> datetime:
    """Today's delivery moment for ``user`` (aware, in their timezone).

    A time after the day's last tick (23:50) is moved back to that tick
    (23:45): the next tick is already tomorrow, before 23:50, so it would
    never be reached.

    DST: ``datetime.combine`` gives ``fold=0``, which ``zoneinfo`` reads with
    the offset in force *before* the transition. A nonexistent time (02:30
    on the spring-forward day in Paris) is therefore 02:30 CET = 03:30 CEST,
    an hour later in wall time; an ambiguous one (02:30 on the fall-back
    day) is its first occurrence. Either way the moment is a real instant
    once converted to UTC, so ``is_due`` stays correct, just late by the gap.
    """
    zone = user_zone(user, default_tz)
    local = now.astimezone(zone)
    at = min(user_send_time(user, default_time), last_tick(tick_minutes))
    return datetime.combine(local.date(), at, tzinfo=zone)


def delivered_today(user: db.User, now: datetime, default_tz: tzinfo) -> bool:
    return user.last_digest_on is not None and user.last_digest_on >= local_today(user, now, default_tz)


def is_due(user: db.User, now: datetime, *, default_time: time, default_tz: tzinfo) -> bool:
    """True if the tick at ``now`` should send ``user`` their daily digest (see the module docstring).

    Catching up only works within the user's local day: if the bot is down
    from before their time until after their local midnight (e.g. down at
    23:45 with a 23:45 time), that day's delivery is lost, not sent late.
    ``now`` must be aware (naive raises ``ValueError``, like ``db.to_utc_iso``).
    """
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    now = now.astimezone(timezone.utc)
    if not user.active or user.paused:
        return False
    if delivered_today(user, now, default_tz):
        return False
    return now >= send_moment(user, now, default_time, default_tz)


def skip_today_for_new_user(now: datetime, default_time: time, default_tz: tzinfo) -> date | None:
    """For a user registering at ``now``: today's date if their (default) time has passed, else None.

    Stored as ``last_digest_on`` at registration, so someone who joins at
    15:00 isn't sent a digest by the next tick while they're still picking
    topics (they can ``/digest``); they get the first one tomorrow. A user
    joining before their time gets today's as usual.
    """
    local = now.astimezone(default_tz)
    if local >= datetime.combine(local.date(), default_time, tzinfo=default_tz):
        return local.date()
    return None


def carried_over_day(user: db.User, now: datetime, old_tz: tzinfo, new_tz: tzinfo) -> date | None:
    """``last_digest_on`` to store when ``user`` moves from ``old_tz`` to ``new_tz`` (None = leave it).

    Moving east can put the user in their next local day right after a
    delivery (20:00 Paris is 04:00 the next day in Tokyo): without this, the
    next tick would treat that day as undelivered and send the same Paris
    digest again. If they got today's digest (old local day), the new local
    day counts as delivered too when it's later.
    """
    old_today = now.astimezone(old_tz).date()
    new_today = now.astimezone(new_tz).date()
    if user.last_digest_on is not None and user.last_digest_on >= old_today and new_today > old_today:
        return new_today
    return None


def next_tick(now: datetime, minutes: int) -> datetime:
    """The next multiple of ``minutes`` past the hour, strictly after ``now`` (UTC).

    Quarter hours line up in every real timezone (all offsets are multiples
    of 15 minutes), so a local 07:30 is always exactly on a tick.
    """
    utc = now.astimezone(timezone.utc).replace(second=0, microsecond=0)
    step = timedelta(minutes=minutes)
    floor = utc - timedelta(minutes=utc.minute % minutes)
    return floor + step


def delivery_status(
    user: db.User, now: datetime, *, default_time: time, default_tz: tzinfo, tick_minutes: int
) -> str:
    """A short human phrase for when the next digest arrives, e.g. ``"tomorrow at 07:30"``.

    Shown after /time, /timezone and /resume, so the user knows what to expect
    (including "within 15 minutes" when the change makes today's due now).
    """
    if user.paused:
        return "paused (send /resume to restart it)"
    if is_due(user, now, default_time=default_time, default_tz=default_tz):
        return f"today's digest arrives within {tick_minutes} minutes"
    at = format_hhmm(user_send_time(user, default_time))
    if delivered_today(user, now, default_tz) or now >= send_moment(user, now, default_time, default_tz):
        return f"next one tomorrow at {at}"
    return f"next one today at {at}"


def effective_time(value: time, tick_minutes: int = config.DIGEST_TICK_MINUTES) -> time:
    """The tick a delivery time is actually served at: 07:05 -> 07:15, 07:30 -> 07:30, 23:50 -> 23:45."""
    total = value.hour * 60 + value.minute
    total = -(-total // tick_minutes) * tick_minutes  # ceil to the tick
    return min(time(total // 60, total % 60) if total < 24 * 60 else time(23, 59), last_tick(tick_minutes))

