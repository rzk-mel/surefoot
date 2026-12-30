"""Schedules by the clock."""

import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from surefoot import SurefootError
from surefoot.settings import settings
from surefoot.when import When, moment_of


def moments(text, zone, begin, count):
    """The next times after a wall clock time, as that clock shows them."""
    when, at, found = When(text, zone), dt.datetime.fromisoformat(begin).replace(tzinfo=ZoneInfo(zone)).timestamp(), []
    for _ in range(count):
        at = when.after(at)
        found.append(f"{dt.datetime.fromtimestamp(at, ZoneInfo(zone)):%a %d %b %H:%M %Z}")
    return found


@pytest.mark.parametrize(("text", "begin", "wanted"), [
    ("08:00", "2026-01-01 08:00", ["Fri 02 Jan 08:00 WIB", "Sat 03 Jan 08:00 WIB"]),
    ("mon-fri 08:00", "2026-01-02 09:00", ["Mon 05 Jan 08:00 WIB", "Tue 06 Jan 08:00 WIB"]),
    ("Sat,Sun 9:05", "2026-01-01 00:00", ["Sat 03 Jan 09:05 WIB", "Sun 04 Jan 09:05 WIB"]),
    ("*/20 9 * * *", "2026-01-01 09:20", ["Thu 01 Jan 09:40 WIB", "Fri 02 Jan 09:00 WIB"]),
    ("0 8 1 * *", "2026-01-01 08:00", ["Sun 01 Feb 08:00 WIB", "Sun 01 Mar 08:00 WIB"]),
    ("0 0 29 feb *", "2026-01-01 00:00", ["Tue 29 Feb 00:00 WIB"]),
    ("0 8 13 * fri", "2026-01-10 00:00", ["Tue 13 Jan 08:00 WIB", "Fri 16 Jan 08:00 WIB"]),  # as in cron: one is enough
    ("0 8 * * 0", "2026-01-01 00:00", ["Sun 04 Jan 08:00 WIB"]),
    ("0 8 * * 7", "2026-01-01 00:00", ["Sun 04 Jan 08:00 WIB"]),
    ("0 8 * * sat-mon", "2026-01-01 00:00", ["Sat 03 Jan 08:00 WIB", "Sun 04 Jan 08:00 WIB", "Mon 05 Jan 08:00 WIB"]),
    ("0 8-12/2,20 * jan,mar *", "2026-01-31 08:00", ["Sat 31 Jan 10:00 WIB", "Sat 31 Jan 12:00 WIB",
                                                   "Sat 31 Jan 20:00 WIB", "Sun 01 Mar 08:00 WIB"]),
])  # fmt: skip
def test_the_next_times(text, begin, wanted):
    assert moments(text, "Asia/Jakarta", begin, len(wanted)) == wanted


def test_the_clock_is_changed():
    """In Berlin, 2 o'clock is skipped on 29 March 2026, and comes twice on 25 October."""
    assert moments("02:30", "Europe/Berlin", "2026-03-28 03:00", 2) == [
        "Sun 29 Mar 03:30 CEST",
        "Mon 30 Mar 02:30 CEST",
    ]
    assert moments("02:30", "Europe/Berlin", "2026-10-24 03:00", 2) == ["Sun 25 Oct 02:30 CEST", "Mon 26 Oct 02:30 CET"]
    assert moments("0 * * * *", "Europe/Berlin", "2026-10-25 01:00", 3) == [
        "Sun 25 Oct 02:00 CEST", "Sun 25 Oct 02:00 CET", "Sun 25 Oct 03:00 CET"]  # fmt: skip
    assert moments("0 * * * *", "Europe/Berlin", "2026-03-29 01:00", 2) == [
        "Sun 29 Mar 03:00 CEST", "Sun 29 Mar 04:00 CEST"]  # fmt: skip


def test_the_last_time():
    when, day = When("08:00", "UTC"), 86_400
    assert when.last(10 * day, 0) == 9 * day + 8 * 3600
    assert when.last(10 * day, 9 * day + 8 * 3600) is None
    assert when.last(day * 9 + 8 * 3600, 0) == 9 * day + 8 * 3600
    assert When("15m").last(1000, 0) == 900
    assert When("15m").last(1000, 900) is None
    assert When("15m").after(900) == 1800


@pytest.mark.parametrize("text", ["", "8", "24:00", "08:60", "0 8 * *", "0 8 * * * *", "61 * * * *", "0 8 * * foo",
                                  "0s", "0 0 31 feb *", "5-1 * * * *", "*/0 * * * *", "every day"])  # fmt: skip
def test_what_is_no_schedule(text):
    with pytest.raises(SurefootError, match=r"no schedule|never happens|more than 0"):
        When(text, "UTC")


def test_the_zone_has_to_be_known(project):
    with pytest.raises(SurefootError, match="Which clock is meant"):
        When("08:00")
    with pytest.raises(SurefootError, match="no time zone 'Jakarta'"):
        When("08:00", "Jakarta")
    with pytest.raises(SurefootError, match="Which clock is meant"):
        moment_of("2027-01-31 08:00")
    with pytest.raises(SurefootError, match="is no time"):
        moment_of("tomorrow")
    Path("surefoot.toml").write_text('[default]\nzone = "Asia/Jakarta"\n')
    settings.cache_clear()
    assert str(When("08:00").zone) == "Asia/Jakarta"
    assert moment_of("2027-01-31 08:00") == moment_of("2027-01-31 01:00+00:00")
    assert moment_of(dt.datetime(2027, 1, 31, 8)) == moment_of("2027-01-31 08:00")
