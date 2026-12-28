"""The local copy of the watch history and the tools that read it."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import Clock, McpSession, error_text, make_settings, ok
from tests.fake_trakt import FakeTrakt, episode_play, movie_play
from trakt_mcp.config import Settings

DAY = 24 * 3600
ARRIVAL, DUNE, SEVERANCE = (
    {"type": "movie", "trakt_id": 1},
    {"type": "movie", "trakt_id": 2},
    {"type": "show", "trakt_id": 10},
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Some tests let more than a day pass within one MCP session.
    return make_settings(tmp_path, access_token_ttl_seconds=2 * DAY)


def hourly_plays(count: int, first: datetime, first_id: int) -> list[dict[str, Any]]:
    return [
        movie_play(first_id + n, 1, f"{first + timedelta(hours=n):%Y-%m-%dT%H:%M:%S.000Z}")
        for n in range(count)
    ]


def malformed_plays(count: int, watched_at: str) -> list[dict[str, Any]]:
    movie = {"title": "No ids"}
    return [
        {"id": 9000 + n, "watched_at": watched_at, "type": "movie", "movie": movie}
        for n in range(count)
    ]


@pytest.fixture
def long_history(fake_trakt: FakeTrakt) -> None:
    """602 plays on three pages (Trakt sends at most 250 per page)."""
    first = datetime(2020, 1, 1, 20, tzinfo=UTC)
    fake_trakt.plays += hourly_plays(600, first, first_id=1000)


def change(fake_trakt: FakeTrakt, *new: dict[str, Any]) -> None:
    """Something outside this server changes the history (and adds ``new`` plays)."""
    fake_trakt.plays += new
    fake_trakt.activity = "2026-11-20T22:00:00.000Z"


def titles(result: dict[str, Any]) -> list[str]:
    return [item["title"] for item in ok(result)["items"]]


def dates(result: dict[str, Any]) -> list[str]:
    return [item["watched_at"] for item in ok(result)["items"]]


# -- syncing with Trakt -------------------------------------------------------


@pytest.mark.usefixtures("long_history")
async def test_a_history_of_several_pages_is_read_to_the_end(mcp: McpSession) -> None:
    assert dates(await mcp.call("get_history", offset=601)) == ["2020-01-01T20:00:00.000Z"]


async def test_a_second_read_within_a_minute_sends_nothing(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    sent = len(fake_trakt.requests)
    clock.now += 58
    ok(await mcp.call("get_history"))
    assert len(fake_trakt.requests) == sent


async def test_an_unchanged_history_costs_one_request(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    fake_trakt.requests.clear()
    clock.now += 60
    ok(await mcp.call("get_history"))
    assert [r.url.path for r in fake_trakt.requests] == ["/sync/last_activities"]


async def test_a_new_play_shows_up_after_a_minute(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    change(fake_trakt, movie_play(5000, 2, "2026-11-20T22:00:00.000Z"))
    clock.now += 60
    assert titles(await mcp.call("get_history")) == ["Dune", "Severance", "Arrival"]


@pytest.mark.usefixtures("long_history")
async def test_a_new_play_does_not_fetch_the_whole_history_again(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    change(fake_trakt, movie_play(5000, 2, "2026-11-20T22:00:00.000Z"))
    fake_trakt.requests.clear()
    clock.now += 60
    assert ok(await mcp.call("get_history"))["total"] == 603
    assert [r.url.path for r in fake_trakt.requests].count("/sync/history") == 1


@pytest.mark.usefixtures("long_history")
async def test_more_new_plays_than_fit_on_a_page_all_arrive(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    change(fake_trakt, *hourly_plays(300, datetime(2026, 11, 7, tzinfo=UTC), first_id=5000))
    clock.now += 60
    assert ok(await mcp.call("get_history"))["total"] == 902


@pytest.mark.usefixtures("long_history")
async def test_a_play_deleted_on_trakt_disappears(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    fake_trakt.plays = [play for play in fake_trakt.plays if play["id"] != 1000]
    change(fake_trakt)
    clock.now += 60
    assert dates(await mcp.call("get_history", offset=600)) == ["2020-01-01T21:00:00.000Z"]


@pytest.mark.usefixtures("long_history")
async def test_a_backdated_play_shows_up(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    change(fake_trakt, movie_play(5000, 2, "2019-05-05T19:00:00.000Z"))
    clock.now += 60
    assert titles(await mcp.call("get_history", offset=602)) == ["Dune"]


async def test_a_change_trakt_does_not_report_shows_up_within_a_day(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    fake_trakt.plays = [play for play in fake_trakt.plays if play["type"] != "movie"]
    clock.now += DAY
    assert titles(await mcp.call("get_history")) == ["Severance"]


async def test_new_plays_show_up_after_the_clock_was_set_back(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    change(fake_trakt, movie_play(5000, 2, "2026-11-20T22:00:00.000Z"))
    clock.now -= DAY
    assert "Dune" in titles(await mcp.call("get_history"))


@pytest.mark.usefixtures("long_history")
async def test_a_play_removed_between_two_pages_does_not_corrupt_the_copy(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    """Every later play moves up a page: one would be missed, and the removed one kept."""
    first_page = fake_trakt.delay("/sync/history")
    read = asyncio.create_task(mcp.call("get_history", type="movies"))
    await first_page.decided.wait()
    fake_trakt.plays = [play for play in fake_trakt.plays if play["type"] != "episode"]
    first_page.arrive.set()
    assert ok(await read)["total"] == 601


async def test_a_page_of_malformed_plays_does_not_block_the_others(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    fake_trakt.plays = [
        *hourly_plays(250, datetime(2026, 1, 1, tzinfo=UTC), first_id=1000),
        *malformed_plays(250, "2025-01-01T20:00:00.000Z"),
        movie_play(1, 2, "2024-01-01T20:00:00.000Z"),
    ]
    assert titles(await mcp.call("get_history", offset=250)) == ["Dune"]


# -- Trakt failing ------------------------------------------------------------


@pytest.mark.parametrize("status", [429, 503])
async def test_the_existing_copy_is_served_with_its_age_when_trakt_fails(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock, status: int
) -> None:
    before = ok(await mcp.call("get_history"))
    clock.now += 3 * 3600
    fake_trakt.fail_next = status
    assert ok(await mcp.call("get_history")) == before


async def test_a_wholly_malformed_history_does_not_replace_the_copy(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    before = ok(await mcp.call("get_history"))
    fake_trakt.plays = malformed_plays(3, "2026-11-01T20:00:00.000Z")
    clock.now += DAY
    assert ok(await mcp.call("get_history")) == before


async def test_a_wholly_malformed_history_is_not_reported_as_empty(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    fake_trakt.plays = malformed_plays(3, "2026-11-01T20:00:00.000Z")
    assert "unexpected format" in error_text(await mcp.call("get_history"))


@pytest.mark.parametrize(
    ("status", "message"), [(429, "Retry after 30 seconds"), (503, "temporarily unavailable")]
)
async def test_without_a_copy_a_failure_is_an_error(
    mcp: McpSession, fake_trakt: FakeTrakt, status: int, message: str
) -> None:
    fake_trakt.fail_next = status
    assert message in error_text(await mcp.call("get_history"))


@pytest.mark.usefixtures("long_history")
async def test_a_first_sync_that_breaks_off_is_not_passed_off_as_complete(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    fake_trakt.fail_history_page = 2
    assert "temporarily unavailable" in error_text(await mcp.call("get_history"))


@pytest.mark.usefixtures("long_history")
async def test_an_update_that_breaks_off_is_completed_by_the_next_read(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    change(fake_trakt, *hourly_plays(300, datetime(2026, 11, 7, tzinfo=UTC), first_id=5000))
    clock.now += 60
    fake_trakt.fail_history_page = 2
    await mcp.call("get_history")
    assert ok(await mcp.call("get_history"))["total"] == 902


# -- our own changes ----------------------------------------------------------


async def test_a_movie_marked_as_watched_is_in_the_next_read(mcp: McpSession) -> None:
    await mcp.call("get_history")
    ok(await mcp.call("mark_watched", movie_trakt_ids=[2]))
    assert titles(await mcp.call("get_history")) == ["Dune", "Severance", "Arrival"]


async def test_an_unmarked_movie_is_gone_from_the_next_read(mcp: McpSession) -> None:
    await mcp.call("get_history")
    ok(await mcp.call("unmark_watched", movie_trakt_ids=[1]))
    assert titles(await mcp.call("get_history")) == ["Severance"]


@pytest.mark.usefixtures("long_history")
async def test_a_movie_moved_to_another_old_date_shows_the_new_date(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    """The totals stay equal and neither play is among the newest."""
    fake_trakt.plays.append(movie_play(900, 2, "2019-05-05T19:00:00.000Z"))
    await mcp.call("get_history")
    ok(await mcp.call("unmark_watched", movie_trakt_ids=[2]))
    ok(await mcp.call("mark_watched", movie_trakt_ids=[2], watched_at="2018-05-05T19:00:00Z"))
    assert dates(await mcp.call("get_history", title="Dune")) == ["2018-05-05T19:00:00.000Z"]


async def test_a_write_during_a_sync_is_in_the_next_read(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    plays_before_the_write = fake_trakt.delay("/sync/history")
    first = asyncio.create_task(mcp.call("get_history"))
    await plays_before_the_write.decided.wait()
    ok(await mcp.call("mark_watched", movie_trakt_ids=[2]))
    second = asyncio.create_task(mcp.call("get_history"))
    await asyncio.wait({second}, timeout=0.1)  # it joins the sync that is still running
    plays_before_the_write.arrive.set()
    await first
    assert "Dune" in titles(await second)


async def test_after_an_unconfirmed_write_the_old_copy_is_not_served(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    """It would look as if the write had failed, and invite a duplicate."""
    await mcp.call("get_history")
    fake_trakt.down = True
    error_text(await mcp.call("mark_watched", movie_trakt_ids=[2]))
    assert "temporarily unavailable" in error_text(await mcp.call("get_history"))


# -- get_history --------------------------------------------------------------


@pytest.fixture
def three_plays(fake_trakt: FakeTrakt) -> None:
    fake_trakt.plays = [
        episode_play(3, 3, "2026-11-06T21:10:00.000Z"),
        movie_play(2, 1, "2026-11-01T20:00:00.000Z"),
        movie_play(1, 2, "2025-05-05T19:00:00.000Z"),
    ]


@pytest.mark.usefixtures("three_plays")
@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"title": "sever"}, ["Severance"]),
        ({"title": "R"}, ["Severance", "Arrival"]),
        # 21:00 at +01:00 is exactly when Arrival was watched: "at or after", "before".
        ({"since": "2026-11-01T21:00:00+01:00"}, ["Severance", "Arrival"]),
        ({"until": "2026-11-01T21:00:00+01:00"}, ["Dune"]),
        ({"since": "2026-01-01T00:00:00Z", "until": "2026-11-06T00:00:00Z"}, ["Arrival"]),
        ({"limit": 1, "offset": 1}, ["Arrival"]),
    ],
)
async def test_history_filters(
    mcp: McpSession, filters: dict[str, Any], expected: list[str]
) -> None:
    assert titles(await mcp.call("get_history", **filters)) == expected


@pytest.mark.usefixtures("three_plays")
async def test_the_total_counts_every_match_not_just_the_returned_ones(mcp: McpSession) -> None:
    assert ok(await mcp.call("get_history", type="movies", limit=1))["total"] == 2


async def test_a_play_without_a_date_has_no_watched_at(mcp: McpSession) -> None:
    ok(await mcp.call("mark_watched", movie_trakt_ids=[2], watched_at="unknown"))
    assert dates(await mcp.call("get_history", title="Dune")) == [None]


# -- get_watched_titles -------------------------------------------------------


@pytest.fixture
def rewatched(fake_trakt: FakeTrakt) -> None:
    fake_trakt.plays = [
        episode_play(4, 4, "2026-11-07T21:10:00.000Z"),
        episode_play(3, 3, "2026-11-06T21:10:00.000Z"),
        movie_play(2, 1, "2026-11-01T20:00:00.000Z"),
        movie_play(1, 2, "1970-01-01T00:00:00.000Z"),
    ]


@pytest.mark.usefixtures("rewatched")
async def test_each_watched_title_is_listed_once_most_recent_first(mcp: McpSession) -> None:
    items = ok(await mcp.call("get_watched_titles"))["items"]
    assert [(i["type"], i["title"], i["plays"], i["last_watched_at"]) for i in items] == [
        ("show", "Severance", 2, "2026-11-07T21:10:00.000Z"),
        ("movie", "Arrival", 1, "2026-11-01T20:00:00.000Z"),
        ("movie", "Dune", 1, None),
    ]


@pytest.mark.usefixtures("rewatched")
async def test_watched_titles_by_type_and_page(mcp: McpSession) -> None:
    result = await mcp.call("get_watched_titles", type="movie", limit=1, offset=1)
    assert (titles(result), ok(result)["total"]) == (["Dune"], 2)


# -- check_watched and get_recommendations ------------------------------------


async def test_check_watched_separates_watched_from_unwatched(mcp: McpSession) -> None:
    movie_with_a_watched_shows_id = {"type": "movie", "trakt_id": 10}
    items = [ARRIVAL, DUNE, SEVERANCE, movie_with_a_watched_shows_id]
    assert ok(await mcp.call("check_watched", items=items)) == {
        "watched": [ARRIVAL, SEVERANCE],
        "not_watched": [DUNE, movie_with_a_watched_shows_id],
    }


@pytest.mark.parametrize(("media", "expected"), [("movie", ["Dune"]), ("show", [])])
async def test_recommendations_leave_out_watched_titles(
    mcp: McpSession, media: str, expected: list[str]
) -> None:
    # Trakt suggests the watched Arrival first; it must not use up the limit.
    found = ok(await mcp.call("get_recommendations", type=media, limit=1))["results"]
    assert [i["title"] for i in found] == expected


# -- changes of old plays, and changes that did not happen ---------------------


async def test_a_play_with_a_corrected_date_shows_the_new_date(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    await mcp.call("get_history")
    fake_trakt.plays = [p for p in fake_trakt.plays if p["id"] != 1]
    change(fake_trakt, movie_play(1, 1, "2026-11-20T22:00:00.000Z"))
    clock.now += 60
    result = await mcp.call("get_history", type="movies")
    assert dates(result) == ["2026-11-20T22:00:00.000Z"]


async def test_history_stays_readable_after_a_change_refused_by_the_rate_limit(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    await mcp.call("get_history")
    fake_trakt.fail_next = 429
    error_text(await mcp.call("mark_watched", movie_trakt_ids=[2]))
    assert titles(await mcp.call("get_history")) == ["Severance", "Arrival"]


async def test_until_leaves_out_plays_without_a_date(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    fake_trakt.plays.append(movie_play(3, 2, "1970-01-01T00:00:00.000Z"))
    result = await mcp.call("get_history", until="2026-11-02T00:00:00Z")
    assert titles(result) == ["Arrival"]


async def test_title_filter_ignores_case_beyond_ascii(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    play = movie_play(3, 2, "2026-11-02T00:00:00.000Z")
    fake_trakt.plays.append({**play, "movie": {**play["movie"], "title": "Élite"}})
    assert titles(await mcp.call("get_history", title="élite")) == ["Élite"]
