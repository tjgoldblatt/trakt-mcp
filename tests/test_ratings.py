"""Ratings through the real MCP endpoint, against the fake Trakt."""

import json
from typing import Any

import pytest

from tests.conftest import McpSession, error_text, ok
from tests.fake_trakt import FakeTrakt

ARRIVAL = {"type": "movie", "trakt_id": 1}
DUNE = {"type": "movie", "trakt_id": 2}
SEVERANCE = {"type": "show", "trakt_id": 10}
UNKNOWN = {"type": "movie", "trakt_id": 999}
WHEN = "2020-05-01T10:00:00.000Z"


def rated(trakt_id: int, *, kind: str = "movie", rated_at: str = WHEN) -> dict[str, Any]:
    media = {"title": f"Title {trakt_id}", "year": 2000, "ids": {"trakt": trakt_id}}
    return {"rated_at": rated_at, "rating": 7, "type": kind, kind: media}


async def saved_ratings(mcp: McpSession) -> dict[str, int]:
    return {i["title"]: i["rating"] for i in ok(await mcp.call("get_ratings"))["items"]}


async def test_a_rating_can_be_read_back(mcp: McpSession) -> None:
    ok(await mcp.call("set_ratings", items=[{**ARRIVAL, "rating": 9, "rated_at": WHEN}]))
    assert ok(await mcp.call("get_ratings")) == {
        "items": [
            {
                "type": "movie",
                "title": "Arrival",
                "year": 2016,
                "trakt_id": 1,
                "rating": 9,
                "rated_at": WHEN,
            }
        ],
        "total": 1,
        "unreadable": 0,
    }


async def test_ratings_can_be_limited_to_one_type(mcp: McpSession, fake_trakt: FakeTrakt) -> None:
    fake_trakt.ratings = [rated(1), rated(1, kind="show")]
    [show] = ok(await mcp.call("get_ratings", type="show"))["items"]
    assert show["type"] == "show"


@pytest.mark.parametrize("paging", ["headers", "no headers", "ignored"])
async def test_every_rating_can_be_paged_through(
    mcp: McpSession, fake_trakt: FakeTrakt, paging: Any
) -> None:
    fake_trakt.ratings_paging = paging
    fake_trakt.ratings = [rated(n) for n in range(1, 601)] + [rated(5, kind="show")]
    seen = []
    for offset in (0, 250, 500):
        result = ok(await mcp.call("get_ratings", limit=250, offset=offset))
        assert result["total"] == 601
        seen += [(i["type"], i["trakt_id"]) for i in result["items"]]
        fake_trakt.ratings.reverse()  # Trakt promises no order for equal times
    assert sorted(seen) == [("movie", n) for n in range(1, 601)] + [("show", 5)]


async def test_the_latest_rating_comes_first(mcp: McpSession, fake_trakt: FakeTrakt) -> None:
    fake_trakt.ratings = [rated(1), rated(2, kind="show", rated_at="2024-01-01T00:00:00.000Z")]
    assert [i["trakt_id"] for i in ok(await mcp.call("get_ratings"))["items"]] == [2, 1]


async def test_unreadable_ratings_are_counted(mcp: McpSession, fake_trakt: FakeTrakt) -> None:
    fake_trakt.ratings = [rated(1), {"type": "movie", "rating": 5, "movie": None}]
    result = ok(await mcp.call("get_ratings"))
    assert (result["total"], result["unreadable"]) == (1, 1)


async def test_a_batch_saves_and_removes_and_reports_unknown_ids(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    ok(await mcp.call("set_ratings", items=[{**ARRIVAL, "rating": 3}, {**DUNE, "rating": 4}]))
    items = [
        {**ARRIVAL, "rating": 8},
        {**SEVERANCE, "rating": 10},
        {**DUNE, "rating": None},
        {**UNKNOWN, "rating": 5},
    ]
    assert ok(await mcp.call("set_ratings", items=items)) == {
        "saved": 2,
        "removed": 1,
        "not_found": [UNKNOWN],
        "unconfirmed": [],
        "retry_after_seconds": None,
    }
    assert await saved_ratings(mcp) == {"Arrival": 8, "Severance": 10}


async def test_rated_at_is_sent_in_utc_and_only_when_given(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    items = [
        {**ARRIVAL, "rating": 8, "rated_at": "2020-05-01T12:00:00+02:00"},
        {**SEVERANCE, "rating": 9},
    ]
    ok(await mcp.call("set_ratings", items=items))
    assert json.loads(fake_trakt.requests[-1].content) == {
        "movies": [{"ids": {"trakt": 1}, "rating": 8, "rated_at": WHEN}],
        "shows": [{"ids": {"trakt": 10}, "rating": 9}],
    }


@pytest.mark.parametrize(("status", "retry_after"), [(429, 7), (503, None), (403, None)])
async def test_a_failed_removal_does_not_hide_what_was_saved(
    mcp: McpSession, fake_trakt: FakeTrakt, status: int, retry_after: int | None
) -> None:
    fake_trakt.fail_rating_removal_with = status
    items = [{**ARRIVAL, "rating": 8}, {**DUNE, "rating": None}]
    assert ok(await mcp.call("set_ratings", items=items)) == {
        "saved": 1,
        "removed": 0,
        "not_found": [],
        "unconfirmed": [DUNE],
        "retry_after_seconds": retry_after,
    }


@pytest.mark.parametrize("rating", [8, None])
async def test_a_failure_before_any_change_is_an_error(
    mcp: McpSession, fake_trakt: FakeTrakt, rating: int | None
) -> None:
    fake_trakt.fail_next = 503
    text = error_text(await mcp.call("set_ratings", items=[{**ARRIVAL, "rating": rating}]))
    assert "did not confirm" in text


@pytest.mark.parametrize(
    "items",
    [
        [],
        [ARRIVAL],  # must not count as a removal
        [{**ARRIVAL, "rating": 0}],
        [{**ARRIVAL, "rating": 11}],
        [{**ARRIVAL, "rating": 7.5}],
        [{**ARRIVAL, "rating": 7}, {**ARRIVAL, "rating": None}],
        [{**ARRIVAL, "rating": None, "rated_at": WHEN}],
        [{**ARRIVAL, "rating": 7, "rated_at": "2020-05-01T10:00:00"}],
        [{**ARRIVAL, "rating": 7, "rated_at": "2999-01-01T00:00:00Z"}],
    ],
)
async def test_invalid_input_changes_nothing(
    mcp: McpSession, fake_trakt: FakeTrakt, items: list[Any]
) -> None:
    fake_trakt.ratings = [rated(1)]
    error_text(await mcp.call("set_ratings", items=items))
    assert fake_trakt.ratings == [rated(1)]
