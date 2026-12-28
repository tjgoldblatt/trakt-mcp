"""Personal lists through the real MCP endpoint, against the fake Trakt."""

from typing import Any

import pytest

from tests.conftest import McpSession, error_text, ok
from tests.fake_trakt import FakeTrakt

WATCHED = {"type": "movie", "trakt_id": 1}  # Arrival is in the fake's history
UNWATCHED = {"type": "movie", "trakt_id": 2}  # Dune


async def new_list(mcp: McpSession) -> int:
    created = ok(await mcp.call("create_list", name="Weekend", description="For Saturday"))
    return int(created["list_id"])


async def titles_on(mcp: McpSession, list_id: int) -> list[str]:
    return [i["title"] for i in ok(await mcp.call("get_list_items", list_id=list_id))["items"]]


async def test_a_new_list_is_private_and_empty(mcp: McpSession) -> None:
    list_id = await new_list(mcp)
    assert ok(await mcp.call("get_lists"))["lists"] == [
        {
            "list_id": list_id,
            "name": "Weekend",
            "privacy": "private",
            "item_count": 0,
            "description": "For Saturday",
        }
    ]


async def test_updating_a_list_leaves_omitted_fields_alone(mcp: McpSession) -> None:
    list_id = await new_list(mcp)
    ok(await mcp.call("update_list", list_id=list_id, name="Sunday"))
    [updated] = ok(await mcp.call("get_lists"))["lists"]
    assert (updated["name"], updated["description"], updated["privacy"]) == (
        "Sunday",
        "For Saturday",
        "private",
    )


async def test_an_update_without_changes_is_refused(mcp: McpSession) -> None:
    list_id = await new_list(mcp)
    assert "Pass a name" in error_text(await mcp.call("update_list", list_id=list_id))


@pytest.mark.parametrize(
    ("skip_watched", "expected"), [(True, ["Dune"]), (False, ["Arrival", "Dune"])]
)
async def test_skip_watched_decides_whether_watched_titles_are_added(
    mcp: McpSession, skip_watched: bool, expected: list[str]
) -> None:
    list_id = await new_list(mcp)
    items = [WATCHED, UNWATCHED]
    ok(await mcp.call("add_to_list", list_id=list_id, items=items, skip_watched=skip_watched))
    assert await titles_on(mcp, list_id) == expected


@pytest.mark.parametrize(
    ("items", "changed"), [([WATCHED, UNWATCHED], 1), ([WATCHED], 0)], ids=["some", "all"]
)
async def test_skipped_titles_are_reported(
    mcp: McpSession, items: list[dict[str, Any]], changed: int
) -> None:
    list_id = await new_list(mcp)
    result = ok(await mcp.call("add_to_list", list_id=list_id, items=items, skip_watched=True))
    assert result == {
        "changed": changed,
        "already_present": 0,
        "not_found": [],
        "skipped_watched": [WATCHED],
    }


async def test_removed_titles_are_gone_from_the_list(mcp: McpSession) -> None:
    list_id = await new_list(mcp)
    items = [WATCHED, UNWATCHED]
    await mcp.call("add_to_list", list_id=list_id, items=items, skip_watched=False)
    ok(await mcp.call("remove_from_list", list_id=list_id, items=[WATCHED]))
    assert await titles_on(mcp, list_id) == ["Dune"]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("get_list_items", {}),
        ("update_list", {"name": "Sunday"}),
        ("add_to_list", {"items": [UNWATCHED], "skip_watched": True}),
        ("remove_from_list", {"items": [UNWATCHED]}),
    ],
)
async def test_an_unknown_list_is_an_error(
    mcp: McpSession, tool: str, arguments: dict[str, Any]
) -> None:
    assert "get_lists" in error_text(await mcp.call(tool, list_id=999, **arguments))


async def test_a_full_list_says_that_nothing_was_added(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    fake_trakt.list_limit = 1
    list_id = await new_list(mcp)
    items = [WATCHED, UNWATCHED]
    text = error_text(
        await mcp.call("add_to_list", list_id=list_id, items=items, skip_watched=False)
    )
    assert "account limit for lists is reached; nothing was changed" in text


async def test_a_list_longer_than_a_page_is_complete(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    list_id = await new_list(mcp)
    fake_trakt.lists[list_id]["items"] = [("movie", 1)] * 299 + [("show", 10)]
    result = ok(await mcp.call("get_list_items", list_id=list_id, offset=299))
    assert ([i["title"] for i in result["items"]], result["total"]) == (["Severance"], 300)
