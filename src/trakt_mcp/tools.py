"""The MCP tools. Kept deliberately small: what an assistant needs in a chat.

Each tool resolves the signed-in Trakt user from the request's access token,
delegates to :class:`~trakt_mcp.trakt.service.TraktService` and turns Trakt
errors into short, actionable messages for the model.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import AwareDatetime, BaseModel, Field, PositiveInt

from trakt_mcp.library import Library, SyncState
from trakt_mcp.models import (
    EpisodeRef,
    EpisodeSelector,
    History,
    HistoryChange,
    HistoryEntry,
    HistoryRemoval,
    ListAddition,
    ListChange,
    ListItems,
    MediaItem,
    MediaRef,
    MediaType,
    PersonalList,
    PersonalLists,
    PlaybackProgress,
    PlaybackRemoval,
    Privacy,
    RatingChange,
    Ratings,
    RatingSelector,
    SearchResult,
    SeasonSelector,
    ShowProgress,
    UpNext,
    WatchedCheck,
    WatchedItems,
    WatchedTitleEntry,
    WatchedTitles,
    Watchlist,
    WatchStats,
)
from trakt_mcp.storage import Play, PlayFilter, Store
from trakt_mcp.trakt.errors import (
    TraktAuthError,
    TraktError,
    TraktLimitError,
    TraktNotFoundError,
    TraktRateLimitError,
)
from trakt_mcp.trakt.service import TraktService, trakt_datetime

logger = logging.getLogger(__name__)

MAX_ITEMS_PER_CALL = 20
MAX_LIST_ITEMS_PER_CALL = 100

SERVER_INSTRUCTIONS = """\
Manage the user's Trakt account: watchlist, personal lists, ratings, watch history
and progress.

- To add or remove something, first call `search` and use the `trakt_id` of the
  matching result. If several results could match (remakes, same title in
  different years), ask the user which one they mean before changing anything.
- `mark_watched` adds plays to the history; Trakt does not deduplicate plays,
  so only call it when the user said they watched something. `unmark_watched`
  removes all plays of an item and cannot be undone: confirm first.
- "Continue watching" in players and apps is Trakt's paused playback
  (`get_playback`). A finished movie or episode can linger there after an old,
  aborted viewing; `remove_playback` clears it without touching the history.
- To recommend something, learn the user's taste from `get_ratings` and
  `get_watched_titles` and combine `get_recommendations` with your own ideas. Check
  your own ideas with `check_watched`; never recommend a watched title as new.
- To refresh a list, find it with `get_lists` and change its items. Do not create a
  second list with the same name: other apps show lists by ID.
- Answer the user in their own language; titles may be returned in English.
"""


@dataclass(frozen=True, slots=True)
class Account:
    """What the tools need to act for one signed-in user."""

    subject: str
    service: TraktService
    library: Library
    store: Store


CurrentAccount = Callable[[], Awaitable[Account]]


def register_tools(server: MCPServer, current: CurrentAccount) -> None:  # noqa: PLR0915 - a flat list of tool declarations
    """Register all tools on ``server``; ``current()`` is the account of this request."""

    async def current_service() -> TraktService:
        return (await current()).service

    def trakt_errors[**P, R](fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            # Arguments are Trakt IDs, titles and dates - no secrets - and make it
            # possible to see what an assistant actually asked for.
            logger.info("tool %s %s", fn.__name__, _summarise(kwargs))
            try:
                return await fn(*args, **kwargs)
            except TraktError as exc:
                raise ToolError(await _describe(exc, fn.__name__, current_service)) from exc

        return wrapper

    read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=True)

    @server.tool(title="Search movies and shows", annotations=read_only)
    @trakt_errors
    async def search(
        query: Annotated[str, Field(min_length=1, max_length=200, description="Title to find.")],
        type: Annotated[MediaType | None, Field(description="Limit to movies or shows.")] = None,
        year: Annotated[int | None, Field(ge=1870, le=2100)] = None,
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> SearchResult:
        """Find movies or shows on Trakt by title. Returns Trakt IDs for the other tools."""
        return await (await current_service()).search(query, type, year, limit)

    @server.tool(title="Get watchlist", annotations=read_only)
    @trakt_errors
    async def get_watchlist(
        type: Annotated[MediaType | None, Field(description="Only movies or only shows.")] = None,
        limit: Annotated[int, Field(ge=1, le=200)] = 50,
    ) -> Watchlist:
        """List the user's watchlist, newest first, with its size and the account's limit."""
        return await (await current_service()).watchlist(type, limit)

    @server.tool(
        title="Add to watchlist",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True
        ),
    )
    @trakt_errors
    async def add_to_watchlist(
        items: Annotated[list[MediaRef], Field(min_length=1, max_length=MAX_ITEMS_PER_CALL)],
    ) -> ListChange:
        """Add movies or shows (by Trakt ID from `search`) to the user's watchlist."""
        return await (await current_service()).add_to_watchlist(items)

    @server.tool(
        title="Remove from watchlist",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=True
        ),
    )
    @trakt_errors
    async def remove_from_watchlist(
        items: Annotated[list[MediaRef], Field(min_length=1, max_length=MAX_ITEMS_PER_CALL)],
    ) -> ListChange:
        """Remove movies or shows (by Trakt ID) from the user's watchlist."""
        return await (await current_service()).remove_from_watchlist(items)

    @server.tool(title="Show progress", annotations=read_only)
    @trakt_errors
    async def get_show_progress(
        show_trakt_id: Annotated[int, Field(gt=0, description="Trakt ID of the show.")],
    ) -> ShowProgress:
        """How many episodes of a show the user has watched, how many are left, and the
        next episode to watch - overall and per season."""
        return await (await current_service()).show_progress(show_trakt_id)

    @server.tool(title="Watch history", annotations=read_only)
    @trakt_errors
    async def get_history(  # noqa: PLR0917 - called by name over MCP
        type: Annotated[
            Literal["movies", "episodes"] | None,
            Field(description="Only movies or only episodes; default both."),
        ] = None,
        title: Annotated[
            str | None, Field(max_length=200, description="Part of the movie or show title.")
        ] = None,
        since: Annotated[AwareDatetime | None, Field(description="Watched at or after.")] = None,
        until: Annotated[AwareDatetime | None, Field(description="Watched before.")] = None,
        limit: Annotated[int, Field(ge=1, le=200)] = 10,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> History:
        """Every single viewing (movies and episodes), newest first, back to the first one.
        For questions like "what did I watch last?" or "when did I see ...?"."""
        account = await current()
        state = await account.library.refresh()
        only = PlayFilter(
            type=type.removesuffix("s") if type else None,
            title=title,
            since=trakt_datetime(since) if since else None,
            until=trakt_datetime(until) if until else None,
        )
        plays = await account.store.list_plays(account.subject, only, limit, offset)
        return History(
            items=[_history_entry(play) for play in plays],
            total=await account.store.count_plays(account.subject, only),
            synced_at=_synced_at(state),
        )

    @server.tool(title="Watched titles", annotations=read_only)
    @trakt_errors
    async def get_watched_titles(
        type: Annotated[MediaType | None, Field(description="Only movies or only shows.")] = None,
        limit: Annotated[int, Field(ge=1, le=500)] = 100,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> WatchedTitles:
        """Each movie or show the user has ever watched, once, most recently watched first.
        Use it to learn their taste."""
        account = await current()
        state = await account.library.refresh()
        titles = [
            WatchedTitleEntry(
                type=t.type,
                title=t.title,
                year=t.year,
                trakt_id=t.trakt_id,
                plays=t.plays,
                last_watched_at=t.last_watched_at,
            )
            for t in await account.store.watched_titles(account.subject)
            if type is None or t.type == type
        ]
        return WatchedTitles(
            items=titles[offset : offset + limit], total=len(titles), synced_at=_synced_at(state)
        )

    @server.tool(title="Check if watched", annotations=read_only)
    @trakt_errors
    async def check_watched(
        items: Annotated[list[MediaRef], Field(min_length=1, max_length=MAX_LIST_ITEMS_PER_CALL)],
    ) -> WatchedCheck:
        """Which of these movies or shows (by Trakt ID) the user has already watched."""
        watched, not_watched = _split_watched(items, await _watched_ids(await current()))
        return WatchedCheck(watched=watched, not_watched=not_watched)

    @server.tool(title="Recommendations", annotations=read_only)
    @trakt_errors
    async def get_recommendations(
        type: MediaType,
        ignore_watchlisted: Annotated[
            bool, Field(description="Leave out titles already on the watchlist.")
        ] = False,
        limit: Annotated[int, Field(ge=1, le=50)] = 20,
    ) -> SearchResult:
        """Movies or shows Trakt suggests from the user's history, never watched before."""
        account = await current()
        seen = await _watched_ids(account)
        found = await account.service.recommendations(type, ignore_watchlisted=ignore_watchlisted)
        _, unwatched = _split_watched(found, seen)
        return SearchResult(results=unwatched[:limit])

    @server.tool(title="Ratings", annotations=read_only)
    @trakt_errors
    async def get_ratings(
        type: Annotated[MediaType | None, Field(description="Only movies or only shows.")] = None,
        limit: Annotated[int, Field(ge=1, le=500)] = 100,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> Ratings:
        """The user's own ratings (1-10) of movies and whole shows."""
        return await (await current_service()).ratings(type, limit, offset)

    @server.tool(
        title="Set ratings",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=True
        ),
    )
    @trakt_errors
    async def set_ratings(
        items: Annotated[
            list[RatingSelector], Field(min_length=1, max_length=MAX_LIST_ITEMS_PER_CALL)
        ],
    ) -> RatingChange:
        """Rate movies or whole shows (by Trakt ID), replacing earlier ratings, or remove
        ratings. Only use ratings the user gave."""
        if len({(item.type, item.trakt_id) for item in items}) < len(items):
            raise ToolError("Pass each movie or show only once.")
        for item in items:
            if item.rated_at and item.rating is None:
                raise ToolError("rated_at does not apply when removing a rating.")
            if item.rated_at and item.rated_at > datetime.now(UTC):
                raise ToolError("rated_at lies in the future.")
        return await (await current_service()).set_ratings(items)

    @server.tool(title="Personal lists", annotations=read_only)
    @trakt_errors
    async def get_lists() -> PersonalLists:
        """The user's own lists with their `list_id` (the watchlist is separate)."""
        return await (await current_service()).lists()

    @server.tool(title="List items", annotations=read_only)
    @trakt_errors
    async def get_list_items(
        list_id: PositiveInt,
        limit: Annotated[int, Field(ge=1, le=250)] = 100,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> ListItems:
        """The movies and shows on one of the user's lists."""
        return await (await current_service()).list_items(list_id, limit, offset)

    @server.tool(
        title="Create list",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True
        ),
    )
    @trakt_errors
    async def create_list(
        name: Annotated[str, Field(min_length=1, max_length=100)],
        description: Annotated[str, Field(max_length=1000)] = "",
        privacy: Privacy = "private",
    ) -> PersonalList:
        """Create an empty list. Check `get_lists` first and reuse a list that fits."""
        return await (await current_service()).create_list(name, description, privacy)

    @server.tool(
        title="Update list",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True
        ),
    )
    @trakt_errors
    async def update_list(
        list_id: PositiveInt,
        name: Annotated[str | None, Field(min_length=1, max_length=100)] = None,
        description: Annotated[str | None, Field(max_length=1000)] = None,
        privacy: Privacy | None = None,
    ) -> PersonalList:
        """Rename a list or change its description or privacy; omitted fields stay."""
        fields = {"name": name, "description": description, "privacy": privacy}
        changes = {key: value for key, value in fields.items() if value is not None}
        if not changes:
            raise ToolError("Pass a name, description or privacy to change.")
        return await (await current_service()).update_list(list_id, changes)

    @server.tool(
        title="Add to list",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True
        ),
    )
    @trakt_errors
    async def add_to_list(
        list_id: PositiveInt,
        items: Annotated[list[MediaRef], Field(min_length=1, max_length=MAX_LIST_ITEMS_PER_CALL)],
        skip_watched: Annotated[
            bool, Field(description="Leave out watched titles. True for recommendation lists.")
        ],
    ) -> ListAddition:
        """Add movies or shows (by Trakt ID) to one of the user's lists."""
        account = await current()
        seen = await _watched_ids(account) if skip_watched else set()
        skipped, wanted = _split_watched(items, seen)
        if not wanted:
            return ListAddition(changed=0, skipped_watched=skipped)
        change = await account.service.add_to_list(list_id, wanted)
        return ListAddition(**change.model_dump(), skipped_watched=skipped)

    @server.tool(
        title="Remove from list",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=True
        ),
    )
    @trakt_errors
    async def remove_from_list(
        list_id: PositiveInt,
        items: Annotated[list[MediaRef], Field(min_length=1, max_length=MAX_LIST_ITEMS_PER_CALL)],
    ) -> ListChange:
        """Remove movies or shows (by Trakt ID) from one of the user's lists."""
        return await (await current_service()).remove_from_list(list_id, items)

    @server.tool(title="Up next", annotations=read_only)
    @trakt_errors
    async def get_up_next(
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> UpNext:
        """Shows the user is in the middle of (not finished or dropped), each with remaining
        episodes and the next episode to watch. Not a watch history - use `get_history`
        for what was watched recently."""
        return await (await current_service()).up_next(limit)

    @server.tool(title="Continue watching", annotations=read_only)
    @trakt_errors
    async def get_playback(
        type: Annotated[
            Literal["movies", "episodes"] | None,
            Field(description="Only movies or only episodes; default both."),
        ] = None,
        limit: Annotated[int, Field(ge=1, le=50)] = 20,
    ) -> PlaybackProgress:
        """Paused, unfinished playbacks with their progress - what players and apps show as
        "Continue watching". Returns the `playback_id` needed by `remove_playback`."""
        return await (await current_service()).playback(type, limit)

    @server.tool(
        title="Remove from continue watching",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=True
        ),
    )
    @trakt_errors
    async def remove_playback(
        playback_ids: Annotated[
            list[PositiveInt],
            Field(
                min_length=1,
                max_length=MAX_ITEMS_PER_CALL,
                description="`playback_id` values from `get_playback`.",
            ),
        ],
    ) -> PlaybackRemoval:
        """Remove paused playbacks from "Continue watching" (e.g. a movie that was already
        watched elsewhere). Only the saved resume position is deleted; the watch history
        and watchlist stay unchanged. Confirm with the user first; it cannot be undone."""
        return await (await current_service()).remove_playback(playback_ids)

    @server.tool(
        title="Mark as watched",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True
        ),
    )
    @trakt_errors
    async def mark_watched(
        movie_trakt_ids: Annotated[list[PositiveInt], Field(max_length=MAX_ITEMS_PER_CALL)] = [],  # noqa: B006
        episodes: Annotated[list[EpisodeSelector], Field(max_length=MAX_ITEMS_PER_CALL)] = [],  # noqa: B006
        seasons: Annotated[
            list[SeasonSelector],
            Field(max_length=MAX_ITEMS_PER_CALL, description="Whole seasons (all aired episodes)."),
        ] = [],  # noqa: B006
        show_trakt_ids: Annotated[
            list[PositiveInt],
            Field(max_length=MAX_ITEMS_PER_CALL, description="Whole shows (all aired episodes)."),
        ] = [],  # noqa: B006
        watched_at: Annotated[
            datetime | Literal["released", "unknown"] | None,
            Field(
                description="When it was watched. 'unknown' when the user does not know or "
                "says the date is unknown - never substitute a release date or guess one. An "
                "ISO 8601 time WITH timezone offset (e.g. 2026-11-07T20:00:00+01:00) only when "
                "the user gave a time. 'released' (each episode's air date; not for movies) "
                "only when the user asks for it. Omit for 'now'."
            ),
        ] = None,
    ) -> HistoryChange:
        """Record that the user watched movies, episodes, whole seasons or whole shows.
        Every call adds new plays (Trakt does not deduplicate), so only call it once per
        viewing, and confirm with the user before marking a whole season or show."""
        items = WatchedItems(
            movie_trakt_ids=movie_trakt_ids,
            episodes=episodes,
            seasons=seasons,
            show_trakt_ids=show_trakt_ids,
        )
        if items.is_empty():
            raise ToolError("Pass at least one movie, episode, season or show.")
        if watched_at == "released" and movie_trakt_ids:
            raise ToolError("'released' only works for episodes, seasons and shows.")
        if isinstance(watched_at, datetime):
            if watched_at.tzinfo is None:
                raise ToolError("Give watched_at with a timezone offset, e.g. +01:00.")
            if watched_at > datetime.now(UTC):
                raise ToolError("watched_at lies in the future.")
        account = await current()
        with account.library.writing(old_plays=isinstance(watched_at, datetime)):
            return await account.service.mark_watched(items, watched_at)

    @server.tool(
        title="Remove from watch history",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=True
        ),
    )
    @trakt_errors
    async def unmark_watched(
        movie_trakt_ids: Annotated[list[PositiveInt], Field(max_length=MAX_ITEMS_PER_CALL)] = [],  # noqa: B006
        episodes: Annotated[list[EpisodeSelector], Field(max_length=MAX_ITEMS_PER_CALL)] = [],  # noqa: B006
        seasons: Annotated[list[SeasonSelector], Field(max_length=MAX_ITEMS_PER_CALL)] = [],  # noqa: B006
        show_trakt_ids: Annotated[list[PositiveInt], Field(max_length=MAX_ITEMS_PER_CALL)] = [],  # noqa: B006
    ) -> HistoryRemoval:
        """Remove ALL plays of the given movies, episodes, seasons or shows from the
        watch history (e.g. to undo a wrong `mark_watched`). This cannot be undone:
        always confirm with the user first, especially for whole seasons or shows."""
        items = WatchedItems(
            movie_trakt_ids=movie_trakt_ids,
            episodes=episodes,
            seasons=seasons,
            show_trakt_ids=show_trakt_ids,
        )
        if items.is_empty():
            raise ToolError("Pass at least one movie, episode, season or show.")
        whole = set(show_trakt_ids)
        shows_with_parts = {s.show_trakt_id for s in seasons} | {e.show_trakt_id for e in episodes}
        if whole & shows_with_parts:
            raise ToolError(
                "A show was given both as a whole show and with seasons/episodes. Removing "
                "the whole show deletes its entire history; pass only what should be removed."
            )
        account = await current()
        with account.library.writing(old_plays=True):
            return await account.service.unmark_watched(items)

    @server.tool(title="Watch statistics", annotations=read_only)
    @trakt_errors
    async def get_stats() -> WatchStats:
        """Lifetime statistics: movies and episodes watched and total watch time."""
        return await (await current_service()).stats()


async def _watched_ids(account: Account) -> set[tuple[str, int]]:
    await account.library.refresh()
    return {(t.type, t.trakt_id) for t in await account.store.watched_titles(account.subject)}


def _history_entry(play: Play) -> HistoryEntry:
    episode = None
    if play.season is not None and play.number is not None:
        episode = EpisodeRef(season=play.season, number=play.number, title=play.episode_title)
    return HistoryEntry(
        watched_at=play.watched_at,
        type=play.type,
        title=play.title,
        year=play.year,
        trakt_id=play.trakt_id,
        episode=episode,
    )


def _synced_at(state: SyncState) -> str:
    return trakt_datetime(datetime.fromtimestamp(state.checked_at, UTC))


def _split_watched[T: (MediaRef, MediaItem)](
    items: list[T], seen: set[tuple[str, int]]
) -> tuple[list[T], list[T]]:
    """The watched and the unwatched ones of ``items``."""
    watched = [item for item in items if (item.type, item.trakt_id) in seen]
    return watched, [item for item in items if item not in watched]


def _summarise(arguments: dict[str, Any]) -> str:
    def plain(value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, list):
            return [plain(v) for v in value]
        if isinstance(value, datetime):
            return value.isoformat()
        return value

    return json.dumps({k: plain(v) for k, v in arguments.items()}, ensure_ascii=False)[:500]


async def _describe(
    exc: TraktError, tool: str, current_service: Callable[[], Awaitable[TraktService]]
) -> str:
    """Turn a Trakt error into a message the assistant can act on."""
    if isinstance(exc, TraktLimitError):
        if tool != "add_to_watchlist":
            return "The Trakt account limit is reached; nothing was changed."
        limit: Any = None
        try:
            limit = await (await current_service()).watchlist_limit()
        except TraktError:
            logger.debug("Could not fetch the watchlist limit", exc_info=True)
        size = f" of {limit} items" if limit else ""
        return (
            f"The Trakt watchlist is full (account limit{size} reached). Nothing was added. "
            "Ask the user to remove items, or check their Trakt VIP status."
        )
    if isinstance(exc, TraktRateLimitError):
        wait = f" Retry after {exc.retry_after} seconds." if exc.retry_after else ""
        return f"Trakt is rate limiting requests.{wait}"
    if isinstance(exc, TraktNotFoundError):
        return (
            "Trakt could not find that list. Use `get_lists` to get a valid list_id."
            if "list" in tool.split("_")
            else "Trakt could not find that item. Use `search` to get a valid trakt_id."
        )
    if isinstance(exc, TraktAuthError):
        return (
            str(exc)
            if "reconnect" in str(exc)
            else ("Trakt rejected the request. Ask the user to reconnect the Trakt connector.")
        )
    return str(exc)
