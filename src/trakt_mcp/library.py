"""A local copy of one user's watch history, kept in step with Trakt.

A sync first asks Trakt whether anything changed (one small request). If so it
fetches the newest plays and compares totals; a mismatch means plays were
deleted or backdated, and the whole history is fetched again. The same full
fetch runs once a day regardless.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Iterator
from dataclasses import asdict, dataclass

from trakt_mcp.storage import Play, Store
from trakt_mcp.trakt.errors import TraktAuthError, TraktError, TraktRateLimitError
from trakt_mcp.trakt.gate import Sleep
from trakt_mcp.trakt.service import TraktService

logger = logging.getLogger(__name__)

PAGE_PAUSE_SECONDS = 1.0
FULL_SYNC_SECONDS = 24 * 3600
FRESH_SECONDS = 60
MAX_FULL_ATTEMPTS = 3
# Tool calls through a tunnel or proxy have a deadline; the sync itself goes on.
MAX_WAIT_SECONDS = 45


@dataclass(frozen=True, slots=True)
class SyncState:
    activity: str
    full_at: int
    checked_at: int
    # Trakt's total minus the plays we could store: unknown shapes, or Trakt miscounting.
    unreadable: int


class Library:
    def __init__(self, store: Store, service: TraktService, subject: str, sleep: Sleep) -> None:
        self._store = store
        self._service = service
        self._subject = subject
        self._sleep = sleep
        self._setting = f"library:{subject}"
        self._task: asyncio.Task[None] | None = None
        self._error: TraktError | None = None
        # Our own writes so far, the last one that touched old plays, and how many the
        # copy is known to include (None: not compared with Trakt since the start).
        self._writes = 0
        self._last_rewrite = 0
        self._synced_writes: int | None = None

    @contextlib.contextmanager
    def writing(self, *, old_plays: bool) -> Iterator[None]:
        """Wrap a change to the history: no later read returns a copy from before it.

        ``old_plays``: it may remove or re-date plays, which totals do not reveal.
        """
        try:
            yield
        except TraktRateLimitError:
            raise  # Trakt refused it, so nothing changed.
        except BaseException:
            self._wrote(old_plays)  # It may have been saved all the same.
            raise
        self._wrote(old_plays)

    def _wrote(self, old_plays: bool) -> None:
        self._writes += 1
        if old_plays:
            self._last_rewrite = self._writes

    async def refresh(self) -> SyncState:
        """Bring the copy up to date and return its state.

        If Trakt is unreachable or rate limiting, the existing copy is good
        enough (its age is reported), unless it misses a change we made: that
        would look as if the change had failed and invite a duplicate.
        """
        wanted = self._writes
        state = await self._state()
        if state and self._synced_writes == wanted and not self._is_stale(state):
            return state
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._sync_and_record())
        await asyncio.wait({self._task}, timeout=MAX_WAIT_SECONDS)
        error = self._error if self._task.done() else None
        if isinstance(error, TraktAuthError):
            raise error
        state = await self._state()
        if state is None or (self._synced_writes or 0) < wanted:
            raise error or TraktError("The watch history is still loading. Try again in a minute.")
        return state

    async def close(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            await asyncio.wait({self._task})

    async def _sync_and_record(self) -> None:
        self._error = None
        try:
            while self._synced_writes != (writes := self._writes) or self._is_stale(
                await self._state()
            ):
                await self._sync(writes)
                self._synced_writes = writes
        except TraktError as exc:
            logger.warning("History sync postponed: %s", exc)
            self._error = exc.with_traceback(None)  # It would keep every fetched play.
        except Exception:
            logger.exception("History sync failed")
            self._error = TraktError("The watch history could not be loaded; see the server log.")

    def _is_stale(self, state: SyncState | None) -> bool:
        # A negative age means the clock was set back.
        return state is None or not 0 <= self._store.now() - state.checked_at < FRESH_SECONDS

    async def _sync(self, writes: int) -> None:
        state = await self._state()
        now = self._store.now()
        # Read before the history: a change in between shows up as new activity next time.
        activity = await self._service.watch_activity()
        # Trakt may not report a removal as activity, so our own writes skip that check.
        unchanged = state and activity == state.activity and writes == self._synced_writes
        rewritten = self._last_rewrite > (self._synced_writes or 0)
        if (
            state
            and not rewritten
            and 0 <= now - state.full_at < FULL_SYNC_SECONDS
            and (unchanged or await self._fetch_recent(state.unreadable))
        ):
            unreadable, full_at = state.unreadable, state.full_at
        else:
            unreadable, full_at = await self._fetch_all(), now
        await self._save(SyncState(activity, full_at, now, unreadable))

    async def _fetch_all(self) -> int:
        """Replace the copy; returns Trakt's total minus the plays we could store."""
        for _ in range(MAX_FULL_ATTEMPTS):
            plays: dict[int, Play] = {}
            first = await self._service.history_page(1)
            plays.update((play.id, play) for play in first.items)
            for page in range(2, first.page_count + 1):
                await self._sleep(PAGE_PAUSE_SECONDS)
                result = await self._service.history_page(page)
                plays.update((play.id, play) for play in result.items)
            # A change in between shifts plays from page to page. Totals are only
            # comparable between requests for the same page: the last one counts differently.
            if first.page_count > 1 and await self._service.history_page(1) != first:
                continue
            if first.total and not plays:
                raise TraktError("Trakt returned a response in an unexpected format.")
            await self._store.replace_plays(self._subject, list(plays.values()))
            logger.info("Fetched the whole history: %d plays", len(plays))
            return first.total - len(plays)
        raise TraktError("The watch history kept changing while it was read. Try again later.")

    async def _fetch_recent(self, unreadable: int) -> bool:
        """Add the newest plays; False if the totals show that this was not enough."""
        first = result = await self._service.history_page(1)
        page = 1
        while await self._store.add_plays(self._subject, result.items) == len(result.items):
            if page >= first.page_count:
                break
            page += 1
            await self._sleep(PAGE_PAUSE_SECONDS)
            result = await self._service.history_page(page)
        return await self._store.count_plays(self._subject) + unreadable == first.total

    async def _state(self) -> SyncState | None:
        raw = await self._store.get_setting(self._setting)
        return SyncState(**json.loads(raw)) if raw else None

    async def _save(self, state: SyncState) -> None:
        await self._store.set_setting(self._setting, json.dumps(asdict(state)))
