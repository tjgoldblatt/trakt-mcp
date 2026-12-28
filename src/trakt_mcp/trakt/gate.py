"""One shared gate for every request to Trakt.

Trakt allows 500 GETs per 5 minutes and one write per second per user, and its
edge blocks an IP address that keeps knocking after a 429. The gate stays below
the first two and turns a 429 into a pause that survives a restart: until it is
over, calls fail locally instead of reaching Trakt.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections import deque
from collections.abc import Awaitable, Callable

from trakt_mcp.storage import Store
from trakt_mcp.trakt.errors import TraktRateLimitError

READ_WINDOW_SECONDS = 300
MAX_READS_PER_WINDOW = 400
WRITE_INTERVAL_SECONDS = 1.1
FIRST_PAUSE_SECONDS = 60
MAX_PAUSE_SECONDS = 3600

#: Setting with [when the pause began, its seconds].
_PAUSE = "trakt_pause"
_jitter = random.SystemRandom()

Sleep = Callable[[float], Awaitable[None]]


class RateGate:
    def __init__(self, store: Store, sleep: Sleep) -> None:
        self._store = store
        self._sleep = sleep
        self._reads: deque[float] = deque()
        self._last_write = -math.inf
        self._write_lock = asyncio.Lock()
        self._unexplained = 0

    async def enter(self, method: str) -> None:
        """Wait for a turn, or raise :class:`TraktRateLimitError` while paused."""
        await self.check()
        if method == "GET":
            self._count_read()
            return
        async with self._write_lock:
            wait = self._last_write + WRITE_INTERVAL_SECONDS - self._store.time()
            wait = min(wait, WRITE_INTERVAL_SECONDS)  # The clock may have been set back.
            if wait > 0:
                await self._sleep(wait)
                await self.check()
            self._last_write = self._store.time()

    async def check(self) -> None:
        remaining = await self._remaining()
        if remaining > 0:
            raise _limited(remaining)

    async def pause(self, retry_after: int | None) -> int:
        """Record a 429; returns the seconds to wait."""
        if retry_after is None:
            backoff = min(FIRST_PAUSE_SECONDS * 2**self._unexplained, MAX_PAUSE_SECONDS)
            self._unexplained += 1
            retry_after = math.ceil(backoff * _jitter.uniform(1, 1.25))
        seconds = max(await self._remaining(), retry_after)
        await self._store.set_setting(_PAUSE, json.dumps([self._store.time(), seconds]))
        return math.ceil(seconds)

    async def _remaining(self) -> float:
        since, seconds = json.loads(await self._store.get_setting(_PAUSE) or "[0, 0]")
        elapsed = self._store.time() - since
        # Negative if the clock was set back: then wait the whole pause at most.
        return float(seconds - max(elapsed, 0))

    def succeeded(self) -> None:
        self._unexplained = 0

    def _count_read(self) -> None:
        now = self._store.time()
        while self._reads and not 0 <= now - self._reads[0] < READ_WINDOW_SECONDS:
            self._reads.popleft()
        if len(self._reads) >= MAX_READS_PER_WINDOW:
            raise _limited(self._reads[0] + READ_WINDOW_SECONDS - now)
        self._reads.append(now)


def _limited(seconds: float) -> TraktRateLimitError:
    return TraktRateLimitError("Trakt rate limit reached.", retry_after=max(1, math.ceil(seconds)))
