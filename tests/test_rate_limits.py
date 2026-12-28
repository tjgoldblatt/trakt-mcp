"""Staying inside Trakt's rate limits, and keeping the login while Trakt is failing."""

import asyncio
import re

import httpx
import pytest

from tests.conftest import Clock, McpSession, Tokens, error_text, login, new_app, ok, running
from tests.fake_trakt import FakeTrakt
from trakt_mcp.config import Settings

# https://github.com/trakt/api-help: 500 GETs per 5 minutes, one write per second.
READS_ALLOWED = 500
READ_WINDOW_SECONDS = 300
HOUR = 3600
MOVIE = [{"type": "movie", "trakt_id": 1}]


async def limit_without_retry_after(mcp: McpSession, fake_trakt: FakeTrakt) -> int:
    """Hit a 429 that does not say how long to wait; returns the wait we announce."""
    fake_trakt.fail_next, fake_trakt.retry_after = 429, None
    announced = re.search(r"Retry after (\d+) seconds", error_text(await mcp.call("get_stats")))
    assert announced
    return int(announced[1])


async def read_until_refused(mcp: McpSession) -> None:
    for _ in range(READS_ALLOWED + 1):
        last = await mcp.call("get_stats")
    assert "rate limiting" in error_text(last)


# -- after a 429 --------------------------------------------------------------


async def test_nothing_is_sent_until_retry_after_has_passed(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    fake_trakt.fail_next = 429  # Retry-After: 30
    await mcp.call("get_stats")
    sent = len(fake_trakt.requests)
    clock.now += 29
    error_text(await mcp.call("get_stats"))
    assert len(fake_trakt.requests) == sent


async def test_calls_work_again_once_retry_after_has_passed(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    fake_trakt.fail_next = 429
    await mcp.call("get_stats")
    clock.now += 30
    ok(await mcp.call("get_stats"))


async def test_the_pause_survives_a_restart(
    settings: Settings, mcp: McpSession, tokens: Tokens, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    fake_trakt.fail_next = 429
    await mcp.call("get_stats")
    restarted = new_app(settings, fake_trakt, clock)
    async with running(restarted, access_token=tokens.access_token) as session:
        assert "rate limiting" in error_text(await session.call("get_stats"))


async def test_a_shorter_retry_after_does_not_shorten_the_pause(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    fake_trakt.fail_next, fake_trakt.retry_after = 429, "5"
    short = fake_trakt.delay("/users/me/stats")
    first = asyncio.create_task(mcp.call("get_stats"))
    await short.decided.wait()
    fake_trakt.fail_next, fake_trakt.retry_after = 429, "60"
    await mcp.call("get_up_next")
    short.arrive.set()
    await first
    clock.now += 59
    assert "rate limiting" in error_text(await mcp.call("get_stats"))


async def test_repeated_429s_without_retry_after_wait_longer_each_time(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    waits = []
    for _ in range(3):
        waits.append(await limit_without_retry_after(mcp, fake_trakt))
        clock.now += waits[-1]
    assert waits[0] < waits[1] < waits[2]


async def test_a_success_resets_the_growing_wait(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    for _ in range(2):
        grown = await limit_without_retry_after(mcp, fake_trakt)
        clock.now += grown
    ok(await mcp.call("get_stats"))
    assert await limit_without_retry_after(mcp, fake_trakt) < grown


# -- before a 429 -------------------------------------------------------------


async def test_parallel_writes_are_sent_at_least_a_second_apart(
    mcp: McpSession, clock: Clock
) -> None:
    started = clock.now
    await asyncio.gather(*(mcp.call("add_to_watchlist", items=MOVIE) for _ in range(3)))
    assert clock.now - started >= 2


async def test_a_burst_of_reads_stays_within_trakts_limit(
    mcp: McpSession, fake_trakt: FakeTrakt
) -> None:
    await read_until_refused(mcp)
    assert sum(r.method == "GET" for r in fake_trakt.requests) <= READS_ALLOWED


async def test_reads_work_again_after_a_burst(mcp: McpSession, clock: Clock) -> None:
    await read_until_refused(mcp)
    clock.now += READ_WINDOW_SECONDS
    ok(await mcp.call("get_stats"))


# -- a clock that is set back -------------------------------------------------


async def test_a_clock_set_back_does_not_delay_the_next_write(
    mcp: McpSession, clock: Clock
) -> None:
    ok(await mcp.call("add_to_watchlist", items=MOVIE))
    clock.now -= HOUR
    set_back = clock.now
    ok(await mcp.call("add_to_watchlist", items=MOVIE))
    assert clock.now - set_back < 2


async def test_a_clock_set_back_does_not_block_reads(mcp: McpSession, clock: Clock) -> None:
    await read_until_refused(mcp)
    clock.now -= HOUR
    ok(await mcp.call("get_stats"))


# -- while renewing the Trakt token -------------------------------------------


@pytest.mark.parametrize("status", [429, 503])
async def test_a_failed_renewal_keeps_the_login(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock, status: int
) -> None:
    fake_trakt.access_tokens.clear()
    fake_trakt.fail_token_with = status
    error_text(await mcp.call("get_stats"))
    fake_trakt.fail_token_with = None
    clock.now += 120
    ok(await mcp.call("get_stats"))


async def test_a_dead_refresh_token_ends_the_login(mcp: McpSession, fake_trakt: FakeTrakt) -> None:
    fake_trakt.access_tokens.clear()
    fake_trakt.refresh_tokens.clear()  # Trakt answers invalid_grant
    error_text(await mcp.call("get_stats"))
    assert (await mcp.rpc("tools/list")).status_code == 401


async def test_a_login_during_a_rejected_renewal_is_kept(
    client: httpx.AsyncClient, mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    fake_trakt.access_tokens.clear()
    fake_trakt.refresh_tokens.clear()
    rejection = fake_trakt.delay("/oauth/token")
    call = asyncio.create_task(mcp.call("get_stats"))
    await rejection.decided.wait()
    await login(client, fake_trakt, clock)
    rejection.arrive.set()
    ok(await call)


async def test_a_clock_set_back_does_not_lengthen_the_pause(
    mcp: McpSession, fake_trakt: FakeTrakt, clock: Clock
) -> None:
    fake_trakt.fail_next = 429  # Retry-After: 30
    await mcp.call("get_stats")
    clock.now -= HOUR
    assert "Retry after 30 seconds" in error_text(await mcp.call("get_stats"))
