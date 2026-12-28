"""Local mode: `trakt-mcp login`, then `trakt-mcp` serving one account on a Unix socket."""

import asyncio
import contextlib
import socket
import sqlite3
import stat
import tempfile
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
import respx
import uvicorn

from tests.conftest import Clock, McpSession, error_text, new_app, ok, running
from tests.fake_trakt import CLIENT_ID, FakeTrakt
from trakt_mcp.__main__ import main
from trakt_mcp.config import Settings

LOCAL_URL = "http://localhost"


@pytest.fixture
def socket_path() -> Iterator[Path]:
    # macOS allows about 104 characters, and pytest's tmp_path can be longer.
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder) / "mcp.sock"


@pytest.fixture(autouse=True)
def local_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, socket_path: Path, fake_trakt: FakeTrakt
) -> Iterator[None]:
    """The environment of a local install; its requests to Trakt end at the fake."""
    monkeypatch.chdir(tmp_path)  # no stray .env
    for name in ("ALLOWED_TRAKT_USERS", "PUBLIC_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRAKT_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_SOCKET", str(socket_path))
    fake_trakt.new_device_status, fake_trakt.device_interval = "approved", 0
    with respx.mock(assert_all_called=False) as router:
        router.route(host="localhost").pass_through()
        router.route(host__regex=r"\.trakt\.tv$").mock(side_effect=fake_trakt.handle)
        yield


@pytest.fixture
async def linked_account() -> None:
    await asyncio.to_thread(main, ["login"])


@contextlib.asynccontextmanager
async def serving(socket_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    """Run ``trakt-mcp`` and connect to its socket."""
    servers: list[uvicorn.Server] = []

    class StoppableServer(uvicorn.Server):
        def __init__(self, config: uvicorn.Config) -> None:
            super().__init__(config)
            servers.append(self)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(uvicorn, "Server", StoppableServer)
        command = asyncio.create_task(asyncio.to_thread(main, []))
        async with asyncio.timeout(10):
            while not (servers and servers[0].started):
                assert not command.done(), command.exception()
                await asyncio.sleep(0.01)
    try:
        transport = httpx.AsyncHTTPTransport(uds=str(socket_path))
        async with httpx.AsyncClient(transport=transport, base_url=LOCAL_URL) as client:
            yield client
    finally:
        servers[0].should_exit = True
        await command


# -- the server ---------------------------------------------------------------


@pytest.mark.usefixtures("linked_account")
async def test_the_linked_account_is_served_without_auth(socket_path: Path) -> None:
    async with serving(socket_path) as client:
        history = ok(await McpSession(client, access_token=None).call("get_history"))
    assert [i["title"] for i in history["items"]] == ["Severance", "Arrival"]


async def test_before_the_login_tools_say_how_to_sign_in(socket_path: Path) -> None:
    async with serving(socket_path) as client:
        text = error_text(await McpSession(client, access_token=None).call("get_history"))
    assert "Run `trakt-mcp login`" in text


async def test_only_owner_and_group_can_open_the_socket(socket_path: Path) -> None:
    async with serving(socket_path):
        status = await asyncio.to_thread(socket_path.stat)
    assert stat.S_IMODE(status.st_mode) == 0o660


async def test_a_socket_left_behind_by_a_crash_is_replaced(socket_path: Path) -> None:
    with socket.socket(socket.AF_UNIX) as crashed:
        crashed.bind(str(socket_path))
    async with serving(socket_path) as client:
        assert (await client.get("/healthz")).status_code == 200


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/login"), ("POST", "/register"), ("GET", "/authorize"), ("POST", "/token")],
)
async def test_there_is_no_web_sign_in(socket_path: Path, method: str, path: str) -> None:
    async with serving(socket_path) as client:
        assert (await client.request(method, path)).status_code == 404


# -- the login command --------------------------------------------------------


@pytest.mark.parametrize("status", ["denied", "expired"])
def test_a_refused_code_ends_the_login(fake_trakt: FakeTrakt, status: str) -> None:
    fake_trakt.new_device_status = status
    with pytest.raises(SystemExit, match=rf"{status}\. Run login again"):
        main(["login"])


def test_a_code_nobody_enters_ends_the_login(fake_trakt: FakeTrakt) -> None:
    fake_trakt.new_device_status = "pending"
    fake_trakt.device_interval = fake_trakt.device_expires_in = 1
    with pytest.raises(SystemExit, match=r"The code expired\. Run login again"):
        main(["login"])


def test_login_during_a_rate_limit_pause_does_not_ask_for_a_code(
    fake_trakt: FakeTrakt, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_trakt.fail_next = 429
    with pytest.raises(SystemExit, match="rate limit"):
        main(["login"])
    capsys.readouterr()
    with pytest.raises(SystemExit, match="rate limit"):
        main(["login"])
    assert "enter" not in capsys.readouterr().out


def test_login_is_refused_without_a_local_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOCAL_SOCKET")
    monkeypatch.setenv("ALLOWED_TRAKT_USERS", "alice")
    monkeypatch.setenv("PUBLIC_URL", "https://mcp.example.test")
    with pytest.raises(SystemExit, match="set LOCAL_SOCKET"):
        main(["login"])


# -- leaving local mode brings the access control back ------------------------


@pytest.mark.parametrize("missing", ["ALLOWED_TRAKT_USERS", "PUBLIC_URL"])
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "unset"])
def test_without_a_local_socket_access_control_is_required(
    monkeypatch: pytest.MonkeyPatch, missing: str, empty: bool
) -> None:
    monkeypatch.setenv("LOCAL_SOCKET", "") if empty else monkeypatch.delenv("LOCAL_SOCKET")
    monkeypatch.setenv("ALLOWED_TRAKT_USERS", "alice")
    monkeypatch.setenv("PUBLIC_URL", "https://mcp.example.test")
    monkeypatch.delenv(missing)
    with pytest.raises(SystemExit, match=f"{missing} is required"):
        main(["login"])


# -- the scheduled sync -------------------------------------------------------


@pytest.mark.usefixtures("linked_account")
async def test_shutting_down_while_the_token_is_renewed_keeps_the_login(
    fake_trakt: FakeTrakt, clock: Clock
) -> None:
    """Trakt has already used up the old refresh token, so the new one must be saved."""
    fake_trakt.access_tokens.clear()
    renewal = fake_trakt.delay("/oauth/token")
    async with running(new_app(Settings(), fake_trakt, clock), base_url=LOCAL_URL):
        await renewal.decided.wait()
        asyncio.get_running_loop().call_later(0.1, renewal.arrive.set)
    async with running(new_app(Settings(), fake_trakt, clock), base_url=LOCAL_URL) as restarted:
        ok(await restarted.call("get_history"))


@pytest.mark.usefixtures("linked_account")
async def test_the_scheduled_sync_goes_on_after_a_database_error(
    fake_trakt: FakeTrakt, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("trakt_mcp.server.SYNC_INTERVAL_SECONDS", 0.01)
    settings = Settings()

    def rename_table(old: str, new: str) -> None:
        with contextlib.closing(sqlite3.connect(settings.database_path)) as other_process:
            other_process.execute(f"ALTER TABLE {old} RENAME TO {new}")

    async def next_scheduled_sync() -> None:
        activity = fake_trakt.delay("/sync/last_activities")
        clock.now += 60
        await asyncio.wait_for(activity.decided.wait(), timeout=5)
        activity.arrive.set()

    async with running(new_app(settings, fake_trakt, clock), base_url=LOCAL_URL) as mcp:
        await next_scheduled_sync()
        ok(await mcp.call("get_history"))
        rename_table("settings", "unavailable")
        await asyncio.sleep(0.1)  # several scheduled syncs fail
        rename_table("unavailable", "settings")
        await next_scheduled_sync()
        ok(await mcp.call("get_history"))
