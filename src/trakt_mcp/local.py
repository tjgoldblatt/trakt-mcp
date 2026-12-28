"""Local mode: one Trakt account, served on a private Unix socket.

For a tunnel or proxy on the same machine that already controls who may
connect. There is no web sign-in: the owner links Trakt once on the command
line, and file permissions on the socket decide which local users can call it.
"""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path

from trakt_mcp.storage import Store
from trakt_mcp.trakt.errors import TraktError
from trakt_mcp.trakt.http import DevicePollStatus, TokenResponse, TraktApi, TraktOAuth
from trakt_mcp.trakt.sessions import TraktSessions, trakt_slug

OWNER_SETTING = "local_owner"


def bind_private_socket(path: Path) -> socket.socket:
    """Listen on ``path``, reachable by its owner and group only."""
    path.unlink(missing_ok=True)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    path.chmod(0o660)
    return listener


async def sign_in(store: Store, oauth: TraktOAuth, api: TraktApi, sessions: TraktSessions) -> str:
    """Link a Trakt account with a device code; returns the account's slug."""
    device = await oauth.device_code()
    print(f"Open {device.verification_url} and enter: {device.user_code}", flush=True)
    token = await _wait_for_approval(oauth, device.device_code, device.interval, device.expires_in)
    profile = await api.request("GET", "/users/settings", access_token=token.access_token)
    try:
        slug = trakt_slug(profile)
    except (KeyError, TypeError, ValueError) as exc:
        raise TraktError("Trakt did not say which account this is.") from exc
    await sessions.save(slug, token)
    await store.set_setting(OWNER_SETTING, slug)
    return slug


async def _wait_for_approval(
    oauth: TraktOAuth, code: str, interval: int, expires_in: int
) -> TokenResponse:
    waited = 0
    while waited < expires_in:
        await asyncio.sleep(interval)
        waited += interval
        result = await oauth.poll_device_token(code)
        if isinstance(result, TokenResponse):
            return result
        if result is DevicePollStatus.SLOW_DOWN:
            interval += 5
        elif result is not DevicePollStatus.PENDING:
            raise TraktError(f"Trakt sign-in {result.value}. Run login again.")
    raise TraktError("The code expired. Run login again.")
