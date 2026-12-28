"""An in-memory stand-in for Trakt's OAuth host and API, used as an httpx transport.

It implements just enough behaviour (and validation) for the endpoints we
call, so tests exercise real request/response round trips instead of mocks of
our own functions.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

import httpx

CLIENT_ID = "test-client-id"
MOVIES: dict[int, dict[str, Any]] = {
    1: {
        "title": "Arrival",
        "year": 2016,
        "ids": {"trakt": 1, "slug": "arrival-2016", "imdb": "tt2543164"},
        "overview": "A linguist works with the military to communicate with alien lifeforms.",
    },
    2: {
        "title": "Dune",
        "year": 2021,
        "ids": {"trakt": 2, "slug": "dune-2021"},
        "overview": "x" * 500,
    },
}
SHOWS: dict[int, dict[str, Any]] = {
    10: {
        "title": "Severance",
        "year": 2022,
        "ids": {"trakt": 10, "slug": "severance"},
        "overview": "Office workers have their memories surgically divided.",
    },
}


def movie_play(play_id: int, trakt_id: int, watched_at: str) -> dict[str, Any]:
    movie = MOVIES[trakt_id]
    return {"id": play_id, "watched_at": watched_at, "type": "movie", "movie": movie}


def episode_play(play_id: int, number: int, watched_at: str) -> dict[str, Any]:
    return {
        "id": play_id,
        "watched_at": watched_at,
        "type": "episode",
        "episode": {"season": 2, "number": number, "title": "Who Is Alive?"},
        "show": SHOWS[10],
    }


def _played_at(item: dict[str, Any]) -> str:
    """Trakt stamps a play without a date as 1970-01-01."""
    when = str(item.get("watched_at", "2026-11-08T20:00:00.000Z"))
    return "1970-01-01T00:00:00.000Z" if when == "unknown" else when


def _page(items: list[Any], query: dict[str, list[str]]) -> httpx.Response:
    page, limit = int(query.get("page", ["1"])[0]), int(query.get("limit", ["10"])[0])
    pages = -(-len(items) // limit)
    # Seen on the real API: only the last page counts exactly, the others can be off by one.
    count = len(items) - (page < pages)
    return httpx.Response(
        200,
        json=items[(page - 1) * limit : page * limit],
        headers={
            "X-Pagination-Page-Count": str(pages),
            "X-Pagination-Item-Count": str(count),
        },
    )


def _list_json(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": entry["name"],
        "description": entry["description"],
        "privacy": entry["privacy"],
        "item_count": len(entry["items"]),
        "ids": {"trakt": entry["id"], "slug": "x"},
    }


@dataclass
class LateAnswer:
    """An answer Trakt has decided on but that has not arrived yet."""

    decided: asyncio.Event = field(default_factory=asyncio.Event)
    arrive: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class FakeTrakt:
    clock: Callable[[], float] = time.time
    username: str = "alice"
    watchlist_limit: int = 100
    access_ttl: int = 86400
    watchlist: list[tuple[str, int, str]] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    playback: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {
                "progress": 61.25,
                "paused_at": "2026-11-07T21:00:00.000Z",
                "id": 501,
                "type": "episode",
                "episode": {"season": 2, "number": 3, "title": "Who Is Alive?"},
                "show": SHOWS[10],
            },
            {
                "progress": 0.4,
                "paused_at": "2025-03-01T19:00:00.000Z",
                "id": 500,
                "type": "movie",
                "movie": MOVIES[1],
            },
            {"progress": 10, "paused_at": "x", "id": 499, "type": "movie"},  # malformed
        ]
    )
    # Everything ever watched; bump ``activity`` when a test changes it.
    plays: list[dict[str, Any]] = field(
        default_factory=lambda: [
            episode_play(2, 3, "2026-11-06T21:10:00.000Z"),
            movie_play(1, 1, "2026-11-01T20:00:00.000Z"),
            # Unknown shapes are skipped.
            {"id": 0, "watched_at": "2026-10-01T20:00:00.000Z", "type": "season"},
        ]
    )
    activity: str = "2026-11-06T21:10:00.000Z"
    # list_id -> list, with its (type, trakt_id) entries under "items"
    lists: dict[int, dict[str, Any]] = field(default_factory=dict)
    list_limit: int = 100
    # Entries as /sync/ratings returns them
    ratings: list[dict[str, Any]] = field(default_factory=list)
    ratings_paging: Literal["headers", "no headers", "ignored"] = "headers"
    fail_rating_removal_with: int | None = None
    fail_token_with: int | None = None  # status for every /oauth/token request
    requests: list[httpx.Request] = field(default_factory=list)
    # device_code -> [user_code, status] with status pending|approved|denied|used
    devices: dict[str, list[str]] = field(default_factory=dict)
    new_device_status: str = "pending"
    device_interval: int = 5
    device_expires_in: int = 600
    access_tokens: set[str] = field(default_factory=set)
    refresh_tokens: set[str] = field(default_factory=set)
    refresh_calls: int = 0
    revoked: int = 0
    fail_next: int | None = None  # force the next API call to return this status
    retry_after: str | None = "30"  # sent with ``fail_next``
    fail_history_page: int | None = None  # this page of plays fails once with a 503
    down: bool = False  # every API call returns a 503
    late: dict[str, LateAnswer] = field(default_factory=dict)  # by path
    # Playback DELETEs that succeed before every further one fails with this status.
    deletes_before_failure: int | None = None
    delete_failure_status: int = 429

    def transport(self) -> httpx.MockTransport:
        async def answer(request: httpx.Request) -> httpx.Response:
            response = self.handle(request)
            late = self.late.pop(request.url.path, None)
            if late:
                late.decided.set()
                await late.arrive.wait()
            return response

        return httpx.MockTransport(answer)

    # -- helpers for tests --------------------------------------------------

    def delay(self, path: str) -> LateAnswer:
        """Hold back the answer to the next request for ``path``."""
        self.late[path] = LateAnswer()
        return self.late[path]

    def approve_device(self, status: str = "approved") -> None:
        """Simulate the user entering the latest code at trakt.tv/activate."""
        device = list(self.devices.values())[-1]
        device[1] = status

    def _tokens(self) -> dict[str, Any]:
        access, refresh = secrets.token_hex(8), secrets.token_hex(8)
        self.access_tokens.add(access)
        self.refresh_tokens.add(refresh)
        return {
            "access_token": access,
            "refresh_token": refresh,
            "token_type": "bearer",
            "expires_in": self.access_ttl,
            "scope": "public",
            "created_at": int(self.clock()),
        }

    # -- transport ----------------------------------------------------------

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = urlsplit(str(request.url))
        if url.hostname == "auth.trakt.tv":
            return self._auth(request, url.path)
        if url.hostname == "api.trakt.tv":
            if request.headers.get("trakt-api-key") != CLIENT_ID:
                return httpx.Response(403)
            if request.headers.get("trakt-api-version") != "2":
                return httpx.Response(400)
            token = request.headers.get("authorization", "").removeprefix("Bearer ")
            if token not in self.access_tokens:
                return httpx.Response(401)
            if self.down:
                return httpx.Response(503)
            if self.fail_next is not None:
                status, self.fail_next = self.fail_next, None
                headers = {"Retry-After": self.retry_after} if self.retry_after else {}
                return httpx.Response(status, headers=headers)
            if url.path.startswith("/sync/playback"):
                rest = url.path.removeprefix("/sync/playback").strip("/")
                return self._playback(request.method, rest, parse_qs(url.query))
            return self._api(request, url.path, parse_qs(url.query))
        return httpx.Response(404)

    def _auth(self, request: httpx.Request, path: str) -> httpx.Response:
        if path == "/oauth/revoke" and request.method == "POST":
            self.access_tokens.discard(json.loads(request.content).get("token", ""))
            self.revoked += 1
            return httpx.Response(200)
        if request.method != "POST":
            return httpx.Response(404)
        body = json.loads(request.content)
        if body.get("client_id") != CLIENT_ID:
            return httpx.Response(401, json={"error": "invalid_client"})
        if path == "/oauth/device/code":
            device_code = secrets.token_hex(16)
            user_code = secrets.token_hex(4).upper()
            self.devices[device_code] = [user_code, self.new_device_status]
            return httpx.Response(
                200,
                json={
                    "device_code": device_code,
                    "user_code": user_code,
                    "verification_url": "https://trakt.tv/activate",
                    "expires_in": self.device_expires_in,
                    "interval": self.device_interval,
                },
            )
        if path == "/oauth/device/token":
            device = self.devices.get(body.get("code", ""))
            if device is None:
                return httpx.Response(404)
            status_codes = {
                "pending": 400,
                "denied": 418,
                "used": 409,
                "expired": 410,
                "slow_down": 429,
            }
            if device[1] in status_codes:
                return httpx.Response(status_codes[device[1]])
            device[1] = "used"
            return httpx.Response(200, json=self._tokens())
        if path != "/oauth/token":
            return httpx.Response(404)
        if self.fail_token_with is not None:
            return httpx.Response(self.fail_token_with)
        if body["grant_type"] == "refresh_token":
            self.refresh_calls += 1
            if body.get("refresh_token") not in self.refresh_tokens:
                return httpx.Response(400, json={"error": "invalid_grant"})
            self.refresh_tokens.discard(body["refresh_token"])  # single use
            return httpx.Response(200, json=self._tokens())
        return httpx.Response(400, json={"error": "unsupported_grant_type"})

    def _api(  # noqa: PLR0912 - one branch per endpoint
        self, request: httpx.Request, path: str, query: dict[str, list[str]]
    ) -> httpx.Response:
        method = request.method
        if method == "GET" and path == "/users/settings":
            return httpx.Response(
                200,
                json={
                    "user": {"username": self.username.title(), "ids": {"slug": self.username}},
                    "limits": {
                        "list": {"count": 5, "item_count": 100},
                        "watchlist": {"item_count": self.watchlist_limit},
                        "favorites": {"item_count": 50},
                    },
                },
            )
        if method == "GET" and path.startswith("/search/"):
            types = path.removeprefix("/search/").split(",")
            needle = query.get("query", [""])[0].replace("\\", "").lower()
            results = [
                {"type": "movie", "score": 1, "movie": m}
                for m in MOVIES.values()
                if "movie" in types and needle in m["title"].lower()
            ]
            results += [
                {"type": "show", "score": 1, "show": s}
                for s in SHOWS.values()
                if "show" in types and needle in s["title"].lower()
            ]
            return httpx.Response(200, json=results)
        if method == "GET" and path.startswith("/sync/watchlist/"):
            plural = path.split("/")[3]
            media = plural.removesuffix("s")
            catalogue = MOVIES if media == "movie" else SHOWS
            items = [
                {"rank": i, "id": i, "listed_at": at, "type": media, media: catalogue[tid]}
                for i, (m, tid, at) in enumerate(self.watchlist)
                if m == media
            ]
            return _page(items, query)
        if method == "POST" and path in ("/sync/watchlist", "/sync/watchlist/remove"):
            return self._change_watchlist(json.loads(request.content), path.endswith("remove"))
        if path.startswith("/sync/ratings"):
            return self._ratings(request, path.removeprefix("/sync/ratings").strip("/"), query)
        if method == "GET" and path == "/shows/10":
            return httpx.Response(200, json=SHOWS[10])
        if method == "GET" and path == "/shows/10/progress/watched":
            return httpx.Response(
                200,
                json={
                    "aired": 19,
                    "completed": 12,
                    "last_watched_at": "2026-10-01T20:00:00.000Z",
                    "reset_at": None,
                    "next_episode": {
                        "season": 2,
                        "number": 3,
                        "title": "Who Is Alive?",
                        "ids": {"trakt": 99},
                    },
                    "last_episode": None,
                    "seasons": [
                        {"number": 1, "aired": 9, "completed": 9, "episodes": []},
                        {"number": 2, "aired": 10, "completed": 3, "episodes": []},
                    ],
                    "hidden_seasons": [],
                },
            )
        if method == "GET" and path.startswith("/shows/"):
            return httpx.Response(404)
        if method == "GET" and path == "/sync/progress/up_next":
            return httpx.Response(
                200,
                json=[
                    {
                        "show": SHOWS[10],
                        "progress": {
                            "aired": 19,
                            "completed": 12,
                            "reset_at": None,
                            "next_episode": {"season": 2, "number": 3, "title": "Who Is Alive?"},
                            "last_episode": None,
                            "last_watched_at": None,
                        },
                    }
                ],
            )
        if method == "GET" and path == "/sync/last_activities":
            stamp = {"watched_at": self.activity}
            return httpx.Response(200, json={"movies": stamp, "episodes": stamp})
        if method == "GET" and path == "/sync/history":
            if query["page"] == [str(self.fail_history_page)]:
                self.fail_history_page = None
                return httpx.Response(503)
            newest_first = sorted(self.plays, key=lambda p: p["watched_at"], reverse=True)
            return _page(newest_first, query)
        if method == "GET" and path.startswith("/recommendations/"):
            catalogue = MOVIES if path.endswith("movies") else SHOWS
            return httpx.Response(200, json=list(catalogue.values()))
        if path.startswith("/users/me/lists"):
            return self._lists(request, path.removeprefix("/users/me/lists").strip("/"), query)
        if method == "POST" and path in ("/sync/history", "/sync/history/remove"):
            body = json.loads(request.content)
            self.history.append(body)
            for movie in body.get("movies", []):
                tid = movie["ids"]["trakt"]
                if tid not in MOVIES:
                    continue
                if path.endswith("remove"):
                    self.plays = [p for p in self.plays if p.get("movie") != MOVIES[tid]]
                else:
                    play_id = max((p["id"] for p in self.plays), default=0) + 1
                    self.plays.append(movie_play(play_id, tid, _played_at(movie)))
            movies, episodes, missing = self._count_history(body)
            key = "deleted" if path.endswith("remove") else "added"
            return httpx.Response(
                200 if key == "deleted" else 201,
                json={
                    key: {"movies": movies, "episodes": episodes},
                    "not_found": {"movies": missing, "shows": [], "seasons": [], "episodes": []},
                },
            )
        if method == "GET" and path == "/users/me/stats":
            return httpx.Response(
                200,
                json={
                    "movies": {"plays": 300, "watched": 250, "minutes": 30000},
                    "shows": {"watched": 40},
                    "episodes": {"plays": 2000, "watched": 1900, "minutes": 84000},
                },
            )
        return httpx.Response(404)

    def _ratings(
        self, request: httpx.Request, rest: str, query: dict[str, list[str]]
    ) -> httpx.Response:
        if request.method == "GET":
            entries = [r for r in self.ratings if f"{r['type']}s" == rest]
            if self.ratings_paging == "ignored":
                return httpx.Response(200, json=entries)
            page = _page(entries, query)
            if self.ratings_paging == "no headers":
                return httpx.Response(200, content=page.content)
            return page
        remove = rest == "remove"
        if remove and self.fail_rating_removal_with is not None:
            return httpx.Response(self.fail_rating_removal_with, headers={"Retry-After": "7"})
        counts = {"movies": 0, "shows": 0, "seasons": 0, "episodes": 0}
        not_found: dict[str, list[Any]] = {"movies": [], "shows": []}
        body = json.loads(request.content)
        for media, catalogue in (("movie", MOVIES), ("show", SHOWS)):
            for sent in body.get(f"{media}s", []):
                tid = sent["ids"]["trakt"]
                if tid not in catalogue:
                    not_found[f"{media}s"].append(sent)
                    continue
                old = [r for r in self.ratings if r.get(media) == catalogue[tid]]
                counts[f"{media}s"] += len(old) if remove else 1
                self.ratings = [r for r in self.ratings if r not in old]
                if not remove:
                    self.ratings.append(
                        {
                            "rated_at": sent.get("rated_at", "2026-11-08T20:00:00.000Z"),
                            "rating": sent["rating"],
                            "type": media,
                            media: catalogue[tid],
                        }
                    )
        return httpx.Response(
            200 if remove else 201,
            json={"deleted" if remove else "added": counts, "not_found": not_found},
        )

    def _lists(
        self, request: httpx.Request, rest: str, query: dict[str, list[str]]
    ) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        if not rest:
            if request.method == "GET":
                return _page([_list_json(entry) for entry in self.lists.values()], query)
            list_id = len(self.lists) + 1
            self.lists[list_id] = {"id": list_id, "description": "", "items": [], **body}
            return httpx.Response(201, json=_list_json(self.lists[list_id]))
        number, _, action = rest.partition("/")
        found = self.lists.get(int(number))
        if found is None:
            return httpx.Response(404)
        if not action:
            found.update(body)
            return httpx.Response(200, json=_list_json(found))
        if request.method == "GET":
            catalogue = {"movie": MOVIES, "show": SHOWS}
            return _page(
                [{"type": kind, kind: catalogue[kind][tid]} for kind, tid in found["items"]], query
            )
        return self._change_list(found["items"], body, action.endswith("remove"))

    def _change_list(
        self, items: list[tuple[str, int]], body: dict[str, Any], remove: bool
    ) -> httpx.Response:
        wanted = [
            (kind, entry["ids"]["trakt"])
            for kind in ("movie", "show")
            for entry in body.get(f"{kind}s", [])
        ]
        present = [item for item in wanted if item in items]
        if remove:
            for item in present:
                items.remove(item)
            return httpx.Response(200, json={"deleted": {"movies": len(present)}})
        new = [item for item in wanted if item not in items]
        if len(items) + len(new) > self.list_limit:
            return httpx.Response(420)
        items.extend(new)
        return httpx.Response(
            201, json={"added": {"movies": len(new)}, "existing": {"movies": len(present)}}
        )

    def _playback(self, method: str, rest: str, query: dict[str, list[str]]) -> httpx.Response:
        """GET /sync/playback[/movies|/episodes] and DELETE /sync/playback/{id}."""
        if method == "GET" and rest in ("", "movies", "episodes"):
            entries = [e for e in self.playback if not rest or f"{e['type']}s" == rest]
            limit = int(query.get("limit", ["1000"])[0])
            return httpx.Response(200, json=entries[:limit])
        if method == "DELETE" and self.deletes_before_failure is not None:
            if self.deletes_before_failure <= 0:
                return httpx.Response(self.delete_failure_status, headers={"Retry-After": "2"})
            self.deletes_before_failure -= 1
        match = [e for e in self.playback if rest.isdigit() and e["id"] == int(rest)]
        if method != "DELETE" or not match:
            return httpx.Response(404)
        self.playback.remove(match[0])
        return httpx.Response(204)

    @staticmethod
    def _count_history(body: dict[str, Any]) -> tuple[int, int, list[Any]]:
        """Plays a history request touches: show 10 has seasons of 9 and 10 episodes."""
        season_sizes = {1: 9, 2: 10}
        movies = [m for m in body.get("movies", []) if m["ids"]["trakt"] in MOVIES]
        missing = [m for m in body.get("movies", []) if m["ids"]["trakt"] not in MOVIES]
        episodes = 0
        for show in body.get("shows", []):
            if "seasons" not in show:
                episodes += sum(season_sizes.values())
                continue
            for season in show["seasons"]:
                episodes += (
                    len(season["episodes"])
                    if "episodes" in season
                    else season_sizes.get(season["number"], 0)
                )
        return len(movies), episodes, missing

    def _change_watchlist(self, body: dict[str, Any], remove: bool) -> httpx.Response:
        counts = {
            "added" if not remove else "deleted": {"movies": 0, "shows": 0},
            "existing": {"movies": 0, "shows": 0},
        }
        not_found: dict[str, list[Any]] = {"movies": [], "shows": []}
        for plural, catalogue in (("movies", MOVIES), ("shows", SHOWS)):
            media = plural.removesuffix("s")
            for entry in body.get(plural, []):
                tid = entry["ids"]["trakt"]
                present = [w for w in self.watchlist if w[:2] == (media, tid)]
                if tid not in catalogue:
                    not_found[plural].append(entry)
                elif remove and present:
                    self.watchlist.remove(present[0])
                    counts["deleted"][plural] += 1
                elif not remove and present:
                    counts["existing"][plural] += 1
                elif not remove:
                    if len(self.watchlist) >= self.watchlist_limit:
                        return httpx.Response(420)
                    self.watchlist.append((media, tid, f"2026-11-0{len(self.watchlist) + 1}"))
                    counts["added"][plural] += 1
        status = 200 if remove else 201
        return httpx.Response(
            status,
            json={**counts, "not_found": not_found, "list": {"updated_at": "x", "item_count": 0}},
        )
