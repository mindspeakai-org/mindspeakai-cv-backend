"""Who may do what when the demo is on the internet.

There are no passwords. A one-time link signs a browser in, either as the owner, who sees
everything, or as a contributor, who is one person and sees only their own recordings.
"""

import hashlib
import secrets
import time
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie

from anyio import to_thread
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .store import Store

COOKIE = "__Host-signed-in"  # the prefix makes browsers insist on HTTPS and this exact host
DAY = 24 * 3600
LOGIN_SECONDS = 90 * DAY
# What a link is for, and how long it works. Links that open existing data expire sooner.
LINK_SECONDS = {"join": 7 * DAY, "return": DAY, "owner": DAY}

PUBLIC = {("POST", "/join"), ("GET", "/health")}


@dataclass(frozen=True)
class Viewer:
    person_id: int | None  # None is the owner

    @property
    def is_owner(self) -> bool:
        return self.person_id is None

    def may_see(self, person_id: int) -> bool:
        return self.is_owner or self.person_id == person_id


OWNER = Viewer(None)


def digest(token: str) -> str:
    """Only this is stored, so reading the database doesn't let anyone sign in."""
    return hashlib.sha256(token.encode()).hexdigest()


def new_link(store: Store, kind: str, person_id: int | None = None) -> str:
    """The secret part of a link. It starts with its kind so the page knows what to ask."""
    token = f"{kind}-{secrets.token_urlsafe(32)}"
    store.add_link(digest(token), kind, person_id, int(time.time()) + LINK_SECONDS[kind])
    return token


def new_login() -> tuple[str, str, int]:
    """A cookie value, what to store for it, and when it expires."""
    token = secrets.token_urlsafe(32)
    return token, digest(token), int(time.time()) + LOGIN_SECONDS


def cookie_token(scope: Scope) -> str | None:
    for name, value in scope["headers"]:
        if name == b"cookie":
            try:
                found = SimpleCookie(value.decode("latin-1")).get(COOKIE)
            except CookieError:
                continue
            if found:
                return found.value
    return None


class SignedInOnly:
    """Refuses everything that isn't listed as public, before reading any upload."""

    def __init__(self, app: ASGIApp, store: Store):
        self.app = app
        self.store = store

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or (scope.get("method"), scope["path"]) in PUBLIC:
            await self.app(scope, receive, send)
            return
        token = cookie_token(scope)
        login = await to_thread.run_sync(self.store.login, digest(token)) if token else None
        if login:
            scope["viewer"] = Viewer(login["person_id"])
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await JSONResponse({"detail": "Not signed in"}, status_code=401)(scope, receive, send)
