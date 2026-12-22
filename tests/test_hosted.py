import sys
import time

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_monitor import frame

from demo_api import config, hosted
from demo_api.accounts import COOKIE, PUBLIC, new_link
from demo_api.app import create_app
from demo_api.store import Store

API = "https://api.example.com"
DASHBOARD = "https://app.example.com"
AGREED = {"consent": True, "adult": True}

# Everything a contributor may call. Add to it only if the route checks whose data it is.
FOR_CONTRIBUTORS = {
    ("GET", "/me"),
    ("POST", "/sign-out"),
    ("GET", "/people"),
    ("DELETE", "/people/{person_id}"),
    ("PUT", "/people/{person_id}/face"),
    ("DELETE", "/people/{person_id}/face"),
    ("GET", "/activities"),
    ("POST", "/sessions"),
    ("POST", "/sessions/{session_id}/clips"),
    ("GET", "/clips"),
    ("DELETE", "/clips/{clip_id}"),
    ("GET", "/clips/{clip_id}/video"),
    ("GET", "/clips/{clip_id}/landmarks"),
    ("GET", "/summary"),
}


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ORIGINS", [DASHBOARD])
    monkeypatch.setattr(config, "MIN_FREE_BYTES", 0)
    return create_app(tmp_path, hosted=True)


@pytest.fixture
def store(tmp_path, app):
    return Store(tmp_path)


@pytest.fixture
def browser(app):
    """Makes separate browsers, all using the same running server."""
    with TestClient(app, base_url=API):
        yield lambda: TestClient(app, base_url=API)


@pytest.fixture
def owner(browser, store):
    client = browser()
    assert client.post("/join", json={"token": new_link(store, "owner")}).status_code == 204
    return client


@pytest.fixture
def join(browser, owner):
    def add(name):
        token = owner.post("/links", json={}).json()["token"]
        client = browser()
        reply = client.post("/join", json={"token": token, "name": name, **AGREED})
        assert reply.status_code == 204
        return client, client.get("/me").json()["person_id"]

    return add


def record(client, person_id, activity_id, video):
    body = {"person_id": person_id, "activity_id": activity_id}
    session = client.post("/sessions", json=body).json()
    clip = client.post(f"/sessions/{session['id']}/clips", files={"video": ("a", video)}).json()
    deadline = time.monotonic() + 60
    while client.get("/clips").json()[0]["status"] == "processing":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    return session, clip


def routes(app):
    return [
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    ]


def call(client, method, path):
    for name in ("person_id", "activity_id", "session_id", "clip_id"):
        path = path.replace(f"{{{name}}}", "1")
    return client.request(method, path)


def test_every_route_needs_signing_in(app, browser):
    stranger = browser()
    stranger.cookies.set(COOKIE, "guess")
    found = routes(app)
    assert len(found) > 20
    for method, path in found:
        if (method, path) not in PUBLIC:
            assert call(stranger, method, path).status_code == 401, (method, path)
    for path in ("/docs", "/openapi.json", "/nothing"):
        assert stranger.get(path).status_code == 401
    assert stranger.get("/health").json() == {"ok": True}
    for path in ("/live", "/monitor"):
        with (
            pytest.raises(WebSocketDisconnect),
            stranger.websocket_connect(f"wss://api.example.com{path}"),
        ):
            pass


def test_contributors_are_refused_unless_a_route_is_listed(app, join):
    sam, _ = join("Sam")
    bodies = {"/people": {"name": "X", "consent": True}, "/activities": {"name": "X"}}
    bodies |= {"/clips/{clip_id}": {"accepted": True}, "/links": {}}
    for method, path in set(routes(app)) - FOR_CONTRIBUTORS - PUBLIC:
        url = path.replace("{clip_id}", "1").replace("{activity_id}", "1")
        reply = sam.request(method, url, json=bodies.get(path))
        assert reply.status_code == 403, (method, path)
    for path in ("/live", "/monitor"):
        with pytest.raises(WebSocketDisconnect) as closed:
            with sam.websocket_connect(f"wss://api.example.com{path}") as socket:
                socket.receive_json()
        assert closed.value.code == 1008


def test_contributors_only_reach_their_own_data(owner, join, video):
    activity = owner.post("/activities", json={"name": "Combing"}).json()["id"]
    (sam, sam_id), (alex, alex_id) = join("Sam"), join("Alex")
    session, clip = record(sam, sam_id, activity, video)
    owner.patch(f"/clips/{clip['id']}", json={"accepted": True})

    assert alex.get("/clips").json() == alex.get("/summary").json() == []
    assert alex.get(f"/clips?session_id={session['id']}").json() == []
    assert [p["name"] for p in alex.get("/people").json()] == ["Alex"]
    image = {"images": ("a.jpg", b"x")}
    for reply in (
        alex.get(f"/clips/{clip['id']}/video"),
        alex.get(f"/clips/{clip['id']}/landmarks"),
        alex.delete(f"/clips/{clip['id']}"),
        alex.post(f"/sessions/{session['id']}/clips", files={"video": ("a", video)}),
        alex.post("/sessions", json={"person_id": sam_id, "activity_id": activity}),
        alex.put(f"/people/{sam_id}/face", files=image),
        alex.delete(f"/people/{sam_id}/face"),
        alex.delete(f"/people/{sam_id}"),
    ):
        assert reply.status_code == 404
    copying = {"person_id": alex_id, "activity_id": activity, "copying_id": sam_id}
    assert alex.post("/sessions", json=copying).status_code == 403

    assert len(owner.get("/clips").json()) == len(sam.get("/clips").json()) == 1
    assert sam.get("/summary").json()[0]["clips"] == 1
    assert sam.get(f"/clips/{clip['id']}/video").status_code == 200
    assert sam.delete(f"/clips/{clip['id']}").status_code == 204


def test_joining_needs_agreement_and_a_free_name(owner, join, browser):
    join("Sam")
    token = owner.post("/links", json={}).json()["token"]
    client = browser()
    for body in ({}, {"name": "Alex"}, {"name": "Alex", "consent": True}):
        assert client.post("/join", json={"token": token, **body}).status_code == 422
    taken = client.post("/join", json={"token": token, "name": "sam", **AGREED})
    assert taken.status_code == 409
    # None of those used up the link.
    body = {"token": token, "name": "Alex", **AGREED}
    reply = client.post("/join", json=body, headers={"Origin": DASHBOARD})
    assert reply.status_code == 204
    cookie = reply.headers["set-cookie"].lower()
    assert all(part in cookie for part in ("httponly", "secure", "samesite=strict", "path=/"))
    assert browser().post("/join", json={**body, "name": "Eve"}).status_code == 403
    assert len(owner.get("/people").json()) == 2


def test_links_and_logins_expire(owner, join, browser, monkeypatch):
    sam, _ = join("Sam")
    token = owner.post("/links", json={}).json()["token"]
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 8 * 24 * 3600)
    late = {"token": token, "name": "Alex", **AGREED}
    assert browser().post("/join", json=late).status_code == 403
    assert sam.get("/me").status_code == 200
    monkeypatch.setattr(time, "time", lambda: real() + 91 * 24 * 3600)
    assert sam.get("/me").status_code == 401


def test_coming_back_on_another_device(owner, join, browser):
    sam, sam_id = join("Sam")
    token = owner.post("/links", json={"person_id": sam_id}).json()["token"]
    phone = browser()
    assert phone.post("/join", json={"token": token}).status_code == 204
    assert phone.get("/me").json() == {"hosted": True, "owner": False, "person_id": sam_id}
    assert owner.post("/links", json={"person_id": 99}).status_code == 404


def test_deleting_yourself_signs_out_every_device(owner, join, browser):
    sam, sam_id = join("Sam")
    token = owner.post("/links", json={"person_id": sam_id}).json()["token"]
    assert sam.delete(f"/people/{sam_id}").status_code == 204
    assert sam.get("/me").status_code == 401
    assert browser().post("/join", json={"token": token}).status_code == 403
    assert owner.get("/people").json() == []


def test_signing_out(join):
    sam, _ = join("Sam")
    value = sam.cookies[COOKIE]
    assert sam.post("/sign-out").status_code == 204
    sam.cookies.set(COOKIE, value)
    assert sam.get("/me").status_code == 401


def test_secrets_are_not_stored(owner, store, tmp_path):
    token = new_link(store, "join")
    data = (tmp_path / "demo.sqlite3").read_bytes()
    assert token.encode() not in data and owner.cookies[COOKIE].encode() not in data


def test_contributor_limits(owner, join, video, monkeypatch):
    activity = owner.post("/activities", json={"name": "Combing"}).json()["id"]
    sam, sam_id = join("Sam")
    session, _ = record(sam, sam_id, activity, video)
    url, files = f"/sessions/{session['id']}/clips", {"video": ("a", video)}
    monkeypatch.setattr(config, "MAX_CLIPS_EACH", 1)
    assert sam.post(url, files=files).status_code == 429
    monkeypatch.setattr(config, "MAX_CONTRIBUTOR_UPLOAD_BYTES", 10)
    assert sam.post(url, files=files).status_code == 413
    monkeypatch.setattr(config, "MIN_FREE_BYTES", 2**60)
    assert owner.post(url, files=files).status_code == 507


def test_only_the_dashboard_may_call(browser, owner):
    stranger = browser()
    refused = stranger.get("/me", headers={"Origin": DASHBOARD})
    assert refused.status_code == 401
    assert refused.headers["access-control-allow-origin"] == DASHBOARD  # so it can be read
    assert refused.headers["access-control-allow-credentials"] == "true"
    assert owner.get("/me", headers={"Origin": "https://evil.example"}).status_code == 403


@pytest.mark.parametrize("origins", [None, "", "http://app.example.com", f"{DASHBOARD},*"])
def test_refuses_to_start_without_a_safe_address(origins, monkeypatch):
    monkeypatch.delenv("DEMO_ORIGINS", raising=False)
    if origins is not None:
        monkeypatch.setenv("DEMO_ORIGINS", origins)
    with pytest.raises(SystemExit):
        hosted.create_hosted_app()


def test_owner_link_command(tmp_path, owner, browser, monkeypatch, capsys):
    monkeypatch.setenv("DEMO_ORIGINS", DASHBOARD)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["hosted", "owner-link", "--revoke"])
    hosted.main()
    link = capsys.readouterr().out.split()[-1]
    assert link.startswith(f"{DASHBOARD}/join#owner-")
    assert owner.get("/me").status_code == 401
    client = browser()
    assert client.post("/join", json={"token": link.split("#")[1]}).status_code == 204
    assert client.get("/me").json()["owner"]


def test_local_mode_has_no_login(client):
    assert client.get("/me").json() == {"hosted": False, "owner": True, "person_id": None}
    assert client.post("/join", json={"token": "x"}).status_code == 404


def test_the_owner_can_monitor(owner, join):
    join("Sam")  # contributors don't stop the owner watching
    with owner.websocket_connect(
        "wss://api.example.com/monitor", headers={"Origin": DASHBOARD}
    ) as socket:
        socket.send_bytes(frame())
        assert socket.receive_json()["type"] == "observation"
    assert owner.get("/monitor").json()["watching"] is None
