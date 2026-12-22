import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from demo_api import config
from demo_api import phone as phone_module
from demo_api.app import create_app
from demo_api.phone import (
    MAX_WRONG,
    behind_windows,
    certificate,
    create_phone_app,
    windows_steps,
)

ORIGIN = "https://192.168.1.5:8443"
LIVE = "wss://192.168.1.5:8443/api/live"


@pytest.fixture
def phone(tmp_path, monkeypatch):
    """An unpaired phone, and the codes shown on the computer so far."""
    monkeypatch.setattr(config, "ORIGINS", config.ORIGINS)  # put back afterwards
    web = tmp_path / "web"
    (web / "people").mkdir(parents=True)
    (web / "index.html").write_text("home")
    (web / "people" / "index.html").write_text("people page")
    codes = []
    app = create_phone_app(tmp_path / "data", web, ORIGIN, codes.append)
    (tmp_path / "data").mkdir(exist_ok=True)
    with TestClient(app, base_url=ORIGIN) as client:
        yield client, codes


def pair(client, code):
    return client.post("/pair-phone", json={"code": code})


def test_nothing_is_open_before_pairing(phone):
    client, codes = phone
    assert client.get("/people/").text == "people page"  # the empty app itself is not secret
    for method, path in (("GET", "/api/people"), ("DELETE", "/api/people/1"), ("GET", "/api/docs")):
        assert client.request(method, path).status_code == 401
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(LIVE):
        pass
    client.cookies.set("paired", "guess")
    assert client.get("/api/people").status_code == 401


def test_pairing_opens_the_api(phone):
    client, codes = phone
    reply = pair(client, f" {codes[0].lower()} ")
    assert reply.status_code == 204
    cookie = reply.headers["set-cookie"].lower()
    assert all(part in cookie for part in ("httponly", "secure", "samesite=strict"))
    added = client.post(
        "/api/people", json={"name": "Sam", "consent": True}, headers={"Origin": ORIGIN}
    )
    assert added.status_code == 201
    assert [p["name"] for p in client.get("/api/people").json()] == ["Sam"]
    evil = {"Origin": "https://evil.example"}
    assert client.get("/api/people", headers=evil).status_code == 403
    with client.websocket_connect(LIVE) as live, pytest.raises(WebSocketDisconnect) as end:
        live.receive_json()
    assert end.value.code == 4404  # let in, but there is no model yet


def test_codes_work_once(phone):
    client, codes = phone
    pair(client, codes[0])
    client.cookies.clear()
    assert pair(client, codes[0]).status_code == 403
    assert len(codes) == 2 and codes[0] != codes[1]
    assert pair(client, codes[1]).status_code == 204


def test_guessing_replaces_the_code(phone):
    client, codes = phone
    for _ in range(MAX_WRONG):
        assert pair(client, "WRONG").status_code == 403
    assert len(codes) == 2
    assert pair(client, codes[0]).status_code == 403


def test_certificate_is_kept_and_its_key_is_private(tmp_path):
    cert, key = certificate(tmp_path / "phone", "192.168.1.5")
    assert key.stat().st_mode & 0o077 == 0
    before = cert.read_bytes()
    assert certificate(tmp_path / "phone", "192.168.1.5")[0].read_bytes() == before
    assert certificate(tmp_path / "phone", "192.168.1.6")[0].read_bytes() != before


def test_two_servers_cannot_share_data(tmp_path):
    with TestClient(create_app(tmp_path)):
        with pytest.raises(RuntimeError, match="already using"), TestClient(create_app(tmp_path)):
            pass
    with TestClient(create_app(tmp_path)):
        pass


def test_inside_windows_it_says_how_to_let_phones_in(monkeypatch):
    """There, this program's own address is one that phones can't reach."""
    monkeypatch.setattr(phone_module.platform, "release", lambda: "6.6-microsoft-standard-WSL2")
    assert behind_windows("172.31.86.94")
    assert not behind_windows("192.168.1.2")  # sharing the computer's own network
    steps = windows_steps("172.31.86.94", 8443)
    assert "connectaddress=172.31.86.94" in steps and "--address" in steps
    monkeypatch.setattr(phone_module.platform, "release", lambda: "6.8.0-generic")
    assert not behind_windows("172.31.86.94")
