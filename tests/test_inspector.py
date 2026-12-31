"""The Object Inspector: a connection that keeps nothing and doesn't end monitoring by itself, and
the judgements somebody makes with it. The detector is a stand-in."""

import csv
import io
import json

import pytest
from cvpipeline.kinds import KINDS
from cvpipeline.scene import Detection
from fastapi.testclient import TestClient
from test_monitor import NOW, NoPictures, closed_with, frame

from demo_api import app as app_module
from demo_api import monitor
from demo_api.app import create_app
from demo_api.monitor import IN_USE, TAKEN_OVER, Monitor

INSPECT = "/monitor?camera_id=desk&inspect=1"


class Desk:
    """A detector that finds a mouse, something a little like a phone, and somebody."""

    model, input_size, min_confidence, weak_people = "fake", 512, 0.35, 0.1
    weak_objects = 0.2
    phone = 0.3

    def detect(self, bgr, weak_people=None, weak_objects=None):
        return [
            Detection(0, "person", (100, 20, 220, 230), 0.91),
            Detection(64, "mouse", (20, 100, 60, 125), 0.8),
            Detection(67, "cell phone", (250, 100, 290, 170), self.phone),
        ]


class Says:
    """A second opinion on what small things are, without loading, or fetching, the real one."""

    problem, loaded = None, False

    def __init__(self, **shares):
        self.given = shares

    def shares(self, image, box):
        return self.given


@pytest.fixture
def client(tmp_path, monkeypatch):
    asked, says = [], Says(phone=0.5, mouse=0.5)
    monkeypatch.setattr(
        app_module,
        "Monitor",
        lambda **more: Monitor(
            load=Desk, human=lambda: (None, None, {}), video=NoPictures, judge=lambda: says,
            **more | {"taught": lambda: asked.append(1)},
        ),
    )  # fmt: skip
    with TestClient(create_app(tmp_path)) as client:
        client.asked = asked  # whether activities taught at home were looked for
        client.says = says
        yield client


def play(socket, count, start=NOW):
    for i in range(count):
        socket.send_bytes(frame(start + 100 * i))
        seen = socket.receive_json()
    return seen


def test_what_became_of_everything_detected(client):
    with client.websocket_connect(INSPECT) as socket:
        seen = play(socket, 6)
    [mouse] = seen["object_tracks"]
    assert (mouse["id"], mouse["track"], mouse["reason"]) == ("mouse_01", 1, "Seen repeatedly")
    inspection = seen["inspection"]
    assert inspection["way"] == "both"
    assert inspection["detector"] == {"model": "fake", "input_size": 512}
    told = {c["names"][0][0]: c["state"] for c in inspection["candidates"]}
    assert told == {"mouse": "confirmed", "phone": "unsure"}
    assert {"crops", "hands"} <= inspection.keys()


def test_the_second_opinion_counts_and_its_cost_is_told(client, monkeypatch):
    monkeypatch.setattr(Desk, "phone", 0.9)
    client.says.given = {"phone": 0.1, "mouse": 0.1, "other": 0.8}
    with client.websocket_connect(INSPECT) as socket:
        first, seen = play(socket, 1), play(socket, 12, NOW + 100)
    assert "object" in {thing["category"] for thing in seen["object_tracks"]}  # not a phone
    assert "phone" not in {thing["category"] for thing in seen["object_tracks"]}
    assert first["metrics"]["judge_ms"] >= 0  # in the frames in which it is asked


def test_what_the_second_opinion_sees_nothing_in_is_not_shown(client, monkeypatch):
    monkeypatch.setattr(Desk, "phone", 0.9)
    client.says.given = {"phone": 0.05, "nothing": 0.95}
    with client.websocket_connect(INSPECT) as socket:
        seen = play(socket, 12)
    [phone] = [c for c in seen["inspection"]["candidates"] if c["names"][0][0] == "phone"]
    assert phone["state"] == "unsure"
    assert phone["reason"] == "From near by there is nothing: a hand, clothes or a wall"


def test_monitoring_is_not_told_any_of_that(client):
    with client.websocket_connect("/monitor") as socket:
        assert "inspection" not in play(socket, 2)
        # nor does it have the Inspector's switches
        socket.send_text(json.dumps({"options": {"way": "whole"}}))
        assert closed_with(socket) == 4400
    with client.websocket_connect("/monitor") as socket:
        socket.send_text(json.dumps({"look": True}))
        assert closed_with(socket) == 4400


def test_nothing_of_it_is_kept(client):
    with client.websocket_connect(INSPECT) as socket:
        play(socket, 8)
        assert client.get("/monitor").json()["watching"]["inspecting"] is True
        # It isn't somebody being at home, nor part of the day
        assert client.get("/monitor/presence").json() is None
        summary = client.get("/monitor/summary?timezone=UTC").json()
        socket.send_text(json.dumps({"camera_status": "paused"}))
        assert socket.receive_json()["camera_status"] == "paused"
    assert client.get("/monitor/sessions").json() in ([], {"sessions": []})
    assert "mouse" not in json.dumps(summary)
    assert client.asked == []


def test_it_does_not_end_monitoring_unless_told_to(client):
    with client.websocket_connect("/monitor?camera_id=room") as monitoring:
        play(monitoring, 2)
        with client.websocket_connect(INSPECT) as refused:
            assert closed_with(refused) == IN_USE
        assert play(monitoring, 1, NOW + 500)["camera_id"] == "room"  # it goes on
        with client.websocket_connect(f"{INSPECT}&takeover=1") as socket:
            assert closed_with(monitoring) == TAKEN_OVER
            assert "inspection" in play(socket, 1)


def test_monitoring_takes_over_from_it_and_so_does_another_of_its_windows(client):
    with client.websocket_connect(INSPECT) as first:
        play(first, 1)
        with client.websocket_connect(INSPECT) as second:
            assert closed_with(first) == TAKEN_OVER
            play(second, 1)
            with client.websocket_connect("/monitor") as monitoring:
                assert closed_with(second) == TAKEN_OVER
                play(monitoring, 1)
                assert client.get("/monitor").json()["watching"]["inspecting"] is False


@pytest.mark.parametrize("way", ["whole", "hands", "both"])
def test_the_ways_of_finding_things(client, way):
    with client.websocket_connect(INSPECT) as socket:
        socket.send_text(json.dumps({"options": {"way": way, "skeleton": True}}))
        assert socket.receive_json() == {"type": "options", "way": way, "skeleton": True}
        seen = play(socket, 8)
    assert seen["inspection"]["way"] == way
    # With hands alone, what only the whole picture has isn't there; people still are
    assert [t["category"] for t in seen["object_tracks"]] == ([] if way == "hands" else ["mouse"])
    assert len(seen["people"]) == 1
    if way == "whole":
        assert seen["inspection"]["crops"] == []


@pytest.mark.parametrize(
    "message",
    [
        {"options": {"way": "sideways"}},
        {"options": {"way": ["whole"]}},
        {"options": {"paths": {"objects": True, "closer": True, "movement": True, "video": True}}},
        {"look": False},
        {"look": True, "options": {"way": "whole"}},
    ],
)
def test_messages_it_does_not_know_end_the_connection(client, message):
    with client.websocket_connect(INSPECT) as socket:
        socket.send_text(json.dumps(message))
        assert closed_with(socket) == 4400


def test_asking_for_a_closer_look(client):
    with client.websocket_connect(INSPECT) as socket:
        socket.send_text(json.dumps({"look": True}))  # before there is anything to look at
        assert socket.receive_json() == {"type": "look"}
        play(socket, 2)
        socket.send_text(json.dumps({"look": True}))
        assert socket.receive_json() == {"type": "look"}
        assert play(socket, 1, NOW + 900)["frame_id"] == 2


# Judgements


def test_every_kind_is_listed_once_with_its_limit(client):
    found = client.get("/inspector/kinds").json()
    assert [kind["name"] for kind in found["kinds"]] == list(KINDS)
    kinds = {kind["name"]: kind for kind in found["kinds"]}
    assert kinds["phone"]["label"] == "cell phone" and kinds["mouse"]["title"] == "Computer mouse"
    assert kinds["cup"]["actions"] and not kinds["clock"]["actions"]
    assert found["limits"]["people"] == 0.55  # as it was before objects had limits of their own
    assert len(found["situations"]) == 13


def judge(client, verdict, predicted=None, expected=None, **details):
    body = {"verdict": verdict, "predicted": predicted, "expected": expected, "details": details}
    return client.post("/inspector/feedback", json=body)


SEEN = {
    "confidence": 0.62, "sources": ["whole", "closer"], "names": [["remote", 0.62], ["phone", 0.3]],
    "state": "confirmed", "reason": "Seen repeatedly, and a closer look agrees", "track": 4,
    "seconds": 3.2, "width": 52, "height": 30, "picture_width": 1280, "picture_height": 720,
    "way": "both", "detector": "dfine_n", "situation": "in one hand", "outcome": "wrong name",
}  # fmt: skip


def test_judgements_are_kept_and_summed_up(client, tmp_path):
    assert client.get("/inspector/feedback").json()["summary"]["tested"] == 0
    first = judge(client, "incorrect", "remote", "mouse", **SEEN)
    assert first.status_code == 201 and first.json()["details"] == SEEN
    judge(client, "incorrect", "remote", "mouse")
    judge(client, "incorrect", "phone", "other")
    judge(client, "correct", "mouse")
    judge(client, "missed", expected="clock", situation="on the desk", outcome="never detected")
    judge(client, "unknown", "handbag")
    judge(client, "correct", expected="nothing", situation="empty hands")
    found = client.get("/inspector/feedback").json()
    summary = found["summary"]
    assert [summary[n] for n in ("tested", "correct", "incorrect", "missed", "unknown")] == [
        7, 2, 3, 1, 1,
    ]  # fmt: skip
    assert summary["confused"][0] == {"expected": "mouse", "predicted": "remote", "times": 2}
    mouse = next(k for k in summary["kinds"] if k["kind"] == "mouse")
    assert (mouse["tested"], mouse["correct"], mouse["incorrect"]) == (3, 1, 2)
    assert found["entries"][0]["expected"] == "nothing"  # the latest first
    # They are still there after a restart
    with TestClient(create_app(tmp_path / "other")) as other:
        assert other.get("/inspector/feedback").json()["entries"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"verdict": "perhaps", "predicted": "cup"},
        {"verdict": "correct"},  # what was?
        {"verdict": "correct", "predicted": "cup", "expected": "glass"},
        {"verdict": "correct", "predicted": "cup", "expected": "nothing"},
        {"verdict": "incorrect", "predicted": "cup", "expected": "cup"},
        {"verdict": "incorrect", "predicted": "unicorn", "expected": "cup"},
        {"verdict": "missed", "predicted": "cup", "expected": "cup"},
        {"verdict": "missed"},
        {"verdict": "missed", "expected": "nothing"},
        {"verdict": "correct", "predicted": "cup", "image": "data:image/jpeg;base64,AAAA"},
        {"verdict": "correct", "predicted": "cup", "details": {"picture": "AAAA"}},
        {"verdict": "correct", "predicted": "cup", "details": {"confidence": 3}},
        {"verdict": "correct", "predicted": "cup", "details": {"reason": "x" * 201}},
        {"verdict": "correct", "predicted": "cup", "details": {"names": [["<b>", 0.5]]}},
    ],
)
def test_what_makes_no_sense_is_refused_and_so_are_pictures(client, body):
    assert client.post("/inspector/feedback", json=body).status_code == 422
    assert client.get("/inspector/feedback").json()["summary"]["tested"] == 0


def test_export(client):
    judge(client, "incorrect", "remote", "mouse", **SEEN)
    judge(client, "missed", expected="clock", reason="=HYPERLINK(1)")
    found = client.get("/inspector/feedback/export?format=json")
    assert found.headers["content-disposition"] == 'attachment; filename="object-feedback.json"'
    assert [e["verdict"] for e in found.json()["entries"]] == ["missed", "incorrect"]
    assert found.json()["summary"]["tested"] == 2
    text = client.get("/inspector/feedback/export?format=csv")
    assert text.headers["content-type"].startswith("text/csv")
    missed, wrong = csv.DictReader(io.StringIO(text.text))
    assert (wrong["predicted"], wrong["expected"], wrong["confidence"]) == (
        "remote",
        "mouse",
        "0.62",
    )
    assert wrong["names"] == "remote 0.62; phone 0.3" and wrong["sources"] == "whole; closer"
    assert missed["reason"] == "'=HYPERLINK(1)" and missed["confidence"] == ""
    assert client.get("/inspector/feedback/export?format=xml").status_code == 422


def test_deleting(client):
    first = judge(client, "correct", "cup").json()["id"]
    judge(client, "correct", "mouse")
    assert client.delete(f"/inspector/feedback/{first}").status_code == 204
    assert client.delete(f"/inspector/feedback/{first}").status_code == 404
    assert client.delete("/inspector/feedback").json() == {"deleted": 1}
    assert client.get("/inspector/feedback").json()["entries"] == []


def test_there_is_an_end_to_it(client, monkeypatch):
    monkeypatch.setattr("demo_api.inspector.MOST", 1)
    assert judge(client, "correct", "cup").status_code == 201
    assert judge(client, "correct", "cup").status_code == 409


def test_it_is_the_owners_alone(tmp_path):
    with TestClient(create_app(tmp_path, hosted=True), base_url="https://testserver") as visitor:
        for path in ("/inspector/kinds", "/inspector/feedback", "/inspector/feedback/export"):
            assert visitor.get(path).status_code in (401, 403)
        assert visitor.delete("/inspector/feedback").status_code in (401, 403)
    with TestClient(create_app(tmp_path / "here")) as client:
        elsewhere = {"origin": "https://elsewhere.example"}
        assert client.delete("/inspector/feedback", headers=elsewhere).status_code == 403


def test_the_detector_can_be_chosen_when_the_program_starts(client, monkeypatch):
    """Only one whose limits for people are known: the others would count people wrongly."""
    limits = lambda: client.get("/inspector/kinds").json()["limits"]  # noqa: E731
    running = lambda: client.get("/monitor").json()["detector"]  # noqa: E731
    assert (running()["model"], running()["input_size"]) == ("dfine_n", 512)
    assert limits()["people"] == 0.55
    monkeypatch.setenv("MONITOR_DETECTOR", "dfine_s")
    assert (running()["model"], running()["input_size"]) == ("dfine_s", 640)
    assert limits()["people"] == 0.65
    for wrong in ("yolox_m", "no such thing", ""):
        monkeypatch.setenv("MONITOR_DETECTOR", wrong)
        assert monitor.chosen_detector() == "dfine_n"


def test_the_chosen_detector_is_the_one_loaded(monkeypatch):
    monkeypatch.setenv("MONITOR_DETECTOR", "dfine_s")
    monkeypatch.setattr(monitor, "SceneDetector", lambda name: f"loaded {name}")
    assert monitor.Monitor()._load() == "loaded dfine_s"
