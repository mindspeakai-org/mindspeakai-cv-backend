"""What people do with things: shown live, kept as history, named and deleted with whoever did it.

The detector and the pose reader are stand-ins playing a script: someone sitting takes a bottle,
drinks from it and puts it back. Whether that is recognised in real video isn't tested here.
"""

import json

import numpy as np
import pytest
from cvpipeline.pose import Pose
from cvpipeline.scene import Detection
from fastapi.testclient import TestClient
from test_monitor import frame

from demo_api import app as app_module
from demo_api.app import create_app
from demo_api.monitor import Monitor
from demo_api.store import Store

NOW = 1_790_000_000_000
PERSON = (60, 20, 180, 230)  # in a picture of 320 by 240
LAP, TABLE, MOUTH = (140, 150), (220, 150), (124, 62)
STOPS = [
    (0, LAP), (2, LAP), (2.8, TABLE), (3.2, TABLE), (4.4, MOUTH), (6.4, MOUTH), (7.6, TABLE),
    (8, TABLE), (8.8, LAP),
]  # fmt: skip


def hand(t):
    times = [stop[0] for stop in STOPS]
    return tuple(float(np.interp(t, times, [stop[1][axis] for stop in STOPS])) for axis in (0, 1))


class Script:
    """The detector and the pose reader, both at the time of the latest frame."""

    model, input_size, min_confidence, weak_people = "fake", 512, 0.35, 0.1
    weak_objects = 0.2

    def __init__(self):
        self.now = 0.0

    def detect(self, image, weak_people=None, weak_objects=None):
        x, y = hand(self.now) if 3.2 <= self.now <= 7.6 else TABLE
        bottle = (round(x - 6), round(y - 18), round(x + 6), round(y + 14))
        return [Detection(0, "person", PERSON, 0.9), Detection(39, "bottle", bottle, 0.8)]

    def estimate(self, image, key, box, time_ms, others=()):
        points = np.zeros((33, 3))
        spots = {
            0: (120, 52), 7: (130, 51), 8: (110, 51), 9: (124, 60), 10: (116, 60), 11: (140, 80),
            12: (100, 80), 23: (135, 150), 24: (105, 150), 25: (137, 180), 26: (103, 180),
            27: (137, 225), 28: (103, 225), 14: (85, 120), 16: (100, 150),
        }  # fmt: skip
        for index, spot in spots.items():
            points[index] = (*spot, 0.95)
        x, y = hand(self.now)
        points[13] = ((140 + x) / 2 + 5, (80 + y) / 2 + 25, 0.95)
        points[15] = points[17] = points[19] = (x, y, 0.95)
        return Pose(points, time_ms / 1000)

    def release(self, key):
        pass


class NoFingers:
    """A hand model that never finds a hand, without loading one."""

    problem, loaded = None, True

    def read(self, *args):
        return None


@pytest.fixture
def client(tmp_path, monkeypatch):
    script = Script()

    def make(**kw):
        return Monitor(load=lambda: script, human=lambda: (script, None, {}), hands=NoFingers, **kw)

    monkeypatch.setattr(app_module, "Monitor", make)
    with TestClient(create_app(tmp_path)) as client:
        client.script = script
        yield client


def play(client, socket, start, end, fps=10):
    answers = []
    for i in range(round((end - start) * fps)):
        client.script.now = start + i / fps
        socket.send_bytes(frame(NOW + round(client.script.now * 1000)))
        answers.append(socket.receive_json())
        assert answers[-1]["type"] == "observation", answers[-1]
    return answers


def only_session(client):
    [session] = client.get("/monitor/sessions").json()
    return client.get(f"/monitor/sessions/{session['id']}").json()


DONE = ["reached", "picked_up", "drinking_started", "drinking_finished", "placed_down"]


def test_drinking_is_shown_live_and_kept(client):
    with client.websocket_connect("/monitor?camera_id=lounge") as socket:
        answers = play(client, socket, 0, 6)
        seen = answers[-1]
        [track] = seen["tracks"]
        assert track["posture"]["state"] == "sitting"  # beside what they do, not instead of it
        assert [a["kind"] for a in track["actions"]] == ["drinking", "holding"]
        [bottle] = seen["object_tracks"]
        assert (bottle["id"], bottle["held_by"]) == ("bottle_01", track["track_id"])
        assert seen["relationships"][0]["relation"] == "near_mouth"
        assert "interaction_ms" in seen["metrics"]
        answers += play(client, socket, 6, 11)
        told = [e["kind"] for a in answers for e in a["events"]]
        assert [k for k in told if k in DONE] == DONE
    kept = only_session(client)
    assert [e["kind"] for e in kept["events"] if e["kind"] in DONE] == DONE
    actions = {a["kind"]: a for a in kept["actions"]}
    assert set(actions) == {"holding", "drinking"} and len(kept["actions"]) == 2
    drinking = actions["drinking"]
    assert (drinking["object"], drinking["category"], drinking["hand"]) == (
        "bottle_01", "bottle", "left",
    )  # fmt: skip
    assert 1500 <= drinking["ended_at"] - drinking["started_at"] <= 3000
    assert drinking["source"] == "rules" and drinking["quality"] == "strong"
    assert ["The bottle was raised to the mouth", True] in drinking["signs"]
    assert (drinking["person_id"], drinking["name"]) == (None, None)


def test_saying_later_who_it_was_names_what_they_did(client):
    with client.websocket_connect("/monitor") as socket:
        play(client, socket, 0, 11)
    person = client.post("/people", json={"name": "Rahul", "consent": True}).json()["id"]
    [segment] = only_session(client)["segments"]
    client.put(f"/monitor/segments/{segment['id']}/person", json={"person_id": person})
    kept = only_session(client)
    assert {a["name"] for a in kept["actions"]} == {"Rahul"}
    assert {e["name"] for e in kept["events"] if e["kind"] in DONE} == {"Rahul"}
    # and deleting them deletes it, leaving no trace of what they did
    client.delete(f"/people/{person}")
    kept = only_session(client)
    assert kept["actions"] == [] and not [e for e in kept["events"] if e["kind"] in DONE]


def test_deleting_someone_in_the_middle_of_it(client):
    person = client.post("/people", json={"name": "Rahul", "consent": True}).json()["id"]
    with client.websocket_connect("/monitor") as socket:
        seen = play(client, socket, 0, 5.5)[-1]
        segment = seen["tracks"][0]["segment_id"]
        client.put(f"/monitor/segments/{segment}/person", json={"person_id": person})
        client.delete(f"/people/{person}")
        play(client, socket, 5.5, 11)
    kept = only_session(client)
    assert {a["name"] for a in kept["actions"]} == {None}
    assert all(a["started_at"] >= NOW + 5400 for a in kept["actions"])
    assert "Rahul" not in json.dumps(kept)


def test_deleting_a_session_deletes_what_was_done_in_it(client, tmp_path):
    with client.websocket_connect("/monitor") as socket:
        play(client, socket, 0, 9)
    session = only_session(client)["session"]["id"]

    def rows(table):
        with Store(tmp_path).connect() as db:
            return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    assert rows("monitor_actions") == 2
    client.delete(f"/monitor/sessions/{session}")
    assert rows("monitor_actions") == rows("monitor_events") == rows("monitor_segments") == 0


def test_a_camera_lost_in_the_middle_ends_it(client):
    with client.websocket_connect("/monitor") as socket:
        play(client, socket, 0, 5.5)
        socket.send_text(json.dumps({"camera_status": "disconnected"}))
        socket.receive_json()
        kept = only_session(client)
        assert {a["kind"] for a in kept["actions"]} == {"holding", "drinking"}
        assert all(a["ended_at"] <= NOW + 5500 for a in kept["actions"])
        play(client, socket, 20, 23)
    kept = only_session(client)
    assert len(kept["actions"]) == 2
    assert not [e for e in kept["events"] if e["kind"] in ("placed_down", "drinking_finished")]
