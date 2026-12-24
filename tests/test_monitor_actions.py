"""What people do with things: shown live, kept as history, named and deleted with whoever did it.

The detector and the pose reader are stand-ins playing a script: someone sitting takes a bottle,
drinks from it and puts it back. So is the video model, which says of them what a test has it say.
Whether any of that is recognised in real video isn't tested here.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from acting import Pictures
from cvpipeline.pose import Pose
from cvpipeline.scene import Detection
from cvpipeline.video_actions import VideoReader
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
        self.missed = False  # the bottle is never found

    def detect(self, image, weak_people=None, weak_objects=None):
        x, y = hand(self.now) if 3.2 <= self.now <= 7.6 else TABLE
        bottle = (round(x - 6), round(y - 18), round(x + 6), round(y + 14))
        found = [Detection(0, "person", PERSON, 0.9), Detection(39, "bottle", bottle, 0.8)]
        return found[:1] if self.missed else found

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


class Video(Pictures):
    """Says `saying(t)` of whoever it is shown, `t` seconds into the script, once that is set."""

    def __init__(self):
        super().__init__(lambda who, at: self.saying(at))
        self.saying = None
        self.closed = False

    def answer(self, who):
        return super().answer(who) if self.saying else None

    def close(self):
        self.closed = True


@pytest.fixture
def client(tmp_path, monkeypatch):
    script, video = Script(), Video()

    def make(**kw):
        return Monitor(
            load=lambda: script, human=lambda: (script, None, {}), hands=NoFingers,
            video=lambda: client.video, **kw,
        )  # fmt: skip

    monkeypatch.setattr(app_module, "Monitor", make)
    client = SimpleNamespace(video=video)
    with TestClient(create_app(tmp_path)) as opened:
        opened.script, opened.video = script, video
        yield opened
    assert video.closed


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
    # and it is remembered of them: what, how often, for how long and with which hand
    memory = client.get(f"/people/{person}/memory").json()
    done = {(d["kind"], d["category"]): d for d in memory["actions"]}
    assert set(done) == {("drinking", "bottle"), ("holding", "bottle")}
    drinking = done[("drinking", "bottle")]
    assert (drinking["times"], drinking["sessions"]) == (1, 1)
    assert (drinking["hand"], drinking["hand_times"], drinking["hand_known"]) == ("left", 1, 1)
    assert 1.5 <= drinking["usual_seconds"] == drinking["seconds"] <= 3
    [drink] = [a for a in kept["actions"] if a["kind"] == "drinking"]
    assert drinking["last"] == drink["ended_at"]
    assert client.get(f"/people/{person}/memory?source=video").json()["actions"] == []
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


# When the bottle isn't found


def drinks(t):
    return {"drinking": 0.8} if 4.8 <= t <= 7 else {"drinking": 0.02}


def options(socket, **chosen):
    socket.send_text(json.dumps({"options": chosen}))
    assert socket.receive_json() == {"type": "options", **chosen}


def test_drinking_from_something_that_is_not_found(client):
    client.script.missed, client.video.saying = True, drinks
    with client.websocket_connect("/monitor") as socket:
        [track] = play(client, socket, 0, 6)[-1]["tracks"]
        assert track["posture"]["state"] == "sitting"
        [action] = [a for a in track["actions"] if a["kind"] == "drinking"]
        assert (action["object"], action["category"]) == (None, None)
        assert "video" in action["source"].split("+") and action["quality"] in ("weak", "fair")
        assert ["In the pictures it looks like drinking", True] in action["signs"]
        play(client, socket, 6, 11)
    kept = only_session(client)
    [drinking] = [a for a in kept["actions"] if a["kind"] == "drinking"]
    assert drinking["object"] is None and "video" in drinking["source"]
    assert 1500 <= drinking["ended_at"] - drinking["started_at"] <= 3500
    told = [e for e in kept["events"] if e["kind"] in ("drinking_started", "drinking_finished")]
    assert [e["detail"]["action"] for e in told] == [drinking["id"]] * 2


def test_the_last_thing_somebody_did(client):
    with client.websocket_connect("/monitor") as socket:
        going = play(client, socket, 0, 6)[-1]["tracks"][0]
        assert going["last_action"] is None  # it goes on
        [track] = play(client, socket, 6, 11)[-1]["tracks"]
        last = track["last_action"]
    assert track["actions"] == [] and (last["kind"], last["category"]) == ("drinking", "bottle")
    assert NOW + 6000 <= last["ended_at"] <= NOW + 7500 and 1.5 <= last["seconds"] <= 3


def test_ways_of_recognising_can_be_switched_off_and_on(client):
    client.script.missed, client.video.saying = True, drinks
    ways = {"objects": True, "closer": True, "movement": True, "video": False}
    with client.websocket_connect("/monitor") as socket:
        options(socket, paths=ways)
        seen = play(client, socket, 0, 11)
        done = [a["kind"] for s in seen for track in s["tracks"] for a in track["actions"]]
        assert "drinking" not in done
        assert "video_ms" not in seen[-1]["metrics"] and not client.video.shown
    # A new connection begins with all of them, and they can be switched while it goes on
    with client.websocket_connect("/monitor") as socket:
        seen = play(client, socket, 0, 6)[-1]
        assert "drinking" in [a["kind"] for a in seen["tracks"][0]["actions"]]
        assert "video_ms" in seen["metrics"]
        options(socket, paths=ways)
        seen = play(client, socket, 6, 6.2)[-1]
        assert "drinking" not in [a["kind"] for a in seen["tracks"][0]["actions"]]


def test_with_things_alone_it_is_what_it_was_before(client):
    client.video.saying = drinks
    alone = {"objects": True, "closer": False, "movement": False, "video": False}
    with client.websocket_connect("/monitor") as socket:
        options(socket, paths=alone)
        play(client, socket, 0, 11)
    kept = only_session(client)
    assert {(a["kind"], a["source"]) for a in kept["actions"]} == {
        ("holding", "rules"), ("drinking", "rules"),
    }  # fmt: skip
    assert [e["kind"] for e in kept["events"] if e["kind"] in DONE] == DONE


def test_what_each_way_makes_of_somebody_only_when_asked_for(client):
    client.video.saying = drinks
    with client.websocket_connect("/monitor") as socket:
        assert "paths" not in play(client, socket, 0, 5)[-1]["tracks"][0]
        options(socket, diagnosis=True)
        found = play(client, socket, 5, 6)[-1]["tracks"][0]["paths"]
        assert found["rules"]["kind"] == "drinking" and found["rules"]["category"] == "bottle"
        assert found["video"]["kind"] == "drinking" and found["video"]["sure"]
        assert found["movement"] and found["watching"] and isinstance(found["missing"], list)
        options(socket, diagnosis=False, skeleton=True)
        [track] = play(client, socket, 6, 6.3)[-1]["tracks"]
        assert "paths" not in track and len(track["pose"]["points"]) == 33


def test_what_becomes_better_known_is_one_thing_in_the_history(client):
    client.script.missed = True

    def says(t):
        if t < 4.6 or t > 7:
            return {"drinking": 0.02}
        return {"eating": 0.35, "drinking": 0.35} if t < 6 else {"drinking": 0.9}

    client.video.saying = says
    client.script.now = 0.0
    with client.websocket_connect("/monitor") as socket:
        first = [a["kind"] for a in play(client, socket, 0, 6)[-1]["tracks"][0]["actions"]]
        assert first == ["hand_at_mouth"]
        play(client, socket, 6, 11)
    kept = only_session(client)
    [action] = [a for a in kept["actions"] if a["kind"] in ("drinking", "hand_at_mouth")]
    assert action["kind"] == "drinking"
    told = [e for e in kept["events"] if (e["detail"] or {}).get("action") == action["id"]]
    assert [e["kind"] for e in told] == ["hand_at_mouth", "drinking_started", "drinking_finished"]


def test_without_the_video_model_everything_else_goes_on(tmp_path, monkeypatch):
    def broken():
        raise OSError("not downloaded, and there is no internet")

    script = Script()
    monkeypatch.setattr(
        app_module,
        "Monitor",
        lambda **kw: Monitor(
            load=lambda: script, human=lambda: (script, None, {}), hands=NoFingers,
            video=lambda: VideoReader(broken, background=False), **kw,
        ),
    )  # fmt: skip
    with TestClient(create_app(tmp_path)) as client:
        client.script = script
        assert client.get("/monitor").json()["human"]["video"] == "not_loaded"
        with client.websocket_connect("/monitor") as socket:
            seen = play(client, socket, 0, 6)[-1]
            assert [a["kind"] for a in seen["tracks"][0]["actions"]] == ["drinking", "holding"]
        human = client.get("/monitor").json()["human"]
        assert human["video"] == "unavailable" and "no internet" in human["problems"]["video"]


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
