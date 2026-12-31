"""Following people through /monitor, and the history it keeps.

Controlled simulations: a stand-in detector reports whatever boxes a test sets, a stand-in pose
reader sees everyone sitting, and a stand-in face reader shows enrolled faces on cue.
"""

import json
import sqlite3
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest
from cvpipeline.faces import Face
from cvpipeline.pose import Pose
from cvpipeline.room import Event, Interval, Segment
from cvpipeline.scene import Detection
from fastapi.testclient import TestClient
from test_monitor import NOW, NoPictures, closed_with, frame

from demo_api import app as app_module
from demo_api import monitor as monitor_module
from demo_api.app import create_app
from demo_api.history import FOREVER, RETENTION_DAYS, Conflict, History, PersonNotFound
from demo_api.monitor import Monitor
from demo_api.store import Store

DAY = datetime.fromtimestamp(NOW / 1000, UTC).date().isoformat()
LEFT, RIGHT = (20, 60, 120, 200), (190, 60, 290, 200)  # two people sitting, in a 320 x 240 frame
SITTING = {  # a side view, as fractions of the box
    0: (0.35, 0.05),
    11: (0.28, 0.15),
    12: (0.32, 0.15),
    23: (0.28, 0.55),
    24: (0.32, 0.55),
    25: (0.68, 0.55),
    26: (0.72, 0.57),
    27: (0.68, 0.95),
    28: (0.72, 0.97),
}


class People:
    """A detector that finds whoever the test says is there."""

    model, input_size, min_confidence, weak_people = "fake", 416, 0.35, 0.1
    weak_objects = 0.2

    def __init__(self):
        self.boxes = [LEFT]

    def detect(self, bgr, weak_people=None, weak_objects=None):
        return [Detection(0, "person", box, 0.9) for box in self.boxes]


class Poses:
    def __init__(self):
        self.released = []

    def estimate(self, image, key, box, time_ms, others=()):
        x1, y1, x2, y2 = box
        points = np.zeros((33, 3))
        for i, (fx, fy) in SITTING.items():
            points[i] = (x1 + fx * (x2 - x1), y1 + fy * (y2 - y1), 0.95)
        return Pose(points, time_ms / 1000)

    def release(self, key):
        self.released.append(key)


# What is said of a face nobody has seen
UNSEEN = {"confidence": None, "alike": None, "face_seen": None, "likely": None}


class Faces:
    """Shows, at the top of each box in `showing`, the face of the person given."""

    def __init__(self):
        self.showing: dict[tuple, int] = {}

    def find(self, image):
        found = []
        for (x1, y1, x2, _), who in self.showing.items():
            nose_x = x1 + 0.35 * (x2 - x1)
            found.append(Face(np.array([nose_x - 15, y1, 30, 30], np.float32), np.array([who])))
        return found

    def find_in(self, image, box, least):
        return self.find(image)

    def embed(self, image, face):
        return np.eye(128, dtype=np.float32)[int(face.raw[0])]

    def face_in(self, image, box):
        """Whether one of the faces shown is inside the box."""
        for face in self.find(image):
            x, y = face.box[0] + face.box[2] / 2, face.box[1] + face.box[3] / 2
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                return 0.9
        return 0.0


@pytest.fixture
def parts(monkeypatch):
    detector, poses, faces = People(), Poses(), Faces()

    def make(**kw):
        human = lambda: (poses, faces, {})  # noqa: E731
        return Monitor(load=lambda: detector, human=human, video=NoPictures, **kw)

    monkeypatch.setattr(app_module, "Monitor", make)
    return detector, poses, faces


@pytest.fixture
def client(tmp_path, parts):
    with TestClient(create_app(tmp_path)) as client:
        yield client


def play(socket, start, seconds, fps=10):
    """Send `seconds` of frames from `start` seconds after NOW; return the last answer."""
    seen = None
    for i in range(round(seconds * fps)):
        socket.send_bytes(frame(NOW + round((start + i / fps) * 1000)))
        seen = socket.receive_json()
        assert seen["type"] == "observation"
    return seen


def send(socket, message):
    socket.send_text(json.dumps(message))
    return socket.receive_json()


def add_person(client, name):
    return client.post("/people", json={"name": name, "consent": True}).json()["id"]


def only_session(client):
    [session] = client.get("/monitor/sessions").json()
    return client.get(f"/monitor/sessions/{session['id']}").json()


def summary(client, **query):
    return client.get("/monitor/summary", params={"date": DAY, "tz": "UTC", **query}).json()


def seconds(found, person_id, posture="sitting"):
    row = next((p for p in found["people"] if p["person_id"] == person_id), None)
    return row["seconds"][posture] if row else 0


def test_people_are_followed_live(client):
    with client.websocket_connect("/monitor?camera_id=lounge") as socket:
        seen = play(socket, 0, 3)
        # What was there before is all still there.
        assert seen["people"][0]["bbox"] == list(LEFT) and seen["metrics"]["inference_ms"] >= 0
        assert seen["room"]["occupancy"] == "occupied" and seen["room"]["followed"] == 1
        [track] = seen["tracks"]
        assert track["track_id"] == 1 and track["state"] == "confirmed" and track["observed"]
        assert track["identity"] == {
            "person_id": None,
            "source": None,
            "status": "unidentified",
            "name": None,
            **UNSEEN,
        }
        assert track["posture"]["state"] == "sitting" and track["posture"]["seconds"] > 2
        assert "points" not in track["pose"] and track["pose"]["available"]  # unless asked for
        assert {"tracking_ms", "pose_ms", "face_ms", "poses", "faces"} <= set(seen["metrics"])
        watching = client.get("/monitor").json()["watching"]
        assert watching["session_id"] == seen["session_id"]
        assert watching["room"]["occupancy"] == "occupied" and len(watching["tracks"]) == 1
    status = client.get("/monitor").json()
    assert status["watching"] is None
    assert status["human"] == {
        "pose": "loaded",
        "faces": "loaded",
        "hands": "not_loaded",  # nothing here is near a hand
        "video": "not_loaded",  # and none comes up
        "judge": "not_loaded",  # nor is anything called a phone
        "problems": {},
        "posture": "learned",
    }


def test_skeletons_only_when_asked_for(client):
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 1)
        assert send(socket, {"options": {"skeleton": True}}) == {
            "type": "options",
            "skeleton": True,
        }
        points = play(socket, 1, 0.3)["tracks"][0]["pose"]["points"]
        assert len(points) == 33 and all(len(p) == 3 for p in points)
        send(socket, {"options": {"skeleton": False}})
        assert "points" not in play(socket, 1.3, 0.3)["tracks"][0]["pose"]


@pytest.mark.parametrize(
    "text",
    [
        '{"options": {"skeleton": "yes"}}',
        '{"options": {"skeleton": true, "faces": true}}',
        '{"options": true}',
        '{"options": {"skeleton": true}, "camera_status": "paused"}',
        '{"options": {}}',
        '{"options": {"diagnosis": 1}}',
        '{"options": {"paths": true}}',
        '{"options": {"paths": {"video": false}}}',  # all four, or it isn't said which are on
        '{"options": {"paths": {"objects": 1, "closer": 1, "movement": 1, "video": 1}}}',
    ],
)
def test_bad_options_end_the_session(client, text):
    with client.websocket_connect("/monitor") as socket:
        socket.send_text(text)
        assert closed_with(socket) == 4400


def test_watching_begins_after_the_models_have_loaded(tmp_path, parts, monkeypatch):
    # The first frame waits while the models load: by the time it's analysed it is old, and
    # starting the room with it would begin every first session with a gap.
    detector, poses, faces = parts

    def slowly():
        time.sleep(0.05)
        return poses, faces, {}

    monkeypatch.setattr(monitor_module, "SLOW_LOAD", 0.01)
    make = lambda **kw: Monitor(load=lambda: detector, human=slowly, video=NoPictures, **kw)  # noqa: E731
    monkeypatch.setattr(app_module, "Monitor", make)
    with TestClient(create_app(tmp_path)) as client:
        with client.websocket_connect("/monitor?camera_id=lounge") as socket:
            socket.send_bytes(frame(NOW))
            first = socket.receive_json()
            assert first["people"] and "session_id" not in first  # found, but not followed
            assert play(socket, 4, 2)["session_id"]  # loading took four seconds
        found = only_session(client)
    assert found["session"]["started_at"] == NOW + 4000
    assert "coverage_ended" not in [e["kind"] for e in found["events"]][:-2]
    assert [r["state"] for r in found["room"]] != [] and all(
        r["state"] != "unavailable" for r in found["room"]
    )


def test_a_session_is_kept_as_history(client):
    with client.websocket_connect("/monitor?camera_id=lounge") as socket:
        play(socket, 0, 5)
    found = only_session(client)
    session = found["session"]
    assert (session["camera_id"], session["source"], session["live"]) == ("lounge", "camera", False)
    assert session["started_at"] == NOW and session["ended_at"] == NOW + 4900
    [segment] = found["segments"]
    assert segment["track_id"] == 1 and segment["ended_by"] == "stopped"
    assert 4.0 < segment["seconds"]["sitting"] <= 4.9
    kinds = [event["kind"] for event in found["events"]]
    assert kinds[0] == "monitoring_started" and kinds[-1] == "monitoring_stopped"
    assert {"person_observed", "room_occupied", "posture_changed"} <= set(kinds)
    assert [r["state"] for r in found["room"]] == ["occupied"]  # from the first sighting
    total = summary(client)
    assert seconds(total, None) == segment["seconds"]["sitting"]  # nobody identified: unassigned
    assert total["room"]["occupied_seconds"] > 4


def test_a_pause_adds_no_time(client):
    """Scenario D: someone sits, monitoring pauses for ten seconds, then carries on."""
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 5)
        reply = send(socket, {"camera_status": "paused"})
        assert reply["camera_status"] == "paused" and reply["occupancy"] == "paused"
        assert client.get("/monitor").json()["watching"]["room"]["occupancy"] == "paused"
        send(socket, {"camera_status": "active"})
        seen = play(socket, 15, 5)  # ten seconds later
        assert seen["room"]["gaps"] == 1 and seen["room"]["covered_seconds"] < 10.1
    found = only_session(client)
    sitting = sum(s["seconds"].get("sitting", 0) for s in found["segments"])
    assert 8.5 < sitting < 10
    assert "coverage_ended" in [e["kind"] for e in found["events"]]
    total = summary(client)
    assert total["room"]["paused_seconds"] >= 10 and total["room"]["gaps"] == 1
    assert seconds(total, None) == pytest.approx(sitting, abs=0.2)


def test_a_lost_camera_is_a_gap(client):
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 3)
        assert send(socket, {"camera_status": "disconnected"})["occupancy"] == "unavailable"
        send(socket, {"camera_status": "active"})
        play(socket, 13, 3)
    total = summary(client)
    assert total["room"]["unavailable_seconds"] >= 10 and total["room"]["gaps"] == 1
    assert seconds(total, None) < 6


def test_reconnecting_starts_afresh(client):
    with client.websocket_connect("/monitor") as socket:
        first = play(socket, 0, 3)
    with client.websocket_connect("/monitor") as socket:
        seen = socket.send_bytes(frame(NOW + 4000)) or socket.receive_json()
        assert seen["session_id"] != first["session_id"]
        assert seen["tracks"] == [] and seen["room"]["occupancy"] == "uncertain"
        seen = play(socket, 4.1, 1)
        assert seen["tracks"][0]["observed_seconds"] < 1.1  # nothing carried over
    assert len(client.get("/monitor/sessions").json()) == 2


def test_a_new_window_ends_the_old_session(client, parts):
    _, poses, _ = parts
    with client.websocket_connect("/monitor?camera_id=a") as first:
        before = play(first, 0, 3)
        with client.websocket_connect("/monitor?camera_id=b") as second:
            assert closed_with(first) == 4409
            seen = play(second, 3, 0.5)
            assert seen["camera_id"] == "b" and seen["session_id"] != before["session_id"]
            [track] = seen["tracks"]  # someone new, as far as this session knows
            assert track["observed_seconds"] < 0.5 and track["posture"]["state"] == "unknown"
            sessions = client.get("/monitor/sessions").json()
            assert [s["live"] for s in sessions] == [True, False]
            old = client.get(f"/monitor/sessions/{sessions[1]['id']}").json()
            assert old["session"]["ended_at"] is not None
            assert all(s["ended_at"] is not None for s in old["segments"])
    assert len(poses.released) == 2  # each session's landmarker went back


def test_a_video_that_goes_back_is_a_new_session(client):
    with client.websocket_connect("/monitor?camera_id=clip&source=video") as socket:
        for i in range(30):
            socket.send_bytes(frame(i * 100))
            first = socket.receive_json()
        socket.send_bytes(frame(0))  # started again
        again = socket.receive_json()
        assert again["session_id"] != first["session_id"] and again["tracks"] == []
    sessions = client.get("/monitor/sessions", params={"source": "video"}).json()
    assert len(sessions) == 2 and all(s["source"] == "video" for s in sessions)
    assert client.get("/monitor/sessions", params={"source": "camera"}).json() == []
    assert summary(client)["people"] == []  # videos are never a household's history


def test_naming_correcting_and_clearing(client, tmp_path):
    """Scenario E: the owner names someone, corrects it, and the totals follow."""
    sam, alex = add_person(client, "Sam"), add_person(client, "Alex")
    with client.websocket_connect("/monitor") as socket:
        seen = play(socket, 0, 3)
        segment = seen["tracks"][0]["segment_id"]
        named = client.put(f"/monitor/segments/{segment}/person", json={"person_id": sam})
        assert named.status_code == 200
        assert named.json()["person_id"] == sam and named.json()["status"] == "assigned"
        identity = play(socket, 3, 0.2)["tracks"][0]["identity"]
        assert identity == {
            "person_id": sam,
            "source": "manual",
            "status": "assigned",
            "name": "Sam",
            **UNSEEN,
        }
        live = summary(client)  # counts what is going on, before it is saved
        assert seconds(live, sam) > 2.5 and seconds(live, None) == 0
        client.put(f"/monitor/segments/{segment}/person", json={"person_id": alex})
        play(socket, 3.2, 2)
    total = summary(client)
    assert seconds(total, sam) == 0 and 4.5 < seconds(total, alex) <= 5.1
    kinds = [e["kind"] for e in only_session(client)["events"]]
    assert "identity_assigned" in kinds and "identity_corrected" in kinds
    assert next(p for p in total["people"] if p["person_id"] == alex)["name"] == "Alex"

    # After the session: cleared, then given back to Sam.
    reply = client.put(f"/monitor/segments/{segment}/person", json={"person_id": None})
    assert reply.json()["status"] == "cleared" and reply.json()["source"] == "manual"
    assert seconds(summary(client), alex) == 0
    client.put(f"/monitor/segments/{segment}/person", json={"person_id": sam})
    before = summary(client)
    # The same after a restart.
    client.__exit__(None, None, None)
    with TestClient(create_app(tmp_path)) as again:
        assert summary(again) == before
        assert seconds(summary(again), sam) > 4.5


def test_two_people_never_share_one_identity(client, parts):
    detector, _, _ = parts
    detector.boxes = [LEFT, RIGHT]
    sam = add_person(client, "Sam")
    with client.websocket_connect("/monitor") as socket:
        tracks = play(socket, 0, 3)["tracks"]
        left, right = (t["segment_id"] for t in tracks)
        assert client.put(f"/monitor/segments/{left}/person", json={"person_id": sam}).is_success
        clash = client.put(f"/monitor/segments/{right}/person", json={"person_id": sam})
        assert clash.status_code == 409 and "same time" in clash.json()["detail"]
        detector.boxes = [RIGHT]  # Sam leaves
        play(socket, 3, 7)
        # Still at the same time, though Sam's segment has ended.
        clash = client.put(f"/monitor/segments/{right}/person", json={"person_id": sam})
        assert clash.status_code == 409
    total = summary(client)
    assert 2.5 < seconds(total, sam) < 3.5  # only the left-hand person's time
    assert seconds(total, None) > 9


def test_someone_who_left_can_be_named_afterwards(client):
    sam = add_person(client, "Sam")
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 3)
    [segment] = only_session(client)["segments"]
    reply = client.put(f"/monitor/segments/{segment['id']}/person", json={"person_id": sam})
    assert reply.json()["name"] == "Sam"
    assert seconds(summary(client), sam) == segment["seconds"]["sitting"]


def test_someone_named_who_leaves_is_named_when_they_have_left(client, parts):
    # Leaving is noticed seconds later, once they are no longer followed: the live event
    # must name them as the history does.
    detector, _, _ = parts
    detector.boxes = [LEFT, RIGHT]
    sam = add_person(client, "Sam")
    live = []
    with client.websocket_connect("/monitor") as socket:
        left = next(t for t in play(socket, 0, 3)["tracks"] if t["bbox"][0] < 100)
        client.put(f"/monitor/segments/{left['segment_id']}/person", json={"person_id": sam})
        detector.boxes = [RIGHT]
        for i in range(80):
            socket.send_bytes(frame(NOW + 3000 + i * 100))
            live += socket.receive_json()["events"]
    [gone] = [e for e in live if e["kind"] == "person_left"]
    assert (gone["track_id"], gone["person_id"], gone["name"]) == (left["track_id"], sam, "Sam")
    [stored] = [e for e in only_session(client)["events"] if e["id"] == gone["id"]]
    assert (stored["person_id"], stored["name"]) == (sam, "Sam")


def test_faces_name_people_and_names_are_sent(client, parts, tmp_path):
    _, _, faces = parts
    sam = add_person(client, "Sam")
    Store(tmp_path).set_face(sam, np.eye(128, dtype=np.float32)[[sam, sam]])
    client.post("/people", json={"name": "Someone", "consent": True})  # reads the faces again
    faces.showing = {LEFT: sam}
    with client.websocket_connect("/monitor") as socket:
        seen = play(socket, 0, 4)
        assert seen["tracks"][0]["identity"]["name"] == "Sam"
        assert seen["tracks"][0]["identity"]["status"] == "recognised"
        assert seen["room"]["recognition"] == "on"
    events = only_session(client)["events"]
    recognised = next(e for e in events if e["kind"] == "identity_recognised")
    assert recognised["name"] == "Sam" and recognised["person_id"] == sam
    # Events about a named segment are about that person.
    sitting = next(e for e in events if e["kind"] == "posture_changed")
    assert sitting["name"] == "Sam"


def test_someone_is_remembered_when_they_leave_and_come_back(client, parts, tmp_path):
    detector, _, faces = parts
    sam = add_person(client, "Sam")
    Store(tmp_path).set_face(sam, np.eye(128, dtype=np.float32)[[sam, sam]])
    alex = add_person(client, "Alex")  # reads the faces again
    assert client.get("/monitor/presence").json() is None
    faces.showing = {LEFT: sam}
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 6)
        here = client.get("/monitor/presence").json()
        [person] = here["people"]
        assert person["name"] == "Sam" and person["ended"] is None and person["at_start"]
        assert person["posture"]["state"] == "sitting" and person["seconds"] == 5.9
        assert here["unidentified"] == 0
        boxes, detector.boxes = detector.boxes, []
        faces.showing = {}
        play(socket, 6, 8)
        [person] = client.get("/monitor/presence").json()["people"]
        assert person["ended"] == "left" and person["posture"] is None
        detector.boxes, faces.showing = boxes, {LEFT: sam}
        play(socket, 14, 4)
        now = client.get("/monitor/presence").json()
        assert [(m["kind"], m["name"], m["at"] - NOW) for m in now["movements"]] == [
            ("arrived", "Sam", 0),
            ("left", "Sam", 5900),
            ("arrived", "Sam", 14_000),
        ]
        assert now["people"][0]["visits"] == 2
        memory = client.get(f"/people/{sam}/memory").json()  # while it is still going on
        assert memory["first_seen"] == NOW and memory["last_seen"] == NOW + 17_900
        assert 8 < memory["seconds"]["sitting"] <= 9.8
    after = client.get(f"/people/{sam}/memory").json()
    [session] = after["sessions"]
    assert [v["ended"] for v in session["visits"]] == ["left", "not_watched"]
    assert after["visits"] == 2 and after["observed_seconds"] == session["observed_seconds"]
    assert client.get(f"/people/{sam}/memory?source=video").json()["sessions"] == []
    assert client.get(f"/people/{alex}/memory").json()["first_seen"] is None
    assert client.get("/monitor/presence").json() is None
    # Correcting who it was moves the visit to them
    last = only_session(client)["segments"][-1]
    client.put(f"/monitor/segments/{last['id']}/person", json={"person_id": alex})
    assert client.get(f"/people/{sam}/memory").json()["visits"] == 1
    assert client.get(f"/people/{alex}/memory").json()["visits"] == 1
    assert client.delete(f"/people/{sam}").status_code == 204
    assert client.get(f"/people/{sam}/memory").status_code == 404


def test_deleting_someone_deletes_their_history(client, parts, tmp_path):
    _, _, faces = parts
    sam = add_person(client, "Sam")
    Store(tmp_path).set_face(sam, np.eye(128, dtype=np.float32)[[sam, sam]])
    client.post("/people", json={"name": "Someone", "consent": True})
    faces.showing = {LEFT: sam}
    with client.websocket_connect("/monitor") as socket:
        assert play(socket, 0, 4)["tracks"][0]["identity"]["person_id"] == sam
        assert client.delete(f"/people/{sam}").status_code == 204
        seen = play(socket, 4, 3)  # still showing the face: but nobody has it any more
        assert seen["tracks"][0]["identity"]["person_id"] is None
    assert seconds(summary(client), sam) == 0
    found = only_session(client)
    assert all(s["person_id"] is None for s in found["segments"])
    assert all(sam not in (e["person_id"], e["previous_person_id"]) for e in found["events"])


def test_deleting_history(client):
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 1)
    with client.websocket_connect("/monitor") as socket:
        seen = play(socket, 2, 1)
        live = seen["session_id"]
        assert client.delete(f"/monitor/sessions/{live}").status_code == 409
        assert client.delete("/monitor/history").json() == {"deleted_sessions": 1}
        assert [s["id"] for s in client.get("/monitor/sessions").json()] == [live]
    assert client.delete(f"/monitor/sessions/{live}").status_code == 204
    assert client.get(f"/monitor/sessions/{live}").status_code == 404
    assert client.get("/monitor/sessions").json() == []
    assert summary(client)["people"] == []


def test_doorway_settings(client):
    assert client.get("/monitor/doorway?camera_id=hall").json() == {
        "camera_id": "hall",
        "box": None,
    }
    body = {"camera_id": "hall", "box": [0.1, 0.2, 0.3, 0.9]}
    assert client.put("/monitor/doorway", json=body).json() == body
    assert client.get("/monitor/doorway?camera_id=hall").json() == body
    assert client.delete("/monitor/doorway?camera_id=hall").status_code == 204
    assert client.get("/monitor/doorway?camera_id=hall").json()["box"] is None


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("PUT", "/monitor/doorway", {"camera_id": "hall", "box": [0.3, 0.2, 0.1, 0.9]}),
        ("PUT", "/monitor/doorway", {"camera_id": "hall", "box": [0, 0, 1.5, 1]}),
        ("PUT", "/monitor/doorway", {"camera_id": "../x", "box": [0, 0, 1, 1]}),
        ("PUT", "/monitor/doorway", {"camera_id": "hall", "box": [0, 0, 1]}),
        ("PUT", "/monitor/doorway", {"camera_id": "hall", "box": [0.5, 0, 0.505, 1]}),
        ("GET", "/monitor/doorway?camera_id=a/b", None),
        ("GET", "/monitor/summary?tz=Not/AZone", None),
        ("GET", "/monitor/summary?tz=../../etc/passwd", None),
        ("GET", "/monitor/summary?date=yesterday", None),
        ("GET", "/monitor/sessions?limit=0", None),
        ("GET", "/monitor/sessions?source=screen", None),
        ("GET", "/monitor/sessions/not-an-id", None),
        ("PUT", f"/monitor/segments/{'a' * 32}/person", {"person": 1}),
        ("PUT", f"/monitor/segments/{'g' * 32}/person", {"person_id": None}),
    ],
)
def test_bad_requests_are_refused(client, method, path, body):
    assert client.request(method, path, json=body).status_code == 422


def test_unknown_things_are_not_found(client):
    with client.websocket_connect("/monitor") as socket:
        segment = play(socket, 0, 3)["tracks"][0]["segment_id"]
        missing = client.put(f"/monitor/segments/{segment}/person", json={"person_id": 99})
        assert missing.status_code == 404
    unknown = f"/monitor/segments/{'a' * 32}/person"
    assert client.put(unknown, json={"person_id": None}).status_code == 404
    assert client.get(f"/monitor/sessions/{'a' * 32}").status_code == 404
    assert client.delete(f"/monitor/sessions/{'a' * 32}").status_code == 404


def test_a_day_is_counted_in_the_browsers_time_zone(client):
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 3)  # just after midnight, UTC
    assert seconds(summary(client), None) > 2
    # In New York it was still the evening before.
    assert summary(client, tz="America/New_York")["people"] == []
    found = summary(client, tz="America/New_York", date="2025-12-18")
    assert found["timezone"] == "America/New_York" and seconds(found, None) > 2


# The history itself


def segment(session="s" * 32, start=0, end=1000, person=None):
    return Segment("g" + str(start), session, 1, start, end, True, person)


def test_saving_twice_changes_nothing(tmp_path):
    history = History(Store(tmp_path))
    session = {"id": "s" * 32, "camera_id": "c", "source": "camera", "started_at": 0}
    records = [
        segment(),
        Interval("i1", "g0", "sitting", 0, 500),
        Event("e1", "s" * 32, "person_observed", 0, 1, "g0"),
    ]
    for _ in range(3):
        history.save(session, records, 1000)
    found = history.session("s" * 32)
    assert len(found["segments"]) == 1 and len(found["events"]) == 1
    assert found["segments"][0]["seconds"] == {"sitting": 0.5}
    # A record saved again with a later end is the same record, longer.
    history.save(session, [Interval("i1", "g0", "sitting", 0, 900)], 1000)
    assert history.session("s" * 32)["segments"][0]["seconds"] == {"sitting": 0.9}


def test_what_a_stopped_backend_left_open_is_ended(tmp_path):
    store = Store(tmp_path)
    history = History(store)
    session = {"id": "s" * 32, "camera_id": "c", "source": "camera", "started_at": 0}
    open_segment = Segment("g0", "s" * 32, 1, 0)
    history.save(session, [open_segment, Interval("i1", "g0", "sitting", 0, 4000)], 5000)
    History(store).start()  # the backend starts again
    found = history.session("s" * 32)
    assert found["session"]["ended_at"] == 5000
    assert found["segments"][0]["ended_at"] == 4000
    assert found["segments"][0]["ended_by"] == "interrupted"


def test_old_history_is_deleted(tmp_path):
    store = Store(tmp_path)
    history = History(store)
    session = {"id": "s" * 32, "camera_id": "c", "source": "camera", "started_at": 0}
    history.save(session, [segment()], 1000, ended=True)
    with store.connect() as db:
        db.execute("UPDATE monitor_sessions SET saved_at = saved_at - ?", (RETENTION_DAYS * 9e7,))
    History(store).start()
    assert history.sessions() == []


def test_history_survives_a_failing_database(client, monkeypatch):
    real = History.save
    failing = {"on": True}

    def save(self, *args, **kw):
        if failing["on"]:
            raise sqlite3.OperationalError("database is locked")
        return real(self, *args, **kw)

    monkeypatch.setattr(History, "save", save)
    with client.websocket_connect("/monitor") as socket:
        segment_id = play(socket, 0, 3)["tracks"][0]["segment_id"]
        sam = add_person(client, "Sam")
        reply = client.put(f"/monitor/segments/{segment_id}/person", json={"person_id": sam})
        assert reply.status_code == 503  # can't be checked against a history not yet saved
        failing["on"] = False
        play(socket, 3, 1)  # saved now, all of it
        reply = client.put(f"/monitor/segments/{segment_id}/person", json={"person_id": sam})
        assert reply.is_success
    found = only_session(client)
    assert found["events"][0]["kind"] == "monitoring_started"
    assert found["segments"][0]["person_id"] == sam


def test_a_record_the_database_refuses_is_dropped_alone(client, monkeypatch):
    real = History.save
    happened = []

    def save(self, session, records, *args, **kw):
        kinds = {getattr(record, "kind", None) for record in records}
        if "person_observed" in kinds:
            happened.append("refused")
            raise sqlite3.IntegrityError("FOREIGN KEY constraint failed")
        if kinds == {"room_occupied"} and "locked" not in happened:
            happened.append("locked")  # and saved with the next, not lost
            raise sqlite3.OperationalError("database is locked")
        return real(self, session, records, *args, **kw)

    monkeypatch.setattr(History, "save", save)
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 3)
    # The batch, then that record alone; the next one alone finds the database locked.
    assert happened == ["refused", "refused", "locked"]
    found = only_session(client)
    kinds = [event["kind"] for event in found["events"]]
    assert "person_observed" not in kinds
    assert kinds.count("room_occupied") == 1
    assert kinds[-1] == "monitoring_stopped"
    assert len(found["segments"]) == 1


def test_an_ongoing_segment_counts_until_its_session_ends(tmp_path):
    history = History(Store(tmp_path))
    with Store(tmp_path).connect() as db:
        db.execute("INSERT INTO people (name) VALUES ('Sam')")
    session = {"id": "s" * 32, "camera_id": "c", "source": "camera", "started_at": 0}
    history.save(session, [Segment("g0", "s" * 32, 1, 0, person_id=1), segment(start=5)], 10)
    with pytest.raises(Exception, match="same time"):
        history.check_free("g5", 1)
    assert FOREVER > NOW * 1000


def test_a_session_taken_over_is_kept_until_it_has_ended(tmp_path, parts):
    """Between a takeover and the old connection's end, its session is still going on."""
    store = Store(tmp_path)
    history = History(store)
    monitor = app_module.Monitor(history=history)
    picture = np.zeros((240, 320, 3), np.uint8)
    first = monitor.begin("a", "camera", SimpleNamespace(cancel=lambda: None))
    for i in range(20):
        monitor.observe(first, picture, NOW + i * 100)
    session = first.room.session_id
    [segment] = first.room.live_segments()
    monitor.begin(
        "b", "camera", SimpleNamespace(cancel=lambda: None)
    )  # a new window, before the old one ends
    assert monitor.live_sessions() == {session}
    assert monitor.delete_history() == 0
    with pytest.raises(Conflict):
        monitor.delete_session(session)
    sam = store.add_person("Sam")["id"]
    assert monitor.assign(segment, sam)["person_id"] == sam  # the old session, still followed
    monitor.observe(first, picture, NOW + 2000)  # its last frame, still in flight
    monitor.end(first)
    assert monitor.live_sessions() == set()
    found = history.session(session)
    assert found["session"]["ended_at"] is not None
    assert [s["person_id"] for s in found["segments"]] == [sam]


def test_someone_deleted_meanwhile_is_not_taken_up(tmp_path, parts):
    store = Store(tmp_path)
    monitor = app_module.Monitor(history=History(store))
    watch = monitor.begin("a", "camera", SimpleNamespace(cancel=lambda: None))
    for i in range(20):
        monitor.observe(watch, np.zeros((240, 320, 3), np.uint8), NOW + i * 100)
    [segment] = watch.room.live_segments()
    sam = store.add_person("Sam")["id"]
    assert monitor.forget(sam, lambda: store.delete_person(sam))
    with pytest.raises(PersonNotFound):
        monitor.assign(segment, sam)
    assert [t["identity"]["person_id"] for t in watch.view["tracks"]] == [None]


def test_plays_of_a_video_are_not_compared_with_each_other(client):
    sam = add_person(client, "Sam")
    with client.websocket_connect("/monitor?camera_id=clip&source=video") as socket:
        for i in range(30):
            socket.send_bytes(frame(i * 100))
            first = socket.receive_json()
        socket.send_bytes(frame(0))  # watched again from the start: the same times again
        again = socket.receive_json()
        for i in range(1, 30):
            socket.send_bytes(frame(i * 100))
            again = socket.receive_json()
        live = again["tracks"][0]["segment_id"]
        assert client.put(f"/monitor/segments/{live}/person", json={"person_id": sam}).is_success
    [earlier] = client.get(f"/monitor/sessions/{first['session_id']}").json()["segments"]
    named = client.put(f"/monitor/segments/{earlier['id']}/person", json={"person_id": sam})
    assert named.status_code == 200


def test_a_second_backend_leaves_the_running_one_alone(client, tmp_path):
    with client.websocket_connect("/monitor") as socket:
        session = play(socket, 0, 1)["session_id"]
        with pytest.raises(RuntimeError):  # refused: this data is in use
            with TestClient(create_app(tmp_path)):
                pass
        found = client.get(f"/monitor/sessions/{session}").json()
        assert found["session"]["ended_at"] is None
        assert all(s["ended_by"] is None for s in found["segments"])


@pytest.mark.parametrize(
    "path, body",
    [
        ("/monitor/summary?tz=America", None),  # a folder of zones, not a zone
        ("/monitor/summary?date=9999-12-31", None),
        ("/monitor/summary?date=0001-01-01", None),
        (f"/monitor/segments/{'a' * 32}/person", {"person_id": 2**63}),
        (f"/monitor/segments/{'a' * 32}/person", {"person_id": 0}),
    ],
)
def test_out_of_range_requests_are_refused(client, path, body):
    response = client.put(path, json=body) if body else client.get(path)
    assert response.status_code == 422


def test_watching_ends_even_if_old_history_cant_be_deleted(client, monkeypatch):
    def failing(self):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(History, "expire", failing)
    with client.websocket_connect("/monitor") as socket:
        play(socket, 0, 1)
    assert client.get("/monitor").json()["watching"] is None
