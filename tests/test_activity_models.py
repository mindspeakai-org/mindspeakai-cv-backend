"""Activities taught at home, for Monitor: from recorded clips to what it says of whoever does them.

The people are made up, and so is the camera: a stand-in shows the points of a clip that nothing
was taught with. So is what the video model answers, of the clips (`conftest.as_recorded`) and of
the camera alike: each activity in its own corner of its 600 answers. How well this works with real
people isn't tested here.
"""

import json
import shutil
import threading
from contextlib import contextmanager

import cv2
import numpy as np
import pytest
from acting import Pictures, answered
from cvpipeline.pose import Pose
from cvpipeline.scene import Detection
from fastapi.testclient import TestClient
from movement import person
from test_model import QUALITY, record, train, wait
from test_monitor import NOW, frame
from test_monitor_actions import NoFingers

from demo_api import app as app_module
from demo_api import training
from demo_api.app import create_app
from demo_api.monitor import Monitor
from demo_api.store import Store

WAVING, STILL = "Waving goodbye", "Sitting still"
SHOWS = {"wave": WAVING, "still": STILL}  # what each made-up movement is recorded as


class Film:
    """The detector and the pose reader, both seeing what a made-up clip has at `now`."""

    model, input_size, min_confidence, weak_people = "fake", 512, 0.35, 0.1
    weak_objects = 0.2
    clip, move, now = person("still"), "still", 0.0

    @property
    def points(self):
        clip = self.clip
        at = min(round(self.now * clip.fps), clip.frames - 1)
        return clip.pose[at][:, [0, 1, 3]] * [clip.width, clip.height, 1]

    def detect(self, image, weak_people=None, weak_objects=None):
        (x1, y1), (x2, y2) = self.points[:, :2].min(axis=0), self.points[:, :2].max(axis=0)
        return [Detection(0, "person", (x1 - 40, y1 - 40, x2 + 40, y2 + 200), 0.9)]

    def estimate(self, image, key, box, time_ms, others=()):
        return Pose(self.points, time_ms / 1000)

    def release(self, key):
        pass


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    """Sam's clips of an activity, and of everyday movement."""
    folder = tmp_path_factory.mktemp("recorded")
    store = Store(folder)
    sam = store.add_person("Sam")["id"]
    record(store, sam, store.add_activity(WAVING, "action")["id"], "wave")
    record(store, sam, store.add_activity(STILL, "background")["id"], "still")
    return folder


class Answering(Pictures):
    """The video model, answering of whoever the camera shows as it did of the clips of that."""

    def __init__(self, film):
        super().__init__({}, lambda who, t: answered(SHOWS[film.move], round(10 * t), 1)[0])

    def close(self):
        pass


@pytest.fixture
def opened(recordings, tmp_path, monkeypatch):
    """Open the home those are of, with a camera. It can be closed, and opened again."""
    shutil.copytree(recordings, tmp_path, dirs_exist_ok=True)
    film = Film()
    pictures = lambda: Answering(film)  # noqa: E731
    monkeypatch.setattr(
        app_module,
        "Monitor",
        lambda **kw: Monitor(
            load=lambda: film, human=lambda: (film, None, {}), hands=NoFingers, video=pictures,
            **kw,
        ),
    )  # fmt: skip

    @contextmanager
    def again():
        with TestClient(create_app(tmp_path)) as client:
            client.film, client.store = film, Store(tmp_path)
            [client.sam] = [person["id"] for person in client.store.people()]
            yield client

    return again


@pytest.fixture
def home(opened):
    with opened() as client:
        yield client


def watch(client, move, seconds=6, fps=8, seed=4321):
    """What was told while someone did something in front of the camera."""
    client.film.clip, client.film.move = person(move, seconds=seconds, seed=seed), move
    told = {}
    with client.websocket_connect("/monitor") as socket:
        for i in range(seconds * fps):
            client.film.now = i / fps
            socket.send_bytes(frame(NOW + round(1000 * i / fps), 1280, 720))
            seen = socket.receive_json()
            assert seen["type"] == "observation", seen
            for track in seen["tracks"]:
                told |= {(a["kind"], a["category"]): a for a in track["actions"]}
    return told


def versions(client):
    return client.get("/activity-models").json()


def switch_on(client, version, force=False):
    return client.post(f"/activity-models/{version}/activate", params={"force": force})


def taught(client):
    """Train, and the version that made."""
    status = train(client)
    assert status["error"] is None, status
    return versions(client)["versions"][0]


def test_an_activity_from_the_recordings_to_the_monitor_page_and_off_it_again(home):
    assert versions(home) == {"active_version": "none", "problem": None, "versions": []}
    first = taught(home)
    assert not first["active"] and first["gates"]["passed"], first["gates"]
    assert first["metrics"]["names"] == [WAVING] and first["metrics"]["backgrounds"] == 6
    # Taught isn't switched on: nothing is said of it yet
    assert (("custom", WAVING)) not in watch(home, "wave")

    assert switch_on(home, first["version_id"]).json()["active_version"] == first["version_id"]
    told = watch(home, "wave")[("custom", WAVING)]
    assert (told["quality"], told["source"], told["object"]) == ("fair", "video", None)
    assert ("custom", WAVING) not in watch(home, "still")
    # It is kept as history, as other things people do are
    session = home.get("/monitor/sessions").json()
    kept = [home.get(f"/monitor/sessions/{s['id']}").json() for s in session]
    [action] = [a for k in kept for a in k["actions"] if a["kind"] == "custom"]
    assert (action["category"], action["source"]) == (WAVING, "video")
    [event] = [e for k in kept for e in k["events"] if e["kind"] == "custom"]
    assert event["detail"]["category"] == WAVING

    second = taught(home)
    assert not second["active"] and second["version_id"] != first["version_id"]
    switch_on(home, second["version_id"])
    assert home.post("/activity-models/rollback").json()["active_version"] == first["version_id"]
    assert ("custom", WAVING) in watch(home, "wave")
    assert switch_on(home, "none").json()["active_version"] == "none"
    assert ("custom", WAVING) not in watch(home, "wave")

    assert home.delete(f"/activity-models/{first['version_id']}").status_code == 204
    assert [v["version_id"] for v in versions(home)["versions"]] == [second["version_id"]]


def test_switching_one_off_counts_at_once(home):
    switch_on(home, taught(home)["version_id"])
    home.film.clip, home.film.move = person("wave", seconds=8, seed=4321), "wave"
    seen = None
    with home.websocket_connect("/monitor") as socket:
        for i in range(56):
            home.film.now = i / 8
            if i == 44:
                assert "custom" in [a["kind"] for a in seen["tracks"][0]["actions"]]
                switch_on(home, "none")
            socket.send_bytes(frame(NOW + 125 * i, 1280, 720))
            seen = socket.receive_json()
            assert i < 44 or not [a for a in seen["tracks"][0]["actions"] if a["kind"] == "custom"]


def test_one_that_did_not_do_well_is_not_switched_on_by_mistake(home):
    # As if everything had been recorded in one sitting: it can't be known how it does in another
    with home.store.connect() as db:
        db.execute(
            "UPDATE clips SET session_id = (SELECT MIN(same.id) FROM sessions AS same, sessions"
            " AS own WHERE own.id = session_id AND same.activity_id = own.activity_id)"
        )
    version = taught(home)
    failed = [check["name"] for check in version["gates"]["checks"] if not check["passed"]]
    assert failed == ["another_day"] and not version["gates"]["passed"]
    reply = switch_on(home, version["version_id"])
    assert reply.status_code == 409 and versions(home)["active_version"] == "none"
    assert switch_on(home, version["version_id"], force=True).status_code == 200
    assert versions(home)["active_version"] == version["version_id"]


def test_versions_that_do_not_exist(home):
    for version in ("activities-1", "none.json", "%2e%2e"):
        assert switch_on(home, version).status_code == 404
        assert home.delete(f"/activity-models/{version}").status_code == 404
    assert home.delete("/activity-models/none").status_code == 409
    assert home.post("/activity-models/rollback").json()["active_version"] == "none"


def test_what_is_switched_on_still_is_after_a_restart_unless_it_is_damaged(opened, tmp_path):
    with opened() as home:
        version = taught(home)["version_id"]
        switch_on(home, version)
    with opened() as home:
        assert versions(home)["active_version"] == version and versions(home)["problem"] is None
        assert ("custom", WAVING) in watch(home, "wave")
    (tmp_path / "activity_models" / version / "model.json").write_text('{"head": {"broken')
    with opened() as home:  # it says so, and monitoring goes on without it
        assert "damaged" in versions(home)["problem"]
        assert ("custom", WAVING) not in watch(home, "wave")
        assert switch_on(home, "none").json()["problem"] is None


def test_without_the_video_model_nothing_is_taught_for_monitor_and_that_is_said(home, monkeypatch):
    def broken():
        raise RuntimeError("no such file")

    monkeypatch.setattr(training, "VideoModel", broken)
    status = train(home)
    assert "Nothing was taught for the Monitor page" in status["error"]
    assert "video model could not be loaded" in status["error"]
    assert status["report"] is not None and versions(home)["versions"] == []  # Live has its own


# Deleting


def test_a_deleted_person_leaves_nothing_they_taught(home, tmp_path):
    version = taught(home)["version_id"]
    switch_on(home, version)
    assert (tmp_path / "activity_models" / version).exists()
    assert home.delete(f"/people/{home.sam}").status_code == 204
    assert versions(home) == {"active_version": "none", "problem": None, "versions": []}
    assert not (tmp_path / "activity_models" / version).exists()
    assert ("custom", WAVING) not in watch(home, "wave")
    left = "".join(p.read_text(errors="ignore") for p in tmp_path.glob("activity_models/**/*.json"))
    assert version not in left and WAVING not in left


def test_a_version_that_learned_from_a_deleted_clip_says_so(home):
    version = taught(home)["version_id"]
    clip = home.get("/clips").json()[0]["id"]
    assert home.delete(f"/clips/{clip}").status_code == 204
    [found] = versions(home)["versions"]
    assert found["affected_by_deletion"] and home.get("/model").json()["out_of_date"]
    assert switch_on(home, version).status_code == 409


def test_a_clip_is_never_gone_without_its_versions_saying_so(home, monkeypatch):
    version = taught(home)["version_id"]
    clip = home.get("/clips").json()[0]["id"]

    def full(self, clip):
        raise OSError("No space left on device")

    monkeypatch.setattr(Store, "delete_clip", full)
    with pytest.raises(OSError):
        home.delete(f"/clips/{clip}")
    assert versions(home)["versions"][0]["affected_by_deletion"]
    assert switch_on(home, version).status_code == 409


def test_a_clip_deleted_during_training_teaches_nothing(home, monkeypatch):
    going, deleted = threading.Event(), threading.Event()
    teach = training.custom.teach

    def slowly(examples):
        going.set()
        assert deleted.wait(20)
        return teach(examples)

    monkeypatch.setattr(training.custom, "teach", slowly)
    home.post("/model/train")
    assert going.wait(20)
    home.delete(f"/clips/{home.get('/clips').json()[0]['id']}")
    deleted.set()
    status = wait(home)
    assert "deleted during training" in status["error"] and status["report"] is None
    assert versions(home)["versions"] == []


# The part of a clip that shows it


def review(client, clip, **body):
    return client.patch(f"/clips/{clip}", json=body)


def test_only_the_marked_part_of_a_clip_is_learned_from(home, monkeypatch):
    clip = next(c for c in home.get("/clips").json() if c["activity"] == WAVING)
    assert clip["interval"] is None and clip["quality"]["duration"] == QUALITY["duration"]
    taught(home)
    assert not home.get("/model").json()["out_of_date"]
    changed = review(home, clip["id"], interval=[1.0, 4.5]).json()
    assert changed["interval"] == [1.0, 4.5] and changed["accepted"]  # as it was
    assert home.get("/model").json()["out_of_date"]
    parts, example = [], training.custom.example

    def noting(video, landmarks, part, *rest):
        parts.append((landmarks.duration, part))  # all of the clip, and which part of it to watch
        return example(video, landmarks, part, *rest)

    monkeypatch.setattr(training.custom, "example", noting)
    taught(home)
    assert sorted(parts, key=str) == [(5.0, None)] * 11 + [(5.0, [1.0, 4.5])]
    # and all of it again
    assert review(home, clip["id"], interval=None).json()["interval"] is None
    assert not review(home, clip["id"], accepted=False).json()["accepted"]


def test_parts_that_make_no_sense(home):
    clip = home.get("/clips").json()[0]
    for body in (
        {}, {"interval": [1.0, 2.0]}, {"interval": [4.0, 1.0]}, {"interval": [-1, 3]},
        {"interval": [2.0, 9.0]}, {"interval": [1.0]}, {"interval": "all"}, {"accepted": None},
    ):  # fmt: skip
        assert review(home, clip["id"], **body).status_code == 422, body
    assert home.get("/clips").json()[0] == clip


def test_a_report_made_to_be_shared_does_not_name_activities(home):
    switch_on(home, taught(home)["version_id"])
    watch(home, "wave")
    report = home.get("/diagnostics").json()
    assert WAVING not in json.dumps(report) and "Sam" not in json.dumps(report)
    assert report["monitoring"]["video"] == "loaded"


def test_the_film_shows_what_it_should():
    """The stand-in itself: its picture is of the size the clip was made for."""
    image = cv2.imdecode(np.frombuffer(frame(NOW, 1280, 720)[8:], np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (Film.clip.height, Film.clip.width, 3)
