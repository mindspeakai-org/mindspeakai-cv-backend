"""What household footage may be kept, for how long, what it teaches, and that it all goes."""

import io
import json
import sqlite3
import subprocess
import time
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from cvpipeline import pose, posture_train, scene
from cvpipeline import room as rooms
from cvpipeline.posture_train import BUILTIN_MODEL_PATH, BUILTIN_VERSION
from fastapi.testclient import TestClient

from demo_api import config, diagnostics
from demo_api import household as household_module
from demo_api.app import create_app
from demo_api.store import SCHEMA_VERSION


@pytest.fixture(scope="module")
def footage(tmp_path_factory):
    """Seconds of moving pictures, as a browser records them. Each `kind` is different."""
    folder = tmp_path_factory.mktemp("footage")

    def make(seconds=4, kind=0):
        path = folder / f"{seconds}-{kind}.webm"
        if not path.exists():
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                 f"testsrc=size=320x240:rate=10:duration={seconds},hue=h={kind * 40}",
                 str(path)],
                check=True,
            )  # fmt: skip
        return path.read_bytes()

    return make


@pytest.fixture
def app(tmp_path):
    return create_app(tmp_path / "data")


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        for name in ("Sam", "Alex"):
            assert client.post("/people", json={"name": name, "consent": True}).status_code == 201
        yield client


def record(client, video, **details):
    known = {"participant_id": "Sam", "scenario": "sitting_sofa", "consent": "true"}
    return client.post(
        "/dataset/recordings", files={"video": ("take.webm", video)}, data=known | details
    )


def label(client, recording, name="sitting", start=0, end=2, **details):
    reply = client.post(
        f"/dataset/recordings/{recording}/annotations",
        json={"start_s": start, "end_s": end, "label": name, **details},
    )
    assert reply.status_code == 201, reply.text
    return reply.json()


def files(tmp_path):
    folder = tmp_path / "data" / "household"
    return [p for p in folder.rglob("*") if p.is_file() and p.name != "manifest.json"]


# Recording


def test_only_people_who_agreed_can_be_recorded(client, footage, tmp_path):
    reply = record(client, footage(), participant_id="Stranger")
    assert reply.status_code == 422 and "People" in reply.json()["detail"]
    reply = record(client, footage(), participants='["Stranger"]')
    assert reply.status_code == 422
    assert record(client, footage(), consent="false").status_code == 422
    assert record(client, footage(), participant_id="").status_code == 422  # someone unnamed
    assert files(tmp_path) == []

    empty = record(client, footage(), participant_id="", scenario="empty_rooms")
    assert empty.status_code == 201 and empty.json()["participants"] == []
    named = record(client, footage(kind=1), participant_id=" sam ", participants='["ALEX"]').json()
    assert named["participants"] == ["Sam", "Alex"]  # as they are under People

    reply = client.post(
        f"/dataset/recordings/{named['id']}/annotations",
        json={"start_s": 0, "end_s": 1, "label": "sitting", "participant_id": "Stranger"},
    )
    assert reply.status_code == 422


def test_footage_is_kept_so_that_labels_and_frames_agree(client, footage, tmp_path):
    found = record(client, footage(), source="webcam").json()
    assert (found["filename"], found["fps"]) == ("video.mp4", 30.0)
    assert found["duration_s"] == pytest.approx(4, abs=0.2)
    assert "stored_path" not in found
    assert [p.name for p in files(tmp_path)] == ["video.mp4"]  # not the upload as well
    video = client.get(f"/dataset/recordings/{found['id']}/video", headers={"Range": "bytes=0-9"})
    assert video.status_code == 206 and video.headers["content-type"] == "video/mp4"

    kept = label(client, found["id"], start=1, end=60)
    assert kept["end_s"] == found["duration_s"]
    late = client.post(
        f"/dataset/recordings/{found['id']}/annotations",
        json={"start_s": 50, "end_s": 60, "label": "sitting"},
    )
    assert late.status_code == 422


@pytest.mark.parametrize("bad", [b"", b"not a video at all"])
def test_files_that_are_not_videos_leave_nothing_behind(client, tmp_path, bad):
    assert record(client, bad).status_code == 422
    assert files(tmp_path) == [] and client.get("/dataset/recordings").json() == []


def test_footage_too_long_or_too_large_is_refused(client, footage, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_RECORDING_SECONDS", 2)
    reply = record(client, footage())
    assert reply.status_code == 422 and "longer than" in reply.json()["detail"]
    monkeypatch.setattr(config, "MAX_RECORDING_UPLOAD_BYTES", 100)
    assert record(client, footage()).status_code == 413
    monkeypatch.setattr(config, "MIN_FREE_BYTES", 2**60)
    monkeypatch.setattr(config, "MAX_RECORDING_UPLOAD_BYTES", 2**40)
    assert record(client, footage()).status_code == 507
    assert files(tmp_path) == []


def test_inside_windows_the_real_drive_decides_what_is_free(tmp_path, monkeypatch):
    """The disk WSL shows can claim a hundred times what the Windows drive has left."""
    sizes = {tmp_path: 800 * 2**30, config.Path("/mnt/c"): 8 * 2**30}
    monkeypatch.setattr(config.shutil, "disk_usage", lambda p: SimpleNamespace(free=sizes[p]))
    monkeypatch.setattr(config.Path, "is_mount", lambda _: True)
    monkeypatch.setattr(config.platform, "release", lambda: "6.6-microsoft-standard-WSL2")
    assert config.free_bytes(tmp_path) == 8 * 2**30
    monkeypatch.setattr(config.platform, "release", lambda: "6.8.0-generic")
    assert config.free_bytes(tmp_path) == 800 * 2**30


def test_without_ffmpeg_it_says_so(client, footage, monkeypatch):
    def missing(*_):
        raise RuntimeError("ffmpeg is not installed")

    monkeypatch.setattr(household_module, "transcode", missing)
    reply = record(client, footage())
    assert reply.status_code == 503 and "ffmpeg is not installed" in reply.json()["detail"]


def test_recordings_can_be_moved_with_the_data_folder(client, app, footage, tmp_path):
    found = record(client, footage()).json()
    client.__exit__(None, None, None)
    (tmp_path / "data").rename(tmp_path / "moved")
    with TestClient(create_app(tmp_path / "moved")) as moved:
        assert moved.get(f"/dataset/recordings/{found['id']}/video").status_code == 200


# Keeping test footage apart


def test_test_footage_comes_from_another_occasion(client, footage):
    first = record(client, footage(kind=0)).json()
    assert first["split"] == "unassigned"
    second = record(client, footage(kind=1)).json()
    assert second["session_id"] == first["session_id"]  # the same sitting

    refused = record(client, footage(kind=2), purpose="test")
    assert refused.status_code == 422 and "another occasion" in refused.json()["detail"]
    test = record(client, footage(kind=2), purpose="test", session_id="evening").json()
    assert test["split"] == "test_sealed" and test["sealed_at"]
    assert record(client, footage(kind=3), session_id="evening").status_code == 422
    moved = client.patch(f"/dataset/recordings/{first['id']}", json={"session_id": "evening"})
    assert moved.status_code == 422

    leakage = client.get("/dataset/leakage").json()
    assert leakage["ok"]  # the same person, on another occasion, which is said
    assert [w["kind"] for w in leakage["warnings"]] == ["same_people_tested"]
    split = client.post("/dataset/split", json={"seed": 1}).json()
    assert split["leakage"]["ok"]
    after = {r["id"]: r["split"] for r in client.get("/dataset/recordings").json()}
    assert after[test["id"]] == "test_sealed" and "test_sealed" not in (
        after[first["id"]], after[second["id"]]
    )  # fmt: skip

    strict = client.post("/dataset/split", json={"seed": 1, "unit": "participant"}).json()
    assert strict["leakage"]["ok"]  # by moving everything of Sam's to the test
    assert {r["split"] for r in client.get("/dataset/recordings").json()} == {"test_sealed"}


# Learning and scoring


class Detector:
    model, input_size, min_confidence, weak_people = "fake", 416, 0.35, 0.1
    weak_objects = 0.2

    def __init__(self, *_):
        pass

    def warm_up(self, _):
        pass

    def detect(self, image, weak_people=None, weak_objects=None):
        return [scene.Detection(0, "person", (100, 40, 200, 220), 0.9)]


class Poses:
    def __init__(self, **_):
        pass

    def estimate(self, image, key, box, time_ms, others=()):
        points = np.zeros((33, 3))
        points[:, 2] = 0.9
        points[:, 0], points[:, 1] = 150, np.linspace(50, 210, 33)
        return pose.Pose(points, time_ms / 1000)

    def release(self, key):
        pass

    def close(self):
        pass


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(scene, "SceneDetector", Detector)
    monkeypatch.setattr(pose, "PoseEstimator", Poses)


def wait(client, what):
    deadline = time.monotonic() + 60
    while (state := client.get("/dataset/models").json()[what])["running"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    return state


def labelled(client, footage, **details):
    found = []
    for i, name in enumerate(("Sam", "Alex")):
        kind = i + 2 * bool(details)
        rec = record(client, footage(kind=kind), participant_id=name, **details).json()
        label(client, rec["id"], "sitting", 0, 2)
        label(client, rec["id"], "standing", 2, 4)
        found.append(rec["id"])
    return found


def train(client):
    assert client.post("/dataset/models/train", json={}).status_code == 202
    return wait(client, "training")


def test_a_new_model_must_beat_the_shipped_one(client, footage, fakes, monkeypatch):
    labelled(client, footage)
    result = train(client)
    assert result["error"] is None, result
    entry = result["last_result"]
    assert set(entry["participant_ids"]) == {"Sam", "Alex"}
    report = client.get(f"/dataset/models/{entry['version_id']}/report").json()
    checks = {c["name"]: c for c in entry["gates"]["checks"]}
    expected = f"vs active {report['builtin_metrics']['macro_f1']:.3f}"
    assert expected in checks["non_regression_macro_f1"]["detail"]


def test_footage_deleted_during_training_is_not_learned_from(
    client, app, footage, fakes, monkeypatch
):
    recordings = labelled(client, footage)
    real = posture_train.compare_and_train

    def meanwhile(*args, **kwargs):
        assert client.delete(f"/dataset/recordings/{recordings[0]}").status_code == 200
        return real(*args, **kwargs)

    monkeypatch.setattr(household_module, "compare_and_train", meanwhile)
    assert "deleted during training" in train(client)["error"]
    versions = client.get("/dataset/models").json()["versions"]
    assert [v["version_id"] for v in versions] == [BUILTIN_VERSION]


def test_a_model_is_scored_only_on_footage_it_never_saw(client, footage, fakes, tmp_path):
    reply = client.post(f"/dataset/models/{BUILTIN_VERSION}/evaluate")
    assert reply.status_code == 409 and "Testing" in reply.json()["detail"]
    assert client.post("/dataset/models/nonsense/evaluate").status_code == 404

    learned = labelled(client, footage)
    version = train(client)["last_result"]["version_id"]
    kept_back = labelled(client, footage, purpose="test", session_id="evening")
    assert client.post(f"/dataset/models/{version}/evaluate").status_code == 202
    assert wait(client, "evaluation")["error"] is None
    (found,) = client.get("/dataset/models").json()["evaluations"]
    assert found["independence"] == "same_people" and found["recordings"] == 2
    assert set(found["models"]) == {version, BUILTIN_VERSION}
    assert found["models"][version]["presence_recall"] > 0.5
    steps = {s["id"]: s["done"] for s in client.get("/dataset/workflow").json()["steps"]}
    assert steps["evaluate"] and not steps["monitor"]

    # Sealing what it learned from doesn't make it a test
    with sqlite3.connect(tmp_path / "data" / "demo.sqlite3") as db:
        db.execute(
            "UPDATE household_recordings SET split = 'test_sealed' WHERE id = ?", (learned[0],)
        )
    reply = client.post(f"/dataset/models/{version}/evaluate")
    assert reply.status_code == 409 and "learned from the same" in reply.json()["detail"]

    # A score goes with the footage it came from
    client.delete(f"/dataset/recordings/{kept_back[0]}")
    assert client.get("/dataset/models").json()["evaluations"] == []


def test_labels_of_two_people_need_boxes(client, footage, fakes):
    """Otherwise the nearer person would be learned as whatever the other was doing."""
    rec = record(client, footage(), participants='["Alex"]').json()
    label(client, rec["id"], "sitting", 0, 4, participant_id="Sam")
    label(client, rec["id"], "standing", 0, 4, participant_id="Alex")
    assert "readable poses" in train(client)["error"]


def test_a_damaged_model_does_not_stop_monitoring(client, footage, fakes, tmp_path):
    labelled(client, footage)
    version = train(client)["last_result"]["version_id"]
    client.post(f"/dataset/models/{version}/activate?force=true")
    assert version in rooms.POSTURE_MODEL
    (tmp_path / "data" / "posture_models" / version / "model.json").write_text("{half")
    client.__exit__(None, None, None)
    with TestClient(create_app(tmp_path / "data")) as again:
        assert rooms.POSTURE_MODEL == str(BUILTIN_MODEL_PATH)
        assert "damaged" in " ".join(again.get("/dataset/workflow").json()["missing_dependencies"])
        assert again.post("/dataset/models/rollback").json()["active_version"] == BUILTIN_VERSION
        assert again.get("/dataset/workflow").json()["missing_dependencies"] == []


# Deleting


def test_deleting_someone_deletes_all_footage_of_them(client, footage, fakes, tmp_path):
    mine, others = labelled(client, footage)
    both = record(client, footage(kind=5), participant_id="Alex", participants='["Sam"]').json()
    version = train(client)["last_result"]["version_id"]
    kept_back = labelled(client, footage, purpose="test", session_id="evening")
    client.post(f"/dataset/models/{version}/evaluate")
    wait(client, "evaluation")
    bundle = client.get("/dataset/export?include_videos=true")
    assert len(zipfile.ZipFile(io.BytesIO(bundle.content)).namelist()) == 7

    sam = next(p["id"] for p in client.get("/people").json() if p["name"] == "Sam")
    assert client.delete(f"/people/{sam}").status_code == 204
    left = {r["id"] for r in client.get("/dataset/recordings").json()}
    assert left == {others, kept_back[1]} and both["id"] not in left
    folders = {p.name for p in (tmp_path / "data" / "household" / "videos").iterdir()}
    assert folders == left  # nor any copy made for downloading
    assert not list((tmp_path / "data" / "household" / "exports").iterdir())
    models = client.get("/dataset/models").json()
    assert models["evaluations"] == []
    assert next(v for v in models["versions"] if not v["builtin"])["affected_by_deletion"]
    assert client.get("/dataset/workflow").json()["affected_models"] == 1
    client.__exit__(None, None, None)
    for path in (tmp_path / "data").rglob("*"):
        if path.is_file():
            assert b"Sam" not in path.read_bytes(), path


def test_work_cut_short_is_cleared_away_and_nothing_else(client, footage, tmp_path):
    kept = record(client, footage()).json()["id"]
    client.__exit__(None, None, None)
    household = tmp_path / "data" / "household"
    for name in (".new-1", ".gone-videos-2", ".import-3"):
        (household / "videos" / name).mkdir()
        (household / "videos" / name / "video.mp4").write_bytes(b"footage")
    (household / "exports" / "old.zip").write_bytes(b"footage")
    (household / "videos" / "unknown").mkdir()  # perhaps the database was replaced: leave it
    with TestClient(create_app(tmp_path / "data")):
        assert {p.name for p in (household / "videos").iterdir()} == {kept, "unknown"}
        assert list((household / "exports").iterdir()) == []


# Bundles


def test_a_bundle_moves_a_dataset_to_another_computer(client, footage, tmp_path):
    rec = record(client, footage()).json()["id"]
    label(client, rec, participant_id="Sam")
    bundle = client.get("/dataset/export?include_videos=true").content
    light = client.get("/dataset/export").content
    with TestClient(create_app(tmp_path / "other")) as other:

        def bring(data):
            return other.post("/dataset/import", files={"bundle": ("bundle.zip", data)})

        assert "Sam" in bring(bundle).json()["detail"]  # who hasn't agreed here
        other.post("/people", json={"name": "Sam", "consent": True})
        assert bring(light).json()["imported_recordings"] == 0  # labels without their video
        reply = bring(bundle).json()
        assert (reply["imported_recordings"], reply["imported_annotations"]) == (1, 1)
        assert other.get(f"/dataset/recordings/{rec}/video").status_code == 200
        assert bring(bundle).json()["imported_recordings"] == 0  # already there

        for junk in (b"junk", _zip({"manifest.json": "{}"}), _zip({"other": ""})):
            assert bring(junk).status_code == 422
        evil = json.loads(zipfile.ZipFile(io.BytesIO(bundle)).read("manifest.json"))
        evil["recordings"][0]["id"] = "../../escaped"
        reply = bring(_zip({"manifest.json": json.dumps(evil), "annotations.json": "{}"}))
        assert reply.status_code == 422 and "unsafe" in reply.json()["detail"]


def _zip(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in entries.items():
            archive.writestr(name, text)
    return buffer.getvalue()


# The database and the report


def test_data_from_a_newer_version_is_left_alone(tmp_path):
    create_app(tmp_path)
    with sqlite3.connect(tmp_path / "demo.sqlite3") as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    before = (tmp_path / "demo.sqlite3").read_bytes()
    with pytest.raises(RuntimeError, match="newer version"):
        create_app(tmp_path)
    assert (tmp_path / "demo.sqlite3").read_bytes() == before
    (found,) = diagnostics._saved_data(tmp_path / "demo.sqlite3")
    assert not found["ok"] and "newer" in found["detail"]
    (tmp_path / "demo.sqlite3").write_bytes(b"x" * 5000)
    (found,) = diagnostics._saved_data(tmp_path / "demo.sqlite3")
    assert not found["ok"] and "damaged" in found["detail"]


def test_the_diagnostic_report_has_nothing_private(client, footage, tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics.doctor, "checks", lambda _=False: [("ffmpeg", True, "yes")])
    client.post("/people", json={"name": "Zebulon", "consent": True})
    client.post("/dataset/rooms", json={"name": "Zeb's bedroom", "notes": "by the crib"})
    rec = record(
        client, footage(), participant_id="Zebulon", room_id="Zeb's bedroom", notes="in pyjamas",
        session_id="after-the-hospital", camera_position="crib-side",
    ).json()  # fmt: skip
    label(client, rec["id"], notes="crying", participant_id="Zebulon")
    try:
        raise ValueError("Zebulon's file")
    except ValueError:
        diagnostics.logging.getLogger("demo_api.test").exception("About Zebulon")

    reply = client.get("/diagnostics")
    assert reply.status_code == 200
    found = reply.json()
    assert found["database"]["sound"] and found["database"]["rows"]["people"] == 3
    assert found["dataset"]["total_recordings"] == 1
    assert found["errors"][-1]["error"] == "ValueError"
    text = reply.text.lower()
    for private in ("zeb", "bedroom", "crib", "pyjamas", "hospital", "crying", rec["id"],
                    str(tmp_path).lower(), "/home/"):  # fmt: skip
        assert private not in text, private


# Cut short, and put right


def test_deleting_someone_can_be_finished_after_it_was_cut_short(
    client, footage, fakes, tmp_path, monkeypatch
):
    mine, others = labelled(client, footage)
    train(client)
    sam = next(p["id"] for p in client.get("/people").json() if p["name"] == "Sam")
    real = household_module.shutil.rmtree

    def refuses(*_, **__):
        raise OSError("disk trouble")

    monkeypatch.setattr(household_module.shutil, "rmtree", refuses)
    with pytest.raises(OSError):
        client.delete(f"/people/{sam}")
    monkeypatch.setattr(household_module.shutil, "rmtree", real)
    assert "Sam" in [p["name"] for p in client.get("/people").json()]  # so it can be tried again
    assert client.delete(f"/people/{sam}").status_code == 204
    client.__exit__(None, None, None)
    with TestClient(create_app(tmp_path / "data")) as again:
        assert [r["id"] for r in again.get("/dataset/recordings").json()] == [others]
        model = next(v for v in again.get("/dataset/models").json()["versions"] if not v["builtin"])
        assert model["affected_by_deletion"] and "Sam" not in model["participant_ids"]
    folders = {p.name for p in (tmp_path / "data" / "household" / "videos").iterdir()}
    assert folders == {others}


@pytest.mark.parametrize("cut", ["record_deletion", "sync_manifest"])
def test_a_deletion_cut_short_is_finished_at_the_next_start(
    client, app, footage, fakes, tmp_path, monkeypatch, cut
):
    mine, others = labelled(client, footage)
    client.patch(f"/dataset/recordings/{mine}", json={"notes": "in Sam's bedroom"})
    train(client)

    def killed(*_, **__):
        raise RuntimeError("killed")

    owner = posture_train.ModelRegistry if cut == "record_deletion" else None
    with monkeypatch.context() as patch:
        patch.setattr(owner or household_module.HouseholdStore, cut, killed)
        with pytest.raises(RuntimeError, match="killed"):
            client.delete(f"/dataset/recordings/{mine}")
    client.__exit__(None, None, None)
    with TestClient(create_app(tmp_path / "data")) as again:
        assert [r["id"] for r in again.get("/dataset/recordings").json()] == [others]
        model = next(v for v in again.get("/dataset/models").json()["versions"] if not v["builtin"])
        assert model["affected_by_deletion"]
    household = tmp_path / "data" / "household"
    assert {p.name for p in (household / "videos").iterdir()} == {others}
    assert "bedroom" not in (household / "manifest.json").read_text()


def test_a_deleted_name_is_not_in_the_last_result(client, footage, fakes):
    labelled(client, footage)
    train(client)
    sam = next(p["id"] for p in client.get("/people").json() if p["name"] == "Sam")
    client.delete(f"/people/{sam}")
    assert "Sam" not in client.get("/dataset/models").text


def test_a_database_cut_short_while_saving_is_not_called_damaged(tmp_path):
    """The journal a killed program leaves is put right by SQLite, if it may write."""
    live, left = tmp_path / "live.sqlite3", tmp_path / "left.sqlite3"
    with sqlite3.connect(live) as db:
        db.execute("PRAGMA cache_size = 5")
        db.execute("CREATE TABLE t (x)")
        db.executemany("INSERT INTO t VALUES (?)", [("a" * 500,)] * 2000)
        db.commit()
        db.execute("UPDATE t SET x = ?", ("b" * 500,))  # more than it keeps in memory
        left.write_bytes(live.read_bytes())
        journal = tmp_path / "live.sqlite3-journal"
        (tmp_path / "left.sqlite3-journal").write_bytes(journal.read_bytes())
        db.rollback()
    (found,) = diagnostics._saved_data(left)
    assert found["ok"], found
    with sqlite3.connect(left) as db:
        assert db.execute("SELECT DISTINCT substr(x, 1, 1) FROM t").fetchall() == [("a",)]

    left.write_bytes(b"not a database" * 100)
    (found,) = diagnostics._saved_data(left)
    assert not found["ok"] and "damaged" in found["detail"]


def test_a_model_whose_footage_was_deleted_is_not_tested(client, footage, fakes):
    """The same footage could have come back as a test, and nothing would show it."""
    learned = labelled(client, footage)
    version = train(client)["last_result"]["version_id"]
    client.delete(f"/dataset/recordings/{learned[0]}")
    again = record(client, footage(kind=0), purpose="test", session_id="evening").json()
    label(client, again["id"])
    reply = client.post(f"/dataset/models/{version}/evaluate")
    assert reply.status_code == 409 and "deleted" in reply.json()["detail"]


def test_someone_must_stay_named_in_footage_of_them(client, footage):
    rec = record(client, footage()).json()["id"]
    reply = client.patch(f"/dataset/recordings/{rec}", json={"participant_id": ""})
    assert reply.status_code == 422 and "who is in" in reply.json()["detail"]
    empty = record(client, footage(kind=1), participant_id="", scenario="empty_rooms").json()["id"]
    reply = client.patch(f"/dataset/recordings/{empty}", json={"scenario": "sitting_sofa"})
    assert reply.status_code == 422


@pytest.fixture
def bundle(client, footage):
    """A dataset of one labelled recording of Sam: what's in it, to change, and its video."""
    rec = record(client, footage()).json()["id"]
    label(client, rec, participant_id="Sam")
    data = client.get("/dataset/export?include_videos=true").content
    archive = zipfile.ZipFile(io.BytesIO(data))
    video = f"videos/{rec}/video.mp4"
    return SimpleNamespace(
        rec=rec,
        manifest=json.loads(archive.read("manifest.json")),
        labels=json.loads(archive.read("annotations.json")),
        video={video: archive.read(video)},
    )


def bring(client, bundle):
    lists = {
        "manifest.json": json.dumps(bundle.manifest),
        "annotations.json": json.dumps(bundle.labels),
    }
    data = _zip(lists | bundle.video)
    return client.post("/dataset/import", files={"bundle": ("bundle.zip", data)})


def test_a_bundles_people_are_those_here_however_they_are_written(bundle, fakes, tmp_path):
    entry = bundle.manifest["recordings"][0]
    entry["participant_id"], entry["participants"] = "JOSÉ", ["JOSÉ"]
    bundle.labels[bundle.rec][0]["participant_id"] = "José "
    with TestClient(create_app(tmp_path / "other")) as other:
        person = other.post("/people", json={"name": "josé", "consent": True}).json()["id"]
        assert bring(other, bundle).status_code == 200
        (rec,) = other.get("/dataset/recordings").json()
        assert (rec["participant_id"], rec["participants"]) == ("josé", ["josé"])
        (kept,) = other.get(f"/dataset/recordings/{rec['id']}/annotations").json()
        assert kept["participant_id"] == "josé"
        assert other.delete(f"/people/{person}").status_code == 204
        assert other.get("/dataset/recordings").json() == []


@pytest.mark.parametrize(
    "change",
    [
        lambda b: b.manifest["recordings"][0].update(duration_s=None),
        lambda b: b.manifest["recordings"][0].update(duration_s="long"),
        lambda b: b.manifest["recordings"][0].update(room_id=None),
        lambda b: b.manifest["recordings"][0].update(notes={"a": 1}),
        lambda b: b.manifest["recordings"][0].update(created_at="zzz"),
        lambda b: b.manifest["recordings"][0].update(created_at="2026-12-01T10:00:00"),
        lambda b: b.manifest["recordings"][0].update(participant_id="", participants=[]),
        lambda b: b.labels[b.rec].append(b.labels[b.rec][0]),
        lambda b: b.labels[b.rec][0].update(notes=["no"]),
    ],
)
def test_a_bundle_that_does_not_fit_leaves_nothing(bundle, tmp_path, change):
    change(bundle)
    with TestClient(create_app(tmp_path / "other")) as other:
        other.post("/people", json={"name": "Sam", "consent": True})
        reply = bring(other, bundle)
        assert reply.status_code == 422, reply.text
        assert other.get("/dataset/recordings").json() == []
        assert list((tmp_path / "other" / "household" / "videos").iterdir()) == []


def test_bundles_leave_no_copies_when_the_disk_fills_up(client, bundle, tmp_path, monkeypatch):
    def full(*_, **__):
        raise OSError(28, "No space left on device")

    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(household_module.tempfile, "tempdir", str(folder))
    with monkeypatch.context() as patch:
        patch.setattr(household_module.shutil, "copyfileobj", full)
        with pytest.raises(OSError):
            bring(client, bundle)
    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "write", full)
        with pytest.raises(OSError):
            client.get("/dataset/export?include_videos=true")
    household = tmp_path / "data" / "household"
    assert [p for p in folder.iterdir() if p.is_file()] == []
    assert list((household / "exports").iterdir()) == []
    assert {p.name for p in (household / "videos").iterdir()} == {bundle.rec}

    monkeypatch.setattr(config, "MIN_FREE_BYTES", 2**60)
    assert bring(client, bundle).status_code == 507
    assert client.get("/dataset/export?include_videos=true").status_code == 507


# Who may read it


def test_a_website_that_takes_this_address_reads_nothing(client):
    """A name can be pointed at this computer after its page has loaded (DNS rebinding)."""
    for path in ("/people", "/dataset/recordings", "/diagnostics", "/dataset/export"):
        assert client.get(path, headers={"Host": "evil.example:8000"}).status_code == 403
    for host in ("localhost:8000", "127.0.0.1:8000"):
        assert client.get("/people", headers={"Host": host}).status_code == 200


def test_the_report_has_no_folders_even_unusual_ones(client, bundle, tmp_path, monkeypatch):
    private = tmp_path / "Alex Smith's models"
    private.mkdir()
    monkeypatch.setenv("CVPIPELINE_MODELS", str(private))
    text = client.get("/diagnostics").text
    assert "Alex Smith" not in text and str(tmp_path) not in text
    checks = client.get("/diagnostics").json()["checks"]
    assert not [c for c in checks if "/" in c["detail"].replace("pipeline/", "")], checks
