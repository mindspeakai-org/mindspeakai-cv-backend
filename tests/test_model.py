import sqlite3
import struct
import threading
import time

import cv2
import numpy as np
import pytest
from cvpipeline.bundle import Bundle
from fastapi.testclient import TestClient
from movement import person
from starlette.websockets import WebSocketDisconnect

from demo_api.app import create_app
from demo_api.export import export
from demo_api.store import Store

QUALITY = {"ok": True, "problems": [], "duration": 5.0}


def record(store, person_id, activity_id, move, count=6, copying=None, **style):
    """Add processed clips over two sessions, as if they had been uploaded."""
    for s in range(2):
        session = store.add_session(person_id, activity_id, copying)
        for i in range(count // 2):
            clip = store.add_clip(session["id"])
            store.folder(clip).mkdir(parents=True)
            seed = (copying or 0) * 7000 + person_id * 1000 + activity_id * 100 + s * 10 + i
            person(move, seed=seed, **style).save(store.folder(clip) / "landmarks.npz")
            store.finish_clip(clip["id"], QUALITY)


@pytest.fixture
def recorded(tmp_path):
    store = Store(tmp_path)
    sam, alex = store.add_person("Sam"), store.add_person("Alex")
    combing = store.add_activity("Combing", "action")
    still = store.add_activity("Sitting still", "background")
    record(store, sam["id"], combing["id"], "comb")
    record(store, sam["id"], still["id"], "still")
    return {"store": store, "sam": sam["id"], "alex": alex["id"], "combing": combing["id"]}


def train(client):
    assert client.post("/model/train").status_code == 202
    return wait(client)


def wait(client):
    deadline = time.monotonic() + 60
    while (status := client.get("/model").json())["training"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    return status


def jpeg_message(time_ms):
    _, data = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))
    return struct.pack("<d", time_ms) + data.tobytes()


def test_training_without_data_explains_what_is_missing(client):
    status = train(client)
    assert "Record at least 5" in status["error"] and status["report"] is None


def test_train_report_and_restart(recorded, tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        status = train(client)
        assert status["error"] is None and not status["out_of_date"]
        assert status["report"]["recognised"] == 6
        assert status["report"]["tested_on"] == "new sessions"

        clip = client.get("/clips").json()[0]
        client.patch(f"/clips/{clip['id']}", json={"accepted": False})
        assert client.get("/model").json()["out_of_date"]

    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/model").json()["report"] == status["report"]


def test_deleting_a_person_deletes_a_model_that_learned_from_them(recorded, tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        train(client)
        client.delete(f"/people/{recorded['alex']}")
        assert client.get("/model").json()["report"]  # nothing was learned from Alex
        client.delete(f"/people/{recorded['sam']}")
        assert client.get("/model").json()["report"] is None
        assert not (tmp_path / "model").exists()


def test_deleting_a_person_during_training_discards_the_model(recorded, tmp_path, monkeypatch):
    import demo_api.training as training

    real_train, trained, resume = training.train, threading.Event(), threading.Event()

    def slow_train(examples):
        result = real_train(examples)
        trained.set()
        resume.wait(30)
        return result

    monkeypatch.setattr(training, "train", slow_train)
    with TestClient(create_app(tmp_path)) as client:
        client.post("/model/train")
        assert trained.wait(30)
        assert client.post("/model/train").status_code == 409
        client.delete(f"/people/{recorded['sam']}")
        resume.set()
        status = wait(client)
    assert "deleted during training" in status["error"] and status["report"] is None
    assert not (tmp_path / "model").exists()


def test_live(recorded, tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        train(client)
        with client.websocket_connect("/live") as socket:
            for i in range(3):
                socket.send_bytes(jpeg_message(1000 + i * 66))
                reply = socket.receive_json()
            assert reply["status"] == "nobody" and reply["landmarks"]["pose"] is None
            socket.send_bytes(b"12345678not a jpeg")
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
            assert closed.value.code == 4400


def test_live_needs_a_model_and_the_dashboard(client):
    with client.websocket_connect("/live") as socket, pytest.raises(WebSocketDisconnect) as closed:
        socket.receive_json()
    assert closed.value.code == 4404
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/live", headers={"Origin": "https://evil.example"}):
            pass


def test_styles_need_two_people(recorded, tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        styles = train(client)["styles"]
        assert styles["reports"] == {}
        assert "from each of 2 people" in styles["left_out"]["Combing"]

        alex = recorded["alex"]
        record(recorded["store"], alex, recorded["combing"], "comb", left_handed=True)
        assert client.get("/model").json()["out_of_date"]
        report = train(client)["styles"]["reports"]["Combing"]
        assert report["people"] == [str(recorded["sam"]), str(alex)]
        assert report["recognised"] >= 10 and report["mistaken"] == 0
        assert report["traits"][str(alex)]["hand"] == "left"

        client.delete(f"/people/{alex}")
        assert client.get("/model").json()["styles"] is None


def test_copies_are_tested_but_not_trained_on(recorded, tmp_path):
    store, sam, alex, combing = (recorded[k] for k in ("store", "sam", "alex", "combing"))
    alexs_way = {"speed": 1.7, "slant": 0.2}
    record(store, alex, combing, "comb", **alexs_way)
    with TestClient(create_app(tmp_path)) as client:
        before = train(client)
        assert before["styles"]["reports"]["Combing"]["copies"] == 0

        record(store, sam, combing, "comb", copying=alex, **alexs_way)
        assert client.get("/model").json()["out_of_date"]
        assert {row["clips"] for row in client.get("/summary").json()} == {6}  # copies don't count
        after = train(client)
        report = after["styles"]["reports"]["Combing"]
        assert report["copies"] == 6 and report["copies_caught"] >= 5 and report["accused"] == 0
        assert report["clips"] == 12 and after["report"] == before["report"]


def test_deleting_someone_deletes_copies_of_them(recorded, tmp_path):
    store, sam, alex = recorded["store"], recorded["sam"], recorded["alex"]
    record(store, sam, recorded["combing"], "comb", count=2, copying=alex)
    with TestClient(create_app(tmp_path)) as client:
        copies = [clip for clip in client.get("/clips").json() if clip["copying"] == "Alex"]
        assert len(copies) == 2
        client.delete(f"/people/{alex}")
        assert not any(store.folder(clip).exists() for clip in copies)
        assert len(client.get("/clips").json()) == 12  # Sam's own clips stay


def test_copying_yourself_makes_no_sense(recorded, tmp_path):
    body = {"person_id": recorded["sam"], "activity_id": recorded["combing"]}
    with TestClient(create_app(tmp_path)) as client:
        assert (
            client.post("/sessions", json={**body, "copying_id": recorded["sam"]}).status_code
            == 422
        )
        assert client.post("/sessions", json={**body, "copying_id": 99}).status_code == 404
        assert (
            client.post("/sessions", json={**body, "copying_id": recorded["alex"]}).status_code
            == 201
        )


def test_older_databases_are_upgraded(tmp_path):
    with sqlite3.connect(tmp_path / "demo.sqlite3") as db:
        db.execute(
            "CREATE TABLE sessions (id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL,"
            " activity_id INTEGER NOT NULL, created_at TEXT)"
        )
        db.execute(
            "CREATE TABLE clips (id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL,"
            " created_at TEXT, status TEXT NOT NULL DEFAULT 'processing', error TEXT,"
            " quality TEXT, accepted INTEGER NOT NULL DEFAULT 0)"
        )
        db.execute("INSERT INTO sessions VALUES (1, 1, 1, '')")
        db.execute("INSERT INTO clips VALUES (1, 1, '', 'ready', NULL, '{}', 1)")
    store = Store(tmp_path)
    Store(tmp_path)  # upgrading twice is harmless
    with store.connect() as db:
        assert "copying_id" in {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}
        [clip] = db.execute("SELECT * FROM clips").fetchall()
        assert (clip["starts"], clip["ends"], clip["accepted"]) == (None, None, 1)


def test_export_for_a_device(recorded, tmp_path):
    with pytest.raises(SystemExit, match="Train a model"):
        export(tmp_path, tmp_path / "bundle")
    store = recorded["store"]
    store.set_face(recorded["sam"], np.eye(128, dtype=np.float32)[:5])
    with TestClient(create_app(tmp_path)) as client:
        train(client)
    export(tmp_path, tmp_path / "bundle")
    bundle = Bundle.load(tmp_path / "bundle")
    assert bundle.names == {recorded["sam"]: "Sam"}  # nothing is known about Alex, so not named
    assert bundle.gallery[recorded["sam"]].shape == (5, 128)
    assert bundle.activity.labels == ["Combing", "Sitting still"]
