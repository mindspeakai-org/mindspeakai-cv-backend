import struct
import sys
import threading
import time
from pathlib import Path

import cv2
import cvpipeline
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from demo_api.app import create_app
from demo_api.store import Store

# Reuse the pipeline's made-up people.
sys.path.append(str(Path(cvpipeline.__file__).parents[2] / "tests"))
from movement import person  # noqa: E402

QUALITY = {"ok": True, "problems": []}


def record(store, person_id, activity_id, move, count=6, **style):
    """Add processed clips over two sessions, as if they had been uploaded."""
    for s in range(2):
        session = store.add_session(person_id, activity_id)
        for i in range(count // 2):
            clip = store.add_clip(session["id"])
            store.folder(clip).mkdir(parents=True)
            seed = person_id * 1000 + activity_id * 100 + s * 10 + i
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
