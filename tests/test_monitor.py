import json
import struct

import cv2
import numpy as np
import pytest
from cvpipeline.scene import Detection, DetectorError
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from demo_api import app as app_module
from demo_api.app import create_app
from demo_api.live import jpeg_size
from demo_api.monitor import Monitor

NOW = 1_766_102_400_000  # ms since the epoch


def frame(time_ms=NOW, width=320, height=240, value=0):
    _, data = cv2.imencode(".jpg", np.full((height, width, 3), value, np.uint8))
    return struct.pack("<d", time_ms) + data.tobytes()


class Fake:
    """A detector that always finds a person with a cup, a couch, a dog and a car."""

    model, input_size, min_confidence, weak_people = "fake", 416, 0.35, 0.1
    weak_objects = 0.2

    def __init__(self):
        self.calls = 0

    def detect(self, bgr, weak_people=None, weak_objects=None):
        self.calls += 1
        return [
            Detection(0, "person", (10, 20, 110, 230), 0.91),
            Detection(41, "cup", (60, 100, 80, 130), 0.62),
            Detection(57, "couch", (0, 120, 320, 240), 0.8),
            Detection(16, "dog", (200, 150, 300, 230), 0.77),
            Detection(2, "car", (250, 0, 320, 40), 0.9),
        ]


class NoPictures:
    """A video model that never has anything to say, without loading, or fetching, the real one."""

    problem, loaded, took = None, False, 0.0

    def show(self, who, at, image):
        pass

    def answer(self, who):
        return None

    def forget(self, who):
        pass

    def close(self):
        pass


@pytest.fixture
def fake(monkeypatch):
    detector = Fake()
    monkeypatch.setattr(
        app_module,
        "Monitor",
        lambda **kw: Monitor(load=lambda: detector, human=lambda: (None, None, {}), **kw),
    )
    return detector


@pytest.fixture
def client(tmp_path, fake):
    with TestClient(create_app(tmp_path)) as client:
        yield client


def closed_with(socket) -> int:
    with pytest.raises(WebSocketDisconnect) as closed:
        socket.receive_json()
    return closed.value.code


def test_a_monitoring_session(client, fake):
    assert client.get("/monitor").json()["watching"] is None
    with client.websocket_connect("/monitor?camera_id=living_room") as socket:
        socket.send_bytes(frame(NOW))
        seen = socket.receive_json()
        assert seen["type"] == "observation"
        assert seen["camera_id"] == "living_room" and seen["source"] == "camera"
        assert (seen["frame_id"], seen["timestamp_ms"]) == (0, NOW)
        assert (seen["frame_width"], seen["frame_height"]) == (320, 240)
        assert seen["people"] == [
            {"class_id": 0, "label": "person", "bbox": [10, 20, 110, 230], "confidence": 0.91}
        ]
        assert [o["label"] for o in seen["objects"]] == ["cup", "couch"]  # not the car
        assert [p["label"] for p in seen["pets"]] == ["dog"]
        assert seen["metrics"]["inference_ms"] >= 0

        socket.send_text(json.dumps({"camera_status": "paused"}))
        status = socket.receive_json()
        assert status["type"] == "status" and status["camera_status"] == "paused"
        assert status["camera_id"] == "living_room"
        watching = client.get("/monitor").json()["watching"]
        assert watching["camera_status"] == "paused" and watching["frames"] == 1

        socket.send_text(json.dumps({"camera_status": "active"}))
        assert socket.receive_json()["camera_status"] == "active"
        socket.send_bytes(frame(NOW + 100))
        assert socket.receive_json()["frame_id"] == 1

    status = client.get("/monitor").json()
    assert status["watching"] is None
    assert status["detector"] == {
        "model": "fake",
        "input_size": 416,
        "loaded": True,
        "schedule": "always",
    }

    # Coming back starts a fresh session with the same detector.
    with client.websocket_connect("/monitor?camera_id=living_room") as socket:
        socket.send_bytes(frame(NOW + 5000))
        assert socket.receive_json()["frame_id"] == 0
    assert fake.calls == 3


def test_recorded_video_keeps_its_times(client):
    with client.websocket_connect("/monitor?camera_id=clip-1&source=video") as socket:
        for time_ms in (0, 100, 200):
            socket.send_bytes(frame(time_ms))
            seen = socket.receive_json()
            assert (seen["timestamp_ms"], seen["source"]) == (time_ms, "video")


def test_a_new_window_takes_over(client):
    with client.websocket_connect("/monitor?camera_id=a") as first:
        first.send_bytes(frame())
        first.receive_json()
        with client.websocket_connect("/monitor?camera_id=b") as second:
            assert closed_with(first) == 4409
            second.send_bytes(frame())
            assert second.receive_json()["camera_id"] == "b"
            assert client.get("/monitor").json()["watching"]["camera_id"] == "b"


bomb = bytearray(frame())
at = bomb.index(b"\xff\xc0", 8)  # the JPEG's size
bomb[at + 5 : at + 9] = struct.pack(">HH", 30000, 30000)
no_height = bytearray(frame())
no_height[at + 5 : at + 7] = b"\x00\x00"  # to be given later in the file, so unchecked


@pytest.mark.parametrize(
    "message",
    [
        b"1234567",
        struct.pack("<d", NOW) + b"not a jpeg",
        struct.pack("<d", float("nan")) + frame()[8:],
        struct.pack("<d", -5) + frame()[8:],
        struct.pack("<d", NOW) + cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes(),
        bytes(bomb),  # a small file that says it is 30000 pixels a side
        bytes(no_height),
        bytes(bomb[:10]) + b"\xff\x01" + bytes(bomb[10:]),  # the same, behind a marker
        frame(width=2000, height=100),
        frame() + bytes(4 * 1024 * 1024),
    ],
)
def test_bad_frames_end_the_session(client, fake, message):
    with client.websocket_connect("/monitor") as socket:
        socket.send_bytes(message)
        assert closed_with(socket) == 4400
    assert fake.calls == 0
    assert client.get("/monitor").json()["watching"] is None


@pytest.mark.parametrize(
    "text",
    [
        "paused",
        "{}",
        '{"camera_status": "asleep"}',
        "[1]",
        '{"camera_status": "paused"}' + " " * 200,
    ],
)
def test_bad_statuses_end_the_session(client, text):
    with client.websocket_connect("/monitor") as socket:
        socket.send_text(text)
        assert closed_with(socket) == 4400


@pytest.mark.parametrize(
    "query", ["camera_id=", "camera_id=../x", f"camera_id={'a' * 65}", "source=screen"]
)
def test_bad_cameras_are_refused(client, query):
    with client.websocket_connect(f"/monitor?{query}") as socket:
        assert closed_with(socket) == 4400


def test_jpeg_size():
    jpeg = frame(width=64, height=48)[8:]
    assert jpeg_size(jpeg) == (64, 48)
    # Markers with no length are stepped over, as the decoder does, not read as lengths.
    for marker in (b"\xff\x01", b"\xff\xd0", b"\xff\xd7"):
        assert jpeg_size(jpeg[:2] + marker + jpeg[2:]) == (64, 48)
    assert jpeg_size(jpeg[:2] + b"\xff\xd9" + jpeg[2:]) is None
    assert jpeg_size(jpeg[:2] + b"\xff\xd8" + jpeg[2:]) is None
    assert jpeg_size(b"\xff\xd8\xff") is None
    assert jpeg_size(b"GIF89a") is None


def test_a_detector_that_fails_to_load(tmp_path, monkeypatch):
    attempts = []

    def broken():
        attempts.append(1)
        raise DetectorError("no network")

    monkeypatch.setattr(app_module, "Monitor", lambda **kw: Monitor(load=broken, **kw))
    with TestClient(create_app(tmp_path)) as client:
        for _ in range(2):  # tried again each time, not given up on
            with client.websocket_connect("/monitor") as socket:
                socket.send_bytes(frame())
                assert closed_with(socket) == 1011
        assert len(attempts) == 2
        assert client.get("/monitor").json()["detector"]["loaded"] is False


def test_only_the_dashboard_may_connect(client):
    headers = {"Origin": "https://evil.example"}
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/monitor", headers=headers) as socket:
            socket.receive_json()
    with client.websocket_connect("/monitor", headers={"Origin": "http://localhost:3000"}) as ok:
        ok.send_bytes(frame())
        assert ok.receive_json()["type"] == "observation"


def test_the_real_detector_without_any_training(tmp_path):
    """Nothing has been recorded or trained: monitoring works all the same."""
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/model").json()["report"] is None
        with client.websocket_connect("/monitor?camera_id=hall") as socket:
            for i, value in enumerate((0, 128, 255)):  # an empty room in any light
                socket.send_bytes(frame(NOW + i * 100, 640, 360, value))
                seen = socket.receive_json()
                assert seen["people"] == seen["objects"] == seen["pets"] == []
                assert (seen["frame_width"], seen["frame_height"]) == (640, 360)
        assert client.get("/monitor").json()["detector"]["loaded"] is True


def test_a_reader_that_fails_to_load_says_why(monkeypatch):
    from cvpipeline.gles import HELP, MissingLibrary

    from demo_api import monitor as monitor_module

    def missing(**_):
        raise MissingLibrary(HELP)

    monkeypatch.setattr(monitor_module, "PoseEstimator", missing)
    monkeypatch.setattr(monitor_module, "FaceReader", lambda: "faces")
    pose, faces, problems = monitor_module.load_human()
    assert (pose, faces) == (None, "faces")
    assert problems == {"pose": HELP}
    assert "cvdoctor --fetch-gles" in problems["pose"]
