import sys
import time
from pathlib import Path

import cv2
import cvpipeline
import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo_api import config
from demo_api.app import create_app

config.OWN_HOSTS.add("testserver")  # what TestClient calls this computer

# The pipeline's made-up people, and its stand-ins for models
sys.path.append(str(Path(cvpipeline.__file__).parents[2] / "tests"))


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        yield client


@pytest.fixture
def session(client):
    person = client.post("/people", json={"name": "Sam", "consent": True}).json()
    activity = client.post("/activities", json={"name": "Combing"}).json()
    body = {"person_id": person["id"], "activity_id": activity["id"]}
    return client.post("/sessions", json=body).json()


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    """A real video with nobody in it."""
    path = tmp_path_factory.mktemp("video") / "empty.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(45):
        writer.write(np.full((240, 320, 3), i, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def upload(client):
    def send(session_id, data, wait=True):
        reply = client.post(f"/sessions/{session_id}/clips", files={"video": ("clip.webm", data)})
        assert reply.status_code == 201
        clip = reply.json()
        deadline = time.monotonic() + 60
        while wait and clip["status"] == "processing":
            assert time.monotonic() < deadline, "clip was never processed"
            time.sleep(0.05)
            clip = next(c for c in client.get("/clips").json() if c["id"] == clip["id"])
        return clip

    return send
