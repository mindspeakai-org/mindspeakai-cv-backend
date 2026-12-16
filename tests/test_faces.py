import cv2
import numpy as np
import pytest
from cvpipeline.faces import FaceError, FaceReader

PHOTO = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))[1].tobytes()


@pytest.fixture
def face(monkeypatch):
    """Choose what the face reader sees."""

    def see(direction=None, error=None):
        def enrol(self, images):
            if error:
                raise FaceError(error)
            vector = np.zeros(128, np.float32)
            vector[direction] = 1
            return np.array([vector] * len(images))

        monkeypatch.setattr(FaceReader, "__init__", lambda self: None)
        monkeypatch.setattr(FaceReader, "enrol", enrol)

    return see


@pytest.fixture
def people(client):
    return [
        client.post("/people", json={"name": name, "consent": True}).json()["id"]
        for name in ("Sam", "Alex")
    ]


def enrol(client, person, photo=PHOTO, count=5):
    files = [("images", (f"{i}.jpg", photo)) for i in range(count)]
    return client.put(f"/people/{person}/face", files=files)


def enrolled(client):
    return {person["name"]: person["has_face"] for person in client.get("/people").json()}


def test_enrol_and_remove(client, people, face):
    assert enrolled(client) == {"Sam": False, "Alex": False}
    face(direction=0)
    assert enrol(client, people[0]).status_code == 204
    assert enrolled(client) == {"Sam": True, "Alex": False}
    assert enrol(client, people[0]).status_code == 204  # doing it again replaces it
    assert client.delete(f"/people/{people[0]}/face").status_code == 204
    assert enrolled(client)["Sam"] is False


def test_one_face_cannot_be_two_people(client, people, face):
    face(direction=0)
    enrol(client, people[0])
    reply = enrol(client, people[1])
    assert reply.status_code == 409 and "already enrolled as Sam" in reply.json()["detail"]
    face(direction=1)
    assert enrol(client, people[1]).status_code == 204


def test_problems_are_explained(client, people, face):
    face(error="Move closer")
    assert enrol(client, people[0]).json()["detail"] == "Move closer"
    assert enrol(client, people[0], photo=b"not a photo").status_code == 422
    assert enrol(client, people[0], count=21).status_code == 422
    assert enrol(client, 99).status_code == 404


def test_deleting_a_person_erases_their_face(client, people, face, tmp_path):
    face(direction=7)
    enrol(client, people[0])
    vector = np.zeros(128, np.float32)
    vector[7] = 1
    assert vector.tobytes() in (tmp_path / "demo.sqlite3").read_bytes()
    client.delete(f"/people/{people[0]}")
    assert vector.tobytes() not in (tmp_path / "demo.sqlite3").read_bytes()
