import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from demo_api import processing
from demo_api.app import create_app
from demo_api.store import Store


def files(tmp_path):
    return [p for p in (tmp_path / "clips").rglob("*") if p.is_file()]


def test_person_needs_consent_and_a_unique_name(client):
    assert client.post("/people", json={"name": "Sam"}).status_code == 422
    assert client.post("/people", json={"name": "Sam", "consent": False}).status_code == 422
    assert client.post("/people", json={"name": "  ", "consent": True}).status_code == 422
    assert client.post("/people", json={"name": "Sam", "consent": True}).status_code == 201
    assert client.post("/people", json={"name": "sam", "consent": True}).status_code == 409


def test_other_websites_are_blocked(client):
    evil = {"Origin": "https://evil.example"}
    assert client.get("/people", headers=evil).status_code == 403
    assert client.get("/people", headers={"Origin": "http://localhost:3000"}).status_code == 200


def test_clip_is_processed_and_flagged_when_nobody_is_there(client, session, video, upload):
    clip = upload(session["id"], video)
    assert clip["status"] == "ready"
    assert not clip["accepted"]
    assert clip["quality"]["problems"] == ["The person isn't visible for the whole clip"]

    landmarks = client.get(f"/clips/{clip['id']}/landmarks").json()
    assert len(landmarks["pose"]) == 45 and landmarks["pose"][0] is None
    assert client.get(f"/clips/{clip['id']}/video").headers["content-type"] == "video/mp4"


def test_original_upload_is_not_kept(session, video, upload, tmp_path):
    upload(session["id"], video)
    time.sleep(0.2)
    assert sorted(p.name for p in files(tmp_path)) == ["landmarks.npz", "video.mp4"]


def test_manual_review_overrides_the_check(client, session, video, upload):
    clip = upload(session["id"], video)
    assert client.get("/summary").json() == []
    client.patch(f"/clips/{clip['id']}", json={"accepted": True})
    [row] = client.get("/summary").json()
    assert (row["clips"], row["sessions"]) == (1, 1)


def test_bad_uploads(client, session, upload):
    url = f"/sessions/{session['id']}/clips"
    assert client.post(url, files={"video": ("a.webm", b"")}).status_code == 422
    assert client.post("/sessions/99/clips", files={"video": ("a", b"x")}).status_code == 404

    clip = upload(session["id"], b"not a video")
    assert clip["status"] == "failed" and clip["error"]
    assert client.get(f"/clips/{clip['id']}/video").status_code == 409


def test_deleting_a_person_removes_everything(client, session, video, upload, tmp_path):
    upload(session["id"], video)
    upload(session["id"], video, wait=False)  # still being processed
    assert client.delete(f"/people/{session['person_id']}").status_code == 204
    assert client.get("/clips").json() == []
    # Give the worker time to notice.
    deadline = time.monotonic() + 30
    while files(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(1)
    assert files(tmp_path) == []
    assert b"Sam" not in (tmp_path / "demo.sqlite3").read_bytes()


def test_deleting_a_person_during_their_upload(client, session, video, tmp_path, monkeypatch):
    real_copy = shutil.copyfileobj

    def delete_then_copy(source, target):
        client.delete(f"/people/{session['person_id']}")
        target_path = Path(target.name)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("wb") as recreated:
            real_copy(source, recreated)

    monkeypatch.setattr("demo_api.app.shutil.copyfileobj", delete_then_copy)
    reply = client.post(f"/sessions/{session['id']}/clips", files={"video": ("a.webm", video)})
    assert reply.status_code == 404
    assert files(tmp_path) == []


def test_activity_in_use_cannot_be_deleted(client, session, video, upload):
    url = f"/activities/{session['activity_id']}"
    clip = upload(session["id"], video)
    assert client.delete(url).status_code == 409
    assert client.delete(f"/clips/{clip['id']}").status_code == 204
    assert client.delete(url).status_code == 204


def test_waiting_clips_resume_after_a_restart(tmp_path, video):
    app = create_app(tmp_path)
    store = Store(tmp_path)
    person = store.add_person("Sam")
    activity = store.add_activity("Combing", "action")
    clip = store.add_clip(store.add_session(person["id"], activity["id"])["id"])
    store.folder(clip).mkdir(parents=True)
    (store.folder(clip) / "upload").write_bytes(video)

    with TestClient(app) as client:
        deadline = time.monotonic() + 30
        while client.get("/clips").json()[0]["status"] == "processing":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert client.get("/clips").json()[0]["status"] == "ready"


def test_a_clip_being_converted_when_the_program_stops_is_converted_at_the_next_start(
    client, session, upload, video, tmp_path, monkeypatch
):
    def stopped(*_):
        raise processing.Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(processing, "transcode", stopped)
        clip = upload(session["id"], video, wait=False)
        client.__exit__(None, None, None)
    with TestClient(create_app(tmp_path)) as again:
        deadline = time.monotonic() + 60
        while (found := again.get("/clips").json()[0])["status"] == "processing":
            assert time.monotonic() < deadline
            time.sleep(0.05)
    assert found["id"] == clip["id"] and found["status"] == "ready"
