"""Household collection, annotation persistence, splitting and models, through the API."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from demo_api.app import create_app


def _make_video(path: Path, frames: int = 12, fps: float = 10.0) -> bytes:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    for i in range(frames):
        frame = np.full((240, 320, 3), 80 + i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_household_lifecycle_persistence_and_integrity(tmp_path: Path):
    data_dir = tmp_path / "data"
    video_bytes = _make_video(tmp_path / "sample.mp4")

    with TestClient(create_app(data_dir)) as client:
        for name in ("alice", "bob"):
            client.post("/people", json={"name": name, "consent": True})
        # 20 guided scenarios
        scenarios = client.get("/dataset/scenarios").json()
        assert len(scenarios) == 20

        # Room CRUD
        room = client.post("/dataset/rooms", json={"name": "Living room"}).json()
        assert room["name"] == "Living room"

        # Recording requires consent
        bad = client.post(
            "/dataset/recordings",
            files={"video": ("clip.mp4", video_bytes, "video/mp4")},
            data={"participant_id": "alice", "consent": "false"},
        )
        assert bad.status_code == 422

        # Upload consented recording
        rec = client.post(
            "/dataset/recordings",
            files={"video": ("clip.mp4", video_bytes, "video/mp4")},
            data={
                "participant_id": "alice",
                "room_id": "Living room",
                "scenario": "sitting_sofa",
                "lighting": "daylight",
                "consent": "true",
                "source": "upload",
            },
        )
        assert rec.status_code == 201
        rec_data = rec.json()
        rec_id = rec_data["id"]
        assert rec_data["consent"] is True
        assert rec_data["sha256"]

        # Duplicate detection flags second identical upload
        dup = client.post(
            "/dataset/recordings",
            files={"video": ("clip2.mp4", video_bytes, "video/mp4")},
            data={"participant_id": "bob", "room_id": "Living room", "consent": "true"},
        ).json()
        assert rec_id in dup["duplicate_of"]

        # Add ground-truth annotation & split/merge
        ann = client.post(
            f"/dataset/recordings/{rec_id}/annotations",
            json={"start_s": 0.0, "end_s": 1.0, "label": "sitting", "participant_id": "alice"},
        )
        assert ann.status_code == 201
        ann_id = ann.json()["id"]

        # Reject ai_suggested as ground-truth provenance
        bad_ann = client.post(
            f"/dataset/recordings/{rec_id}/annotations",
            json={"start_s": 0.0, "end_s": 1.0, "label": "sitting", "provenance": "ai_suggested"},
        )
        assert bad_ann.status_code == 422

        parts = client.post(f"/dataset/annotations/{ann_id}/split", json={"split_at_s": 0.5}).json()
        assert len(parts) == 2

        merged = client.post(
            "/dataset/annotations/merge",
            json={"first_id": parts[0]["id"], "second_id": parts[1]["id"]},
        ).json()
        assert merged["start_s"] == 0.0 and merged["end_s"] == 1.0

        # Coverage & labels CSV
        cov = client.get("/dataset/coverage").json()
        assert cov["total_recordings"] == 2
        assert cov["total_ground_truth_intervals"] == 1
        csv_text = client.get("/dataset/labels.csv").text
        assert "sitting,alice,Living room" in csv_text

        # Export bundle zip
        bundle = client.get("/dataset/export?include_videos=false")
        assert bundle.status_code == 200
        assert len(bundle.content) > 50

        # Split & workflow status
        split_res = client.post("/dataset/split", json={"seed": 42, "keep_sealed": True}).json()
        assert split_res["version"] >= 2
        wf = client.get("/dataset/workflow").json()
        assert len(wf["steps"]) == 7

        # Models endpoint starts with builtin-9a1 baseline
        models = client.get("/dataset/models").json()
        assert models["active_version"] == "builtin-9a1"

    # Restart simulation: annotations MUST survive backend restart!
    with TestClient(create_app(data_dir)) as restarted:
        anns = restarted.get(f"/dataset/recordings/{rec_id}/annotations").json()
        assert len(anns) == 1
        assert anns[0]["label"] == "sitting"
        assert anns[0]["provenance"] == "human"

        # Import bundle into fresh server check (just verify valid zip parsing)
        exported = restarted.get("/dataset/export?include_videos=false").content
        imp = restarted.post(
            "/dataset/import",
            files={"bundle": ("export.zip", io.BytesIO(exported), "application/zip")},
        )
        assert imp.status_code == 200

        # Full deletion removes recording & annotations
        deleted = restarted.delete(f"/dataset/recordings/{rec_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted_id"] == rec_id
        assert restarted.get(f"/dataset/recordings/{rec_id}").status_code == 404
