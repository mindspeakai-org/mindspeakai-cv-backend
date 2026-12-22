"""Household data collection, human-in-the-loop annotation, dataset integrity & model registry.

All footage stays local under `<data_dir>/household/`. AI predictions are stored in
`household_ai_suggestions` and are never silently promoted to ground truth: only explicit
human actions create/approve rows in `household_annotations`.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import tempfile
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock, RLock
from typing import Annotated, Literal

import cv2
import numpy as np
from cvpipeline import room as room_mod
from cvpipeline.annotations import (
    PROVENANCE_TYPES,
    REVIEW_STATUSES,
    AnnotationInterval,
    export_labels_csv,
    merge_intervals,
    promote_suggestion,
    split_interval,
)
from cvpipeline.dataset import (
    LIGHTING_CONDITIONS,
    OCCLUSION_LEVELS,
    SOURCES,
    DatasetManifest,
    RecordingEntry,
    check_leakage,
    export_dataset_bundle,
    file_sha256,
    find_duplicates,
    import_dataset_bundle,
    split_dataset,
)
from cvpipeline.posture_model import PostureModel
from cvpipeline.posture_train import (
    BUILTIN_MODEL_PATH,
    BUILTIN_VERSION,
    ModelRegistry,
    compare_and_train,
    evaluate_promotion_gates,
    score_predictions,
)
from cvpipeline.scenarios import SCENARIO_MAP, compute_coverage, list_scenarios
from cvpipeline.scene import DetectorError
from cvpipeline.video import VideoError, transcode
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.background import BackgroundTask

from . import config
from .store import Store

log = logging.getLogger(__name__)

# Recordings made within this long of each other, unless named otherwise, are one session:
# footage of one sitting is too alike to train on some of it and test on the rest.
MAX_LIST_BYTES = 64 * 1024**2  # of a bundle's list of recordings, or of labels
SAME_SITTING = timedelta(hours=2)

SCHEMA = """
CREATE TABLE IF NOT EXISTS household_rooms (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    camera_position TEXT NOT NULL DEFAULT 'eye_level',
    lighting_default TEXT NOT NULL DEFAULT 'daylight',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS household_recordings (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    duration_s REAL NOT NULL DEFAULT 0,
    fps REAL NOT NULL DEFAULT 0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    brightness_mean REAL NOT NULL DEFAULT 0,
    quality_notes TEXT NOT NULL DEFAULT '[]',
    participant_id TEXT NOT NULL DEFAULT '',
    participants_json TEXT NOT NULL DEFAULT '[]',
    room_id TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    camera_position TEXT NOT NULL DEFAULT 'default',
    scenario TEXT NOT NULL DEFAULT '',
    lighting TEXT NOT NULL DEFAULT 'daylight',
    occlusion TEXT NOT NULL DEFAULT 'none',
    annotation_version INTEGER NOT NULL DEFAULT 0,
    review_status TEXT NOT NULL DEFAULT 'unreviewed',
    consent INTEGER NOT NULL DEFAULT 0,
    consent_at TEXT,
    source TEXT NOT NULL DEFAULT 'upload',
    split TEXT NOT NULL DEFAULT 'unassigned',
    sealed_at TEXT,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS household_annotations (
    id TEXT PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES household_recordings (id) ON DELETE CASCADE,
    track_id INTEGER,
    participant_id TEXT NOT NULL DEFAULT '',
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    label TEXT NOT NULL,
    bbox_json TEXT,
    occlusion TEXT NOT NULL DEFAULT 'none',
    visibility TEXT NOT NULL DEFAULT 'full',
    uncertain INTEGER NOT NULL DEFAULT 0,
    missed_person INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    provenance TEXT NOT NULL CHECK (provenance IN ('human', 'ai_corrected')),
    review_status TEXT NOT NULL CHECK (review_status IN ('draft', 'reviewed', 'approved')),
    annotation_version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    CHECK (end_s > start_s AND start_s >= 0)
);
CREATE TABLE IF NOT EXISTS household_ai_suggestions (
    id TEXT PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES household_recordings (id) ON DELETE CASCADE,
    track_id INTEGER,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    label TEXT NOT NULL,
    confidence REAL,
    bbox_json TEXT,
    model_version TEXT NOT NULL DEFAULT 'unknown',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'accepted', 'dismissed')),
    created_at TEXT NOT NULL
);
-- What a model scored on the sealed test recordings. Goes when one of them is deleted.
CREATE TABLE IF NOT EXISTS household_evaluations (
    id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    recordings_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS hh_ann_rec ON household_annotations (recording_id, start_s);
CREATE INDEX IF NOT EXISTS hh_sug_rec ON household_ai_suggestions (recording_id, start_s);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def inspect_video(path: Path) -> dict:
    """Measure basic video metadata and simple quality indicators (brightness, static frame)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "duration_s": 0.0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "brightness_mean": 0.0,
            "quality_notes": ["Could not open video stream; check file format."],
        }
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        samples = []
        grays = []
        step = max(1, frame_count // 10) if frame_count > 0 else 10
        idx = 0
        while len(samples) < 10:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                samples.append(float(gray.mean()))
                grays.append(cv2.resize(gray, (64, 36)))
            idx += 1
        if frame_count <= 0 and idx > 0:
            frame_count = idx
        duration_s = round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else 0.0
        brightness = round(float(np.mean(samples)), 1) if samples else 0.0
        notes = []
        if duration_s < 3.0 and duration_s > 0:
            notes.append("Short clip (< 3 s). Record longer for reliable temporal context.")
        if min(width, height) < 320 and width > 0:
            notes.append("Low resolution (< 320 px). Move closer or increase camera quality.")
        if brightness < 45.0 and samples:
            notes.append(
                "Very dark lighting detected (good for low-light testing, harder for pose)."
            )
        elif brightness > 220.0 and samples:
            notes.append("Overexposed/very bright frame detected; avoid strong backlight.")
        if len(grays) >= 2:
            diffs = [
                float(cv2.absdiff(a, b).mean()) for a, b in zip(grays[:-1], grays[1:], strict=True)
            ]
            if max(diffs) < 0.8:
                notes.append("Nearly static scene (ideal for empty rooms or hanging clothes).")
        if not notes:
            notes.append("Video quality looks usable for labelling.")
        return {
            "duration_s": duration_s,
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "brightness_mean": brightness,
            "quality_notes": notes,
        }
    finally:
        cap.release()


class HouseholdStore:
    """SQLite + local filesystem store for household dataset, annotations and posture models."""

    def __init__(self, store: Store, data_dir: Path):
        self.store = store
        self.root = data_dir / "household"
        self.videos_dir = self.root / "videos"
        self.features_dir = self.root / "features"
        self.manifest_path = self.root / "manifest.json"
        self.exports_dir = self.root / "exports"
        self.registry = ModelRegistry(data_dir / "posture_models")
        for folder in (self.root, self.videos_dir, self.features_dir, self.exports_dir):
            folder.mkdir(parents=True, exist_ok=True)
        with store.connect() as db:
            db.executescript(SCHEMA)

        self._lock = Lock()
        self._changes = RLock()  # deleting, and keeping what was learned from what's there
        self._pool = ThreadPoolExecutor(max_workers=1)
        self.training_state: dict = {"running": False, "error": None, "last_result": None}
        self.evaluation_state: dict = {"running": False, "error": None, "done": 0, "total": 0}
        # Ensure active posture model path is wired into cvpipeline.room
        self.apply_active_model()

    def start(self) -> None:
        """Once no other backend can be using the data: remove what an interrupted one left."""
        shutil.rmtree(self.exports_dir, ignore_errors=True)  # copies made to be downloaded
        self.exports_dir.mkdir()
        for folder in self.videos_dir.glob(".gone-*"):
            self._finish_deleting(folder.name.removeprefix(".gone-"))
        for folder in self.videos_dir.glob(".*"):  # uploads and imports cut short
            shutil.rmtree(folder, ignore_errors=True)

    def stop(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def apply_active_model(self) -> str:
        """Use the active model from the next monitoring session on, or the shipped one if its
        file can't be read, so that monitoring still works."""
        active_path = self.registry.active_model_path()
        self.model_problem = None
        try:
            PostureModel.load(active_path)
        except Exception:
            log.exception("The active posture model can't be read; using the shipped one")
            active_path = BUILTIN_MODEL_PATH
            self.model_problem = "damaged, so the shipped model is used. Train again or roll back"
        room_mod.POSTURE_MODEL = str(active_path)
        return self.registry.active_version()

    # Rooms

    def list_rooms(self) -> list[dict]:
        with self.store.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM household_rooms ORDER BY name")]

    def add_room(self, name: str, camera_position: str, lighting_default: str, notes: str) -> dict:
        rid = uuid.uuid4().hex[:12]
        now = _now()
        with self.store.connect() as db:
            db.execute(
                "INSERT INTO household_rooms"
                " (id, name, camera_position, lighting_default, notes, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (rid, name.strip(), camera_position.strip(), lighting_default, notes.strip(), now),
            )
            row = db.execute("SELECT * FROM household_rooms WHERE id = ?", (rid,)).fetchone()
            return dict(row)

    def delete_room(self, room_id: str) -> bool:
        with self.store.connect() as db:
            return db.execute("DELETE FROM household_rooms WHERE id = ?", (room_id,)).rowcount > 0

    # Recordings

    def _row_to_recording(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["participants"] = json.loads(d.pop("participants_json") or "[]")
        d["quality_notes"] = json.loads(d.pop("quality_notes") or "[]")
        d["consent"] = bool(d["consent"])
        del d["stored_path"]  # where it was when saved: the data folder may have moved since
        return d

    def list_recordings(self) -> list[dict]:
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT * FROM household_recordings ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_recording(r) for r in rows]

    def get_recording(self, recording_id: str) -> dict | None:
        with self.store.connect() as db:
            row = db.execute(
                "SELECT * FROM household_recordings WHERE id = ?", (recording_id,)
            ).fetchone()
            return self._row_to_recording(row) if row else None

    def recording_path(self, recording: dict) -> Path:
        return self.videos_dir / recording["id"] / recording["filename"]

    def _agreed(self, names: list[str]) -> list[str]:
        """The people of these names, as written under People, where their agreement is kept.

        Everyone in the footage must be there, so that deleting them deletes it too.
        """
        people = {p["name"].casefold(): p["name"] for p in self.store.people()}
        wanted = list(dict.fromkeys(name.strip() for name in names if name.strip()))
        missing = [name for name in wanted if name.casefold() not in people]
        if missing:
            raise ValueError(
                f"Add {', '.join(missing)} under People first: everyone recorded must have agreed"
            )
        return list(dict.fromkeys(people[name.casefold()] for name in wanted))

    def _check_named(self, names: list[str], scenario: str) -> None:
        """Footage of someone unnamed would stay when they are deleted."""
        guide = SCENARIO_MAP.get(scenario.strip())
        if not names and not (guide and guide.target_labels == ("person_absent",)):
            raise ValueError("Say who is in the recording, or choose an empty-room scenario")

    def _sitting(self, name: str, purpose: str) -> str:
        """The session a new recording belongs to, which must be all for training or for testing."""
        now = datetime.now(UTC)
        latest = max(self.list_recordings(), key=lambda r: r["created_at"], default=None)
        recent = latest and now - datetime.fromisoformat(latest["created_at"]) < SAME_SITTING
        session = name.strip()
        if not session:
            session = latest["session_id"] if recent else now.strftime("sitting-%Y%m%d-%H%M%S")
        tested = {
            r["split"] == "test_sealed"
            for r in self.list_recordings()
            if r["session_id"] == session
        }
        if tested and tested != {purpose == "test"}:
            other = "training" if purpose == "test" else "testing"
            raise ValueError(
                f"Session “{session}” is already used for {other}. Test footage must come from"
                " another occasion: record it at another time of day, or give this one its own"
                " session name if it was"
            )
        return session

    def add_recording(
        self,
        upload_file: UploadFile,
        participant_id: str,
        participants: list[str],
        room_id: str,
        session_id: str,
        camera_position: str,
        scenario: str,
        lighting: str,
        occlusion: str,
        consent: bool,
        source: str,
        notes: str,
        purpose: str = "train",
    ) -> tuple[dict, list[str]]:
        """Converts the footage first: browsers and phones record at a varying frame rate, which
        would put labels and frames at different times, and in formats browsers may not play."""
        if not consent:
            raise ValueError("Explicit consent is required before saving a recording")
        if lighting not in LIGHTING_CONDITIONS:
            raise ValueError(f"Unknown lighting '{lighting}'")
        if occlusion not in OCCLUSION_LEVELS:
            raise ValueError(f"Unknown occlusion '{occlusion}'")
        if source not in SOURCES:
            raise ValueError(f"Unknown source '{source}'")
        if purpose not in ("train", "test"):
            raise ValueError(f"Unknown purpose '{purpose}'")
        clean_parts = self._agreed([participant_id, *participants])
        self._check_named(clean_parts, scenario)
        primary = clean_parts[0] if clean_parts else ""
        sess = self._sitting(session_id, purpose)

        rec_id = uuid.uuid4().hex[:16]
        filename = "video.mp4"
        folder = self.videos_dir / f".new-{rec_id}"
        folder.mkdir(parents=True)
        dest = folder / filename
        upload = folder / "upload"
        try:
            with upload.open("wb") as target:
                shutil.copyfileobj(upload_file.file, target)
            if upload.stat().st_size == 0:
                raise ValueError("Uploaded recording is empty")
            longest = config.MAX_RECORDING_SECONDS
            transcode(upload, dest, longest + 1, config.MAX_RECORDING_SIDE)
            meta = inspect_video(dest)
            if not meta["duration_s"]:
                raise ValueError("The recording has no pictures in it")
            if meta["duration_s"] > longest:
                raise ValueError(
                    f"The recording is longer than {longest // 60} minutes. Cut it into parts"
                )
            upload.unlink()
        except VideoError as error:
            shutil.rmtree(folder, ignore_errors=True)
            log.warning("Could not convert a recording: %s", error)
            raise ValueError("This file couldn't be read as a video") from error
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

        sha = file_sha256(dest)
        dest = folder.replace(self.videos_dir / rec_id) / filename
        now = _now()

        # Check duplicates against existing recordings
        existing = self.list_recordings()
        dup_ids = [r["id"] for r in existing if r["sha256"] == sha]

        with self.store.connect() as db:
            db.execute(
                """
                INSERT INTO household_recordings (
                    id, filename, stored_path, sha256, duration_s, fps, width, height,
                    brightness_mean, quality_notes, participant_id, participants_json,
                    room_id, session_id, camera_position, scenario, lighting, occlusion,
                    annotation_version, review_status, consent, consent_at, source, split,
                    sealed_at, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'unreviewed',
                          1, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    filename,
                    str(dest),
                    sha,
                    meta["duration_s"],
                    meta["fps"],
                    meta["width"],
                    meta["height"],
                    meta["brightness_mean"],
                    json.dumps(meta["quality_notes"]),
                    primary,
                    json.dumps(clean_parts),
                    room_id.strip(),
                    sess,
                    camera_position.strip() or "default",
                    scenario.strip(),
                    lighting,
                    occlusion,
                    now,
                    source,
                    "test_sealed" if purpose == "test" else "unassigned",
                    now if purpose == "test" else None,
                    notes.strip(),
                    now,
                ),
            )
        # Someone in it may have been deleted while it was being converted.
        try:
            self._agreed(clean_parts)
        except ValueError:
            self.delete_recording(rec_id)
            raise
        self.sync_manifest()
        return self.get_recording(rec_id), dup_ids

    def update_recording(self, recording_id: str, updates: dict) -> dict | None:
        rec = self.get_recording(recording_id)
        if rec is None:
            return None
        allowed = {
            "participant_id",
            "room_id",
            "session_id",
            "camera_position",
            "scenario",
            "lighting",
            "occlusion",
            "review_status",
            "notes",
        }
        fields = {k: v for k, v in updates.items() if k in allowed and v is not None}
        named = rec["participants"]
        if "participant_id" in fields:
            others = [p for p in rec["participants"] if p != rec["participant_id"]]
            named = self._agreed([fields["participant_id"], *others])
            fields["participant_id"] = named[0] if named else ""
            fields["participants_json"] = json.dumps(named)
        if fields.keys() & {"participant_id", "scenario"}:
            self._check_named(named, fields.get("scenario", rec["scenario"]))
        if "session_id" in fields and fields["session_id"].strip() != rec["session_id"]:
            sealed = rec["split"] == "test_sealed"
            fields["session_id"] = self._sitting(
                fields["session_id"], "test" if sealed else "train"
            )
        if "lighting" in fields and fields["lighting"] not in LIGHTING_CONDITIONS:
            raise ValueError("Invalid lighting value")
        if "occlusion" in fields and fields["occlusion"] not in OCCLUSION_LEVELS:
            raise ValueError("Invalid occlusion value")
        if "review_status" in fields and fields["review_status"] not in REVIEW_STATUSES:
            raise ValueError("Invalid review status")
        if fields:
            sets = ", ".join(f"{k} = ?" for k in fields)
            with self.store.connect() as db:
                db.execute(
                    f"UPDATE household_recordings SET {sets} WHERE id = ?",
                    (*fields.values(), recording_id),
                )
        self.sync_manifest()
        return self.get_recording(recording_id)

    def delete_recording(self, recording_id: str) -> dict | None:
        with self._changes:
            return self._delete_recording(recording_id)

    def _delete_recording(self, recording_id: str) -> dict | None:
        if self.get_recording(recording_id) is None:
            return None
        # Set aside first: if this is cut short, start() finds it and finishes.
        gone = self.videos_dir / f".gone-{recording_id}"
        gone.mkdir(exist_ok=True)
        for parent in (self.videos_dir, self.features_dir):
            if (parent / recording_id).exists():
                (parent / recording_id).replace(gone / parent.name)
        affected = self._finish_deleting(recording_id)
        return {
            "deleted_id": recording_id,
            "affected_models": affected,
            "retrain_recommended": bool(affected),
        }

    def _finish_deleting(self, recording_id: str) -> list[dict]:
        """Everything but the files first: while they are there, this can be done again."""
        affected = self.registry.record_deletion(recording_id=recording_id)
        with self.store.connect() as db:
            db.execute("DELETE FROM household_recordings WHERE id = ?", (recording_id,))
            db.execute(
                "DELETE FROM household_evaluations WHERE id IN (SELECT e.id FROM"
                " household_evaluations e, json_each(e.recordings_json) j WHERE j.value = ?)",
                (recording_id,),
            )
        self.sync_manifest()
        shutil.rmtree(self.videos_dir / f".gone-{recording_id}")  # and say so if it can't be
        return affected

    def delete_person(self, name: str) -> dict:
        """Every recording they are in goes, with its labels, and the models it taught are marked.

        Others in the same footage lose it too: nobody can be cut out of a video.
        """
        they = name.casefold()  # not in SQL, which knows only the capitals of A to Z
        found = {a["recording_id"] for a in self.list_annotations()
                 if a["participant_id"].casefold() == they}  # fmt: skip
        for rec in self.list_recordings():
            if they in (p.casefold() for p in (rec["participant_id"], *rec["participants"])):
                found.add(rec["id"])
        for recording_id in found:
            self.delete_recording(recording_id)
        affected = self.registry.record_deletion(participant_id=name)
        with self._lock:
            self.training_state = {**self.training_state, "last_result": None}  # names them
        return {"deleted_recordings": len(found), "affected_models": affected}

    # Annotations (strict separation from AI suggestions)

    def _row_to_ann(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        raw_bbox = d.pop("bbox_json", None)
        d["bbox"] = json.loads(raw_bbox) if raw_bbox else None
        d["uncertain"] = bool(d["uncertain"])
        d["missed_person"] = bool(d["missed_person"])
        return d

    def list_annotations(self, recording_id: str | None = None) -> list[dict]:
        with self.store.connect() as db:
            if recording_id:
                rows = db.execute(
                    "SELECT * FROM household_annotations"
                    " WHERE recording_id = ? ORDER BY start_s, end_s",
                    (recording_id,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM household_annotations ORDER BY recording_id, start_s, end_s"
                ).fetchall()
            return [self._row_to_ann(r) for r in rows]

    def _bump_annotation_version(self, db: sqlite3.Connection, recording_id: str) -> int:
        row = db.execute(
            "SELECT annotation_version FROM household_recordings WHERE id = ?",
            (recording_id,),
        ).fetchone()
        if row is None:
            raise KeyError(recording_id)
        new_ver = int(row["annotation_version"]) + 1
        db.execute(
            "UPDATE household_recordings SET annotation_version = ?, "
            "review_status = CASE WHEN review_status = 'unreviewed' "
            "THEN 'in_progress' ELSE review_status END "
            "WHERE id = ?",
            (new_ver, recording_id),
        )
        return new_ver

    def add_annotation(self, recording_id: str, payload: dict) -> dict:
        recording = self.get_recording(recording_id)
        if recording is None:
            raise KeyError(recording_id)
        person = self._agreed([str(payload.get("participant_id") or "")])
        if payload["start_s"] >= recording["duration_s"]:
            raise ValueError(f"The recording is only {recording['duration_s']} seconds long")
        payload = {**payload, "end_s": min(payload["end_s"], recording["duration_s"])}
        with self.store.connect() as db:
            new_ver = self._bump_annotation_version(db, recording_id)
            interval = AnnotationInterval(
                id=uuid.uuid4().hex[:16],
                recording_id=recording_id,
                start_s=round(float(payload["start_s"]), 3),
                end_s=round(float(payload["end_s"]), 3),
                label=payload["label"],
                track_id=payload.get("track_id"),
                participant_id=person[0] if person else "",
                bbox=payload.get("bbox"),
                occlusion=payload.get("occlusion") or "none",
                visibility=payload.get("visibility") or "full",
                uncertain=bool(payload.get("uncertain", False)),
                missed_person=bool(payload.get("missed_person", False)),
                notes=str(payload.get("notes") or ""),
                provenance=payload.get("provenance") or "human",
                review_status=payload.get("review_status") or "draft",
                annotation_version=new_ver,
                updated_at=_now(),
            )
            interval.validate()
            self._insert_ann(db, interval)
        self.sync_manifest()
        return interval.to_dict()

    def _insert_ann(self, db: sqlite3.Connection, interval: AnnotationInterval) -> None:
        db.execute(
            """
            INSERT INTO household_annotations (
                id, recording_id, track_id, participant_id, start_s, end_s, label, bbox_json,
                occlusion, visibility, uncertain, missed_person, notes, provenance,
                review_status, annotation_version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                interval.id,
                interval.recording_id,
                interval.track_id,
                interval.participant_id,
                interval.start_s,
                interval.end_s,
                interval.label,
                json.dumps(interval.bbox) if interval.bbox else None,
                interval.occlusion,
                interval.visibility,
                int(interval.uncertain),
                int(interval.missed_person),
                interval.notes,
                interval.provenance,
                interval.review_status,
                interval.annotation_version,
                interval.updated_at,
            ),
        )

    def _get_ann_obj(self, db: sqlite3.Connection, ann_id: str) -> AnnotationInterval | None:
        row = db.execute("SELECT * FROM household_annotations WHERE id = ?", (ann_id,)).fetchone()
        if row is None:
            return None
        d = self._row_to_ann(row)
        return AnnotationInterval(**d)

    def update_annotation(self, ann_id: str, payload: dict) -> dict | None:
        if payload.get("participant_id"):
            payload = {**payload, "participant_id": self._agreed([payload["participant_id"]])[0]}
        with self.store.connect() as db:
            current = self._get_ann_obj(db, ann_id)
            if current is None:
                return None
            new_ver = self._bump_annotation_version(db, current.recording_id)
            merged = AnnotationInterval(
                id=current.id,
                recording_id=current.recording_id,
                track_id=payload.get("track_id", current.track_id),
                participant_id=payload.get("participant_id", current.participant_id),
                start_s=round(float(payload.get("start_s", current.start_s)), 3),
                end_s=round(float(payload.get("end_s", current.end_s)), 3),
                label=payload.get("label", current.label),
                bbox=payload["bbox"] if "bbox" in payload else current.bbox,
                occlusion=payload.get("occlusion", current.occlusion),
                visibility=payload.get("visibility", current.visibility),
                uncertain=bool(payload.get("uncertain", current.uncertain)),
                missed_person=bool(payload.get("missed_person", current.missed_person)),
                notes=str(payload.get("notes", current.notes)),
                provenance=payload.get("provenance", current.provenance),
                review_status=payload.get("review_status", current.review_status),
                annotation_version=new_ver,
                updated_at=_now(),
            )
            merged.validate()
            db.execute("DELETE FROM household_annotations WHERE id = ?", (ann_id,))
            self._insert_ann(db, merged)
        self.sync_manifest()
        return merged.to_dict()

    def delete_annotation(self, ann_id: str) -> bool:
        with self.store.connect() as db:
            row = db.execute(
                "SELECT recording_id FROM household_annotations WHERE id = ?", (ann_id,)
            ).fetchone()
            if row is None:
                return False
            self._bump_annotation_version(db, row["recording_id"])
            db.execute("DELETE FROM household_annotations WHERE id = ?", (ann_id,))
        self.sync_manifest()
        return True

    def split_annotation(self, ann_id: str, split_at_s: float) -> list[dict]:
        with self.store.connect() as db:
            current = self._get_ann_obj(db, ann_id)
            if current is None:
                raise KeyError(ann_id)
            new_ver = self._bump_annotation_version(db, current.recording_id)
            left, right = split_interval(current, split_at_s, new_version=new_ver)
            db.execute("DELETE FROM household_annotations WHERE id = ?", (ann_id,))
            self._insert_ann(db, left)
            self._insert_ann(db, right)
        self.sync_manifest()
        return [left.to_dict(), right.to_dict()]

    def merge_annotations(self, first_id: str, second_id: str) -> dict:
        with self.store.connect() as db:
            first = self._get_ann_obj(db, first_id)
            second = self._get_ann_obj(db, second_id)
            if first is None or second is None:
                raise KeyError(first_id if first is None else second_id)
            new_ver = self._bump_annotation_version(db, first.recording_id)
            merged = merge_intervals(first, second, new_version=new_ver)
            db.execute(
                "DELETE FROM household_annotations WHERE id IN (?, ?)", (first_id, second_id)
            )
            self._insert_ann(db, merged)
        self.sync_manifest()
        return merged.to_dict()

    # AI Suggestions (NEVER ground truth until explicitly promoted)

    def list_suggestions(self, recording_id: str) -> list[dict]:
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT * FROM household_ai_suggestions"
                " WHERE recording_id = ? ORDER BY start_s, end_s",
                (recording_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                raw_bbox = d.pop("bbox_json", None)
                d["bbox"] = json.loads(raw_bbox) if raw_bbox else None
                out.append(d)
            return out

    def generate_suggestions(self, recording_id: str) -> list[dict]:
        """Run the local pipeline on a recording and store optional AI annotation suggestions."""
        from cvpipeline.device import video_images
        from cvpipeline.pose import PoseEstimator
        from cvpipeline.room import Room
        from cvpipeline.scene import DEFAULT_DETECTOR, DetectorScheduler, Scene, SceneDetector

        rec = self.get_recording(recording_id)
        if rec is None:
            raise KeyError(recording_id)
        path = self.recording_path(rec)
        if not path.exists():
            raise FileNotFoundError("Recording video file missing on disk")

        detector = SceneDetector(DEFAULT_DETECTOR)
        detector.warm_up(1)
        poses = None
        try:
            poses = PoseEstimator(warm=1)
        except Exception:
            log.warning("PoseEstimator unavailable during suggestion generation; continuing")
        try:
            scheduler = DetectorScheduler("every_2", max_skip_frames=1, max_skip_ms=300)
            scene = Scene(detector, recording_id, source="video", scheduler=scheduler)
            room = Room(recording_id, poses, None)
            spans: dict[int, list[dict]] = {}
            frame_w, frame_h = max(rec["width"], 1), max(rec["height"], 1)
            for t_ms, img in video_images(path, rate=4.0):
                frame_h, frame_w = img.shape[:2]
                seen = scene.observe(img, t_ms, hints=room.scheduler_hints())
                upd = room.observe(seen, img)
                sec = t_ms / 1000.0
                for tr in upd.view["tracks"]:
                    tid = tr["track_id"]
                    label = tr["posture"]["state"]
                    conf = tr["posture"].get("confidence")
                    bbox = tr["bbox"]
                    x1 = round(max(0.0, min(1.0, bbox[0] / frame_w)), 4)
                    y1 = round(max(0.0, min(1.0, bbox[1] / frame_h)), 4)
                    x2 = round(max(0.0, min(1.0, bbox[2] / frame_w)), 4)
                    y2 = round(max(0.0, min(1.0, bbox[3] / frame_h)), 4)
                    norm_bbox = [x1, y1, x2, y2] if (x1 < x2 and y1 < y2) else None
                    track_spans = spans.setdefault(tid, [])
                    if (
                        track_spans
                        and track_spans[-1]["label"] == label
                        and sec - track_spans[-1]["end_s"] <= 0.6
                    ):
                        track_spans[-1]["end_s"] = round(sec + 0.25, 3)
                        track_spans[-1]["bbox"] = norm_bbox
                    else:
                        track_spans.append(
                            {
                                "track_id": tid,
                                "start_s": round(sec, 3),
                                "end_s": round(sec + 0.25, 3),
                                "label": label,
                                "confidence": conf,
                                "bbox": norm_bbox,
                            }
                        )
            room.close()
        finally:
            if poses is not None:
                poses.close()

        active_ver = self.registry.active_version()
        now = _now()
        with self.store.connect() as db:
            db.execute(
                "DELETE FROM household_ai_suggestions"
                " WHERE recording_id = ? AND status = 'pending'",
                (recording_id,),
            )
            for track_spans in spans.values():
                for item in track_spans:
                    if item["end_s"] - item["start_s"] < 0.25:
                        continue
                    db.execute(
                        """
                        INSERT INTO household_ai_suggestions (
                            id, recording_id, track_id, start_s, end_s, label, confidence,
                            bbox_json, model_version, status, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                        """,
                        (
                            uuid.uuid4().hex[:16],
                            recording_id,
                            item["track_id"],
                            item["start_s"],
                            item["end_s"],
                            item["label"],
                            item["confidence"],
                            json.dumps(item["bbox"]),
                            active_ver,
                            now,
                        ),
                    )
        return self.list_suggestions(recording_id)

    def accept_suggestion(
        self, suggestion_id: str, label_override: str | None = None, participant_id: str = ""
    ) -> dict:
        person = self._agreed([participant_id])
        with self.store.connect() as db:
            row = db.execute(
                "SELECT * FROM household_ai_suggestions WHERE id = ?", (suggestion_id,)
            ).fetchone()
            if row is None:
                raise KeyError(suggestion_id)
            sug = dict(row)
            raw_bbox = sug.pop("bbox_json", None)
            sug["bbox"] = json.loads(raw_bbox) if raw_bbox else None
            rec_id = sug["recording_id"]
            new_ver = self._bump_annotation_version(db, rec_id)
            interval = promote_suggestion(
                sug,
                recording_id=rec_id,
                label_override=label_override,
                participant_id=person[0] if person else "",
                review_status="reviewed",
                annotation_version=new_ver,
            )
            self._insert_ann(db, interval)
            db.execute(
                "UPDATE household_ai_suggestions SET status = 'accepted' WHERE id = ?",
                (suggestion_id,),
            )
        self.sync_manifest()
        return interval.to_dict()

    def dismiss_suggestion(self, suggestion_id: str) -> bool:
        with self.store.connect() as db:
            return (
                db.execute(
                    "UPDATE household_ai_suggestions SET status = 'dismissed' WHERE id = ?",
                    (suggestion_id,),
                ).rowcount
                > 0
            )

    # Manifest, split, leakage, export/import

    def build_manifest(self) -> DatasetManifest:
        entries = []
        for rec in self.list_recordings():
            entries.append(
                RecordingEntry(
                    id=rec["id"],
                    filename=rec["filename"],
                    sha256=rec["sha256"],
                    duration_s=rec["duration_s"],
                    fps=rec["fps"],
                    width=rec["width"],
                    height=rec["height"],
                    participant_id=rec["participant_id"],
                    participants=rec["participants"],
                    room_id=rec["room_id"],
                    session_id=rec["session_id"],
                    camera_position=rec["camera_position"],
                    scenario=rec["scenario"],
                    lighting=rec["lighting"],
                    occlusion=rec["occlusion"],
                    annotation_version=rec["annotation_version"],
                    review_status=rec["review_status"],
                    consent=rec["consent"],
                    consent_at=rec["consent_at"],
                    source=rec["source"],
                    split=rec["split"],
                    sealed_at=rec["sealed_at"],
                    notes=rec["notes"],
                    created_at=rec["created_at"],
                )
            )
        # A household usually has too few people to keep some for testing alone (SPLIT_UNITS).
        old = DatasetManifest(split_unit="session")
        if self.manifest_path.exists():
            old = DatasetManifest.load(self.manifest_path)
        old.recordings, old.updated_at = entries, _now()
        return old

    def sync_manifest(self) -> DatasetManifest:
        manifest = self.build_manifest()
        manifest.save(self.manifest_path)
        return manifest

    def run_split(
        self,
        seed: int = 42,
        ratios: dict[str, float] | None = None,
        keep_sealed: bool = True,
        group_by_room: bool = False,
        unit: str | None = None,
    ) -> dict:
        manifest = self.build_manifest()
        result = split_dataset(
            manifest,
            seed=seed,
            ratios=ratios,
            keep_sealed=keep_sealed,
            group_by_room=group_by_room,
            unit=unit,
        )
        with self.store.connect() as db:
            for rec in manifest.recordings:
                db.execute(
                    "UPDATE household_recordings SET split = ?, sealed_at = ? WHERE id = ?",
                    (rec.split, rec.sealed_at, rec.id),
                )
        manifest.save(self.manifest_path)
        return result

    def leakage_report(self) -> dict:
        manifest = self.build_manifest()
        report = check_leakage(manifest)
        report["duplicates"] = find_duplicates(manifest)
        return report

    def coverage_report(self) -> dict:
        recs = self.list_recordings()
        anns = self.list_annotations()
        leak = self.leakage_report()
        unit = self.build_manifest().split_unit
        cov = compute_coverage(recs, anns, leakage=leak, split_unit=unit)
        cov["split_unit"] = unit
        cov["leakage_ok"] = leak["ok"]
        cov["duplicate_count"] = len(leak["duplicates"]["exact"])
        cov["split_counts"] = leak["split_counts"]
        return cov

    def export_bundle(self, include_videos: bool = False) -> Path:
        manifest = self.sync_manifest()
        recs = self.list_recordings()
        anns_by_rec: dict[str, list[dict]] = {}
        for ann in self.list_annotations():
            anns_by_rec.setdefault(ann["recording_id"], []).append(ann)
        video_paths = {r["id"]: self.recording_path(r) for r in recs}
        bundle = self.exports_dir / f"household-v{manifest.version}-{uuid.uuid4().hex[:6]}.zip"
        try:
            export_dataset_bundle(
                manifest,
                anns_by_rec,
                bundle,
                video_paths=video_paths,
                include_videos=include_videos,
            )
        except BaseException:
            bundle.unlink(missing_ok=True)
            raise
        return bundle

    def import_bundle(self, upload_file: UploadFile) -> dict:
        # Here, not in the system's temporary folder: start() clears it if this is cut short
        with tempfile.TemporaryDirectory(dir=self.videos_dir, prefix=".import-") as folder:
            bundle = Path(folder) / "bundle.zip"
            with bundle.open("wb") as target:
                shutil.copyfileobj(upload_file.file, target)
            return self._import_bundle(bundle)

    def _import_bundle(self, bundle: Path) -> dict:
        before = {path.name for path in self.videos_dir.iterdir()}
        try:
            known = frozenset(rec["id"] for rec in self.list_recordings())
            with zipfile.ZipFile(bundle) as archive:  # before any video is unpacked
                size = sum(item.file_size for item in archive.infolist())
                if config.free_bytes(self.root) < config.MIN_FREE_BYTES + size:
                    raise ValueError("This computer's disk is almost full. Free some space first")
                if any(
                    archive.getinfo(name).file_size > MAX_LIST_BYTES
                    for name in ("manifest.json", "annotations.json")
                ):
                    raise ValueError("The bundle is too large")
                listed = json.loads(archive.read("manifest.json"))["recordings"]
                labels = json.loads(archive.read("annotations.json"))
            named = [p for r in listed for p in [r["participant_id"], *r["participants"]]]
            named += [a["participant_id"] for anns in labels.values() for a in anns]
            here = {name.casefold(): name for name in self._agreed(named)}
            for ann in (ann for anns in labels.values() for ann in anns):
                AnnotationInterval(**ann).validate()
            for rec in listed:
                self._check_named([p for p in rec["participants"] if p], rec["scenario"])
            manifest, anns_by_rec, warnings = import_dataset_bundle(bundle, self.videos_dir, known)
        except (zipfile.BadZipFile, KeyError, TypeError, AttributeError) as error:
            raise ValueError("This isn't a dataset bundle exported from here") from error
        # As they are written under People here, or deleting them there would miss this
        for entry in manifest.recordings:
            entry.participant_id = here.get(entry.participant_id.strip().casefold(), "")
            names = (here.get(name.strip().casefold()) for name in entry.participants)
            entry.participants = list(dict.fromkeys(name for name in names if name))
        for ann in (ann for anns in anns_by_rec.values() for ann in anns):
            ann["participant_id"] = here.get(ann["participant_id"].strip().casefold(), "")
        try:
            found = self._keep_imported(manifest, anns_by_rec, warnings)
        except BaseException as error:
            for entry in manifest.recordings:
                if entry.id not in before:
                    shutil.rmtree(self.videos_dir / entry.id, ignore_errors=True)
            if isinstance(error, (sqlite3.Error, TypeError)):
                raise ValueError("The bundle has details that don't fit here") from error
            raise
        people = {p["name"].casefold() for p in self.store.people()}
        for name in here.values():
            if name.casefold() not in people:
                self.delete_person(name)  # deleted while their footage was being imported
        self.sync_manifest()
        return found

    def _keep_imported(self, manifest: DatasetManifest, anns_by_rec: dict, warnings: list) -> dict:
        imported_recs = 0
        imported_anns = 0
        with self.store.connect() as db:
            for entry in manifest.recordings:
                exists = db.execute(
                    "SELECT 1 FROM household_recordings WHERE id = ?", (entry.id,)
                ).fetchone()
                if exists:
                    continue
                stored = self.videos_dir / entry.id / entry.filename
                if not stored.exists():
                    warnings.append(f"Skipped {entry.id}: the bundle has no video for it")
                    continue
                db.execute(
                    """
                    INSERT INTO household_recordings (
                        id, filename, stored_path, sha256, duration_s, fps, width, height,
                        brightness_mean, quality_notes, participant_id, participants_json,
                        room_id, session_id, camera_position, scenario, lighting, occlusion,
                        annotation_version, review_status, consent, consent_at, source, split,
                        sealed_at, notes, created_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, 0, '[]',
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        entry.id,
                        entry.filename,
                        str(stored),
                        entry.sha256,
                        entry.duration_s,
                        entry.fps,
                        entry.width,
                        entry.height,
                        entry.participant_id,
                        json.dumps(entry.participants),
                        entry.room_id,
                        entry.session_id,
                        entry.camera_position,
                        entry.scenario,
                        entry.lighting,
                        entry.occlusion,
                        entry.annotation_version,
                        entry.review_status,
                        int(entry.consent),
                        entry.consent_at,
                        entry.source,
                        entry.split,
                        entry.sealed_at,
                        entry.notes,
                        entry.created_at,
                    ),
                )
                imported_recs += 1
                for ann in anns_by_rec.get(entry.id, []):
                    self._insert_ann(db, AnnotationInterval(**{**ann, "recording_id": entry.id}))
                    imported_anns += 1
        return {
            "imported_recordings": imported_recs,
            "imported_annotations": imported_anns,
            "warnings": warnings,
        }

    # Posture model training (from eligible train/dev/val recordings — NEVER test_sealed!)

    def start_training(self, auto_activate: bool = True) -> bool:
        with self._lock:
            if self.training_state["running"]:
                return False
            self.training_state = {"running": True, "error": None, "last_result": None}
        self._pool.submit(self._train_worker, auto_activate)
        return True

    def _train_worker(self, auto_activate: bool) -> None:
        from cvpipeline.device import video_images
        from cvpipeline.household_eval import choose, spans_at
        from cvpipeline.pose import PoseEstimator
        from cvpipeline.posture import UNKNOWN, read
        from cvpipeline.posture_model import features, features_v2
        from cvpipeline.room import Room
        from cvpipeline.scene import DEFAULT_DETECTOR, Scene, SceneDetector

        try:
            leak = self.leakage_report()
            eligible_splits = ("train", "dev", "val", "unassigned")
            recs = [
                r for r in self.list_recordings() if r["split"] in eligible_splits and r["consent"]
            ]
            anns_by_rec: dict[str, list[dict]] = {}
            for ann in self.list_annotations():
                if ann["provenance"] in PROVENANCE_TYPES and not ann["uncertain"]:
                    if ann["label"] in ("sitting", "standing", "lying", "bending"):
                        anns_by_rec.setdefault(ann["recording_id"], []).append(ann)
            usable_recs = [r for r in recs if r["id"] in anns_by_rec]
            if not usable_recs:
                raise ValueError(
                    "No labelled household recordings available outside test_sealed. "
                    "Record and annotate clips of sitting, standing, lying or bending first."
                )

            detector = SceneDetector(DEFAULT_DETECTOR)
            detector.warm_up(1)
            poses = PoseEstimator(warm=1)
            rows_v1, rows_v2, rows_y, groups, rule_preds, scenarios = [], [], [], [], [], []
            used_rec_ids, used_people = [], set()
            try:
                for rec in usable_recs:
                    path = self.recording_path(rec)
                    if not path.exists():
                        continue
                    before = len(rows_y)
                    scene = Scene(detector, rec["id"], source="video")
                    room = Room(rec["id"], poses, None)
                    for t_ms, img in video_images(path, rate=5.0):
                        spans = spans_at(anns_by_rec[rec["id"]], t_ms / 1000.0)
                        if not spans:
                            continue
                        seen = scene.observe(img, t_ms)
                        room.observe(seen, img)
                        people = [p for p in room.people.values() if p.track.observed]
                        furniture = [
                            o for o in seen.objects if o.label in ("chair", "couch", "bed")
                        ]
                        for span in spans:
                            if not people or (len(spans) > 1 and not span["bbox"]):
                                continue  # no telling whose label it is
                            size = (img.shape[1], img.shape[0])
                            index = choose([p.track.box for p in people], span, size)
                            person = people[index] if index is not None else None
                            if person is None or person.pose is None:
                                continue
                            box = person.track.box
                            rule_read = read(person.pose, box, furniture, person.stood)
                            temporal = {"speed_cam_comp": person.movement.speed() or 0.0}
                            rows_v1.append(features(person.pose, box, furniture))
                            rows_v2.append(features_v2(person.pose, box, furniture, temporal))
                            rows_y.append(span["label"])
                            grp = span["participant_id"] or rec["participant_id"] or rec["id"]
                            groups.append(grp)
                            used_people.add(grp)
                            rule_preds.append(
                                rule_read.posture if rule_read.posture != UNKNOWN else None
                            )
                            scenarios.append(rec["scenario"] or "unspecified")
                    room.close()
                    if len(rows_y) > before:
                        used_rec_ids.append(rec["id"])
            finally:
                poses.close()

            if len(rows_y) < 10:
                raise ValueError(
                    f"Only {len(rows_y)} readable poses found in labelled spans (need at least 10)."
                )
            model, report = compare_and_train(
                np.asarray(rows_v1),
                np.asarray(rows_v2),
                np.asarray(rows_y),
                np.asarray(groups),
                rule_preds,
                scenarios=scenarios,
            )
            # The shipped model never saw these people, so its score on them is a fair one to beat.
            shipped = PostureModel.load(BUILTIN_MODEL_PATH)
            report["builtin_metrics"] = score_predictions(
                rows_y,
                [
                    rule or shipped.predict(row)[0]
                    for rule, row in zip(rule_preds, rows_v1, strict=True)
                ],
            )
            active_meta = next((v for v in self.registry.list_versions() if v["active"]), None)
            learned = active_meta and not active_meta["builtin"]
            gates = evaluate_promotion_gates(
                report,
                active_metrics=active_meta["metrics"] if learned else report["builtin_metrics"],
                leakage_ok=leak["ok"],
            )
            manifest = self.build_manifest()
            with self._changes:
                # Deleting waits for this, or came first, and then this model mustn't be kept.
                left = {rec["id"] for rec in self.list_recordings()}
                if not set(used_rec_ids) <= left:
                    raise ValueError(
                        "Some of the footage was deleted during training, so the model was thrown"
                        " away. Train again"
                    )
                entry = self.registry.register(
                    model,
                    report,
                    gates,
                    training_recording_ids=used_rec_ids,
                    participant_ids=sorted(used_people),
                    dataset_version=manifest.version,
                    auto_activate=auto_activate,
                )
                if entry["active"]:
                    self.apply_active_model()
            with self._lock:
                self.training_state = {"running": False, "error": None, "last_result": entry}
        except Exception as err:
            log.exception("Household posture training failed")
            with self._lock:
                self.training_state = {"running": False, "error": str(err), "last_result": None}

    # Scoring a model on the sealed test recordings

    def start_evaluation(self, version_id: str) -> None:
        """Raises LookupError for an unknown version, and ValueError if it can't be scored."""
        version = next(
            (v for v in self.registry.list_versions() if v["version_id"] == version_id), None
        )
        if version is None:
            raise LookupError(version_id)
        labels: dict[str, list[dict]] = {}
        for ann in self.list_annotations():
            labels.setdefault(ann["recording_id"], []).append(ann)
        everything = {rec["id"]: rec for rec in self.list_recordings()}
        test = [
            {**rec, "path": str(self.recording_path(rec)), "spans": labels[rec["id"]]}
            for rec in everything.values()
            if rec["split"] == "test_sealed" and rec["id"] in labels
        ]
        if not test:
            raise ValueError(
                "There are no labelled test recordings. Record some on another occasion with"
                " “Use for: Testing”, then label them"
            )
        learned = set(version["training_recording_ids"])
        if learned - everything.keys():
            raise ValueError(
                "Some of the footage this model learned from has been deleted, so nothing shows"
                " whether the test would be fair. Train it again first"
            )
        taught = [everything[i] for i in learned]
        shared = {
            kind
            for rec in test
            for kind, seen in (
                ("recordings", rec["id"] in learned),
                ("recordings", rec["sha256"] in {t["sha256"] for t in taught}),
                ("sessions", rec["session_id"] in {t["session_id"] for t in taught}),
            )
            if seen
        }
        if shared:
            raise ValueError(
                f"This model learned from the same {' and '.join(sorted(shared))} it would be"
                " tested on, so the result would mean nothing. Train it again first"
            )
        people = {p for rec in test for p in rec["participants"]}
        same = sorted(people & set(version["participant_ids"]))
        if version["builtin"] or not same:
            independence = "new_people"
        else:
            independence = "same_people" if people <= set(same) else "some_same_people"
        with self._lock:
            if self.evaluation_state["running"] or self.training_state["running"]:
                raise ValueError("Wait for the training or test that is running to finish")
            self.evaluation_state = {
                "running": True, "error": None, "version_id": version_id,
                "done": 0, "total": len(test),
            }  # fmt: skip
        self._pool.submit(self._evaluation_worker, version_id, test, independence)

    def _evaluation_worker(self, version_id: str, test: list[dict], independence: str) -> None:
        from cvpipeline.household_eval import evaluate
        from cvpipeline.scene import DEFAULT_DETECTOR, SceneDetector

        def progress(done: int) -> None:
            self.evaluation_state = {**self.evaluation_state, "done": done}

        error = None
        try:
            models = {BUILTIN_VERSION: PostureModel.load(BUILTIN_MODEL_PATH)}
            if version_id != BUILTIN_VERSION:
                models[version_id] = PostureModel.load(
                    self.registry.root / version_id / "model.json"
                )
            detector = SceneDetector(DEFAULT_DETECTOR)
            detector.warm_up(1)
            report = evaluate(test, models, detector, progress)
            report |= {
                "independence": independence,
                "recordings": len(test),
                "sessions": len({rec["session_id"] for rec in test}),
                "people": len({p for rec in test for p in rec["participants"]}),
                "seconds": round(sum(rec["duration_s"] for rec in test), 1),
            }
            ids = sorted(rec["id"] for rec in test)
            with self._changes, self.store.connect() as db:
                kept = db.execute(
                    "SELECT COUNT(*) FROM household_recordings WHERE id IN"
                    " (SELECT value FROM json_each(?))",
                    (json.dumps(ids),),
                ).fetchone()[0]
                if kept < len(ids):
                    raise ValueError("Test footage was deleted meanwhile. Run the test again")
                db.execute(
                    "INSERT INTO household_evaluations VALUES (?, ?, ?, ?, ?)",
                    (
                        uuid.uuid4().hex[:16],
                        version_id,
                        _now(),
                        json.dumps(ids),
                        json.dumps(report),
                    ),
                )
        except Exception as problem:
            log.exception("Evaluation failed")
            error = str(problem)
        with self._lock:
            self.evaluation_state = {**self.evaluation_state, "running": False, "error": error}

    def evaluations(self) -> list[dict]:
        """Newest first. `models_tried` is how many of our own models had been scored on the test
        recordings by then: the more, the less a good score proves, as one of them had to win."""
        with self.store.connect() as db:
            rows = db.execute("SELECT * FROM household_evaluations ORDER BY rowid").fetchall()
        found, tried = [], set()
        for row in rows:
            tried |= {row["version_id"]} - {BUILTIN_VERSION}
            found.append(
                {
                    "id": row["id"],
                    "version_id": row["version_id"],
                    "created_at": row["created_at"],
                    "models_tried": len(tried),
                    **json.loads(row["report_json"]),
                }
            )
        return found[::-1]

    def workflow_status(self, monitor_status: dict) -> dict:
        """Simple non-technical readiness overview and single recommended next action."""
        rooms = self.list_rooms()
        people = self.store.people()
        cov = self.coverage_report()
        versions = self.registry.list_versions()
        active_model = next((v for v in versions if v["active"]), versions[0])
        human = monitor_status.get("human") or {}
        problems = human.get("problems") or {}
        missing_deps = [f"{k}: {v}" for k, v in problems.items()]
        if self.model_problem:
            missing_deps.append(f"posture model: {self.model_problem}")

        steps = [
            {"id": "room", "title": "Set up a room", "done": len(rooms) > 0, "href": "/collect"},
            {
                "id": "people",
                "title": "Add consenting participants",
                "done": len(people) > 0,
                "href": "/people",
            },
            {
                "id": "record",
                "title": "Record examples",
                "done": cov["total_recordings"] >= 3,
                "href": "/collect",
            },
            {
                "id": "label",
                "title": "Review and label",
                "done": cov["total_ground_truth_intervals"] >= 5,
                "href": "/annotate",
            },
            {
                "id": "train",
                "title": "Train posture model",
                "done": any(not v["builtin"] for v in versions),
                "href": "/train",
            },
            {
                "id": "evaluate",
                "title": "Test on kept-back footage",
                "done": bool(self.evaluations()),
                "href": "/train" if cov["evaluation_ready"] else "/collect",
            },
            {
                "id": "monitor",
                "title": "Start monitoring",
                "done": self._ever_monitored(),
                "href": "/monitor",
            },
        ]
        next_step = next((s for s in steps if not s["done"]), steps[-1])
        evaluations = [
            e for e in self.evaluations() if e["version_id"] == active_model["version_id"]
        ]
        tested = evaluations[0]["models"][active_model["version_id"]] if evaluations else None
        return {
            "steps": steps,
            "recommended_next_action": {
                "title": next_step["title"],
                "href": next_step["href"],
            },
            "current_model_version": active_model["version_id"],
            "model_ready": not missing_deps,
            "dataset_ready": cov["training_ready"],
            "evaluation_ready": cov["evaluation_ready"],
            "missing_dependencies": missing_deps,
            "training": self.training_state,
            "latest_evaluation": tested and tested["posture"],
            "affected_models": sum(1 for v in versions if v.get("affected_by_deletion")),
        }

    def _ever_monitored(self) -> bool:
        with self.store.connect() as db:
            return bool(db.execute("SELECT 1 FROM monitor_sessions LIMIT 1").fetchone())


# Request schemas


class RoomCreate(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
    camera_position: str = "eye_level"
    lighting_default: str = "daylight"
    notes: str = ""


class RecordingPatch(BaseModel):
    participant_id: str | None = None
    room_id: str | None = None
    session_id: str | None = None
    camera_position: str | None = None
    scenario: str | None = None
    lighting: str | None = None
    occlusion: str | None = None
    review_status: str | None = None
    notes: str | None = None


class AnnotationBody(BaseModel):
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)
    label: str
    track_id: int | None = None
    participant_id: str = ""
    bbox: list[float] | None = None
    occlusion: str = "none"
    visibility: str = "full"
    uncertain: bool = False
    missed_person: bool = False
    notes: str = ""
    provenance: Literal["human", "ai_corrected"] = "human"
    review_status: Literal["draft", "reviewed", "approved"] = "draft"


class AnnotationPatch(BaseModel):
    start_s: float | None = Field(default=None, ge=0)
    end_s: float | None = Field(default=None, gt=0)
    label: str | None = None
    track_id: int | None = None
    participant_id: str | None = None
    bbox: list[float] | None = None
    occlusion: str | None = None
    visibility: str | None = None
    uncertain: bool | None = None
    missed_person: bool | None = None
    notes: str | None = None
    provenance: Literal["human", "ai_corrected"] | None = None
    review_status: Literal["draft", "reviewed", "approved"] | None = None


class SplitRequest(BaseModel):
    seed: int = 42
    ratios: dict[str, float] | None = None
    keep_sealed: bool = True
    group_by_room: bool = False
    unit: Literal["participant", "session"] | None = None


class MergeRequest(BaseModel):
    first_id: str
    second_id: str


class IntervalSplitRequest(BaseModel):
    split_at_s: float = Field(gt=0)


class AcceptSuggestionBody(BaseModel):
    label_override: str | None = None
    participant_id: str = ""


class TrainRequest(BaseModel):
    auto_activate: bool = True


def build_household_router(hh: HouseholdStore, monitor, owner_only: list) -> APIRouter:
    router = APIRouter(prefix="/dataset", dependencies=owner_only)

    def check_space(size: int) -> None:
        if config.free_bytes(hh.root) < config.MIN_FREE_BYTES + size:
            raise HTTPException(507, "This computer's disk is almost full. Free some space first")

    @router.get("/workflow")
    def workflow():
        return hh.workflow_status(monitor.status())

    @router.get("/scenarios")
    def scenarios():
        return list_scenarios()

    @router.get("/rooms")
    def list_rooms():
        return hh.list_rooms()

    @router.post("/rooms", status_code=201)
    def add_room(body: RoomCreate):
        try:
            return hh.add_room(body.name, body.camera_position, body.lighting_default, body.notes)
        except sqlite3.IntegrityError as err:
            raise HTTPException(409, "A room with that name already exists") from err

    @router.delete("/rooms/{room_id}", status_code=204)
    def delete_room(room_id: str):
        if not hh.delete_room(room_id):
            raise HTTPException(404, "Room not found")

    @router.get("/recordings")
    def list_recordings():
        return hh.list_recordings()

    @router.post("/recordings", status_code=201)
    def upload_recording(
        video: UploadFile = File(...),
        participant_id: str = Form(""),
        participants: str = Form("[]"),
        room_id: str = Form(""),
        session_id: str = Form(""),
        camera_position: str = Form("default"),
        scenario: str = Form(""),
        lighting: str = Form("daylight"),
        occlusion: str = Form("none"),
        consent: bool = Form(False),
        source: str = Form("upload"),
        notes: str = Form(""),
        purpose: Literal["train", "test"] = Form("train"),
    ):
        if (video.size or 0) > config.MAX_RECORDING_UPLOAD_BYTES:
            raise HTTPException(413, "The recording is too large. Cut it into parts")
        check_space(2 * (video.size or 0))
        try:
            parsed_parts = json.loads(participants) if participants else []
            if not isinstance(parsed_parts, list):
                parsed_parts = []
        except ValueError:
            parsed_parts = []
        try:
            rec, dup_ids = hh.add_recording(
                upload_file=video,
                participant_id=participant_id,
                participants=[str(x) for x in parsed_parts],
                room_id=room_id,
                session_id=session_id,
                camera_position=camera_position,
                scenario=scenario,
                lighting=lighting,
                occlusion=occlusion,
                consent=consent,
                source=source,
                notes=notes,
                purpose=purpose,
            )
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        except RuntimeError as err:  # ffmpeg is missing
            raise HTTPException(503, f"{err}. Run ./start.sh, which says how to fix it") from err
        return {**rec, "duplicate_of": dup_ids}

    @router.get("/recordings/{recording_id}")
    def get_recording(recording_id: str):
        rec = hh.get_recording(recording_id)
        if rec is None:
            raise HTTPException(404, "Recording not found")
        return rec

    @router.patch("/recordings/{recording_id}")
    def patch_recording(recording_id: str, body: RecordingPatch):
        try:
            rec = hh.update_recording(recording_id, body.model_dump(exclude_none=True))
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        if rec is None:
            raise HTTPException(404, "Recording not found")
        return rec

    @router.delete("/recordings/{recording_id}")
    def delete_recording(recording_id: str):
        result = hh.delete_recording(recording_id)
        if result is None:
            raise HTTPException(404, "Recording not found")
        return result

    @router.get("/recordings/{recording_id}/video")
    def stream_recording(recording_id: str):
        rec = hh.get_recording(recording_id)
        if rec is None:
            raise HTTPException(404, "Recording not found")
        path = hh.recording_path(rec)
        if not path.exists():
            raise HTTPException(404, "Video file missing")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @router.get("/recordings/{recording_id}/annotations")
    def get_annotations(recording_id: str):
        if hh.get_recording(recording_id) is None:
            raise HTTPException(404, "Recording not found")
        return hh.list_annotations(recording_id)

    @router.post("/recordings/{recording_id}/annotations", status_code=201)
    def create_annotation(recording_id: str, body: AnnotationBody):
        try:
            return hh.add_annotation(recording_id, body.model_dump())
        except KeyError as err:
            raise HTTPException(404, "Recording not found") from err
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @router.patch("/annotations/{ann_id}")
    def patch_annotation(ann_id: str, body: AnnotationPatch):
        try:
            updated = hh.update_annotation(ann_id, body.model_dump(exclude_unset=True))
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        if updated is None:
            raise HTTPException(404, "Annotation not found")
        return updated

    @router.delete("/annotations/{ann_id}", status_code=204)
    def delete_annotation(ann_id: str):
        if not hh.delete_annotation(ann_id):
            raise HTTPException(404, "Annotation not found")

    @router.post("/annotations/{ann_id}/split")
    def split_ann(ann_id: str, body: IntervalSplitRequest):
        try:
            return hh.split_annotation(ann_id, body.split_at_s)
        except KeyError as err:
            raise HTTPException(404, "Annotation not found") from err
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/annotations/merge")
    def merge_ann(body: MergeRequest):
        try:
            return hh.merge_annotations(body.first_id, body.second_id)
        except KeyError as err:
            raise HTTPException(404, "Annotation not found") from err
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @router.get("/recordings/{recording_id}/suggestions")
    def get_suggestions(recording_id: str):
        if hh.get_recording(recording_id) is None:
            raise HTTPException(404, "Recording not found")
        return hh.list_suggestions(recording_id)

    @router.post("/recordings/{recording_id}/suggestions")
    def run_suggestions(recording_id: str):
        try:
            return hh.generate_suggestions(recording_id)
        except KeyError as err:
            raise HTTPException(404, "Recording not found") from err
        except FileNotFoundError as err:
            raise HTTPException(404, str(err)) from err
        except sqlite3.IntegrityError as err:  # deleted meanwhile
            raise HTTPException(404, "Recording not found") from err
        except (DetectorError, OSError, RuntimeError) as err:
            log.exception("Could not make suggestions")
            raise HTTPException(503, f"The models could not be loaded or run: {err}") from err

    @router.post("/suggestions/{suggestion_id}/accept")
    def accept_sug(suggestion_id: str, body: AcceptSuggestionBody):
        try:
            return hh.accept_suggestion(suggestion_id, body.label_override, body.participant_id)
        except KeyError as err:
            raise HTTPException(404, "Suggestion not found") from err
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/suggestions/{suggestion_id}/dismiss", status_code=204)
    def dismiss_sug(suggestion_id: str):
        if not hh.dismiss_suggestion(suggestion_id):
            raise HTTPException(404, "Suggestion not found")

    @router.get("/labels.csv")
    def download_labels_csv():
        csv_text = export_labels_csv(hh.list_recordings(), hh.list_annotations())
        return PlainTextResponse(
            csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="labels.csv"'},
        )

    @router.get("/coverage")
    def coverage():
        return hh.coverage_report()

    @router.get("/manifest")
    def manifest():
        return hh.sync_manifest().to_dict()

    @router.get("/leakage")
    def leakage():
        return hh.leakage_report()

    @router.post("/split")
    def run_split(body: SplitRequest):
        try:
            return hh.run_split(
                seed=body.seed,
                ratios=body.ratios,
                keep_sealed=body.keep_sealed,
                group_by_room=body.group_by_room,
                unit=body.unit,
            )
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @router.get("/export")
    def export_zip(include_videos: bool = Query(False)):
        size = sum(f.stat().st_size for f in hh.videos_dir.glob("*/*")) if include_videos else 0
        check_space(size)
        bundle = hh.export_bundle(include_videos=include_videos)
        return FileResponse(
            bundle,
            media_type="application/zip",
            filename=bundle.name,
            headers={"Cache-Control": "no-store"},
            # Not kept here: a copy would outlive the people deleted from the dataset.
            background=BackgroundTask(bundle.unlink, missing_ok=True),
        )

    @router.post("/import")
    def import_zip(bundle: UploadFile = File(...)):
        check_space(2 * (bundle.size or 0))
        try:
            return hh.import_bundle(bundle)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @router.get("/models")
    def list_models():
        return {
            "active_version": hh.registry.active_version(),
            "training": hh.training_state,
            "evaluation": hh.evaluation_state,
            "evaluations": hh.evaluations(),
            "versions": hh.registry.list_versions(),
        }

    @router.post("/models/train", status_code=202)
    def train_models(body: TrainRequest):
        if not hh.start_training(auto_activate=body.auto_activate):
            raise HTTPException(409, "Posture model training is already running")
        return {"started": True, "training": hh.training_state}

    @router.post("/models/{version_id}/evaluate", status_code=202)
    def evaluate_model(version_id: str):
        """Score it, beside the shipped model, on the sealed test recordings."""
        try:
            hh.start_evaluation(version_id)
        except LookupError as err:
            raise HTTPException(404, "Model version not found") from err
        except ValueError as err:
            raise HTTPException(409, str(err)) from err
        return hh.evaluation_state

    @router.get("/models/{version_id}/report")
    def model_report(version_id: str):
        report = hh.registry.get_report(version_id)
        if report is None:
            raise HTTPException(404, "Model report not found")
        return report

    @router.post("/models/{version_id}/activate")
    def activate_model(version_id: str, force: bool = Query(False)):
        try:
            res = hh.registry.activate(version_id, force=force)
            hh.apply_active_model()
            return res
        except FileNotFoundError as err:
            raise HTTPException(404, str(err)) from err
        except ValueError as err:
            raise HTTPException(409, str(err)) from err

    @router.post("/models/rollback")
    def rollback_model():
        res = hh.registry.rollback()
        hh.apply_active_model()
        return res

    @router.delete("/models/{version_id}", status_code=204)
    def delete_model(version_id: str):
        try:
            if not hh.registry.delete_version(version_id):
                raise HTTPException(404, "Model version not found")
            hh.apply_active_model()
        except ValueError as err:
            raise HTTPException(409, str(err)) from err

    return router
