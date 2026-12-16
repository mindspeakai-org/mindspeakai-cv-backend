"""Train the activity model in the background and keep the current one ready for use."""

import json
import logging
import shutil
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from cvpipeline.activity import ActivityModel, Example, TrainingError, train
from cvpipeline.landmarks import ClipLandmarks

from .processing import Processor
from .store import Store

log = logging.getLogger(__name__)


class Trainer:
    def __init__(self, store: Store, processor: Processor, folder: Path):
        self.store = store
        self.processor = processor
        self.folder = folder
        self.lock = Lock()  # held while the model, or the people it was trained on, change
        self.training = False
        self.error: str | None = None
        self.model: ActivityModel | None = None
        self.info: dict | None = None
        self._load()

    def _load(self) -> None:
        model, info = self.folder / "model.joblib", self.folder / "info.json"
        if model.exists() and info.exists():
            self.model = ActivityModel.load(model)
            self.info = json.loads(info.read_text()) if self.model else None

    def start(self) -> bool:
        """Queue training after any clips still being processed. False if already under way."""
        with self.lock:
            if self.training:
                return False
            self.training, self.error = True, None
        self.processor.pool.submit(self._train)
        return True

    def status(self) -> dict:
        with self.lock:
            info, training, error = self.info, self.training, self.error
        current = {clip["id"] for clip in self.store.training_clips()}
        return {
            "training": training,
            "error": error,
            "trained_at": info["trained_at"] if info else None,
            "report": info["report"] if info else None,
            "out_of_date": bool(info) and set(info["clip_ids"]) != current,
        }

    def delete_person(self, person_id: int) -> bool:
        """Delete someone's data, and the model too if it learned from them."""
        with self.lock:
            found = self.store.delete_person(person_id)
            if self.info and person_id in self.info["person_ids"]:
                self.model = self.info = None
                if self.folder.exists():
                    shutil.rmtree(self.folder)
            return found

    def _train(self) -> None:
        error = None
        try:
            clips = self.store.training_clips()
            model, report = train([self._example(clip) for clip in clips])
            info = {
                "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "clip_ids": [clip["id"] for clip in clips],
                "person_ids": sorted({clip["person_id"] for clip in clips}),
                "report": asdict(report),
            }
            with self.lock:
                remaining = {person["id"] for person in self.store.people()}
                if not remaining.issuperset(info["person_ids"]):
                    raise TrainingError("Someone was deleted during training. Train again")
                self._save(model, info)
        except TrainingError as problem:
            error = str(problem)
        except FileNotFoundError:
            error = "A clip was deleted during training. Train again"
        except Exception:
            log.exception("Training failed")
            error = "Training failed. See the backend log"
        finally:
            with self.lock:
                self.training, self.error = False, error

    def _example(self, clip: dict) -> Example:
        return Example.from_clip(
            ClipLandmarks.load(self.store.folder(clip) / "landmarks.npz"),
            activity=clip["activity"],
            background=clip["kind"] == "background",
            session=clip["session_id"],
        )

    def _save(self, model: ActivityModel, info: dict) -> None:
        """Swap in the whole folder, so a model never sits next to another model's report."""
        fresh = self.folder.with_suffix(".new")
        shutil.rmtree(fresh, ignore_errors=True)
        fresh.mkdir(parents=True)
        model.save(fresh / "model.joblib")
        (fresh / "info.json").write_text(json.dumps(info))
        if self.folder.exists():
            shutil.rmtree(self.folder)
        fresh.rename(self.folder)
        self.model, self.info = model, info
