"""Train the activity and style models in the background and keep the current ones ready."""

import json
import logging
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from cvpipeline.activity import train
from cvpipeline.classifier import Classifier, Example, TrainingError
from cvpipeline.features import clip_windows
from cvpipeline.landmarks import ClipLandmarks
from cvpipeline.style import Copy, StyleModel, train_styles

from .processing import Processor
from .store import Store

log = logging.getLogger(__name__)


@dataclass
class Models:
    activity: Classifier
    style: StyleModel  # people are labelled by id, as text


class Trainer:
    def __init__(self, store: Store, processor: Processor, folder: Path):
        self.store = store
        self.processor = processor
        self.folder = folder
        self.lock = Lock()  # held while the models, or the people it was trained on, change
        self.training = False
        self.error: str | None = None
        self.models: Models | None = None
        self.info: dict | None = None
        self._load()

    def _load(self) -> None:
        info = self.folder / "info.json"
        if not info.exists():
            return
        activity = Classifier.load(self.folder / "activity.joblib")
        style = StyleModel.load(self.folder / "style.joblib")
        if activity and style:
            self.models = Models(activity, style)
            self.info = json.loads(info.read_text())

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
        current = {clip["id"] for clip in self.store.accepted_clips()}
        return {
            "training": training,
            "error": error,
            "trained_at": info["trained_at"] if info else None,
            "report": info["report"] if info else None,
            "styles": info["styles"] if info else None,
            "out_of_date": bool(info) and set(info["clip_ids"]) != current,
        }

    def delete_person(self, person_id: int) -> bool:
        """Delete someone's data, and the model too if it learned from them."""
        with self.lock:
            found = self.store.delete_person(person_id)
            if self.info and person_id in self.info["person_ids"]:
                self.models = self.info = None
                if self.folder.exists():
                    shutil.rmtree(self.folder)
            return found

    def _train(self) -> None:
        error = None
        try:
            accepted = self.store.accepted_clips()
            clips = [clip for clip in accepted if clip["copying_id"] is None]
            movement = [clip_windows(self._landmarks(clip)) for clip in clips]
            activity, report = train(
                [
                    Example(
                        clip["activity"], clip["session_id"], features, clip["kind"] == "background"
                    )
                    for clip, features in zip(clips, movement, strict=True)
                ]
            )
            by_activity: dict[str, list[Example]] = {}
            for clip, features in zip(clips, movement, strict=True):
                if clip["kind"] == "action":
                    example = Example(str(clip["person_id"]), clip["session_id"], features)
                    by_activity.setdefault(clip["activity"], []).append(example)
            copies: dict[str, list[Copy]] = {}
            for clip in accepted:
                if clip["copying_id"] is not None:
                    copy = Copy(
                        str(clip["person_id"]),
                        str(clip["copying_id"]),
                        clip_windows(self._landmarks(clip)),
                    )
                    copies.setdefault(clip["activity"], []).append(copy)
            style, style_reports, left_out = train_styles(by_activity, copies)
            info = {
                "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "clip_ids": [clip["id"] for clip in accepted],
                "person_ids": sorted({clip["person_id"] for clip in accepted}),
                "report": asdict(report),
                "styles": {
                    "reports": {name: asdict(found) for name, found in style_reports.items()},
                    "left_out": left_out,
                },
            }
            with self.lock:
                remaining = {person["id"] for person in self.store.people()}
                if not remaining.issuperset(info["person_ids"]):
                    raise TrainingError("Someone was deleted during training. Train again")
                self._save(Models(activity, style), info)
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

    def _landmarks(self, clip: dict) -> ClipLandmarks:
        return ClipLandmarks.load(self.store.folder(clip) / "landmarks.npz")

    def _save(self, models: Models, info: dict) -> None:
        """Swap in the whole folder, so a model never sits next to another model's report."""
        fresh = self.folder.with_suffix(".new")
        shutil.rmtree(fresh, ignore_errors=True)
        fresh.mkdir(parents=True)
        models.activity.save(fresh / "activity.joblib")
        models.style.save(fresh / "style.joblib")
        (fresh / "info.json").write_text(json.dumps(info))
        if self.folder.exists():
            shutil.rmtree(self.folder)
        fresh.rename(self.folder)
        self.models, self.info = models, info
