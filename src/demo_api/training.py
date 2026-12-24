"""Train the activity and style models in the background and keep the current ones ready.

Those of the Live page are replaced each time. What the Monitor page is to recognise is taught from
the same clips, shown to the video model as that page shows it somebody, and kept as versions
(cvpipeline.custom). None is used until the owner switches it on.
"""

import json
import logging
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from cvpipeline import custom
from cvpipeline.activity import train
from cvpipeline.classifier import Classifier, Example, TrainingError
from cvpipeline.features import clip_windows
from cvpipeline.landmarks import ClipLandmarks
from cvpipeline.style import Copy, StyleModel, train_styles
from cvpipeline.video_actions import VideoModel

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
        self.activities = custom.ActivityModels(folder.with_name("activity_models"))
        self.taught: custom.Activities | None = None  # what Monitor uses of them
        self.taught_problem: str | None = None  # why it can't, though one is switched on
        self._take_up()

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
        current = _parts(self.store.accepted_clips())
        # Models from before clips had parts say only which clips they learned from
        learned = info and info.get("parts", {str(clip_id): None for clip_id in info["clip_ids"]})
        return {
            "training": training,
            "error": error,
            "trained_at": info["trained_at"] if info else None,
            "report": info["report"] if info else None,
            "styles": info["styles"] if info else None,
            "out_of_date": bool(info) and learned != current,
        }

    # What Monitor recognises

    def versions(self) -> dict:
        with self.lock:
            return {
                "active_version": self.activities.active_version(),
                "problem": self.taught_problem,
                "versions": self.activities.list_versions(),
            }

    def activate(self, version_id: str, force: bool = False) -> None:
        """Use a version, or none of them (custom.NONE). Raises FileNotFoundError if there is no
        such version, and ValueError if it shouldn't be used, unless forced."""
        with self.lock:
            self.activities.activate(version_id, force)
            self._take_up()

    def roll_back(self) -> None:
        with self.lock:
            self.activities.rollback()
            self._take_up()

    def delete_version(self, version_id: str) -> bool:
        """False if there is no such version. If it was in use, the one before it is again."""
        with self.lock:
            found = self.activities.delete_version(version_id)
            self._take_up()
            return found

    def _take_up(self) -> None:
        """Read whichever version is switched on now. If it can't be read, monitoring goes on
        without it."""
        self.taught = self.taught_problem = None
        try:
            self.taught = self.activities.active()
        except custom.Outdated as problem:
            self.taught_problem = str(problem)
        except Exception:
            log.exception("Could not read the activity model that is switched on")
            self.taught_problem = "It is damaged. Train again, or switch on another"

    # Deleting

    def delete_clip(self, clip: dict) -> None:
        with self.lock:
            # First: if it is cut short, nothing taught by a clip that is gone goes unmarked
            self.activities.record_deletion(recording_id=str(clip["id"]))
            self.store.delete_clip(clip)

    def delete_person(self, person_id: int) -> bool:
        """Delete someone's data, and every model that learned from them."""
        with self.lock:
            # First: if it is cut short they are still listed, to try again
            self.activities.forget_person(person_id)
            self._take_up()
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
            landmarks = [self._landmarks(clip) for clip in clips]
            movement = [clip_windows(found) for found in landmarks]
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
            try:
                taught = custom.teach(self._seen(clips))
            except TrainingError as problem:  # it needs more of a clip than the Live page does
                taught, error = None, f"Nothing was taught for the Monitor page. {problem}"
            info = {
                "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "clip_ids": [clip["id"] for clip in accepted],
                "parts": _parts(accepted),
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
                if not {clip["id"] for clip in self.store.clips()}.issuperset(info["clip_ids"]):
                    raise TrainingError("A clip was deleted during training. Train again")
                self._save(Models(activity, style), info)
                if taught is not None:
                    self.activities.register(
                        *taught,
                        training_recording_ids=[str(clip["id"]) for clip in clips],
                        participant_ids=[clip["person_id"] for clip in clips],
                        auto_activate=False,
                    )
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
        """The part of a clip that shows the activity."""
        found = ClipLandmarks.load(self.store.folder(clip) / "landmarks.npz")
        return found.between(*clip["interval"]) if clip["interval"] else found

    def _seen(self, clips: list[dict]) -> list[Example]:
        """The clips as the Monitor page learns from them: what the video model makes of each.
        Raises TrainingError if that model can't be had."""
        try:
            model = VideoModel()
        except Exception as problem:
            log.exception("Could not load the video model to teach with")
            raise TrainingError("The video model could not be loaded") from problem
        found = []
        for clip in clips:
            folder = self.store.folder(clip)
            whole = ClipLandmarks.load(folder / "landmarks.npz")
            found.append(
                custom.example(
                    folder / "video.mp4",
                    whole,
                    clip["interval"],
                    clip["activity"],
                    clip["session_id"],
                    clip["kind"] == "background",
                    model,
                )  # fmt: skip
            )
        return found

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


def _parts(clips: list[dict]) -> dict[str, list[float] | None]:
    """Which part of each clip is learned from, as it is kept: JSON has only text for keys."""
    return {str(clip["id"]): clip["interval"] for clip in clips}
