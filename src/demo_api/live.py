"""Recognise people, activities and styles from a browser's camera over a WebSocket.

The browser sends one message per frame: the capture time in milliseconds as a little-endian
float64, then a JPEG. It waits for the reply before sending another, so a slow computer drops
frames instead of falling behind. Frames are never stored.
"""

import struct

import cv2
import numpy as np
from anyio import to_thread
from cvpipeline.classifier import UNSURE
from cvpipeline.extract import Detector, Frame
from cvpipeline.faces import FaceReader
from cvpipeline.identity import STRANGER, IdentityTracker
from cvpipeline.live import LiveRecognizer, LiveState
from cvpipeline.mimic import COPYING
from cvpipeline.style import differences
from fastapi import WebSocket, WebSocketDisconnect

from .store import Store
from .training import Models, Trainer

NO_MODEL = 4404
BAD_FRAME = 4400
MAX_FRAME_BYTES = 4 * 1024 * 1024


async def run_live(socket: WebSocket, trainer: Trainer, store: Store) -> None:
    await socket.accept()
    if trainer.models is None:
        await socket.close(NO_MODEL, "Train a model first")
        return

    session = await to_thread.run_sync(LiveSession, store)
    try:
        last = -1
        while True:
            message = await socket.receive_bytes()
            parsed = _parse(message)
            if parsed is None:
                await socket.close(BAD_FRAME, "Could not read that frame")
                return
            time_ms, image = parsed
            models = trainer.models
            if models is None:  # deleted along with someone it learned from
                await socket.close(NO_MODEL, "The model was deleted. Train again")
                return
            time_ms = last = max(time_ms, last + 1)
            await socket.send_json(
                await to_thread.run_sync(session.recognise, models, image, time_ms)
            )
    except WebSocketDisconnect:
        pass
    finally:
        await to_thread.run_sync(session.close)


def _parse(message: bytes) -> tuple[int, np.ndarray] | None:
    if not 8 < len(message) <= MAX_FRAME_BYTES:
        return None
    (time_ms,) = struct.unpack("<d", message[:8])
    if not 0 <= time_ms < 2**52:  # also rejects NaN
        return None
    image = cv2.imdecode(np.frombuffer(message, np.uint8, offset=8), cv2.IMREAD_COLOR)
    return None if image is None else (round(time_ms), image)


class LiveSession:
    """Everything remembered about one camera."""

    def __init__(self, store: Store):
        self.store = store
        self.detector = Detector()
        self.faces = FaceReader()
        self.identity = IdentityTracker()
        self.recognizer: LiveRecognizer | None = None

    def close(self) -> None:
        self.detector.close()

    def recognise(self, models: Models, image: np.ndarray, time_ms: int) -> dict:
        if self.recognizer is None or self.recognizer.model is not models.activity:
            self.recognizer = LiveRecognizer(models.activity, models.style)
        height, width = image.shape[:2]
        seconds, aspect = time_ms / 1000, width / height

        frame = self.detector.detect(image, time_ms)
        state = self.recognizer.add(frame, seconds, aspect)
        # Read every time, so a deleted person is forgotten at once.
        gallery = self.store.faces()
        self.identity.follow(frame, seconds, aspect)
        self.identity.look(image, frame, seconds, self.faces, gallery)
        person = self.identity.current(gallery)
        names = {str(row["id"]): row["name"] for row in self.store.people()}

        return {
            "status": state.status,
            "activity": state.activity,
            "scores": state.prediction.scores if state.prediction else None,
            "familiar": state.prediction.familiar if state.prediction else None,
            "person": _who(None if person == STRANGER else person, names),
            "stranger": person == STRANGER,
            "style": _style(state, names),
            "manner": self._manner(models, state, person, names),
            "landmarks": _landmarks(frame, width, height),
        }

    def _manner(
        self, models: Models, state: LiveState, person: int | str | None, names: dict[str, str]
    ) -> dict | None:
        """Whether a recognised person is moving as usual or copying someone, and what changed."""
        if person is None or person == STRANGER or state.activity is None:
            return None
        verdict = self.recognizer.verdict(str(person))
        if verdict is None:
            return None
        changes = []
        usual = models.style.traits[state.activity]
        now = self.recognizer.traits()
        if verdict.kind == COPYING and now:
            own = usual[str(person)]
            changes = [
                {"trait": name, "now": getattr(now, name), "usual": getattr(own, name)}
                for name in differences(now, own, usual[verdict.target])
            ]
        return {"kind": verdict.kind, "target": _who(verdict.target, names), "changes": changes}


def _style(state: LiveState, names: dict[str, str]) -> dict | None:
    """Whose way of doing the activity this looks like, or None if there is nothing to say yet."""
    if state.style is None and state.style_scores is None:
        return None
    return {
        "person": _who(state.style, names),
        "unsure": state.style == UNSURE,
        "scores": [
            {"name": names[label], "score": score}
            for label, score in (state.style_scores or {}).items()
            if label in names
        ],
    }


def _who(person: int | str | None, names: dict[str, str]) -> dict | None:
    name = names.get(str(person))
    return {"id": int(person), "name": name} if name else None


def _landmarks(frame: Frame, width: int, height: int) -> dict:
    return {
        "width": width,
        "height": height,
        "pose": points(frame.pose[:, [0, 1, 3]]),
        "left_hand": points(frame.hands[0, :, :2]),
        "right_hand": points(frame.hands[1, :, :2]),
    }


def points(values: np.ndarray) -> list | None:
    """Landmarks as plain numbers, or None if they were not detected."""
    return None if np.isnan(values).any() else np.round(values.astype(float), 4).tolist()
