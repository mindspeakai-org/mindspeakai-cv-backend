"""Recognise people, activities and styles from a browser's camera over a WebSocket.

The browser sends one message per frame: the capture time in milliseconds as a little-endian
float64, then a JPEG. It waits for the reply before sending another, so a slow computer drops
frames instead of falling behind. Frames are never stored.
"""

import struct
from dataclasses import asdict

import cv2
import numpy as np
from anyio import to_thread
from cvpipeline.classifier import UNSURE
from cvpipeline.extract import Frame
from cvpipeline.live import LiveState
from cvpipeline.session import Session
from fastapi import WebSocket, WebSocketDisconnect

from .store import Store
from .training import Models, Trainer

NO_MODEL = 4404
BAD_FRAME = 4400
MAX_FRAME_BYTES = 4 * 1024 * 1024
MAX_FRAME_SIDE = 1920  # pixels; the dashboard sends far smaller


async def run_live(socket: WebSocket, trainer: Trainer, store: Store) -> None:
    await socket.accept()
    if trainer.models is None:
        await socket.close(NO_MODEL, "Train a model first")
        return

    session = await to_thread.run_sync(Session)
    try:
        last = -1
        while True:
            message = await socket.receive_bytes()
            parsed = parse_frame(message)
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
                await to_thread.run_sync(_recognise, session, models, store, image, time_ms)
            )
    except WebSocketDisconnect:
        pass
    finally:
        await to_thread.run_sync(session.close)


def parse_frame(message: bytes) -> tuple[int, np.ndarray] | None:
    """A frame's time and image, or None if it isn't a reasonable JPEG with a time."""
    if not 8 < len(message) <= MAX_FRAME_BYTES:
        return None
    (time_ms,) = struct.unpack("<d", message[:8])
    if not 0 <= time_ms < 2**52:  # also rejects NaN
        return None
    size = jpeg_size(message[8:])
    # A small file can claim a huge image: check before decoding it. A height of 0 would be given
    # later in the file, unchecked.
    if size is None or not (0 < min(size) and max(size) <= MAX_FRAME_SIDE):
        return None
    image = cv2.imdecode(np.frombuffer(message, np.uint8, offset=8), cv2.IMREAD_COLOR)
    return None if image is None else (round(time_ms), image)


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """A JPEG's width and height from its header, or None if it isn't a JPEG.

    Reads the markers as the decoder does, so that a file can't show this a different size.
    """
    if data[:2] != b"\xff\xd8":
        return None
    at = 2
    while at + 4 <= len(data):
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker == 0xFF:  # padding
            at += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:  # markers with nothing after them
            at += 2
            continue
        if marker in (0xD8, 0xD9):  # a second start, or the end, before any image
            return None
        (length,) = struct.unpack(">H", data[at + 2 : at + 4])
        # Start of frame, in any of its kinds; C4, C8 and CC are other things.
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if at + 9 > len(data):
                return None
            height, width = struct.unpack(">HH", data[at + 5 : at + 9])
            return width, height
        at += 2 + length
    return None


def _recognise(
    session: Session, models: Models, store: Store, image: np.ndarray, time_ms: int
) -> dict:
    # Read every time, so a deleted person is forgotten at once.
    moment = session.see(image, time_ms, models.activity, models.style, store.faces())
    names = {str(row["id"]): row["name"] for row in store.people()}
    state, verdict = moment.state, moment.verdict
    height, width = image.shape[:2]
    return {
        "status": state.status,
        "activity": state.activity,
        "scores": state.prediction.scores if state.prediction else None,
        "familiar": state.prediction.familiar if state.prediction else None,
        "person": _who(moment.person, names),
        "stranger": moment.stranger,
        "style": _style(state, names),
        "manner": {
            "kind": verdict.kind,
            "target": _who(verdict.target, names),
            "changes": [asdict(change) for change in moment.changes],
        }
        if verdict
        else None,
        "landmarks": _landmarks(moment.frame, width, height),
    }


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
