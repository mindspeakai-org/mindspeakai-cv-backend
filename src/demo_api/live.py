"""Recognise activities from a browser's camera over a WebSocket.

The browser sends one message per frame: the capture time in milliseconds as a little-endian
float64, then a JPEG. It waits for the reply before sending another, so a slow computer drops
frames instead of falling behind. Frames are never stored.
"""

import struct

import cv2
import numpy as np
from anyio import to_thread
from cvpipeline.extract import Detector, Frame
from cvpipeline.live import LiveRecognizer
from fastapi import WebSocket, WebSocketDisconnect

from .training import Trainer

NO_MODEL = 4404
BAD_FRAME = 4400
MAX_FRAME_BYTES = 4 * 1024 * 1024


async def run_live(socket: WebSocket, trainer: Trainer) -> None:
    await socket.accept()
    if trainer.model is None:
        await socket.close(NO_MODEL, "Train a model first")
        return

    detector = await to_thread.run_sync(Detector)
    try:
        recognizer = LiveRecognizer(trainer.model)
        last = -1
        while True:
            message = await socket.receive_bytes()
            parsed = _parse(message)
            if parsed is None:
                await socket.close(BAD_FRAME, "Could not read that frame")
                return
            time_ms, image = parsed
            if trainer.model is None:  # deleted along with someone it learned from
                await socket.close(NO_MODEL, "The model was deleted. Train again")
                return
            recognizer.model = trainer.model
            time_ms = last = max(time_ms, last + 1)
            await socket.send_json(
                await to_thread.run_sync(_recognise, detector, recognizer, image, time_ms)
            )
    except WebSocketDisconnect:
        pass
    finally:
        await to_thread.run_sync(detector.close)


def _parse(message: bytes) -> tuple[int, np.ndarray] | None:
    if not 8 < len(message) <= MAX_FRAME_BYTES:
        return None
    (time_ms,) = struct.unpack("<d", message[:8])
    if not 0 <= time_ms < 2**52:  # also rejects NaN
        return None
    image = cv2.imdecode(np.frombuffer(message, np.uint8, offset=8), cv2.IMREAD_COLOR)
    return None if image is None else (round(time_ms), image)


def _recognise(
    detector: Detector, recognizer: LiveRecognizer, image: np.ndarray, time_ms: int
) -> dict:
    height, width = image.shape[:2]
    frame = detector.detect(image, time_ms)
    state = recognizer.add(frame, time_ms / 1000, width / height)
    return {
        "status": state.status,
        "activity": state.activity,
        "scores": state.prediction.scores if state.prediction else None,
        "familiar": state.prediction.familiar if state.prediction else None,
        "landmarks": _landmarks(frame, width, height),
    }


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
