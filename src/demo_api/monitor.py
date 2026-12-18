"""Watch a camera for people, household objects and pets over a WebSocket. Needs no training.

Connect to `/monitor?camera_id=living_room&source=camera` (`source` is `camera` or `video`).
Then send:

- One binary message per frame, as for /live: the capture time in milliseconds as a
  little-endian float64, then a JPEG of at most 1920 pixels a side. From a camera the time is
  milliseconds since the Unix epoch; from a video, the frame's place in it. Wait for the reply
  before sending the next frame, so that a slow computer analyses fewer frames instead of falling
  behind, and the one analysed is always the latest.
- A text message `{"camera_status": "paused"}` (or `"active"`, or `"disconnected"`) whenever the
  camera stops or starts again, so that a gap in observations has a known cause.

Each frame is answered with an observation and each status with a status message, as described
in cvpipeline.scene. Frames are analysed in memory and never stored or logged.

One camera is watched at a time. A new connection takes over, and the one before is closed with
TAKEN_OVER, so a forgotten window can't hold the camera or slow the computer down.
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from threading import Lock

import anyio
import numpy as np
from anyio import to_thread
from cvpipeline.scene import (
    CAMERA_STATUSES,
    DEFAULT_DETECTOR,
    DETECTORS,
    DetectorError,
    Observation,
    Scene,
    SceneDetector,
    camera_status,
)
from fastapi import WebSocket, WebSocketDisconnect

from .live import BAD_FRAME, parse_frame

log = logging.getLogger(__name__)

BAD_REQUEST = 4400  # the same as a bad frame: the client sent something it shouldn't
TAKEN_OVER = 4409
UNAVAILABLE = 1011
CAMERA_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
SOURCES = ("camera", "video")


@dataclass
class Watch:
    """The camera being watched, for reporting its health."""

    camera_id: str
    source: str
    started_at: int  # ms since the epoch
    cancel: anyio.CancelScope
    camera_status: str = "active"
    scene: Scene | None = None  # made once the detector is loaded
    last: Observation | None = None
    last_at: int | None = None  # when the last observation was made, ms since the epoch
    frames: int = field(default=0)


class Monitor:
    """The detector, loaded once and shared, and the one camera being watched."""

    def __init__(self, load=SceneDetector):
        self._load = load
        self._detector: SceneDetector | None = None
        self._lock = Lock()  # one frame at a time: the detector can't share itself
        self.watch: Watch | None = None

    def begin(self, camera_id: str, source: str, cancel: anyio.CancelScope) -> Watch:
        """Start watching, taking over from any other connection."""
        if self.watch:
            self.watch.cancel.cancel()
        self.watch = Watch(camera_id, source, _now_ms(), cancel)
        return self.watch

    def end(self, watch: Watch) -> None:
        if self.watch is watch:
            self.watch = None

    def observe(self, watch: Watch, image: np.ndarray, time_ms: int) -> Observation:
        """Run in a worker thread. Loads the detector the first time."""
        with self._lock:
            if self._detector is None:
                self._detector = self._load()
            if watch.scene is None:
                watch.scene = Scene(self._detector, watch.camera_id, watch.source)
            return watch.scene.observe(image, time_ms)

    def status(self) -> dict:
        detector = self._detector
        watch = self.watch
        return {
            "detector": {
                "model": detector.model if detector else DEFAULT_DETECTOR,
                "input_size": detector.input_size if detector else DETECTORS[DEFAULT_DETECTOR],
                "loaded": detector is not None,
            },
            "watching": None
            if watch is None
            else {
                "camera_id": watch.camera_id,
                "source": watch.source,
                "camera_status": watch.camera_status,
                "started_at": watch.started_at,
                "frames": watch.frames,
                "last_frame_at": watch.last_at,
                "inference_ms": watch.last.inference_ms if watch.last else None,
                "processing_fps": watch.last.processing_fps if watch.last else None,
            },
        }


async def run_monitor(socket: WebSocket, monitor: Monitor) -> None:
    await socket.accept()
    camera_id = socket.query_params.get("camera_id", "camera")
    source = socket.query_params.get("source", "camera")
    if not CAMERA_ID.fullmatch(camera_id) or source not in SOURCES:
        await socket.close(BAD_REQUEST, "Unknown camera or source")
        return

    problem = None
    try:
        with anyio.CancelScope() as cancel:
            watch = monitor.begin(camera_id, source, cancel)
            try:
                problem = await _serve(socket, monitor, watch)
            finally:
                monitor.end(watch)
        if cancel.cancelled_caught:
            problem = (TAKEN_OVER, "Monitoring continued in another window")
        if problem:
            await socket.close(*problem)
    except WebSocketDisconnect:
        pass  # the browser left while a frame was being analysed


async def _serve(socket: WebSocket, monitor: Monitor, watch: Watch) -> tuple[int, str] | None:
    """Answer frames and statuses until the browser leaves. Returns why to close, if not."""
    while True:
        message = await socket.receive()
        if message["type"] == "websocket.disconnect":
            return None

        if message.get("text") is not None:
            status = _status(message["text"])
            if status is None:
                return BAD_REQUEST, "Unknown camera status"
            watch.camera_status = status
            await socket.send_json(camera_status(watch.camera_id, status, _now_ms()))
            continue

        parsed = parse_frame(message.get("bytes") or b"")
        if parsed is None:
            return BAD_FRAME, "Could not read that frame"
        time_ms, image = parsed
        try:
            observation = await to_thread.run_sync(monitor.observe, watch, image, time_ms)
        except DetectorError:
            log.exception("Could not load the detector")
            return UNAVAILABLE, "Could not load the detector. See the backend log"
        watch.camera_status = "active"
        watch.last, watch.last_at = observation, _now_ms()
        watch.frames += 1
        await socket.send_json(observation.to_dict())


def _status(text: str) -> str | None:
    if len(text) > 100:  # {"camera_status": "disconnected"} is 33
        return None
    try:
        status = json.loads(text).get("camera_status")
    except (ValueError, AttributeError):
        return None
    return status if status in CAMERA_STATUSES else None


def _now_ms() -> int:
    return round(time.time() * 1000)
