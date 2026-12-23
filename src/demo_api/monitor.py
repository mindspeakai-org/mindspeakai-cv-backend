"""Watch a camera for people, household objects and pets over a WebSocket. Needs no training.

Connect to `/monitor?camera_id=living_room&source=camera` (`source` is `camera` or `video`).
Then send:

- One binary message per frame, as for /live: the capture time in milliseconds as a
  little-endian float64, then a JPEG of at most 1920 pixels a side. From a camera the time is
  milliseconds since the Unix epoch; from a video, the frame's place in it. Wait for the reply
  before sending the next frame, so that a slow computer analyses fewer frames instead of falling
  behind, and the one analysed is always the latest.
- A text message `{"camera_status": "paused"}` (or `"active"`, or `"disconnected"`) whenever the
  camera stops or starts again, so that a gap in observations has a known cause. It is answered
  with a status message, as described in cvpipeline.scene, which also gives the room's
  `occupancy`.
- A text message `{"options": {...}}`, answered with `{"type": "options", ...}` and the same, for
  the observations from then on. It has one or more of:
    - `"skeleton": true` to have each person's body points sent, or false to stop;
    - `"diagnosis": true` to have what each way of recognising makes of each person sent, as their
      `paths`, or false to stop;
    - `"paths": {"objects": true, "closer": true, "movement": true, "video": true}`, all four, for
      which of those ways to use (cvpipeline.fusion.Paths). Every connection begins with all.

Each frame is answered with an observation as described in cvpipeline.scene, with what
cvpipeline.room adds: `session_id`, `room`, `tracks` and `events`, the things followed
(`object_tracks`) and what is between them and people (`relationships`), and more `metrics`. A
track's `actions` are what that person is doing now, beside their `posture`, and `last_action`
what they did last. Names are filled in here, as `name` (and `previous_name` in events) beside
each person id. Frames are analysed in memory and never stored or logged; what happened is kept
as history (history.py).

One camera is watched at a time. A new connection takes over, and the one before is closed with
TAKEN_OVER, so a forgotten window can't hold the camera or slow the computer down. Each
connection is a new monitoring session, which inherits nothing from the one before; so is a
video that jumps back (sought or started again).
"""

import json
import logging
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from threading import Lock

import anyio
import numpy as np
from anyio import to_thread
from cvpipeline import room as rooms
from cvpipeline.classifier import Classifier
from cvpipeline.closer import CloserLook
from cvpipeline.faces import FaceReader
from cvpipeline.fusion import Paths
from cvpipeline.hands import HandReader
from cvpipeline.interactions import Interactions
from cvpipeline.pose import PoseEstimator
from cvpipeline.room import Doorway, Room, Segment, Update
from cvpipeline.scene import (
    CAMERA_STATUSES,
    DEFAULT_DETECTOR,
    DETECTORS,
    SCHEDULES,
    DetectorError,
    DetectorScheduler,
    Observation,
    Scene,
    SceneDetector,
    camera_status,
)
from cvpipeline.video_actions import VideoReader
from fastapi import WebSocket, WebSocketDisconnect

from .history import Conflict, History, PersonNotFound
from .live import BAD_FRAME, parse_frame

log = logging.getLogger(__name__)

BAD_REQUEST = 4400  # the same as a bad frame: the client sent something it shouldn't
TAKEN_OVER = 4409
UNAVAILABLE = 1011
CAMERA_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
SOURCES = ("camera", "video")
BACKWARDS_MS = 1000  # a video that goes back further than this was sought or started again
MAX_PENDING = 10_000  # records kept to save again after the database failed
# A frame that waited longer than this for the models to load is old by the time it's analysed:
# watching begins with the next one, or every first session would begin with a gap.
SLOW_LOAD = 1.0  # seconds


@dataclass
class Watch:
    """The camera being watched, for reporting its health."""

    camera_id: str
    source: str
    started_at: int  # ms since the epoch
    cancel: anyio.CancelScope
    camera_status: str = "active"
    skeleton: bool = False  # send body points
    diagnosis: bool = False  # and what each way of recognising what people do makes of them
    paths: Paths = Paths()  # those that are switched on
    doing: Interactions | None = None  # the room's, to switch them
    scene: Scene | None = None  # made once the detector is loaded
    room: Room | None = None  # made at the first frame, and again when a video goes back
    session: dict | None = None  # the room's session, as history keeps it
    view: dict | None = None  # the room as the latest frame left it
    last: Observation | None = None
    last_at: int | None = None  # when the last observation was made, ms since the epoch
    frames: int = field(default=0)
    pending: list = field(default_factory=list)  # records the database didn't take yet


def load_human() -> tuple[PoseEstimator | None, FaceReader | None, dict[str, str]]:
    """The pose and face readers, or None for one that can't be loaded, and why, by reader."""
    found, problems = [], {}
    for name, load in (("pose", lambda: PoseEstimator(warm=1)), ("faces", FaceReader)):
        try:
            found.append(load())
        except Exception as error:  # a missing model or library: monitoring carries on
            log.exception("Could not load the %s reader; monitoring continues without it", name)
            found.append(None)
            problems[name] = str(error) or type(error).__name__
    return found[0], found[1], problems


class Monitor:
    """The models, loaded once and shared, and the one camera being watched."""

    def __init__(
        self,
        load=SceneDetector,
        human: Callable[[], tuple] = load_human,
        history: History | None = None,
        hands: Callable[[], HandReader] = HandReader,
        video: Callable[[], VideoReader] = VideoReader,
        taught: Callable[[], Classifier | None] = lambda: None,
    ):
        """`taught` gives the activities taught at home that are switched on, if any. It is asked
        at every frame, so what is switched off or deleted isn't used again."""
        self._load = load
        self._load_human = human
        self.history = history
        self._detector: SceneDetector | None = None
        self._pose: PoseEstimator | None = None
        self._faces: FaceReader | None = None
        self._human = "not_loaded"  # "loaded" once tried; what loaded is in _pose and _faces
        self._problems: dict[str, str] = {}  # why a reader couldn't be loaded, by reader
        self._hands = hands()  # it loads its model when a hand is first near something
        self._video = video()  # and this one when a hand first comes up
        self._taught = taught
        self._gallery: dict | None = None  # enrolled faces, read again after a change
        self._names: dict[int, str] | None = None
        # One frame or change at a time: the models and the room can't share themselves.
        self._lock = Lock()
        self.watch: Watch | None = None
        # Connections with a session going on: the one watched, and one taken over still ending.
        self._open: list[Watch] = []
        self.saves = 0  # database writes, for measuring

    def begin(self, camera_id: str, source: str, cancel: anyio.CancelScope) -> Watch:
        """Start watching, taking over from any other connection."""
        if self.watch:
            self.watch.cancel.cancel()
        self.watch = Watch(camera_id, source, _now_ms(), cancel)
        return self.watch

    def end(self, watch: Watch) -> None:
        """Run in a worker thread when a connection ends: its session ends at its last frame."""
        with self._lock:
            try:
                self._close_room(watch)
            finally:
                if self.watch is watch:
                    self.watch = None

    def observe(self, watch: Watch, image: np.ndarray, time_ms: int) -> tuple[Observation, dict]:
        """Run in a worker thread. Loads the models the first time.

        Returns the observation and the message for the browser.
        """
        with self._lock:
            started = time.monotonic()
            if self._detector is None:
                self._detector = self._load()
                if hasattr(self._detector, "warm_up"):
                    self._detector.warm_up(1)
            if self._human == "not_loaded":
                self._pose, self._faces, self._problems = self._load_human()
                self._human = "loaded"
            waited = time.monotonic() - started
            if watch.scene is None:
                mode = os.environ.get("MONITOR_DETECTOR_SCHEDULE", "always")
                if mode not in SCHEDULES:
                    mode = "always"
                watch.scene = Scene(
                    self._detector,
                    watch.camera_id,
                    watch.source,
                    scheduler=DetectorScheduler(mode),
                )
            hints = watch.room.scheduler_hints() if watch.room is not None else None
            observation = watch.scene.observe(image, time_ms, hints=hints)
            if watch.room is None and waited > SLOW_LOAD:
                return observation, observation.to_dict()
            room = watch.room
            if room is not None and room.last_ms - observation.timestamp_ms > BACKWARDS_MS:
                self._close_room(watch)
            if watch.room is None:
                self._open_room(watch, observation.timestamp_ms)
            watch.doing.paths, watch.doing.taught = watch.paths, self._taught()
            update = watch.room.observe(observation, image, watch.skeleton, watch.diagnosis)
            self._save(watch, update)
            view = self._name(update.view, update.records)
            message = observation.to_dict()
            message["metrics"].update(view.pop("metrics"))
            watch.view = view
            return observation, message | view

    def camera(self, watch: Watch, status: str) -> str | None:
        """The camera stopped or started again. Returns the room's state."""
        with self._lock:
            watch.camera_status = status
            if watch.room is None:
                return None
            self._save(watch, watch.room.camera(status))
            return watch.room.occupancy

    def assign(self, segment_id: str, person_id: int | None) -> dict | None:
        """Say who a segment was or is, whether still being followed or long past.

        None if there is no such segment. Raises history.Conflict if that person was someone
        else at the time, and sqlite3.Error if the history can't be brought up to date first.
        """
        with self._lock:
            # Checked here, where deleting someone waits, so a room can't take up someone gone.
            if person_id is not None and not self.history.names({person_id}):
                raise PersonNotFound(person_id)
            for watch in self._open:
                self._flush(watch)
            for watch in self._open:
                room = watch.room
                if segment_id in room.live_segments():
                    if person_id is not None:
                        self.history.check_free(segment_id, person_id, until=room.last_ms)
                    self._save(watch, room.assign(segment_id, person_id))
                    self._flush(watch)
                    return self.history.segment(segment_id)
            segment = self.history.assign(segment_id, person_id)
            if segment and person_id is not None:
                for watch in self._open:
                    if segment["session_id"] == watch.room.session_id:
                        watch.room.ended_as(person_id, segment["ended_at"])
            return segment

    def forget(self, person_id: int, delete: Callable[[], bool]) -> bool:
        """Delete someone (with `delete`), first making sure nobody in view stays them."""
        with self._lock:
            for watch in self._open:
                self._save(watch, watch.room.forget_person(person_id))
                self._flush(watch)
            try:
                return delete()
            finally:
                self._gallery = self._names = None

    def stop(self) -> None:
        self._video.close()

    def people_changed(self) -> None:
        """Someone was added, or their face enrolled or removed: read them again.

        Under the lock, so a frame can't put back what it read just before the change.
        """
        with self._lock:
            self._gallery = self._names = None

    def set_doorway(self, camera_id: str, box: tuple | None) -> None:
        with self._lock:
            self.history.set_doorway(camera_id, box)
            watch = self.watch
            if watch is not None and watch.room is not None and watch.camera_id == camera_id:
                watch.room.doorway = Doorway(box) if box else None

    def live_sessions(self) -> set[str]:
        """The sessions going on: the one being watched, and one taken over, still ending."""
        return {room.session_id for watch in list(self._open) if (room := watch.room)}

    def delete_session(self, session_id: str) -> bool:
        """Raises Conflict if it is still going on."""
        with self._lock:
            if session_id in self.live_sessions():
                raise Conflict("That session is still being watched. Stop it first")
            return self.history.delete_session(session_id)

    def delete_history(self) -> int:
        """Every session but those going on. Returns how many were deleted."""
        with self._lock:
            return self.history.delete_all(keep=self.live_sessions())

    def ongoing(self, source: str = "camera") -> dict | None:
        """What the camera (or video) being watched is in the middle of, for totals."""
        with self._lock:
            watch = self.watch
            if watch is None or watch.room is None or watch.source != source:
                return None
            postures, room = watch.room.ongoing()
            return {
                "postures": postures,
                "room": room,
                "session": watch.room.session_id,
                "at": watch.room.last_ms,
            }

    def presence(self) -> dict | None:
        """Who is here, who probably is, and who came and went, in the session being watched."""
        with self._lock:
            watch = self.watch
            if watch is None or watch.view is None or self.history is None:
                return None
            found = self.history.presence(watch.room.session_id, watch.room.last_ms)
            tracks = watch.view["tracks"]
            now = {t["identity"]["person_id"]: t for t in tracks}
            likely = {
                t["identity"]["likely"]["person_id"] for t in tracks if t["identity"]["likely"]
            }
            for person in found["people"]:
                track = now.get(person["person_id"])
                person["posture"] = track["posture"] if track else None
                person["likely"] = track is None and person["person_id"] in likely
            found["unidentified"] = sum(
                t["identity"]["person_id"] is None and t["identity"]["likely"] is None
                for t in tracks
            )
            return found | {"source": watch.source}

    def status(self) -> dict:
        detector = self._detector
        watch = self.watch
        room = watch.room if watch else None
        view = watch.view if watch and room else None
        loaded = self._human == "loaded"
        return {
            "detector": {
                "model": detector.model if detector else DEFAULT_DETECTOR,
                "input_size": detector.input_size if detector else DETECTORS[DEFAULT_DETECTOR],
                "loaded": detector is not None,
                "schedule": os.environ.get("MONITOR_DETECTOR_SCHEDULE", "always"),
            },
            "human": {
                "pose": _state(loaded, self._pose),
                "faces": _state(loaded, self._faces),
                # Both optional, and loaded only once there is something for them to look at
                "hands": _optional(self._hands),
                "video": _optional(self._video),
                "problems": self._problems
                | {
                    name: reader.problem
                    for name, reader in (("hands", self._hands), ("video", self._video))
                    if reader.problem
                },
                # How postures are read: the rules, then the learned model where they can't tell
                "posture": "learned" if rooms.POSTURE_MODEL else "rules",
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
                "session_id": room.session_id if room else None,
                "room": {**view["room"], "occupancy": room.occupancy} if view else None,
                "tracks": view["tracks"] if view else [],
            },
        }

    # Sessions and their history, under the lock

    def _open_room(self, watch: Watch, time_ms: int) -> None:
        session_id = uuid.uuid4().hex
        door = self.history.doorway(watch.camera_id) if self.history else None
        watch.doing = Interactions(
            self._hands, watch.paths, CloserLook(self._detector), self._video, self._taught()
        )
        watch.room = Room(
            session_id,
            self._pose,
            self._faces,
            self._enrolled,
            Doorway(door) if door else None,
            interactions=watch.doing,
        )
        watch.session = {
            "id": session_id,
            "camera_id": watch.camera_id,
            "source": watch.source,
            "started_at": time_ms,
        }
        watch.view = None
        self._open.append(watch)

    def _close_room(self, watch: Watch) -> None:
        room = watch.room
        if room is None:
            return
        self._save(watch, room.close(), ended=True)
        watch.room = watch.view = watch.doing = None
        self._open.remove(watch)
        if watch.pending:
            log.error("Lost %d monitoring records the database would not take", len(watch.pending))
            watch.pending = []
        if self.history is not None:
            try:
                self.history.expire()
            except sqlite3.Error:
                log.exception("Could not delete old monitoring history")

    def _save(self, watch: Watch, update: Update, ended: bool = False) -> None:
        """Keep a room's records. If the database fails, they are tried again next time."""
        if self.history is None or watch.room is None or watch.room.last_ms is None:
            return
        records = watch.pending + update.records
        if not records and not ended:
            return
        try:
            self.history.save(watch.session, records, watch.room.last_ms, ended)
            watch.pending = []
        except sqlite3.IntegrityError:
            # One record the database refuses mustn't hold up the rest: save each by itself.
            log.exception("A monitoring record was refused; saving the others one by one")
            watch.pending = []
            for record in records:
                try:
                    self.history.save(watch.session, [record], watch.room.last_ms, ended)
                except sqlite3.IntegrityError:
                    log.error("Dropped a %s the database refused", type(record).__name__)
                except sqlite3.Error:
                    watch.pending = (watch.pending + [record])[-MAX_PENDING:]
        except sqlite3.Error:
            log.exception("Could not save monitoring history; trying again with the next")
            watch.pending = records[-MAX_PENDING:]
        self.saves += 1

    def _flush(self, watch: Watch) -> None:
        """Save what the database didn't take before. Raises sqlite3.Error if it still can't."""
        if watch.pending:
            self.history.save(watch.session, watch.pending, watch.room.last_ms)
            watch.pending = []

    def _enrolled(self) -> dict:
        if self._gallery is None:
            self._gallery = self.history.store.faces() if self.history else {}
        return self._gallery

    def _name(self, view: dict, records: list) -> dict:
        """Put names beside person ids. An event about someone followed is about who they are.

        Someone who has just stopped being followed is no longer among the tracks, but their
        segment, ended, is among the records, as the history will tell it.
        """
        if self._names is None:
            people = self.history.store.people() if self.history else []
            self._names = {person["id"]: person["name"] for person in people}
        names = self._names
        current = {r.id: r.person_id for r in records if isinstance(r, Segment)}
        for track in view["tracks"]:
            identity = track["identity"]
            identity["name"] = names.get(identity["person_id"])
            if identity["likely"] is not None:
                identity["likely"]["name"] = names.get(identity["likely"]["person_id"])
            current[track["segment_id"]] = identity["person_id"]
        for event in view["events"]:
            if event["person_id"] is None and not event["kind"].startswith("identity"):
                event["person_id"] = current.get(event["segment_id"])
            event["name"] = names.get(event["person_id"])
            event["previous_name"] = names.get(event["previous_person_id"])
        return view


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
                # Shielded: a session taken over must still be ended and saved.
                with anyio.CancelScope(shield=True):
                    await to_thread.run_sync(monitor.end, watch)
        if cancel.cancelled_caught:
            problem = (TAKEN_OVER, "Monitoring continued in another window")
        if problem:
            await socket.close(*problem)
    except WebSocketDisconnect:
        pass  # the browser left while a frame was being analysed


async def _serve(socket: WebSocket, monitor: Monitor, watch: Watch) -> tuple[int, str] | None:
    """Answer frames and messages until the browser leaves. Returns why to close, if not."""
    while True:
        message = await socket.receive()
        if message["type"] == "websocket.disconnect":
            return None

        if message.get("text") is not None:
            kind, value = _message(message["text"])
            if kind == "options":
                for option, chosen in value.items():
                    setattr(watch, option, Paths(**chosen) if option == "paths" else chosen)
                await socket.send_json({"type": "options", **value})
            elif kind == "camera_status":
                occupancy = await to_thread.run_sync(monitor.camera, watch, value)
                reply = camera_status(watch.camera_id, value, _now_ms())
                await socket.send_json(reply | {"occupancy": occupancy})
            else:
                return BAD_REQUEST, "Unknown message"
            continue

        parsed = parse_frame(message.get("bytes") or b"")
        if parsed is None:
            return BAD_FRAME, "Could not read that frame"
        time_ms, image = parsed
        try:
            observation, reply = await to_thread.run_sync(monitor.observe, watch, image, time_ms)
        except DetectorError:
            log.exception("Could not load the detector")
            # A browser is told no more than 123 bytes of this
            return UNAVAILABLE, (
                "Could not load the detector. Stop the program and run ./start.sh again:"
                " it checks the models"
            )
        watch.camera_status = "active"
        watch.last, watch.last_at = observation, _now_ms()
        watch.frames += 1
        await socket.send_json(reply)


def _message(text: str) -> tuple[str | None, object]:
    """A camera status or options message, or (None, None) for anything else."""
    if len(text) > 200:  # every option there is comes to about 140
        return None, None
    try:
        message = json.loads(text)
    except ValueError:
        return None, None
    if not isinstance(message, dict) or len(message) != 1:
        return None, None
    status = message.get("camera_status")
    if status in CAMERA_STATUSES:
        return "camera_status", status
    options = message.get("options")
    if isinstance(options, dict) and options and all(map(_option, options, options.values())):
        return "options", options
    return None, None


def _option(name: str, value) -> bool:
    if name == "paths":
        switches = {way.name for way in fields(Paths)}
        return (
            isinstance(value, dict)
            and set(value) == switches
            and all(isinstance(on, bool) for on in value.values())
        )
    return name in ("skeleton", "diagnosis") and isinstance(value, bool)


def _state(loaded: bool, reader) -> str:
    if not loaded:
        return "not_loaded"
    return "loaded" if reader is not None else "unavailable"


def _optional(reader: HandReader | VideoReader) -> str:
    return "unavailable" if reader.problem else _state(reader.loaded, reader)


def _now_ms() -> int:
    return round(time.time() * 1000)
