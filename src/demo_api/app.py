import logging
import shutil
import sqlite3
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import cv2
import numpy as np
from cvpipeline.faces import (
    MATCH,
    VIEWS,
    FaceError,
    FaceReader,
    average,
    identify,
    similarity,
)
from cvpipeline.features import MIN_WINDOW
from cvpipeline.landmarks import ClipLandmarks
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
)
from fastapi import Path as PathPart
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StringConstraints, model_validator

from . import config, diagnostics
from .accounts import (
    COOKIE,
    LOGIN_SECONDS,
    OWNER,
    SignedInOnly,
    Viewer,
    cookie_token,
    digest,
    new_link,
    new_login,
)
from .history import Conflict, History, PersonNotFound
from .household import HouseholdStore, build_household_router
from .inspector import build_inspector_router
from .live import points, run_live
from .memory import MemoryStore
from .monitor import CAMERA_ID, Monitor, run_monitor
from .processing import Processor
from .store import Store, exclusive
from .training import Trainer

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class NewPerson(BaseModel):
    name: Name
    consent: Literal[True]  # recording someone requires their agreement


class Join(BaseModel):
    token: str
    # These are for someone new. Anyone returning has already given them.
    name: Name | None = None
    consent: Literal[True] | None = None
    adult: Literal[True] | None = None


class NewLink(BaseModel):
    person_id: int | None = None  # to let someone back in, instead of inviting someone new


class NewActivity(BaseModel):
    name: Name
    kind: Literal["action", "background"] = "action"


class NewSession(BaseModel):
    person_id: int
    activity_id: int
    copying_id: int | None = None  # who they are deliberately copying, if anyone


class ClipReview(BaseModel):
    """What to change about a clip: whether it is used, and which part of it."""

    accepted: bool = False
    # From and to, in seconds, or null for all of it
    interval: tuple[Seconds, Seconds] | None = None

    @model_validator(mode="after")
    def says_something(self):
        if not self.model_fields_set:
            raise ValueError("Say what to change")
        if self.interval and self.interval[1] - self.interval[0] < MIN_WINDOW:
            raise ValueError(f"The part that is used has to be at least {MIN_WINDOW} seconds long")
        return self


CAMERA = f"^{CAMERA_ID.pattern}$"  # patterns here find a match anywhere, unless anchored


class Assignment(BaseModel):
    person_id: Annotated[int, Field(ge=1, le=2**63 - 1)] | None  # None: nobody in particular


class DoorwayBox(BaseModel):
    """A doorway, as fractions of the picture: left, top, right, bottom. Experimental."""

    camera_id: Annotated[str, StringConstraints(pattern=CAMERA)]
    box: tuple[float, float, float, float]

    @model_validator(mode="after")
    def inside_the_picture(self):
        x1, y1, x2, y2 = self.box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("The doorway must be a box inside the picture")
        if x2 - x1 < 0.01 or y2 - y1 < 0.01:
            raise ValueError("The doorway is too small")
        return self


class NewZone(BaseModel):
    camera_id: Annotated[str, StringConstraints(pattern=CAMERA)]
    name: Name
    kind: Literal["zone", "mask", "doorway"] = "zone"
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=20)


class MemoryObjectUpdate(BaseModel):
    label: Name | None = None
    owner_confirmed: bool | None = None
    note: Annotated[str, Field(max_length=200)] | None = None


class MemoryQuery(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
    camera_id: Annotated[str, StringConstraints(pattern=CAMERA)] | None = None
    source: Literal["camera", "video"] = "camera"
    hours: Annotated[int, Field(ge=1, le=720)] = 24
    use_llm: bool = False


# The days a summary can be asked for: any day whose start and end are valid times.
FIRST_DAY, LAST_DAY = date(1970, 1, 2), date(9999, 12, 30)

# Ids made by cvpipeline.room.
RecordId = Annotated[str, PathPart(pattern=r"^[0-9a-f]{32}$")]


def create_app(data_dir: Path = config.DATA_DIR, hosted: bool = False) -> FastAPI:
    """Without `hosted` there is no login: whoever can reach it is the owner."""
    store = Store(data_dir)
    processor = Processor(store)
    trainer = Trainer(store, processor, data_dir / "model")
    history = History(store)
    memory = MemoryStore(store)
    household = HouseholdStore(store, data_dir)
    monitor = Monitor(history=history, taught=lambda: trainer.taught, memory=memory)
    logging.getLogger().addHandler(diagnostics.errors)  # adding it again changes nothing

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        with exclusive(data_dir):
            history.start()
            memory.expire()
            household.start()
            processor.start()
            yield
            monitor.stop()
            household.stop()
            processor.stop()

    docs = {"docs_url": None, "redoc_url": None, "openapi_url": None} if hosted else {}
    app = FastAPI(title="Activity demo API", lifespan=lifespan, **docs)

    # Added first so it runs last: other sites are refused before this, and the dashboard can
    # read its refusals.
    if hosted:
        app.add_middleware(SignedInOnly, store=store)

    def get_viewer(request: Request) -> Viewer:
        return request.scope["viewer"] if hosted else OWNER

    CurrentViewer = Annotated[Viewer, Depends(get_viewer)]

    def check_owner(viewer: CurrentViewer) -> None:
        if not viewer.is_owner:
            raise HTTPException(403, "Only the organiser can do that")

    owner_only = [Depends(check_owner)]

    @app.middleware("http")
    async def block_other_sites(request: Request, call_next):
        """CORS stops other websites reading replies, but not sending uploads or deletes, nor a
        website whose own name was pointed at this computer after its page loaded."""
        if not hosted:
            own = config.OWN_HOSTS | {urlsplit(site).hostname for site in config.ORIGINS}
            if request.url.hostname not in own:
                return JSONResponse({"detail": "Address not allowed"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin not in config.ORIGINS:
            return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ORIGINS,
        allow_credentials=True,  # the dashboard always sends them, even if there is no login
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_clip(clip_id: int, viewer: Viewer) -> dict:
        clip = store.clip(clip_id)
        if clip is None or not viewer.may_see(clip["person_id"]):
            raise HTTPException(404, "Clip not found")
        return clip

    def get_ready_clip(clip_id: int, viewer: Viewer) -> dict:
        clip = get_clip(clip_id, viewer)
        if clip["status"] != "ready":
            raise HTTPException(409, "Clip is not ready")
        return clip

    def check_person(person_id: int, viewer: Viewer) -> None:
        if not viewer.may_see(person_id):
            raise HTTPException(404, "Person not found")

    @app.get("/me")
    def me(viewer: CurrentViewer):
        return {"hosted": hosted, "owner": viewer.is_owner, "person_id": viewer.person_id}

    if hosted:

        @app.get("/health")
        def health():
            return {"ok": True}

        @app.post("/join", status_code=204)
        def join(body: Join, response: Response):
            """Trade a one-time link for a login."""
            agreed = body.consent and body.adult
            cookie, login, expires_at = new_login()
            try:
                name = body.name if agreed else None
                if not store.use_link(digest(body.token), name, login, expires_at):
                    raise HTTPException(403, "This link has expired or was already used")
            except ValueError as error:
                raise HTTPException(422, "Your name and agreement are needed") from error
            except sqlite3.IntegrityError as error:
                raise HTTPException(409, "That name is taken. Add an initial") from error
            response.set_cookie(
                COOKIE, cookie, LOGIN_SECONDS, httponly=True, secure=True, samesite="strict"
            )

        @app.post("/sign-out", status_code=204)
        def sign_out(request: Request, response: Response):
            store.delete_login(digest(cookie_token(request.scope) or ""))
            response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")

        @app.post("/links", status_code=201, dependencies=owner_only)
        def add_link(body: NewLink):
            kind = "join" if body.person_id is None else "return"
            try:
                return {"token": new_link(store, kind, body.person_id)}
            except sqlite3.IntegrityError as error:
                raise HTTPException(404, "Person not found") from error

    @app.get("/diagnostics", dependencies=owner_only)
    def diagnostic_report():
        """How this installation is doing, with nothing private in it, to send for help."""
        return diagnostics.report(store, monitor, household)

    @app.get("/people")
    def list_people(viewer: CurrentViewer):
        return [person for person in store.people() if viewer.may_see(person["id"])]

    @app.post("/people", status_code=201, dependencies=owner_only)
    def add_person(body: NewPerson):
        try:
            person = store.add_person(body.name)
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "Someone with that name already exists") from error
        monitor.people_changed()
        return person

    @app.delete("/people/{person_id}", status_code=204)
    def delete_person(person_id: int, viewer: CurrentViewer):
        """Everything about them goes: monitoring history, clips, and household footage of them."""
        check_person(person_id, viewer)
        name = next((p["name"] for p in store.people() if p["id"] == person_id), None)
        if name is None:
            raise HTTPException(404, "Person not found")
        household.delete_person(name)  # first: if it is cut short they are still listed, to retry
        monitor.forget(person_id, lambda: trainer.delete_person(person_id))
        household.delete_person(name)  # and what was being added meanwhile

    @app.put("/people/{person_id}/face")
    def enrol_face(
        person_id: int, images: list[UploadFile], viewer: CurrentViewer, add: bool = False
    ):
        """Learn a face from several photos, in place of what was known or (`add`) as well as it.

        Only measurements are kept, never the photos. Returns how many are now kept, and how
        many of these photos showed the face from the `front`, and turned to their `left` and
        `right`.
        """
        check_person(person_id, viewer)
        people = {person["id"]: person["name"] for person in store.people()}
        if person_id not in people:
            raise HTTPException(404, "Person not found")
        if len(images) > config.MAX_FACE_IMAGES:
            raise HTTPException(422, "Too many images")
        if any((image.size or 0) > config.MAX_IMAGE_BYTES for image in images):
            raise HTTPException(413, "An image is too large")
        photos = [
            cv2.imdecode(np.frombuffer(image.file.read() or b"0", np.uint8), cv2.IMREAD_COLOR)
            for image in images
        ]
        if any(photo is None for photo in photos):
            raise HTTPException(422, "Could not read an image")
        try:
            embeddings, views = FaceReader().enrol(photos)
        except FaceError as error:
            raise HTTPException(422, str(error)) from error

        others = store.faces()
        known = others.pop(person_id, None)
        matches = [identify(embedding, others) for embedding in embeddings]
        for person in set(matches) - {None}:
            if matches.count(person) > len(matches) / 2:
                who = f"as {people[person]}" if viewer.is_owner else "by someone else"
                raise HTTPException(409, f"This face is already enrolled {who}")
        if add and known is not None and similarity(average([*embeddings]), known) < MATCH:
            name = people[person_id] if viewer.is_owner else "the face enrolled before"
            raise HTTPException(409, f"This doesn't look like {name}. Nothing was added")
        try:
            keep = config.MAX_FACE_SAMPLES - len(embeddings) if add else 0
            samples = store.set_face(person_id, embeddings, keep)
        except sqlite3.IntegrityError as error:
            raise HTTPException(404, "Person not found") from error
        finally:
            monitor.people_changed()
        return {"samples": samples, "views": {view: views.count(view) for view in VIEWS}}

    @app.get("/people/{person_id}/memory", dependencies=owner_only)
    def person_memory(person_id: int, source: Literal["camera", "video"] = "camera"):
        """When someone was seen, for how long, doing what, over the history kept."""
        found = history.memory(person_id, source, monitor.ongoing(source))
        if found is None:
            raise HTTPException(404, "Person not found")
        return found

    @app.delete("/people/{person_id}/face", status_code=204)
    def delete_face(person_id: int, viewer: CurrentViewer):
        check_person(person_id, viewer)
        found = store.delete_face(person_id)
        monitor.people_changed()
        if not found:
            raise HTTPException(404, "No face enrolled")

    @app.get("/activities")
    def list_activities():
        return store.activities()

    @app.post("/activities", status_code=201, dependencies=owner_only)
    def add_activity(body: NewActivity):
        try:
            return store.add_activity(body.name, body.kind)
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "That activity already exists") from error

    @app.delete("/activities/{activity_id}", status_code=204, dependencies=owner_only)
    def delete_activity(activity_id: int):
        try:
            if not store.delete_activity(activity_id):
                raise HTTPException(404, "Activity not found")
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "Delete this activity's clips first") from error

    @app.post("/sessions", status_code=201)
    def add_session(body: NewSession, viewer: CurrentViewer):
        if not viewer.may_see(body.person_id):
            raise HTTPException(404, "Person or activity not found")
        if body.copying_id is not None and not viewer.is_owner:
            raise HTTPException(403, "Only the organiser can record copying")
        if body.copying_id == body.person_id:
            raise HTTPException(422, "Choose someone else to copy")
        try:
            return store.add_session(body.person_id, body.activity_id, body.copying_id)
        except sqlite3.IntegrityError as error:
            raise HTTPException(404, "Person or activity not found") from error

    @app.post("/sessions/{session_id}/clips", status_code=201)
    def upload_clip(session_id: int, video: UploadFile, viewer: CurrentViewer):
        session = store.session(session_id)
        if session is None or not viewer.may_see(session["person_id"]):
            raise HTTPException(404, "Session not found")
        if not video.size:
            raise HTTPException(422, "The recording is empty")
        largest = (
            config.MAX_UPLOAD_BYTES if viewer.is_owner else config.MAX_CONTRIBUTOR_UPLOAD_BYTES
        )
        if video.size > largest:
            raise HTTPException(413, "The recording is too large")
        if hosted and config.free_bytes(data_dir) < config.MIN_FREE_BYTES:
            raise HTTPException(507, "The server is full. Tell the organiser")
        if not viewer.is_owner and store.count_clips(viewer.person_id) >= config.MAX_CLIPS_EACH:
            raise HTTPException(429, f"You can keep up to {config.MAX_CLIPS_EACH} clips")

        clip = store.add_clip(session_id)
        try:
            folder = store.folder(clip)
            folder.mkdir(parents=True)
            with (folder / "upload").open("wb") as target:
                shutil.copyfileobj(video.file, target)
        except OSError:
            store.delete_clip(clip)
            raise
        if store.clip(clip["id"]) is None:
            # The person was deleted while we were writing their file.
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(404, "Session not found")
        processor.submit(clip["id"])
        return clip

    @app.get("/clips")
    def list_clips(viewer: CurrentViewer, session_id: int | None = None):
        return [clip for clip in store.clips(session_id) if viewer.may_see(clip["person_id"])]

    @app.patch("/clips/{clip_id}", dependencies=owner_only)
    def review_clip(clip_id: int, body: ClipReview, viewer: CurrentViewer):
        clip = get_ready_clip(clip_id, viewer)
        if "interval" in body.model_fields_set:
            if body.interval and body.interval[1] > clip["quality"]["duration"] + 0.1:
                raise HTTPException(422, "The clip is shorter than that")
            store.set_interval(clip_id, body.interval)
        if "accepted" in body.model_fields_set:
            store.set_accepted(clip_id, body.accepted)
        return get_clip(clip_id, viewer)

    @app.delete("/clips/{clip_id}", status_code=204)
    def delete_clip(clip_id: int, viewer: CurrentViewer):
        trainer.delete_clip(get_clip(clip_id, viewer))

    @app.get("/clips/{clip_id}/video")
    def clip_video(clip_id: int, viewer: CurrentViewer):
        path = store.folder(get_ready_clip(clip_id, viewer)) / "video.mp4"
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @app.get("/clips/{clip_id}/landmarks")
    def clip_landmarks(clip_id: int, viewer: CurrentViewer):
        """Just what the overlay draws. Missing detections are null."""
        data = ClipLandmarks.load(store.folder(get_ready_clip(clip_id, viewer)) / "landmarks.npz")
        body = {
            "fps": data.fps,
            "width": data.width,
            "height": data.height,
            "pose": _frames(data.pose[:, :, [0, 1, 3]]),
            "left_hand": _frames(data.hands[:, 0, :, :2]),
            "right_hand": _frames(data.hands[:, 1, :, :2]),
        }
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    @app.get("/summary")
    def summary(viewer: CurrentViewer):
        return [row for row in store.summary() if viewer.may_see(row["person_id"])]

    # The report names everyone, so it is not for contributors.
    @app.get("/model", dependencies=owner_only)
    def model_status():
        return trainer.status()

    @app.post("/model/train", status_code=202, dependencies=owner_only)
    def train_model():
        if not trainer.start():
            raise HTTPException(409, "Training is already running")
        return trainer.status()

    # Activities taught at home, for Monitor. Each training adds a version, and none is used until
    # it is switched on.

    @app.get("/activity-models", dependencies=owner_only)
    def activity_models():
        return trainer.versions()

    @app.post("/activity-models/rollback", dependencies=owner_only)
    def roll_back_activity_model():
        trainer.roll_back()
        return trainer.versions()

    @app.post("/activity-models/{version_id}/activate", dependencies=owner_only)
    def activate_activity_model(version_id: str, force: bool = False):
        """`none` switches off whichever is in use. `force` uses one that failed its checks."""
        try:
            trainer.activate(version_id, force)
        except FileNotFoundError as error:
            raise HTTPException(404, "There is no such version") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return trainer.versions()

    @app.delete("/activity-models/{version_id}", status_code=204, dependencies=owner_only)
    def delete_activity_model(version_id: str):
        try:
            found = trainer.delete_version(version_id)
        except ValueError as error:  # "none" isn't a version
            raise HTTPException(409, "That can't be deleted") from error
        if not found:
            raise HTTPException(404, "There is no such version")

    def camera_allowed(socket: WebSocket) -> bool:
        # The check above only covers plain HTTP, and CORS doesn't apply to WebSockets at all.
        origin = socket.headers.get("origin")
        if origin and origin not in config.ORIGINS:
            return False
        # Cameras see anyone in view and keep a processor busy, so they are the owner's alone.
        return not hosted or socket.scope["viewer"].is_owner

    @app.websocket("/live")
    async def live(socket: WebSocket):
        if not camera_allowed(socket):
            await socket.close(1008)
            return
        await run_live(socket, trainer, store)

    @app.get("/monitor", dependencies=owner_only)
    def monitor_status():
        """The detector, and the camera being watched, if any, with how fast it is going."""
        return monitor.status()

    # Monitoring history, the owner's alone: it is about everyone in the house.

    @app.get("/monitor/sessions", dependencies=owner_only)
    def monitor_sessions(
        source: Literal["camera", "video"] | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ):
        live = monitor.live_sessions()
        return [{**s, "live": s["id"] in live} for s in history.sessions(source, limit)]

    @app.get("/monitor/sessions/{session_id}", dependencies=owner_only)
    def monitor_session(session_id: RecordId):
        found = history.session(session_id)
        if found is None:
            raise HTTPException(404, "Session not found")
        found["session"]["live"] = session_id in monitor.live_sessions()
        return found

    @app.delete("/monitor/sessions/{session_id}", status_code=204, dependencies=owner_only)
    def delete_monitor_session(session_id: RecordId):
        try:
            deleted = monitor.delete_session(session_id)
        except Conflict as error:
            raise HTTPException(409, str(error)) from error
        if not deleted:
            raise HTTPException(404, "Session not found")

    @app.delete("/monitor/history", dependencies=owner_only)
    def delete_monitor_history():
        """Every session but the one being watched now."""
        return {"deleted_sessions": monitor.delete_history()}

    @app.put("/monitor/segments/{segment_id}/person", dependencies=owner_only)
    def assign_segment(segment_id: RecordId, body: Assignment):
        """Say who someone was, or (null) that they were nobody in particular."""
        try:
            segment = monitor.assign(segment_id, body.person_id)
        except PersonNotFound as error:
            raise HTTPException(404, "Person not found") from error
        except Conflict as error:
            raise HTTPException(409, str(error)) from error
        except sqlite3.IntegrityError as error:  # they were deleted meanwhile
            raise HTTPException(404, "Person not found") from error
        except (sqlite3.Error, LookupError) as error:  # LookupError: a live segment not saved
            raise HTTPException(503, "The history could not be saved. Try again") from error
        if segment is None:
            raise HTTPException(404, "Segment not found")
        return segment

    @app.get("/monitor/summary", dependencies=owner_only)
    def monitor_summary(
        tz: Annotated[str, Query(max_length=64)] = "UTC",
        day: Annotated[date | None, Query(alias="date")] = None,
    ):
        """Each person's postures and the room's coverage over one day, in the browser's zone."""
        try:
            zone = ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError, OSError) as error:  # OSError: a folder's name
            raise HTTPException(422, "Unknown time zone") from error
        if day is not None and not FIRST_DAY <= day <= LAST_DAY:
            raise HTTPException(422, "No history from that day")
        return history.summary(day or datetime.now(zone).date(), zone, monitor.ongoing())

    @app.get("/monitor/presence", dependencies=owner_only)
    def monitor_presence():
        """Who is here now and who came and went, or null while nothing is being watched."""
        return monitor.presence()

    @app.get("/monitor/doorway", dependencies=owner_only)
    def get_doorway(camera_id: Annotated[str, Query(pattern=CAMERA)]):
        box = history.doorway(camera_id)
        return {"camera_id": camera_id, "box": list(box) if box else None}

    @app.put("/monitor/doorway", dependencies=owner_only)
    def put_doorway(body: DoorwayBox):
        monitor.set_doorway(body.camera_id, body.box)
        return {"camera_id": body.camera_id, "box": list(body.box)}

    @app.delete("/monitor/doorway", status_code=204, dependencies=owner_only)
    def delete_doorway(camera_id: Annotated[str, Query(pattern=CAMERA)]):
        monitor.set_doorway(camera_id, None)

    # Room zones, exclusion masks, persistent object memory, and grounded queries.

    @app.get("/monitor/zones", dependencies=owner_only)
    def list_zones(camera_id: Annotated[str | None, Query(pattern=CAMERA)] = None):
        return memory.list_zones(camera_id)

    @app.post("/monitor/zones", status_code=201, dependencies=owner_only)
    def create_zone(body: NewZone):
        try:
            created = memory.add_zone(body.camera_id, body.name, body.kind, body.polygon)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        monitor.zones_changed(body.camera_id)
        return created

    @app.delete("/monitor/zones/{zone_id}", status_code=204, dependencies=owner_only)
    def remove_zone(zone_id: RecordId):
        if not memory.delete_zone(zone_id):
            raise HTTPException(404, "Zone not found")
        monitor.zones_changed()

    @app.get("/monitor/memory/objects", dependencies=owner_only)
    def list_memory_objects(
        camera_id: Annotated[str | None, Query(pattern=CAMERA)] = None,
        source: Literal["camera", "video"] | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ):
        return memory.list_objects(camera_id=camera_id, source=source, limit=limit)

    @app.patch("/monitor/memory/objects/{object_id}", dependencies=owner_only)
    def patch_memory_object(object_id: RecordId, body: MemoryObjectUpdate):
        updated = memory.update_object(
            object_id,
            label=body.label,
            owner_confirmed=body.owner_confirmed,
            note=body.note,
        )
        if updated is None:
            raise HTTPException(404, "Remembered object not found")
        return updated

    @app.delete("/monitor/memory/objects/{object_id}", status_code=204, dependencies=owner_only)
    def delete_memory_object(object_id: RecordId):
        if not memory.delete_object(object_id):
            raise HTTPException(404, "Remembered object not found")

    @app.post("/monitor/memory/query", dependencies=owner_only)
    def query_memory(body: MemoryQuery):
        summarizer = monitor._vlm.client.summarize_facts if body.use_llm else None
        return memory.query(
            body.question,
            camera_id=body.camera_id,
            source=body.source,
            hours=body.hours,
            summarize=summarizer,
        )

    @app.get("/monitor/vlm", dependencies=owner_only)
    def vlm_status():
        available = monitor._vlm.check_available(force=True)
        return monitor._vlm.status() | {"available": available}

    @app.websocket("/monitor")
    async def watch(socket: WebSocket):
        """People, objects and pets in view, frame by frame. The protocol is in monitor.py."""
        if not camera_allowed(socket):
            await socket.close(1008)
            return
        await run_monitor(socket, monitor)

    app.include_router(build_household_router(household, monitor, owner_only))
    app.include_router(build_inspector_router(store, owner_only))

    return app


def _frames(values: np.ndarray) -> list:
    return [points(frame) for frame in values]
