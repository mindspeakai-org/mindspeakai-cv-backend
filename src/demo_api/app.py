import shutil
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from cvpipeline.faces import FaceError, FaceReader, identify
from cvpipeline.landmarks import ClipLandmarks
from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, StringConstraints

from . import config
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
from .live import points, run_live
from .monitor import Monitor, run_monitor
from .processing import Processor
from .store import Store, exclusive
from .training import Trainer

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]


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
    accepted: bool


def create_app(data_dir: Path = config.DATA_DIR, hosted: bool = False) -> FastAPI:
    """Without `hosted` there is no login: whoever can reach it is the owner."""
    store = Store(data_dir)
    processor = Processor(store)
    trainer = Trainer(store, processor, data_dir / "model")
    monitor = Monitor()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        with exclusive(data_dir):
            processor.start()
            yield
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
        """CORS stops other websites reading replies, but not sending uploads or deletes."""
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

    @app.get("/people")
    def list_people(viewer: CurrentViewer):
        return [person for person in store.people() if viewer.may_see(person["id"])]

    @app.post("/people", status_code=201, dependencies=owner_only)
    def add_person(body: NewPerson):
        try:
            return store.add_person(body.name)
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "Someone with that name already exists") from error

    @app.delete("/people/{person_id}", status_code=204)
    def delete_person(person_id: int, viewer: CurrentViewer):
        check_person(person_id, viewer)
        if not trainer.delete_person(person_id):
            raise HTTPException(404, "Person not found")

    @app.put("/people/{person_id}/face", status_code=204)
    def enrol_face(person_id: int, images: list[UploadFile], viewer: CurrentViewer):
        """Learn a face from several photos. Only measurements are kept, never the photos."""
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
            embeddings = FaceReader().enrol(photos)
        except FaceError as error:
            raise HTTPException(422, str(error)) from error

        others = {person: known for person, known in store.faces().items() if person != person_id}
        matches = [identify(embedding, others) for embedding in embeddings]
        for person in set(matches) - {None}:
            if matches.count(person) > len(matches) / 2:
                who = f"as {people[person]}" if viewer.is_owner else "by someone else"
                raise HTTPException(409, f"This face is already enrolled {who}")
        try:
            store.set_face(person_id, embeddings)
        except sqlite3.IntegrityError as error:
            raise HTTPException(404, "Person not found") from error

    @app.delete("/people/{person_id}/face", status_code=204)
    def delete_face(person_id: int, viewer: CurrentViewer):
        check_person(person_id, viewer)
        if not store.delete_face(person_id):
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
        if hosted and shutil.disk_usage(data_dir).free < config.MIN_FREE_BYTES:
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
        get_ready_clip(clip_id, viewer)
        store.set_accepted(clip_id, body.accepted)
        return get_clip(clip_id, viewer)

    @app.delete("/clips/{clip_id}", status_code=204)
    def delete_clip(clip_id: int, viewer: CurrentViewer):
        store.delete_clip(get_clip(clip_id, viewer))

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

    @app.websocket("/monitor")
    async def watch(socket: WebSocket):
        """People, objects and pets in view, frame by frame. The protocol is in monitor.py."""
        if not camera_allowed(socket):
            await socket.close(1008)
            return
        await run_monitor(socket, monitor)

    return app


def _frames(values: np.ndarray) -> list:
    return [points(frame) for frame in values]
