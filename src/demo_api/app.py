import shutil
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from cvpipeline.faces import FaceError, FaceReader, identify
from cvpipeline.landmarks import ClipLandmarks
from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, StringConstraints

from . import config
from .live import points, run_live
from .processing import Processor
from .store import Store, exclusive
from .training import Trainer

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]


class NewPerson(BaseModel):
    name: Name
    consent: Literal[True]  # recording someone requires their agreement


class NewActivity(BaseModel):
    name: Name
    kind: Literal["action", "background"] = "action"


class NewSession(BaseModel):
    person_id: int
    activity_id: int
    copying_id: int | None = None  # who they are deliberately copying, if anyone


class ClipReview(BaseModel):
    accepted: bool


def create_app(data_dir: Path = config.DATA_DIR) -> FastAPI:
    store = Store(data_dir)
    processor = Processor(store)
    trainer = Trainer(store, processor, data_dir / "model")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        with exclusive(data_dir):
            processor.start()
            yield
            processor.stop()

    app = FastAPI(title="Activity demo API", lifespan=lifespan)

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
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_clip(clip_id: int) -> dict:
        clip = store.clip(clip_id)
        if clip is None:
            raise HTTPException(404, "Clip not found")
        return clip

    def get_ready_clip(clip_id: int) -> dict:
        clip = get_clip(clip_id)
        if clip["status"] != "ready":
            raise HTTPException(409, "Clip is not ready")
        return clip

    @app.get("/people")
    def list_people():
        return store.people()

    @app.post("/people", status_code=201)
    def add_person(body: NewPerson):
        try:
            return store.add_person(body.name)
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "Someone with that name already exists") from error

    @app.delete("/people/{person_id}", status_code=204)
    def delete_person(person_id: int):
        if not trainer.delete_person(person_id):
            raise HTTPException(404, "Person not found")

    @app.put("/people/{person_id}/face", status_code=204)
    def enrol_face(person_id: int, images: list[UploadFile]):
        """Learn a face from several photos. Only measurements are kept, never the photos."""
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
                raise HTTPException(409, f"This face is already enrolled as {people[person]}")
        try:
            store.set_face(person_id, embeddings)
        except sqlite3.IntegrityError as error:
            raise HTTPException(404, "Person not found") from error

    @app.delete("/people/{person_id}/face", status_code=204)
    def delete_face(person_id: int):
        if not store.delete_face(person_id):
            raise HTTPException(404, "No face enrolled")

    @app.get("/activities")
    def list_activities():
        return store.activities()

    @app.post("/activities", status_code=201)
    def add_activity(body: NewActivity):
        try:
            return store.add_activity(body.name, body.kind)
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "That activity already exists") from error

    @app.delete("/activities/{activity_id}", status_code=204)
    def delete_activity(activity_id: int):
        try:
            if not store.delete_activity(activity_id):
                raise HTTPException(404, "Activity not found")
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "Delete this activity's clips first") from error

    @app.post("/sessions", status_code=201)
    def add_session(body: NewSession):
        if body.copying_id == body.person_id:
            raise HTTPException(422, "Choose someone else to copy")
        try:
            return store.add_session(body.person_id, body.activity_id, body.copying_id)
        except sqlite3.IntegrityError as error:
            raise HTTPException(404, "Person or activity not found") from error

    @app.post("/sessions/{session_id}/clips", status_code=201)
    def upload_clip(session_id: int, video: UploadFile):
        if store.session(session_id) is None:
            raise HTTPException(404, "Session not found")
        if not video.size:
            raise HTTPException(422, "The recording is empty")
        if video.size > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The recording is too large")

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
    def list_clips(session_id: int | None = None):
        return store.clips(session_id)

    @app.patch("/clips/{clip_id}")
    def review_clip(clip_id: int, body: ClipReview):
        get_ready_clip(clip_id)
        store.set_accepted(clip_id, body.accepted)
        return get_clip(clip_id)

    @app.delete("/clips/{clip_id}", status_code=204)
    def delete_clip(clip_id: int):
        store.delete_clip(get_clip(clip_id))

    @app.get("/clips/{clip_id}/video")
    def clip_video(clip_id: int):
        path = store.folder(get_ready_clip(clip_id)) / "video.mp4"
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @app.get("/clips/{clip_id}/landmarks")
    def clip_landmarks(clip_id: int):
        """Just what the overlay draws. Missing detections are null."""
        data = ClipLandmarks.load(store.folder(get_ready_clip(clip_id)) / "landmarks.npz")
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
    def summary():
        return store.summary()

    @app.get("/model")
    def model_status():
        return trainer.status()

    @app.post("/model/train", status_code=202)
    def train_model():
        if not trainer.start():
            raise HTTPException(409, "Training is already running")
        return trainer.status()

    @app.websocket("/live")
    async def live(socket: WebSocket):
        # The check above only covers plain HTTP, and CORS doesn't apply to WebSockets at all.
        origin = socket.headers.get("origin")
        if origin and origin not in config.ORIGINS:
            await socket.close(1008)
            return
        await run_live(socket, trainer, store)

    return app


def _frames(values: np.ndarray) -> list:
    return [points(frame) for frame in values]
