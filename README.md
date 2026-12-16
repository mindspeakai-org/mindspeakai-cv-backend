# backend

API and storage for recording activity clips. Runs the sibling `pipeline` package on each upload.

## Run

Needs [uv](https://docs.astral.sh/uv/), `ffmpeg`, and the `pipeline` repo checked out next to this one.

```sh
uv sync
uv run uvicorn demo_api.app:create_app --factory --host 127.0.0.1 --port 8000
uv run pytest
```

API docs are at http://127.0.0.1:8000/docs.

## Data and privacy

- Everything is stored in `data/` (change with `DEMO_DATA_DIR`), which git ignores.
- There is no login. Keep it on `127.0.0.1`; don't expose it to a network as it is.
- Only the dashboard's address may call the API from a browser (change with `DEMO_ORIGINS`).
- Adding a person requires consent. Deleting a person deletes their clips, landmarks and records,
  clips of others copying them,
  and the trained model if it learned from them.
- Enrolling a face keeps measurements of it, never the photos. `PUT /people/{id}/face` replaces
  them and `DELETE` removes them. They are used for live recognition only, never for training.
- Live camera frames are processed in memory and never stored.
- The original upload is deleted once converted; the H.264 copy is kept for replay.

## How a clip moves through

1. The dashboard creates a **session** (one person, one activity, one sitting) and uploads clips to it.
2. A single background worker converts each clip, extracts landmarks and checks quality.
3. Good takes are accepted automatically. Anyone can override that when reviewing.

Sessions matter later: training must hold out whole sessions to measure accuracy honestly.

## Training and live recognition

- `POST /model/train` trains on every accepted clip, after any clips still being processed.
  `GET /model` gives progress, the accuracy report, and whether clips have changed since.
- Training also learns each person's style for activities that 2 or more people have recorded.
- A session with a `copying_id` records someone deliberately copying another person. Those clips
  only test how well copying is noticed. They are never trained on or counted in `/summary`.
- `WS /live` takes camera frames and replies with landmarks, who it is (from the face), the
  activity, whose style it looks like (from movement alone), and whether a
  recognised person is moving as usual or copying someone. The message
  format is described in `live.py`.
- The model lives in `data/model/`. Never load a model file from someone else: the format can run code.
