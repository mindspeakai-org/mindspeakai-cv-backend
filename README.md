# Backend

The API and storage for a project that learns **what** people are doing and **how each person does
it**, such as the way they comb their hair, and then recognises it live from a camera. It can even
notice when one person imitates another.

This repository receives recorded clips, has them processed in the background, keeps track of people
and their consent, trains the models, and answers live. The computer vision is in the pipeline
repository, which this one imports.

| Repository | Role |
|---|---|
| [mindspeakai-cv-demo](https://github.com/mindspeakai-org/mindspeakai-cv-demo) | **Start here.** Explains the project and runs everything together |
| [mindspeakai-cv-frontend](https://github.com/mindspeakai-org/mindspeakai-cv-frontend) | The dashboard that uses this API |
| mindspeakai-cv-backend | This one |
| [mindspeakai-cv-pipeline](https://github.com/mindspeakai-org/mindspeakai-cv-pipeline) | The computer vision, required by this |

## Run it

The easiest way is `./start.sh` in the main repository, which has everything in the right place.

To run only the API you need [uv](https://docs.astral.sh/uv/) (it installs Python for you) and
[ffmpeg](https://ffmpeg.org), on macOS or Linux. The pipeline must be beside this folder and be
called `pipeline`:

```sh
git clone https://github.com/mindspeakai-org/mindspeakai-cv-backend.git backend
git clone https://github.com/mindspeakai-org/mindspeakai-cv-pipeline.git pipeline
cd backend
uv sync
uv run uvicorn demo_api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000/docs to see every request and try it.

| Setting | Meaning |
|---|---|
| `DEMO_DATA_DIR` | Where everything is stored. Default `data/` |
| `DEMO_ORIGINS` | Addresses of dashboards allowed to call this, separated by commas. Default is port 3000 on this computer |

## Finding your way around

| File in `src/demo_api/` | What it does |
|---|---|
| `app.py` | Every request the API answers |
| `store.py` | The database, and the folder of files for each clip |
| `processing.py` | Runs the pipeline on uploaded clips, one at a time |
| `training.py` | Trains the models and keeps the current ones ready, for Live and for Monitor |
| `live.py` | Live recognition over a WebSocket |
| `monitor.py` | Watching a camera for people, objects and pets, over a WebSocket |
| `history.py` | What monitoring keeps: sessions, segments, posture and room intervals, actions, events |
| `visits.py` | When each person arrived and left, worked out from the history |
| `phone.py` | Serves phones on the same Wi-Fi |
| `hosted.py`, `accounts.py` | Serves invited people over the internet |
| `export.py` | Packs the models for a device |

Before committing:

```sh
uv run pytest
uv run ruff check .
uv run ruff format .
```

## Data and privacy

- Everything is stored in `data/` (change with `DEMO_DATA_DIR`), which git ignores.
- `demo_api.app` has no login. Keep it on `127.0.0.1`. To reach it from a phone, use
  `demo_api.phone`, below.
- Only one server may use a data folder at a time.
- Only the dashboard's address may call the API from a browser (change with `DEMO_ORIGINS`).
- Adding a person requires consent. Deleting a person deletes their clips, landmarks and records,
  clips of others copying them,
  and the trained model if it learned from them.
- Enrolling a face keeps measurements of it, never the photos. `PUT /people/{id}/face` replaces
  them and `DELETE` removes them. They are used for live recognition only, never for training.
- Live camera frames are processed in memory and never stored or logged. That includes
  `/monitor`. What monitoring keeps is times, postures, actions and events, never pictures, faces or body
  points. It is deleted after 30 days, with the person it was given to, or on request.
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
- The same button teaches a model of the household's own activities for Monitor, from the same clips: the
  video model watches each again, so it has to be there (`./start.sh` fetches it).
  See [below](#activities-taught-for-monitor).
- `PATCH /clips/{id}` with `{"interval": [2.0, 6.5]}` says which seconds of a clip show the activity, and
  `null` that all of it does. Training uses only those.
- A session with a `copying_id` records someone deliberately copying another person. Those clips
  only test how well copying is noticed. They are never trained on or counted in `/summary`.
- `WS /live` takes camera frames and replies with landmarks, who it is (from the face), the
  activity, whose style it looks like (from movement alone), and whether a
  recognised person is moving as usual or copying someone. The message
  format is described in `live.py`.
- The model lives in `data/model/`. Never load a model file from someone else: the format can run code.

## Monitoring

`WS /monitor` finds every person, household object and pet in each camera frame and replies with
an observation: boxes, labels, confidences, the frame's time and size, and how fast it is going.
It needs no training or enrolled faces and works with an empty database. The message format is
described in `monitor.py` and the main repository's PERCEPTION.md.

- Frames are framed as for `/live`. Each must be a JPEG of at most 1920 pixels a side and 4 MB;
  anything else closes the connection with code 4400.
- The client sends `{"camera_status": "paused"}`, `"disconnected"` or `"active"` when the camera
  stops or starts, so a gap in observations is never mistaken for an empty room.
- One camera is watched at a time. A new connection takes over and the old one is closed with
  code 4409. If the detector can't load, the connection closes with 1011 and the next one tries
  again.
- The detector loads on the first frame and stays loaded. Frames are analysed one at a time, in
  a worker thread, so the rest of the API keeps answering meanwhile.
- `GET /monitor` says which detector is used and what is being watched now, with its speed, and for
  each other model, the optional video model included, whether it is loaded and what is wrong with it.
- Like `/live`, it is the owner's alone.

Each observation also follows the people in view: a track number, posture and how long it has
lasted, who they are when their enrolled face or the owner says so, and the room's state. It follows
the things around them too: `object_tracks` has each with its number and who holds it, `others` says which of
`objects` are of kinds that aren't followed (the rest are only the detector's word until they are followed),
`relationships` what is between a person and a thing, and each track's `actions` what they are doing,
the signs it was recognised by and which ways of looking it came from (`source`). `last_action` is the last
that ended. The main repository's ACTION_RECOGNITION.md and MULTIMODAL_ACTION_RECOGNITION.md describe them.

**The Object Inspector** uses the same connection with `inspect=1`. It is told `inspection` as well: every
candidate with its names, state and reason, the closer looks, and where the hands are. It keeps no session, and
isn't told of activities. If a camera is being monitored it is closed with code 4423 instead of taking over, unless
`takeover=1` is given. It has two options, `skeleton` and `way` (`whole`, `hands` or `both`), and `{"look": true}`
asks for a closer look now. What the owner judges there is kept as words and numbers, without pictures:

- `GET /inspector/kinds`: everything that can be recognised, and the limits.
- `GET`, `POST`, `DELETE /inspector/feedback`, `DELETE /inspector/feedback/{id}`: the judgements and their counts.
- `GET /inspector/feedback/export?format=json|csv`: all of them, as a file.

`MONITOR_DETECTOR=dfine_s` starts the program with the larger detector, about four times as slow as `dfine_n`.

The client may send `{"options": {...}}` at any time, with any of these, and is answered with
`{"type": "options", ...}`. They last as long as the connection:

| Option | Meaning | At first |
|---|---|---|
| `skeleton` | Send each person's body points too | `false` |
| `diagnosis` | Send `paths` for each person: what each way of recognising makes of them, and what is missing | `false` |
| `paths` | Which ways are used: `{"objects": , "closer": , "movement": , "video": }`, all four | All `true` |

A connection is one monitoring **session**, kept in the database as segments (stretches of one
person), posture and room intervals, actions (who did what with what, from when to when), and
events. Actions belong to a segment: naming it names them, and deleting the person or the session
deletes them. Sessions from a video file are marked `video` and
never count towards the household's days. Routes, all owner only:

- `GET /monitor/sessions`, `GET` and `DELETE /monitor/sessions/{id}`, `DELETE /monitor/history`.
- `PUT /monitor/segments/{id}/person` names a segment, corrects or clears it. One person can't be
  two segments of the same camera at the same time (409).
- `GET /monitor/summary?date=&tz=`: a local day's seconds in each posture for each person, and the
  room's time in each state.
- `GET /monitor/presence`: who is here now, and who came and went.
- `GET /people/{id}/memory?source=camera|video`: when someone was seen, and for how long doing what.
- `GET`, `PUT`, `DELETE /monitor/doorway`: an experimental doorway, for entry and exit events.

### Activities taught for Monitor

Every training makes a **version** in `data/activity_models/`, with how it did on clips that were held
back. None is ever switched on by itself. Routes, all owner only:

- `GET /activity-models`: the versions, which one is on, and what is wrong if it can't be used.
- `POST /activity-models/{id}/activate`: switches it on, from the next frame. One that failed its checks, or
  learned from a clip deleted since, needs `?force=true` (409 otherwise). `none` as the id switches off.
- `POST /activity-models/rollback`: back to the version that was on before.
- `DELETE /activity-models/{id}`.

Deleting a person deletes every version that learned from them. Deleting a clip marks the versions that
learned from it. The main repository's ACTIVITY_MODEL_GUIDE.md walks through it.

`scripts/monitor_soak.py` watches a recording through a running server for as long as you like
and checks what it kept. The main repository's HUMAN_INTELLIGENCE.md has the details.

## On the internet

`demo_api.hosted` runs the same API for invited people only. The main repository has the Docker setup.

- **Signing in** is by one-time link, with no passwords. Only hashes of links and logins are stored.
- **The owner** can do everything. **A contributor** is one person, and reaches only their own clips,
  face and details. They can't train, use Live or Monitor, or choose which clips are used.
- Every request is refused unless signed in, except `POST /join` and `GET /health`. A new route is
  open to contributors unless it has `dependencies=owner_only`; `tests/test_hosted.py` fails until
  you decide which.
- Contributors can keep 400 clips of up to 40 MB each. Uploads stop when 2 GB of disk is left.
- It won't start without `DEMO_ORIGINS` set to the dashboard's HTTPS address.

## Phones

`demo_api.phone` serves the exported dashboard and the API to phones on the same Wi-Fi. Start it
with `./start.sh --phone` in the main repository, which builds the dashboard first.

- **HTTPS**, because browsers only allow the camera there. The certificate is self-signed, made for
  this computer's address and kept in `data/phone/`.
- **Pairing**: every API call needs a cookie that a phone gets by entering a one-time code from this
  computer's terminal. 10 wrong guesses replace the code. Restarting the server unpairs every phone.
- It listens only on this computer's Wi-Fi address. Nothing is reachable from the internet unless
  your router forwards the port.

A self-signed certificate doesn't prove to the phone that it is talking to this computer. That is
fine at home; don't use it on a network with people you don't trust.

## Devices

```sh
uv run python -m demo_api.export path/to/bundle
```

Packs the models, names and faces to run with `cvdevice` from the `pipeline` repo. The bundle is
personal data, and deleting someone here does not reach bundles already copied elsewhere.
