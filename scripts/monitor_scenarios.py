"""The demonstration scenarios, on recorded footage, through the real backend and models.

  LD_LIBRARY_PATH=... uv run python scripts/monitor_scenarios.py FOOTAGE --out scenarios.json

FOOTAGE is the folder holding the earlier research's videos (`videos/caviar`, ...). Each scenario
plays a video through `WS /monitor` exactly as the Monitor page plays a camera (1280-pixel JPEGs,
one at a time, 10 a second, timed by the video and starting at 09:00 UTC on the day below), with
the backend's own detector, pose and face models, into a fresh data folder that is deleted
afterwards. Nothing is enrolled, so nobody is named by a face. It prints, and writes to --out,
what each scenario showed: the events, each segment's posture seconds, the room's intervals, and
the checks the scenario is about.

A  One person: Rest_InChair (CAVIAR) walks in, sits in a chair and walks away, too small to
   read their posture.
a2 One person, close enough for postures, in two GMDCSA24 clips (no clip holds the whole story):
   walking into an empty room and sitting down; and sitting, standing up and walking off.
B  Two people: two women on a sofa, one stands up and leaves (Pexels 4008311).
b2 Two people at a table: a woman sits throughout; a man walks in, serves and sits down at about
   8 s (Mixkit 42982).
C  Crossing: EnterExitCrossingPaths1front (CAVIAR); the first person is named by the owner before
   they cross, and the name must stay with them.
c2 Crossing and occlusion close up: two people dance, swap sides twice and hug (Mixkit 42262).
   The person on the left is named by the owner at 2 s; in every labelled frame afterwards
   where both are followed, the box carrying the name must be where the labels put that person
   (the earlier research's stage 3 labels, which say who is on the left).
D  Interruption: a person stands, then sits from 11.1 s (Mixkit 16156, labelled by the earlier
   research); watched straight through, and again paused for 10 seconds at 18 s while they sit,
   with the camera lost for 5 seconds at 23 s.
E  Correction: B again; the owner names a segment, corrects it, and the backend is restarted.
F  The pilot's checklist, one person close enough for postures, on GMDCSA24 clips: the share of
   each labelled stretch in which the page showed that posture (walking, sitting and lying as the
   dataset labels them; standing and bending read off the frames by eye); someone leaving, the
   room emptying and someone coming back; a minute of nobody; and someone hidden for 1.5 s. The
   clips never show their room empty, so "nobody" is the clip's median picture with camera
   noise, and "hidden" is that picture pasted over the person: made up, unlike the rest.
"""

import argparse
import json
import struct
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from cvpipeline.device import video_images
from fastapi.testclient import TestClient

from demo_api.app import create_app

DAY = "2026-12-19"
START = int(datetime(2026, 12, 19, 9, tzinfo=UTC).timestamp() * 1000)
RATE = 10
HERE = "http://127.0.0.1"
LONGEST = 1280
VIDEOS = {
    "one": "videos/caviar/Rest_InChair.mpg",
    "two": "videos/stage2-two-person/pexels_4008311.mp4",
    "crossing": "videos/caviar/EnterExitCrossingPaths1front.mpg",
    "walk_in_and_sit": "videos/stage2-public/gmdcsa24/Subject 1/ADL/05.mp4",
    "sit_stand_and_walk": "videos/stage2-public/gmdcsa24/Subject 2/ADL/01.mp4",
    "sitting": "videos/stage2-unseen/mixkit_16156.mp4",
    "dinner": "videos/stage3-public/42982/mixkit_42982.mp4",
    "dance": "videos/stage3-public/42262/mixkit_42262.mp4",
}
GMDCSA24 = "videos/stage2-public/gmdcsa24"
SPANS = {  # clip: (posture, from, to) in seconds
    "Subject 1/ADL/08": [("walking", 0.5, 5.5)],
    "Subject 1/ADL/13": [("walking", 0.5, 2.5), ("sitting", 3, 6)],
    "Subject 1/ADL/15": [("bending", 1.5, 2.4), ("sitting", 4.5, 7)],
    "Subject 1/ADL/03": [("lying", 1.5, 6)],
    "Subject 2/ADL/21": [("bending", 1.5, 3.8), ("standing", 4.5, 6.6)],
    "Subject 2/ADL/18": [("standing", 2.5, 11)],
    "Subject 2/ADL/03": [("lying", 8.5, 11)],
}
LABELS = "checks/stage03_profiles/labels.json"


def frames(path: Path) -> list[tuple[int, bytes]]:
    found = []
    for time_ms, image in video_images(path, RATE):
        scale = min(1, LONGEST / max(image.shape[:2]))
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        found.append((time_ms, jpeg))
    return found


class Player:
    """One connection to the monitor, sending a video's frames as a camera would."""

    def __init__(self, socket, shift: int = START):
        self.socket, self.shift, self.last = socket, shift, None

    def play(self, clip, start_s=0.0, end_s=None, on_frame=None):
        for time_ms, jpeg in clip:
            if time_ms < start_s * 1000 or (end_s is not None and time_ms >= end_s * 1000):
                continue
            self.socket.send_bytes(struct.pack("<d", self.shift + time_ms) + jpeg)
            self.last = self.socket.receive_json()
            if on_frame:
                on_frame(time_ms, self.last)
        return self.last

    def status(self, status: str):
        self.socket.send_text(json.dumps({"camera_status": status}))
        return self.socket.receive_json()


def session(client) -> dict:
    sessions = client.get("/monitor/sessions").json()
    return client.get(f"/monitor/sessions/{sessions[0]['id']}").json()


def report(found: dict) -> dict:
    return {
        "events": [
            [
                round((e["at"] - START) / 1000, 1),
                e["kind"],
                e.get("track_id"),
                e.get("person_id"),
                e["detail"].get("to") or e["detail"].get("reason"),
            ]
            for e in found["events"]
        ],
        "segments": [
            {
                "track_id": s["track_id"],
                "from": round((s["started_at"] - START) / 1000, 1),
                "to": round((s["ended_at"] - START) / 1000, 1) if s["ended_at"] else None,
                "ended_by": s["ended_by"],
                "reliable": s["reliable"],
                "person_id": s["person_id"],
                "status": s["status"],
                "seconds": {k: round(v, 1) for k, v in s["seconds"].items() if v},
            }
            for s in found["segments"]
        ],
        "room": [
            [
                r["state"],
                round((r["started_at"] - START) / 1000, 1),
                round((r["ended_at"] - START) / 1000, 1),
            ]
            for r in found["room"]
        ],
    }


def summary(client) -> dict:
    return client.get("/monitor/summary", params={"date": DAY, "tz": "UTC"}).json()


def person_seconds(found: dict, person_id, posture: str) -> float:
    row = next((p for p in found["people"] if p["person_id"] == person_id), None)
    return round(row["seconds"].get(posture, 0), 1) if row else 0.0


def add_person(client, name: str) -> int:
    reply = client.post("/people", json={"name": name, "consent": True})
    reply.raise_for_status()
    return reply.json()["id"]


def scenario_a(client, clips) -> dict:
    with client.websocket_connect("/monitor?camera_id=scenario") as socket:
        Player(socket).play(clips["one"])
    found = report(session(client))
    kinds = [e[1] for e in found["events"]]
    return found | {
        "checks": {
            "a_track_appears": "person_observed" in kinds,
            "room_states": [state for state, _, _ in found["room"]],
            "postures_seen": sorted({k for s in found["segments"] for k in s["seconds"]}),
            "posture_events": [e for e in found["events"] if e[1] == "posture_changed"],
        }
    }


def scenario_a2(client, clips) -> dict:
    found = {}
    for name in ("walk_in_and_sit", "sit_stand_and_walk"):
        with client.websocket_connect(f"/monitor?camera_id={name}") as socket:
            Player(socket).play(clips[name])
        sessions = client.get("/monitor/sessions").json()
        mine = next(s for s in sessions if s["camera_id"] == name)
        found[name] = report(client.get(f"/monitor/sessions/{mine['id']}").json())
    return found | {
        "checks": {
            name: [e[0:2] + e[4:] for e in found[name]["events"] if e[1] != "coverage_started"]
            for name in found
        }
    }


def scenario_b(client, clips) -> dict:
    with client.websocket_connect("/monitor?camera_id=scenario") as socket:
        Player(socket).play(clips["two"])
    found = report(session(client))
    return found | {
        "checks": {
            "tracks": sorted({s["track_id"] for s in found["segments"]}),
            "segments": len(found["segments"]),
        }
    }


def scenario_b2(client, clips) -> dict:
    with client.websocket_connect("/monitor?camera_id=dinner") as socket:
        Player(socket).play(clips["dinner"])
    found = report(session(client))
    return found | {
        "checks": {
            "segments": [
                [s["track_id"], s["from"], s["to"], s["ended_by"], s["seconds"]]
                for s in found["segments"]
            ]
        }
    }


def scenario_c2(client, clips, order) -> dict:
    named, seen = {}, []

    def name_left(time_ms, reply):
        followed = [t for t in reply.get("tracks", []) if t["observed"]]
        seen.append((time_ms, followed))
        if named or time_ms < 2000 or len(followed) != 2:
            return
        left = min(followed, key=_middle)
        if left["state"] == "confirmed":
            pat = add_person(client, "Pat")
            client.put(f"/monitor/segments/{left['segment_id']}/person", json={"person_id": pat})
            named.update(person=pat, who=_order_at(order, time_ms)[0], at=time_ms / 1000)

    with client.websocket_connect("/monitor?camera_id=dance") as socket:
        Player(socket).play(clips["dance"], on_frame=name_left)
    right, wrong, unscored = [], [], 0
    for time_ms, followed in seen:
        pat = [t for t in followed if t["identity"]["person_id"] == named.get("person")]
        if not pat:
            continue
        labelled = _order_at(order, time_ms)
        if labelled is None or len(followed) != 2:
            unscored += 1
            continue
        place = sorted(followed, key=_middle).index(pat[0])
        (right if labelled[place] == named["who"] else wrong).append(round(time_ms / 1000, 1))
    found = report(session(client))
    theirs = [s for s in found["segments"] if s["person_id"] == named.get("person")]
    return found | {
        "checks": {
            "named_at": named.get("at"),
            "named_frames_on_the_right_person": len(right),
            "named_frames_on_the_other_person": wrong,
            "named_frames_not_scorable": unscored,
            "named_segments": [[s["from"], s["to"], s["ended_by"]] for s in theirs],
            "other_segments": [
                [s["track_id"], s["from"], s["to"], s["status"], s["reliable"]]
                for s in found["segments"]
                if s["person_id"] != named.get("person")
            ],
        }
    }


def _middle(track: dict) -> float:
    return track["bbox"][0] + track["bbox"][2]


def _order_at(order: list, time_ms: int) -> list | None:
    return next((who for a, b, who in order if a <= time_ms / 1000 < b), None)


def scenario_c(client, clips) -> dict:
    named = {}

    def name_first(time_ms, reply):
        if not named and reply.get("tracks") and time_ms > 2000:
            first = min(reply["tracks"], key=lambda t: t["track_id"])
            if first["state"] == "confirmed":
                pat = add_person(client, "Pat")
                answer = client.put(
                    f"/monitor/segments/{first['segment_id']}/person", json={"person_id": pat}
                )
                named.update(person=pat, segment=first["segment_id"], status=answer.status_code)

    with client.websocket_connect("/monitor?camera_id=scenario") as socket:
        Player(socket).play(clips["crossing"], on_frame=name_first)
    found = report(session(client))
    pat = named.get("person")
    theirs = [s for s in found["segments"] if s["person_id"] == pat]
    return found | {
        "checks": {
            "named_live": named.get("status"),
            "segments_named_pat": len(theirs),
            "pat_on_one_track_only": len({s["track_id"] for s in theirs}) <= 1,
            "pat_never_twice_at_once": all(a is b or _apart(a, b) for a in theirs for b in theirs),
        }
    }


def scenario_d(client, clips) -> dict:
    """The same clip watched straight through, and with a pause and a lost camera while sitting."""
    clip = clips["sitting"]
    with client.websocket_connect("/monitor?camera_id=straight") as socket:
        Player(socket).play(clip)
    with client.websocket_connect("/monitor?camera_id=interrupted") as socket:
        player = Player(socket)
        player.play(clip, 0, 18)
        before = player.last
        paused = player.status("paused")
        player.shift += 10_000  # ten seconds pass while paused
        player.status("active")
        after = player.play(clip, 18, 18.5)
        player.play(clip, 18.5, 23)
        player.status("disconnected")
        player.shift += 5_000  # and five with the camera gone
        player.status("active")
        player.play(clip, 23)
    found = {}
    for session in client.get("/monitor/sessions").json():
        detail = client.get(f"/monitor/sessions/{session['id']}").json()
        found[session["camera_id"]] = report(detail)
    straight, interrupted = found["straight"], found["interrupted"]
    room = interrupted["room"]
    return found | {
        "checks": {
            "occupancy_while_paused": paused["occupancy"],
            "paused_seconds_recorded": round(sum(b - a for s, a, b in room if s == "paused"), 1),
            "unavailable_seconds_recorded": round(
                sum(b - a for s, a, b in room if s == "unavailable"), 1
            ),
            "posture_before_and_after_the_pause": [
                [
                    (t["track_id"], t["posture"]["state"], t["observed_seconds"])
                    for t in before["tracks"]
                ],
                [
                    (t["track_id"], t["posture"]["state"], t["observed_seconds"])
                    for t in after["tracks"]
                ],
            ],
            "sitting_seconds_straight": _sum(straight, "sitting"),
            "sitting_seconds_interrupted": _sum(interrupted, "sitting"),
            "observed_seconds_straight": _sum(straight),
            "observed_seconds_interrupted": _sum(interrupted),
            "labelled_seated_seconds": 16.94,
        }
    }


def _sum(found: dict, posture: str | None = None) -> float:
    return round(
        sum(v for s in found["segments"] for k, v in s["seconds"].items() if posture in (None, k)),
        1,
    )


def scenario_e(data: Path, clips) -> dict:
    with TestClient(create_app(data), base_url=HERE) as client:
        sam, alex = add_person(client, "Sam"), add_person(client, "Alex")
        with client.websocket_connect("/monitor?camera_id=scenario") as socket:
            Player(socket).play(clips["two"])
        found = session(client)
        segment = max(found["segments"], key=lambda s: sum(s["seconds"].values()))
        seconds = round(sum(segment["seconds"].values()), 1)
        steps = {}
        client.put(f"/monitor/segments/{segment['id']}/person", json={"person_id": sam})
        day = summary(client)
        steps["assigned_to_sam"] = [_observed(day, sam), _observed(day, alex)]
        client.put(f"/monitor/segments/{segment['id']}/person", json={"person_id": alex})
        day = summary(client)
        steps["corrected_to_alex"] = [_observed(day, sam), _observed(day, alex)]
    with TestClient(create_app(data), base_url=HERE) as client:  # the backend restarted
        day = summary(client)
        steps["after_restart"] = [_observed(day, sam), _observed(day, alex)]
        kinds = [e["kind"] for e in session(client)["events"]]
    return {
        "segment_seconds": seconds,
        "sam_and_alex_observed_seconds": steps,
        "identity_events": [k for k in kinds if k.startswith("identity_")],
        "checks": {
            "moved_to_alex": steps["corrected_to_alex"][0] == 0
            and abs(steps["corrected_to_alex"][1] - steps["assigned_to_sam"][0]) < 0.05,
            "kept_after_restart": steps["after_restart"] == steps["corrected_to_alex"],
        },
    }


def scenario_f(client, footage: Path) -> dict:
    shown, checks = {}, {}

    def watch(camera_id: str, clip) -> tuple[list, dict]:
        """What the page showed for each frame, and what was kept."""
        seen = []
        with client.websocket_connect(f"/monitor?camera_id={camera_id}") as socket:
            Player(socket).play(clip, on_frame=lambda t, reply: seen.append((t, reply)))
        sessions = client.get("/monitor/sessions").json()
        mine = next(s for s in sessions if s["camera_id"] == camera_id)
        shown[camera_id] = report(client.get(f"/monitor/sessions/{mine['id']}").json())
        return seen, shown[camera_id]

    for name, spans in SPANS.items():
        clip = frames(footage / GMDCSA24 / f"{name}.mp4")
        seen, _ = watch(name.replace("/", "-").replace(" ", ""), clip)
        for posture, start, end in spans:
            during = [r for t, r in seen if start * 1000 <= t < end * 1000]
            states = [t["posture"]["state"] for r in during for t in r["tracks"][:1]]
            checks[f"{posture}, {name}"] = {
                "share_right": round(states.count(posture) / len(during), 2),
                "shown": {state: states.count(state) for state in sorted(set(states))},
                "frames": len(during),
            }

    walking = frames(footage / GMDCSA24 / "Subject 1/ADL/08.mp4")
    pictures = [cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1) for _, jpeg in walking]
    empty = np.median(pictures, axis=0)
    noise = np.random.default_rng(0)

    def nobody() -> bytes:
        picture = np.clip(empty + noise.normal(0, 3, empty.shape), 0, 255).astype(np.uint8)
        return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    end = walking[-1][0] + 100
    away = [(end + i * 100, nobody()) for i in range(150)]
    back = [(end + 15_000 + t, jpeg) for t, jpeg in walking]
    _, kept = watch("leaves-and-returns", walking + away + back)
    checks["leaving, an empty room, and coming back"] = {
        "room": kept["room"],
        "segments": [[s["track_id"], s["from"], s["to"], s["ended_by"]] for s in kept["segments"]],
    }
    seen, kept = watch("nobody", [(i * 100, nobody()) for i in range(600)])
    checks["a minute of nobody"] = {
        "frames_with_someone": sum(bool(r["people"] or r.get("tracks")) for _, r in seen),
        "room": kept["room"],
    }
    hidden = [(t, nobody() if 2500 <= t < 4000 else jpeg) for t, jpeg in walking]
    _, kept = watch("hidden", hidden)
    checks["hidden for 1.5 s while walking"] = {
        "room": kept["room"],
        "segments": [[s["track_id"], s["from"], s["to"], s["ended_by"]] for s in kept["segments"]],
    }
    return shown | {"checks": checks}


def _apart(a: dict, b: dict) -> bool:
    """Two segments that don't overlap in time (an open one runs to the end)."""
    end = float("inf")
    return (a["to"] or end) <= b["from"] or (b["to"] or end) <= a["from"]


def _observed(day: dict, person_id: int) -> float:
    row = next((p for p in day["people"] if p["person_id"] == person_id), None)
    return round(row["observed_seconds"], 1) if row else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("footage", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default="a,a2,b,b2,c,c2,d,e,f")
    args = parser.parse_args()
    chosen = args.only.split(",")
    clips = {}
    if chosen != ["f"]:  # which reads its own
        clips = {name: frames(args.footage / path) for name, path in VIDEOS.items()}
    results = {}
    for name in chosen:
        with tempfile.TemporaryDirectory() as folder:
            if name == "e":
                results[name] = scenario_e(Path(folder), clips)
            elif name == "f":
                with TestClient(create_app(Path(folder)), base_url=HERE) as client:
                    results[name] = scenario_f(client, args.footage)
            elif name == "c2":
                labels = json.loads((args.footage / LABELS).read_text())["clips"]
                with TestClient(create_app(Path(folder)), base_url=HERE) as client:
                    results[name] = scenario_c2(client, clips, labels["mixkit_42262"]["order"])
            else:
                with TestClient(create_app(Path(folder)), base_url=HERE) as client:
                    results[name] = globals()[f"scenario_{name}"](client, clips)
        print(name, json.dumps(results[name]["checks"]), flush=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
