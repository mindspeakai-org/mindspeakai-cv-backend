"""Watch recorded footage through a running backend for a long time, as the Monitor page does.

  uv run python scripts/monitor_soak.py VIDEO --minutes 30 --pid SERVER_PID --data DATA_DIR

Start the backend first with its own data folder, never the household's, and give its process
id (uvicorn's own, not that of a `uv run` around it):

  DEMO_DATA_DIR=/tmp/soak .venv/bin/uvicorn demo_api.app:create_app --factory --port 8000 &

It sends the video in a loop as a camera would (640-pixel JPEGs, one in flight, at most 15 a
second, times from the clock), pauses for PAUSE seconds every PAUSE_EVERY seconds, and every 30
seconds samples the server's memory and CPU. At the end it checks the history the backend kept:
no posture interval overlaps another of the same track or a pause, every interval lies inside its
segment, and today's totals add up. It prints a JSON report.
"""

import argparse
import asyncio
import json
import os
import sqlite3
import statistics
import struct
import time
import urllib.request
from pathlib import Path

import cv2
import websockets

MAX_RATE = 15
LONGEST = 640
PAUSE_EVERY, PAUSE = 300, 10  # seconds


def jpegs(video: Path):
    """The video's frames as the page sends them, again and again."""
    while True:
        capture = cv2.VideoCapture(str(video))
        while True:
            ok, image = capture.read()
            if not ok:
                break
            scale = min(1, LONGEST / max(image.shape[:2]))
            size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
            small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            yield cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        capture.release()


def sample(pid: int) -> dict:
    with open(f"/proc/{pid}/statm") as statm:
        rss = int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    with open(f"/proc/{pid}/stat") as stat:
        fields = stat.read().rsplit(")", 1)[1].split()
    ticks = int(fields[11]) + int(fields[12])  # user and system time
    return {"at": time.monotonic(), "rss_mb": rss, "cpu_s": ticks / os.sysconf("SC_CLK_TCK")}


async def watch(args) -> dict:
    frames = jpegs(args.video)
    trips, inference, people, tracks = [], [], [], []
    samples = [sample(args.pid)]
    ended = time.monotonic() + args.minutes * 60
    next_pause = time.monotonic() + PAUSE_EVERY
    next_sample = time.monotonic() + 30
    pauses = 0
    async with websockets.connect(f"{args.url}/monitor?camera_id=soak", max_size=2**22) as socket:
        while time.monotonic() < ended:
            if time.monotonic() >= next_pause:
                await socket.send(json.dumps({"camera_status": "paused"}))
                await socket.recv()
                await asyncio.sleep(PAUSE)
                await socket.send(json.dumps({"camera_status": "active"}))
                await socket.recv()
                pauses += 1
                next_pause = time.monotonic() + PAUSE_EVERY
            sent = time.monotonic()
            stamp = time.time() * 1000
            await socket.send(struct.pack("<d", stamp) + next(frames))
            reply = json.loads(await socket.recv())
            trips.append((time.monotonic() - sent) * 1000)
            inference.append(reply["metrics"]["inference_ms"])
            people.append(len(reply["people"]))
            tracks.append(len(reply.get("tracks", [])))  # none while the models first load
            if time.monotonic() >= next_sample:
                samples.append(sample(args.pid))
                next_sample += 30
            await asyncio.sleep(max(0, 1 / MAX_RATE - (time.monotonic() - sent)))
    samples.append(sample(args.pid))
    pairs = zip(samples, samples[1:], strict=False)
    windows = [(b["cpu_s"] - a["cpu_s"]) / (b["at"] - a["at"]) for a, b in pairs]
    watched = args.minutes * 60 - pauses * PAUSE
    return {
        "frames": len(trips),
        "frames_a_second": round(len(trips) / watched, 1),
        "pauses": pauses,
        "round_trip_ms": _spread(trips),
        "inference_ms": _spread(inference),
        "people_detected": dict(sorted(_count(people).items())),
        "people_followed": dict(sorted(_count(tracks).items())),
        "server_rss_mb": [round(s["rss_mb"], 1) for s in samples],
        "server_cpu_cores": _spread(windows) if windows else None,
    }


def check_history(data: Path, url: str) -> dict:
    """What must hold of the kept history, whatever happened."""
    db = sqlite3.connect(f"file:{data / 'demo.sqlite3'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    postures = db.execute(
        "SELECT p.*, s.track_id, s.session_id, s.started_at AS s_start, s.ended_at AS s_end"
        " FROM monitor_postures p JOIN monitor_segments s ON s.id = p.segment_id"
        " ORDER BY s.session_id, s.track_id, p.started_at"
    ).fetchall()
    gaps = db.execute(
        "SELECT session_id, started_at, ended_at FROM monitor_room"
        " WHERE state IN ('paused', 'unavailable')"
    ).fetchall()
    found = {"intervals": len(postures), "gaps": len(gaps)}
    overlaps = outside = during_gaps = 0
    last: dict = {}
    for row in postures:
        key = (row["session_id"], row["track_id"])
        if key in last and row["started_at"] < last[key]:
            overlaps += 1
        last[key] = max(last.get(key, 0), row["ended_at"])
        if row["started_at"] < row["s_start"] or (
            row["s_end"] is not None and row["ended_at"] > row["s_end"]
        ):
            outside += 1
        during_gaps += any(
            g["session_id"] == row["session_id"]
            and row["started_at"] < g["ended_at"]
            and row["ended_at"] > g["started_at"]
            for g in gaps
        )
    found |= {
        "overlapping_intervals": overlaps,
        "intervals_outside_their_segment": outside,
        "intervals_during_pauses": during_gaps,
        "events": db.execute("SELECT COUNT(*) FROM monitor_events").fetchone()[0],
        "segments": db.execute("SELECT COUNT(*) FROM monitor_segments").fetchone()[0],
        "database_mb": round((data / "demo.sqlite3").stat().st_size / 2**20, 2),
    }
    with urllib.request.urlopen(f"{url.replace('ws', 'http', 1)}/monitor/summary?tz=UTC") as reply:
        summary = json.load(reply)
    found["summary_room"] = summary["room"]
    found["summary_people"] = summary["people"]
    return found


def _spread(values) -> dict:
    ordered = sorted(values)
    return {
        "median": round(statistics.median(ordered), 1),
        "mean": round(statistics.fmean(ordered), 1),
        "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 1),
        "max": round(ordered[-1], 1),
    }


def _count(values) -> dict:
    found: dict[int, int] = {}
    for value in values:
        found[value] = found.get(value, 0) + 1
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--pid", type=int, required=True, help="the backend's process id")
    parser.add_argument("--data", type=Path, required=True, help="the backend's data folder")
    parser.add_argument("--url", default="ws://127.0.0.1:8000")
    args = parser.parse_args()
    started = os.getloadavg()
    report = asyncio.run(watch(args))
    report["load_at_start"] = [round(v, 1) for v in started]
    report["load_at_end"] = [round(v, 1) for v in os.getloadavg()]
    time.sleep(1)  # the session ends and is saved when the connection closes
    report["history"] = check_history(args.data, args.url)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
