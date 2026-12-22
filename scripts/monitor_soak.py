"""Watch recorded footage through a running backend for a long time, as the Monitor page does.

  uv run python scripts/monitor_soak.py VIDEO --minutes 60 --pid SERVER_PID --data DATA_DIR \\
      --log SERVER_LOG --out soak.json

Start the backend first with its own data folder, never the household's, and give its process
id (uvicorn's own, not that of a `uv run` around it):

  DEMO_DATA_DIR=/tmp/soak .venv/bin/uvicorn demo_api.app:create_app --factory --port 8000 &

It stands in for a camera and the page: the video plays in a loop in real time, the page looks at
most MAX_RATE times a second, sends the picture of that moment (1280-pixel JPEG) and waits for the
answer, so a moment that passes meanwhile is never analysed: a dropped frame. Every BREAK_EVERY
seconds the camera is paused, or lost, by turns, for BREAK seconds. Halfway the page is closed and
opened again, which begins a new session. Every 30 seconds it samples the server's memory, CPU
and database, and writes the report so far.

At the end it checks the history the backend kept: no posture interval overlaps another of the
same track or a break, every interval lies inside its segment, and the day's totals are what the
intervals add up to. As every loop shows the same people, tracking that wears out would show as
loops needing more tracks as time goes on.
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
from collections import Counter
from pathlib import Path

import cv2
import websockets
from cvpipeline.device import video_images

MAX_RATE = 15  # looks a second, as the page
LONGEST = 1280
BREAK_EVERY, BREAK = 300, 10  # seconds
SAMPLE_EVERY = 30
SETTLED = 300  # seconds before memory growth is measured: models load and caches fill first


def jpegs(video: Path) -> list[bytes]:
    """The video at MAX_RATE, as the page would send each moment of it."""
    found = []
    for _, image in video_images(video, MAX_RATE):
        scale = min(1, LONGEST / max(image.shape[:2]))
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        found.append(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
    return found


def sample(pid: int, data: Path) -> dict:
    with open(f"/proc/{pid}/statm") as statm:
        rss = int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    with open(f"/proc/{pid}/stat") as stat:
        fields = stat.read().rsplit(")", 1)[1].split()
    ticks = int(fields[11]) + int(fields[12])  # user and system time
    kept = sum(file.stat().st_size for file in data.glob("demo.sqlite3*"))
    return {
        "at": time.monotonic(),
        "rss_mb": rss,
        "cpu_s": ticks / os.sysconf("SC_CLK_TCK"),
        "threads": int(fields[17]),
        "database_mb": kept / 2**20,
        "load": os.getloadavg()[0],
    }


class Soak:
    """What was seen so far."""

    def __init__(self, args):
        self.args = args
        self.clip = jpegs(args.video)
        self.loop = len(self.clip) / MAX_RATE  # seconds
        self.began = time.monotonic()
        self.samples = [sample(args.pid, args.data)]
        self.trips, self.server, self.people = [], [], []
        self.due = self.dropped = self.detector_runs = 0
        self.lost_from_view = 0  # frames with someone detected and nobody followed
        self.breaks = {"paused": 0, "disconnected": 0}
        self.sessions = 0
        self.watched = 0.0
        self.tracks: dict[int, set] = {}  # by loop of the video: who was followed
        self.errors: list[str] = []

    async def watch(self, until: float) -> None:
        """One page open until then."""
        url = f"{self.args.url}/monitor?camera_id=soak"
        async with websockets.connect(url, max_size=2**22) as socket:
            self.sessions += 1
            next_break = time.monotonic() + BREAK_EVERY
            last_look = None
            while (now := time.monotonic()) < until:
                if now >= next_break:
                    await self._break(socket)
                    next_break, last_look = time.monotonic() + BREAK_EVERY, None
                    continue
                look = int((now - self.began) * MAX_RATE)  # moments since the start
                if look == last_look:
                    await asyncio.sleep((look + 1) / MAX_RATE - (now - self.began))
                    continue
                if last_look is not None:
                    self.due += look - last_look
                    self.dropped += look - last_look - 1
                    self.watched += (look - last_look) / MAX_RATE
                last_look = look
                stamp = struct.pack("<d", time.time() * 1000)
                await socket.send(stamp + self.clip[look % len(self.clip)])
                self._answer(json.loads(await socket.recv()), now, look // len(self.clip))
                if now - self.samples[-1]["at"] >= SAMPLE_EVERY:
                    self.samples.append(sample(self.args.pid, self.args.data))
                    self.args.out.write_text(json.dumps(self.report(), indent=2) + "\n")

    def _answer(self, reply: dict, sent: float, loop: int) -> None:
        if reply.get("type") != "observation":
            self.errors.append(f"answered with {reply.get('type')}: {str(reply)[:200]}")
            return
        metrics = reply["metrics"]
        self.trips.append((time.monotonic() - sent) * 1000)
        self.server.append(metrics["inference_ms"])
        self.detector_runs += metrics["detector_ran"]
        self.people.append(len(reply["people"]))
        tracks = [t for t in reply.get("tracks", []) if t["observed"]]
        self.lost_from_view += bool(reply["people"]) and not tracks
        self.tracks.setdefault(loop, set()).update((self.sessions, t["track_id"]) for t in tracks)

    async def _break(self, socket) -> None:
        kind = min(self.breaks, key=self.breaks.get)
        for status in (kind, "active"):
            await socket.send(json.dumps({"camera_status": status}))
            answer = json.loads(await socket.recv())
            if answer.get("camera_status") != status:
                self.errors.append(f"said {status}, answered {str(answer)[:200]}")
            if status == kind:
                await asyncio.sleep(BREAK)
        self.breaks[kind] += 1

    def report(self) -> dict:
        samples = self.samples
        pairs = list(zip(samples, samples[1:], strict=False))
        cores = [(b["cpu_s"] - a["cpu_s"]) / (b["at"] - a["at"]) for a, b in pairs]
        settled = [s for s in samples if s["at"] - self.began >= SETTLED]
        loops = [len(found) for _, found in sorted(self.tracks.items())]
        hours = (samples[-1]["at"] - samples[0]["at"]) / 3600
        return {
            "minutes": round((time.monotonic() - self.began) / 60, 1),
            "video_seconds": round(self.loop, 1),
            "pages_opened": self.sessions,
            "camera_breaks": self.breaks,
            "frames_analysed": len(self.trips),
            "frames_a_second": _round(len(self.trips) / self.watched) if self.watched else None,
            "frames_due": self.due,
            "frames_dropped": self.dropped,
            "share_dropped": round(self.dropped / self.due, 3) if self.due else None,
            "round_trip_ms": _spread(self.trips),
            "detection_ms": _spread(self.server),
            "detector_runs": self.detector_runs,
            "detector_runs_a_second": _round(self.detector_runs / self.watched)
            if self.watched
            else None,
            "people_detected": dict(sorted(Counter(self.people).items())),
            "frames_with_someone_detected_and_nobody_followed": self.lost_from_view,
            "tracks_in_each_loop": loops,
            "cpu_cores": _spread(cores),
            "cpu_share_of_machine": round(statistics.fmean(cores) / os.cpu_count(), 3)
            if cores
            else None,
            "rss_mb": [round(s["rss_mb"]) for s in samples],
            "rss_growth_mb_an_hour": _slope(settled, "rss_mb"),
            "threads": sorted({s["threads"] for s in samples}),
            "database_mb": [round(s["database_mb"], 2) for s in samples],
            "database_growth_mb_an_hour": round(
                (samples[-1]["database_mb"] - samples[0]["database_mb"]) / hours, 2
            )
            if hours
            else None,
            "load_average": [round(s["load"], 1) for s in samples],
            "errors": self.errors,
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
    kept = db.execute(
        "SELECT SUM(p.ended_at - p.started_at) / 1000.0 FROM monitor_postures p"
        " JOIN monitor_segments s ON s.id = p.segment_id"
    ).fetchone()[0]
    days = {
        time.strftime("%Y-%m-%d", time.gmtime(row["started_at"] / 1000)) for row in postures
    } | {time.strftime("%Y-%m-%d", time.gmtime(row["ended_at"] / 1000)) for row in postures}
    told = 0.0
    for day in sorted(days):
        address = f"{url.replace('ws', 'http', 1)}/monitor/summary?tz=UTC&date={day}"
        with urllib.request.urlopen(address) as reply:
            told += sum(person["observed_seconds"] for person in json.load(reply)["people"])
    found["observed_seconds_kept"] = round(kept or 0, 1)
    found["observed_seconds_in_the_daily_totals"] = round(told, 1)
    found["open_segments"] = db.execute(
        "SELECT COUNT(*) FROM monitor_segments WHERE ended_at IS NULL"
    ).fetchone()[0]
    found["integrity"] = db.execute("PRAGMA integrity_check").fetchone()[0]
    return found


def _round(value: float) -> float:
    return round(value, 2)


def _slope(samples: list[dict], name: str) -> float | None:
    """Growth an hour, by a straight line through the samples."""
    if len(samples) < 3:
        return None
    line = statistics.linear_regression(
        [s["at"] / 3600 for s in samples], [s[name] for s in samples]
    )
    return round(line.slope, 1)


def _spread(values) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)

    def at(share: float) -> float:
        return round(ordered[int(share * (len(ordered) - 1))], 1)

    return {
        "mean": round(statistics.fmean(ordered), 1),
        "p50": at(0.5),
        "p95": at(0.95),
        "p99": at(0.99),
        "max": at(1),
    }


def problems_in(log: Path) -> list[str]:
    """Errors the server logged."""
    signs = ("ERROR", "CRITICAL", "Traceback", "Exception")
    lines = log.read_text(errors="replace").splitlines()
    return [line[:300] for line in lines if any(sign in line for sign in signs)][:50]


async def run(args) -> dict:
    soak = Soak(args)
    half = soak.began + args.minutes * 30
    await soak.watch(half)
    await soak.watch(soak.began + args.minutes * 60)
    soak.samples.append(sample(args.pid, args.data))
    return soak.report()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--pid", type=int, required=True, help="the backend's process id")
    parser.add_argument("--data", type=Path, required=True, help="the backend's data folder")
    parser.add_argument("--log", type=Path, help="the backend's output, searched for errors")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default="ws://127.0.0.1:8000")
    args = parser.parse_args()
    report = asyncio.run(run(args))
    time.sleep(1)  # the session ends and is saved when the connection closes
    report["history"] = check_history(args.data, args.url)
    if args.log:
        report["server_errors"] = problems_in(args.log)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
