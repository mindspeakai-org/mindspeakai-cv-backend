"""Whether this computer can run the prototype, and a report of how it is doing to send for help.

  python -m demo_api.diagnostics             # check, and say how to fix what's wrong
  python -m demo_api.diagnostics --download  # also fetch missing models

The report (GET /diagnostics, or the Setup check page) is made to be shared. It has versions,
settings, counts and timings only: no pictures, faces, body points, names, notes, room names,
dates of what anyone did, or folders. Error messages can quote any of those, so only where an
error happened and its type are kept.
"""

import argparse
import importlib.metadata
import logging
import os
import platform
import re
import sqlite3
import subprocess
import sys
import time
from collections import deque
from contextlib import closing
from pathlib import Path

import cv2
from cvpipeline import doctor
from cvpipeline.models import MODELS, model_path, models_dir
from cvpipeline.scenarios import SCENARIO_MAP

from . import config
from .store import SCHEMA_VERSION, Store

PACKAGES = ("demo-api", "cvpipeline", "fastapi", "uvicorn", "opencv-python-headless", "mediapipe",
            "numpy", "scikit-learn")  # fmt: skip
SETTINGS = ("MONITOR_DETECTOR", "MONITOR_DETECTOR_SCHEDULE", "CVPIPELINE_GLES", "CVPIPELINE_MODELS",
            "DEMO_DATA_DIR", "DEMO_ORIGINS")  # fmt: skip
ROOT = Path(__file__).parents[3]  # the repository holding backend, frontend and pipeline
# What two people at about 10 frames a second took on the project's laptop, rounded down.
CORES, MEMORY_GB, DISK_GB = 4, 4, 5

started = time.time()


class RecentErrors(logging.Handler):
    """The last warnings and errors, without what they say."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.found: deque[dict] = deque(maxlen=50)

    def emit(self, record: logging.LogRecord) -> None:
        self.found.append(
            {
                "seconds_after_start": round(record.created - started),
                "level": record.levelname,
                "where": f"{record.name}:{record.lineno}",
                "error": record.exc_info[0].__name__
                if record.exc_info and record.exc_info[0]
                else None,
            }
        )


errors = RecentErrors()


def machine() -> dict:
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        memory = None
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((x.split(":", 1)[1].strip() for x in lines if x.startswith("model name")), cpu)
    folder = config.DATA_DIR
    while not folder.exists():
        folder = folder.parent
    return {
        "system": f"{platform.system()} {platform.machine()}",
        "wsl": "microsoft" in platform.release().lower(),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "memory_gb": memory and round(memory, 1),
        "free_disk_gb": round(config.free_bytes(folder) / 2**30, 1),
        "opencv_threads": cv2.getNumThreads(),
        "load_average": [round(v, 2) for v in os.getloadavg()],
    }


def checks(download: bool = False) -> list[dict]:
    """What is needed, whether it's there, and how to fix it if not. `needed`: can't do without."""
    here = machine()
    found = [
        {
            "name": name,
            "ok": value is None or value >= least,
            "needed": False,
            "detail": f"{value} {unit}"
            + ("" if value is None or value >= least else f": {least} or more is recommended"),
        }
        for name, value, least, unit in (
            ("processor cores", here["cores"], CORES, "cores"),
            ("memory", here["memory_gb"], MEMORY_GB, "GB"),
            ("free disk", here["free_disk_gb"], DISK_GB, "GB"),
        )
    ]
    for name, ok, detail in doctor.checks(download):
        found.append({"name": name, "ok": ok, "needed": doctor.needed(name), "detail": detail})
    home = str(Path.home())
    return [{**c, "detail": c["detail"].replace(home, "~")} for c in found]


def versions() -> dict:
    found = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = None
    code = {}
    for name in (".", "backend", "frontend", "pipeline"):
        try:
            git = ["git", "-C", str(ROOT / name)]
            head = _output([*git, "rev-parse", "--short=12", "HEAD"])
            changed = _output([*git, "status", "--porcelain"])
        except (OSError, subprocess.SubprocessError):
            continue
        code["parent" if name == "." else name] = {
            "commit": head.strip(),
            "changed_files": len(changed.splitlines()),
        }
    return {"packages": found, "code": code}


def _output(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True, timeout=20).stdout


def database(store: Store) -> dict:
    with store.connect() as db:
        tables = [
            row["name"]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
                " AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        return {
            "schema_version": db.execute("PRAGMA user_version").fetchone()[0],
            "supported_schema_version": SCHEMA_VERSION,
            "sound": db.execute("PRAGMA quick_check").fetchone()[0] == "ok",
            "megabytes": round(store.database.stat().st_size / 2**20, 2),
            "rows": {t: db.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables},
        }


def monitoring(store: Store, status: dict) -> dict:
    with store.connect() as db:
        sessions = db.execute(
            """
            SELECT source, (COALESCE(ended_at, last_seen_at) - started_at) / 1000 AS seconds,
                   (SELECT COUNT(*) FROM monitor_segments WHERE session_id = s.id) AS segments,
                   (SELECT COUNT(*) FROM monitor_events WHERE session_id = s.id) AS events,
                   (SELECT COUNT(*) FROM monitor_room WHERE session_id = s.id
                    AND state IN ('paused', 'unavailable')) AS gaps
            FROM monitor_sessions s ORDER BY rowid DESC LIMIT 10
            """
        ).fetchall()
    now = status["watching"]
    return {
        "detector": status["detector"],
        "pose": status["human"]["pose"],
        "faces": status["human"]["faces"],
        "hands": status["human"]["hands"],
        "video": status["human"]["video"],
        "watching": now
        and {
            key: now[key]
            for key in ("source", "camera_status", "frames", "inference_ms", "processing_fps")
        }
        | {"followed": len(now["tracks"])},
        "recent_sessions": [dict(row) for row in sessions],
    }


def dataset(household) -> dict:
    found = household.coverage_report()
    keep = ("total_recordings", "participant_count", "room_count", "total_duration_s",
            "labelled_duration_s", "class_distribution", "lighting_counts", "split_counts",
            "split_unit", "leakage_ok", "training_ready", "evaluation_ready")  # fmt: skip
    return {key: found[key] for key in keep} | {
        "scenarios": {s["id"]: s["recorded_clips"] for s in found["scenarios"]},
        "models": [
            {
                key: version.get(key)
                for key in (
                    "version_id",
                    "active",
                    "builtin",
                    "selected_model",
                    "metrics",
                    "affected_by_deletion",
                )  # fmt: skip
            }
            | {"gates_passed": version["gates"]["passed"]}
            for version in household.registry.list_versions()
        ],
        "evaluations": [_without_free_text(found) for found in household.evaluations()],
    }


def report(store: Store, monitor, household) -> dict:
    status = monitor.status()
    return {
        "report": "mindspeakai-diagnostics-1",
        "contains": "Versions, settings, counts and timings. No pictures, faces, body points,"
        " names, notes, room names or folders.",
        "running_seconds": round(time.time() - started),
        "machine": machine(),
        "checks": [{**check, "detail": _without_folders(check["detail"])} for check in checks()],
        "versions": versions(),
        # Whether each setting was changed; not its value, which can be a folder or an address
        "settings_changed": [name for name in SETTINGS if name in os.environ],
        "models": {
            name: MODELS[name][1][:12]
            for name in (*doctor.NEEDED, *doctor.OPTIONAL)
            if model_path(name).exists()
        },
        "database": database(store),
        "monitoring": monitoring(store, status),
        "dataset": dataset(household),
        "errors": list(errors.found),
    }


def _without_folders(text: str) -> str:
    """A library's error can name a file, and folders often name people."""
    known = (config.DATA_DIR, models_dir(), ROOT, Path.home())
    for folder in sorted({str(folder) for folder in known}, key=len, reverse=True):
        text = text.replace(folder, "(folder)")
    return re.sub(r"(?<![\w.:/)])(?:~|/)[\w.-]+/\S*", "(folder)", text)


def _without_free_text(evaluation: dict) -> dict:
    """Scenarios are ours, but someone's own dataset can say anything there."""
    models = {
        name: {**scores, "by_scenario": {
            scenario: score for scenario, score in scores.get("by_scenario", {}).items()
            if scenario in SCENARIO_MAP
        }}
        for name, scores in evaluation["models"].items()
    }  # fmt: skip
    return {**evaluation, "models": models}


def _saved_data(path: Path) -> list[dict]:
    """Whether the data saved so far can be read. It may be in use, and nothing here changes it,
    but SQLite may put right what a killed program left half saved, which it must to read it."""
    if not path.exists():
        return []
    try:
        address = f"{path.resolve().as_uri()}?mode=rw"
        with closing(sqlite3.connect(address, uri=True, timeout=10)) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            sound = db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    except sqlite3.Error as error:
        if error.sqlite_errorcode & 0xFF not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            detail = f"{path} can't be opened ({error}). Check that nothing else is using it"
            return [{"name": "saved data", "ok": False, "needed": True, "detail": detail}]
        version, sound = 0, False
    detail = "sound"
    if not sound:
        detail = f"damaged: put back a copy of {path}, or move it away to start afresh"
    elif version > SCHEMA_VERSION:
        detail = f"saved by a newer version of this program ({version}): update the program"
    fine = sound and version <= SCHEMA_VERSION
    return [{"name": "saved data", "ok": fine, "needed": True, "detail": detail}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true", help="fetch missing models")
    found = checks(parser.parse_args().download)
    found += _saved_data(config.DATA_DIR / "demo.sqlite3")
    for check in found:
        mark = "ok" if check["ok"] else "PROBLEM" if check["needed"] else "note"
        print(f"  {mark:8} {check['name']:28} {check['detail']}")
    sys.exit(0 if all(c["ok"] or not c["needed"] for c in found) else 1)


if __name__ == "__main__":
    main()
