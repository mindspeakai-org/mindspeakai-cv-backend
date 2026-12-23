"""SQLite records, plus the folder of files for each clip.

Files live in data/clips/<person id>/<clip id>/, so deleting a person is deleting one folder.
"""

import fcntl
import json
import shutil
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

# The layout of the whole database, history's and household's tables included. Raise it when one
# changes in a way older versions of this program can't read. Databases from before it was kept
# say 0, and are upgraded where they are opened.
SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    consented_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
-- Measurements of a face, one row per image. The images themselves are not kept.
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL REFERENCES people (id) ON DELETE CASCADE,
    embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS activities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    kind TEXT NOT NULL CHECK (kind IN ('action', 'background'))
);
-- One sitting. Training must hold out whole sessions, or accuracy looks better than it is.
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL REFERENCES people (id) ON DELETE CASCADE,
    activity_id INTEGER NOT NULL REFERENCES activities (id),
    -- Set when they are deliberately copying someone. Used for testing, never for training.
    copying_id INTEGER REFERENCES people (id) ON DELETE CASCADE,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'processing'
        CHECK (status IN ('processing', 'ready', 'failed')),
    accepted INTEGER NOT NULL DEFAULT 0,
    quality TEXT,
    error TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    -- The part that shows the activity, in seconds. Without them, all of it does.
    starts REAL,
    ends REAL
);
-- Only used when hosted; see accounts.py. Without a person, they are the owner's.
CREATE TABLE IF NOT EXISTS links (
    digest TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('join', 'return', 'owner')),
    person_id INTEGER REFERENCES people (id) ON DELETE CASCADE,
    expires_at INTEGER NOT NULL,
    CHECK ((kind = 'return') = (person_id IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS logins (
    digest TEXT PRIMARY KEY,
    person_id INTEGER REFERENCES people (id) ON DELETE CASCADE,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS clips_session ON clips (session_id);
CREATE INDEX IF NOT EXISTS sessions_person ON sessions (person_id);
"""

# Columns that older databases were created without. Older programs do without them.
ADDED = (
    ("sessions", "copying_id", "INTEGER REFERENCES people (id) ON DELETE CASCADE"),
    ("clips", "starts", "REAL"),
    ("clips", "ends", "REAL"),
)

CLIP_QUERY = """
SELECT clips.*, sessions.person_id, sessions.activity_id,
       sessions.copying_id, people.name AS person, copied.name AS copying,
       activities.name AS activity, activities.kind
FROM clips
JOIN sessions ON sessions.id = clips.session_id
JOIN people ON people.id = sessions.person_id
LEFT JOIN people AS copied ON copied.id = sessions.copying_id
JOIN activities ON activities.id = sessions.activity_id
"""


@contextmanager
def exclusive(data_dir: Path) -> Iterator[None]:
    """Allow one server per data folder.

    Two would process the same clips, and one could keep using a model that the other deleted
    along with a person.
    """
    with (data_dir / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another backend is already using this data. Stop it first"
            ) from error
        yield


class Store:
    def __init__(self, data_dir: Path):
        self.clips_dir = data_dir / "clips"
        self.database = data_dir / "demo.sqlite3"
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        data_dir.chmod(0o700)
        with self.connect() as db:
            found = db.execute("PRAGMA user_version").fetchone()[0]
            if found > SCHEMA_VERSION:
                raise RuntimeError(
                    f"This data was saved by a newer version (database {found}, this version reads"
                    f" up to {SCHEMA_VERSION}). Update the program, or set DEMO_DATA_DIR to another"
                    " folder. Nothing was changed"
                )
            db.executescript(SCHEMA)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            for table, column, kind in ADDED:
                columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                if column not in columns:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            # Overwrite deleted rows so removed people don't linger in the file.
            db.execute("PRAGMA secure_delete = ON")
            with db:
                yield db
        finally:
            db.close()

    # People

    def people(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT *, id IN (SELECT person_id FROM faces) AS has_face"
                " FROM people ORDER BY name"
            )
            return [{**row, "has_face": bool(row["has_face"])} for row in rows]

    def add_person(self, name: str) -> dict:
        with self.connect() as db:
            row = db.execute("INSERT INTO people (name) VALUES (?) RETURNING *", (name,))
            return {**row.fetchone(), "has_face": False}

    def delete_person(self, person_id: int) -> bool:
        # Clips of others copying them go too: they are recordings of this person's style.
        copies = [clip for clip in self.clips() if clip["copying_id"] == person_id]
        # Row first: a clip being processed right now sees it is gone and cleans up after itself.
        with self.connect() as db:
            found = db.execute("DELETE FROM people WHERE id = ?", (person_id,)).rowcount > 0
        for folder in [self.clips_dir / str(person_id), *map(self.folder, copies)]:
            _remove(folder)
        return found

    # Links and logins

    def add_link(self, digest: str, kind: str, person_id: int | None, expires_at: int) -> None:
        """Raises sqlite3.IntegrityError if the person does not exist."""
        with self.connect() as db:
            db.execute("DELETE FROM links WHERE expires_at <= ?", (int(time.time()),))
            db.execute(
                "INSERT INTO links VALUES (?, ?, ?, ?)", (digest, kind, person_id, expires_at)
            )

    def use_link(self, link: str, name: str | None, login: str, expires_at: int) -> bool:
        """Trade a link for a login, adding the person if it is for someone new.

        False if the link doesn't work. If anything fails, the link still works afterwards.
        Raises ValueError if a name is needed, and sqlite3.IntegrityError if it is taken.
        """
        now = int(time.time())
        with self.connect() as db:
            found = db.execute(
                "DELETE FROM links WHERE digest = ? AND expires_at > ? RETURNING kind, person_id",
                (link, now),
            ).fetchall()
            if not found:
                return False
            person_id = found[0]["person_id"]
            if found[0]["kind"] == "join":
                if name is None:
                    raise ValueError("A name is needed")
                person_id = db.execute("INSERT INTO people (name) VALUES (?)", (name,)).lastrowid
            db.execute("DELETE FROM logins WHERE expires_at <= ?", (now,))
            db.execute("INSERT INTO logins VALUES (?, ?, ?)", (login, person_id, expires_at))
            return True

    def login(self, digest: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT person_id FROM logins WHERE digest = ? AND expires_at > ?",
                (digest, int(time.time())),
            ).fetchone()
            return dict(row) if row else None

    def delete_login(self, digest: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM logins WHERE digest = ?", (digest,))

    def revoke_owner(self) -> None:
        """Sign out every owner browser and cancel unused owner links."""
        with self.connect() as db:
            db.execute("DELETE FROM logins WHERE person_id IS NULL")
            db.execute("DELETE FROM links WHERE kind = 'owner'")

    # Faces

    def set_face(self, person_id: int, embeddings: np.ndarray, keep: int = 0) -> int:
        """Replace someone's face, but for the latest `keep` measurements. Returns how many now.

        Raises sqlite3.IntegrityError if they no longer exist.
        """
        with self.connect() as db:
            db.execute(
                "DELETE FROM faces WHERE person_id = ? AND rowid NOT IN"
                " (SELECT rowid FROM faces WHERE person_id = ? ORDER BY rowid DESC LIMIT ?)",
                (person_id, person_id, keep),
            )
            db.executemany(
                "INSERT INTO faces (person_id, embedding) VALUES (?, ?)",
                [(person_id, row.astype(np.float32).tobytes()) for row in embeddings],
            )
            rows = db.execute("SELECT COUNT(*) FROM faces WHERE person_id = ?", (person_id,))
            return rows.fetchone()[0]

    def delete_face(self, person_id: int) -> bool:
        with self.connect() as db:
            return db.execute("DELETE FROM faces WHERE person_id = ?", (person_id,)).rowcount > 0

    def faces(self) -> dict[int, np.ndarray]:
        """Everyone's face measurements, by person."""
        found: dict[int, list] = {}
        with self.connect() as db:
            for row in db.execute("SELECT person_id, embedding FROM faces"):
                vector = np.frombuffer(row["embedding"], np.float32)
                found.setdefault(row["person_id"], []).append(vector)
        return {person: np.array(rows) for person, rows in found.items()}

    # Activities

    def activities(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM activities ORDER BY name")]

    def add_activity(self, name: str, kind: str) -> dict:
        with self.connect() as db:
            row = db.execute(
                "INSERT INTO activities (name, kind) VALUES (?, ?) RETURNING *", (name, kind)
            )
            return dict(row.fetchone())

    def delete_activity(self, activity_id: int) -> bool:
        """Raises sqlite3.IntegrityError if clips still use it."""
        with self.connect() as db:
            db.execute(
                "DELETE FROM sessions WHERE activity_id = ?"
                " AND id NOT IN (SELECT session_id FROM clips)",
                (activity_id,),
            )
            return db.execute("DELETE FROM activities WHERE id = ?", (activity_id,)).rowcount > 0

    # Sessions

    def add_session(self, person_id: int, activity_id: int, copying_id: int | None = None) -> dict:
        with self.connect() as db:
            row = db.execute(
                "INSERT INTO sessions (person_id, activity_id, copying_id)"
                " VALUES (?, ?, ?) RETURNING *",
                (person_id, activity_id, copying_id),
            )
            return dict(row.fetchone())

    def session(self, session_id: int) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return dict(row) if row else None

    # Clips

    def add_clip(self, session_id: int) -> dict:
        with self.connect() as db:
            clip_id = db.execute(
                "INSERT INTO clips (session_id) VALUES (?)", (session_id,)
            ).lastrowid
        return self.clip(clip_id)

    def clips(self, session_id: int | None = None) -> list[dict]:
        where = "WHERE clips.session_id = ?" if session_id else ""
        with self.connect() as db:
            rows = db.execute(
                f"{CLIP_QUERY} {where} ORDER BY clips.id DESC", (session_id,) if session_id else ()
            )
            return [_clip(row) for row in rows]

    def clip(self, clip_id: int) -> dict | None:
        with self.connect() as db:
            row = db.execute(f"{CLIP_QUERY} WHERE clips.id = ?", (clip_id,)).fetchone()
            return _clip(row) if row else None

    def count_clips(self, person_id: int) -> int:
        with self.connect() as db:
            return db.execute(
                "SELECT COUNT(*) FROM clips JOIN sessions ON sessions.id = clips.session_id"
                " WHERE person_id = ?",
                (person_id,),
            ).fetchone()[0]

    def unprocessed(self) -> list[int]:
        with self.connect() as db:
            rows = db.execute("SELECT id FROM clips WHERE status = 'processing' ORDER BY id")
            return [row["id"] for row in rows]

    def finish_clip(self, clip_id: int, quality: dict) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE clips SET status = 'ready', quality = ?, accepted = ? WHERE id = ?",
                (json.dumps(quality), quality["ok"], clip_id),
            )

    def fail_clip(self, clip_id: int, error: str) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE clips SET status = 'failed', error = ? WHERE id = ?", (error, clip_id)
            )

    def set_accepted(self, clip_id: int, accepted: bool) -> None:
        with self.connect() as db:
            db.execute("UPDATE clips SET accepted = ? WHERE id = ?", (accepted, clip_id))

    def set_interval(self, clip_id: int, interval: tuple[float, float] | None) -> None:
        """Which part of a clip shows the activity, in seconds. None for all of it."""
        with self.connect() as db:
            db.execute(
                "UPDATE clips SET starts = ?, ends = ? WHERE id = ?",
                (*(interval or (None, None)), clip_id),
            )

    def delete_clip(self, clip: dict) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM clips WHERE id = ?", (clip["id"],))
        _remove(self.folder(clip))

    def folder(self, clip: dict) -> Path:
        return self.clips_dir / str(clip["person_id"]) / str(clip["id"])

    def accepted_clips(self) -> list[dict]:
        """Every accepted clip. Those with a copying_id are for testing, not training."""
        with self.connect() as db:
            rows = db.execute(
                f"{CLIP_QUERY} WHERE status = 'ready' AND accepted = 1 ORDER BY clips.id"
            )
            return [_clip(row) for row in rows]

    # Overview

    def summary(self) -> list[dict]:
        """Usable clips and the number of separate sessions, per person and activity."""
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT person_id, activity_id, COUNT(*) AS clips,
                       COUNT(DISTINCT session_id) AS sessions
                FROM clips JOIN sessions ON sessions.id = clips.session_id
                WHERE status = 'ready' AND accepted = 1 AND copying_id IS NULL
                GROUP BY person_id, activity_id
                """
            )
            return [dict(row) for row in rows]


def _clip(row: sqlite3.Row) -> dict:
    clip = dict(row)
    clip["accepted"] = bool(clip["accepted"])
    clip["quality"] = json.loads(clip["quality"]) if clip["quality"] else None
    starts, ends = clip.pop("starts"), clip.pop("ends")
    clip["interval"] = None if starts is None else [starts, ends]
    return clip


def _remove(folder: Path) -> None:
    """Delete a folder, and report it if the files could not be removed."""
    if folder.exists():
        shutil.rmtree(folder)
