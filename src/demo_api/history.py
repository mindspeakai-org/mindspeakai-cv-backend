"""Monitoring history: who was in view, in what posture, and doing what, from when to when.

What `cvpipeline.room` reports is kept here as it comes: sessions, segments (a stretch of one
tracked person, with who they are), posture intervals, what they did with the things around them
(actions), the room's state, and events. Totals are always worked out from the intervals, so a
correction to who someone was changes every total that depends on it. An action belongs to its
segment too: it is always of whoever that segment is now known to be, and goes when it does.
Pictures, faces and body points are never kept.

Times are milliseconds in the frames' own clock: since the epoch for a camera, the place in the
video for a recorded video. Recorded videos are kept apart (`source`) and never count towards a
household's days. Everything is deleted RETENTION_DAYS after it was last written, when its
session is deleted, or, for a person, when they are deleted.
"""

import json
import time
import uuid
from collections import Counter
from dataclasses import asdict
from datetime import date, datetime, timedelta
from statistics import median
from zoneinfo import ZoneInfo

from cvpipeline.posture import POSTURES
from cvpipeline.room import (
    ASSIGNED,
    CLEARED,
    MANUAL,
    ROOM_STATES,
    Action,
    Event,
    Interval,
    RoomInterval,
    Segment,
)

from .store import Store
from .visits import LEFT, Visit, visits

RETENTION_DAYS = 30
FOREVER = 2**62  # ms: the end of something still going on
GAPS = ("paused", "unavailable")
MAX_EVENTS = MAX_ACTIONS = 500
MAX_MOVEMENTS = 20  # arrivals and departures told, the latest
MAX_REMEMBERED = 50  # sessions told of in someone's memory; totals count them all

SCHEMA = """
-- One monitoring connection: one camera or video, from its first frame to its last.
CREATE TABLE IF NOT EXISTS monitor_sessions (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('camera', 'video')),
    started_at INTEGER NOT NULL,
    last_seen_at INTEGER NOT NULL,
    ended_at INTEGER,
    saved_at INTEGER NOT NULL -- ms since the epoch on this computer, for retention
);
-- A stretch of one tracked person believed to be one person throughout.
CREATE TABLE IF NOT EXISTS monitor_segments (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES monitor_sessions (id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL,
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    reliable INTEGER NOT NULL,
    person_id INTEGER REFERENCES people (id) ON DELETE CASCADE,
    source TEXT CHECK (source IN ('face', 'manual')),
    status TEXT NOT NULL,
    ended_by TEXT,
    CHECK (ended_at IS NULL OR ended_at >= started_at)
);
CREATE TABLE IF NOT EXISTS monitor_postures (
    id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL REFERENCES monitor_segments (id) ON DELETE CASCADE,
    posture TEXT NOT NULL,
    started_at INTEGER NOT NULL,
    ended_at INTEGER NOT NULL,
    CHECK (ended_at >= started_at)
);
-- Something someone did, such as drinking, beside their posture and not instead of it. `object`
-- is the number a thing had in that session only ("bottle_01"). `signs` lists what it was
-- recognised by, and `quality` how much of that was seen: neither is a probability.
CREATE TABLE IF NOT EXISTS monitor_actions (
    id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL REFERENCES monitor_segments (id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    object TEXT,
    category TEXT,
    hand TEXT CHECK (hand IN ('left', 'right', 'both')),
    started_at INTEGER NOT NULL,
    ended_at INTEGER NOT NULL,
    quality TEXT NOT NULL,
    signs TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL,
    CHECK (ended_at >= started_at)
);
CREATE TABLE IF NOT EXISTS monitor_room (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES monitor_sessions (id) ON DELETE CASCADE,
    state TEXT NOT NULL,
    started_at INTEGER NOT NULL,
    ended_at INTEGER NOT NULL,
    CHECK (ended_at >= started_at)
);
CREATE TABLE IF NOT EXISTS monitor_events (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES monitor_sessions (id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    at INTEGER NOT NULL,
    track_id INTEGER,
    segment_id TEXT REFERENCES monitor_segments (id) ON DELETE CASCADE,
    person_id INTEGER REFERENCES people (id) ON DELETE CASCADE,
    previous_person_id INTEGER REFERENCES people (id) ON DELETE SET NULL,
    detail TEXT NOT NULL DEFAULT '{}'
);
-- Experimental: where a camera's doorway is, as fractions of the picture.
CREATE TABLE IF NOT EXISTS monitor_doorways (
    camera_id TEXT PRIMARY KEY,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    CHECK (0 <= x1 AND x1 < x2 AND x2 <= 1 AND 0 <= y1 AND y1 < y2 AND y2 <= 1)
);
CREATE INDEX IF NOT EXISTS monitor_segments_session ON monitor_segments (session_id);
CREATE INDEX IF NOT EXISTS monitor_segments_person ON monitor_segments (person_id);
CREATE INDEX IF NOT EXISTS monitor_postures_segment ON monitor_postures (segment_id);
CREATE INDEX IF NOT EXISTS monitor_actions_segment ON monitor_actions (segment_id);
CREATE INDEX IF NOT EXISTS monitor_postures_time ON monitor_postures (started_at);
CREATE INDEX IF NOT EXISTS monitor_room_session ON monitor_room (session_id);
CREATE INDEX IF NOT EXISTS monitor_events_session ON monitor_events (session_id, at);
CREATE INDEX IF NOT EXISTS monitor_events_segment ON monitor_events (segment_id);
"""

SEGMENT_QUERY = """
SELECT monitor_segments.*, people.name
FROM monitor_segments LEFT JOIN people ON people.id = monitor_segments.person_id
"""


class Conflict(Exception):
    """The change would make one person two people at once. The message says so."""


class PersonNotFound(Exception):
    """Nobody has that id, or not any more."""


class History:
    def __init__(self, store: Store):
        self.store = store
        self.writes = self.records = self.failures = 0
        with store.connect() as db:
            db.executescript(SCHEMA)

    def start(self) -> None:
        """Once this backend alone has the data: tidy what an earlier one left."""
        self.recover()
        self.expire()

    # Saving

    def save(self, session: dict, records: list, last_ms: int, ended: bool = False) -> None:
        """Keep a session's latest records, all or none. Storing a record twice changes nothing.

        `session` has the session's id, camera_id, source and started_at.
        """
        with self.store.connect() as db:
            db.execute(
                """
                INSERT INTO monitor_sessions
                    (id, camera_id, source, started_at, last_seen_at, ended_at, saved_at)
                VALUES (:id, :camera_id, :source, :started_at, :last, :ended, :now)
                ON CONFLICT (id) DO UPDATE SET
                    last_seen_at = MAX(last_seen_at, excluded.last_seen_at),
                    ended_at = COALESCE(excluded.ended_at, ended_at),
                    saved_at = excluded.saved_at
                """,
                {**session, "last": last_ms, "ended": last_ms if ended else None, "now": _now()},
            )
            for record in records:
                _write(db, record)
        self.writes += 1
        self.records += len(records)

    def recover(self) -> None:
        """End what a stopped backend left going on, at the last moment it saved."""
        with self.store.connect() as db:
            db.execute(
                """
                UPDATE monitor_segments SET ended_by = 'interrupted', ended_at = MAX(started_at,
                    COALESCE((SELECT MAX(ended_at) FROM monitor_postures
                              WHERE segment_id = monitor_segments.id), started_at))
                WHERE ended_at IS NULL
                """
            )
            db.execute("UPDATE monitor_sessions SET ended_at = last_seen_at WHERE ended_at IS NULL")

    def expire(self) -> int:
        """Delete sessions last written more than RETENTION_DAYS ago."""
        cutoff = _now() - RETENTION_DAYS * 86_400_000
        with self.store.connect() as db:
            return db.execute("DELETE FROM monitor_sessions WHERE saved_at < ?", (cutoff,)).rowcount

    # Reading

    def sessions(self, source: str | None = None, limit: int = 50) -> list[dict]:
        where = "WHERE source = ?" if source else ""
        with self.store.connect() as db:
            rows = db.execute(
                f"SELECT * FROM monitor_sessions {where} ORDER BY saved_at DESC, started_at DESC"
                " LIMIT ?",
                (source, limit) if source else (limit,),
            )
            return [_session(row) for row in rows]

    def session(self, session_id: str) -> dict | None:
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM monitor_sessions WHERE id = ?", (session_id,))
            found = row.fetchone()
            if found is None:
                return None
            segments = db.execute(
                f"{SEGMENT_QUERY} WHERE session_id = ? ORDER BY started_at, track_id",
                (session_id,),
            ).fetchall()
            seconds = _seconds(db, "segments.session_id = ?", (session_id,))
            events = db.execute(
                f"""
                SELECT * FROM (
                    SELECT {EVENT_COLUMNS} FROM monitor_events AS events {EVENT_JOINS}
                    WHERE events.session_id = ? ORDER BY events.at DESC, events.rowid DESC
                    LIMIT ?
                ) ORDER BY at, rowid
                """,
                (session_id, MAX_EVENTS),
            ).fetchall()
            actions = db.execute(
                """
                SELECT * FROM (
                    SELECT actions.*, segments.track_id, segments.person_id, people.name
                    FROM monitor_actions AS actions
                    JOIN monitor_segments AS segments ON segments.id = actions.segment_id
                    LEFT JOIN people ON people.id = segments.person_id
                    WHERE segments.session_id = ? ORDER BY actions.started_at DESC LIMIT ?
                ) ORDER BY started_at
                """,
                (session_id, MAX_ACTIONS),
            ).fetchall()
            room = db.execute(
                "SELECT state, started_at, ended_at FROM monitor_room WHERE session_id = ?"
                " ORDER BY started_at",
                (session_id,),
            ).fetchall()
        return {
            "session": _session(found),
            "segments": [_segment(row, seconds.get(row["id"], {})) for row in segments],
            "actions": [dict(row) | {"signs": json.loads(row["signs"])} for row in actions],
            "events": [_event(row) for row in events],
            "room": [dict(row) for row in room],
        }

    def segment(self, segment_id: str) -> dict | None:
        with self.store.connect() as db:
            row = db.execute(f"{SEGMENT_QUERY} WHERE monitor_segments.id = ?", (segment_id,))
            found = row.fetchone()
            if found is None:
                return None
            seconds = _seconds(db, "segments.id = ?", (segment_id,))
            return _segment(found, seconds.get(segment_id, {}))

    def names(self, person_ids: set[int]) -> dict[int, str]:
        if not person_ids:
            return {}
        marks = ",".join("?" * len(person_ids))
        with self.store.connect() as db:
            rows = db.execute(f"SELECT id, name FROM people WHERE id IN ({marks})", [*person_ids])
            return {row["id"]: row["name"] for row in rows}

    # Changing who someone was

    def check_free(
        self, segment_id: str, person_id: int, until: int | None = None, ignore: set = frozenset()
    ) -> None:
        """Raise Conflict if someone else on that camera was this person during the segment.

        `until` stands for the end of a segment still going on; `ignore` lists segments whose
        person is about to change anyway.
        """
        with self.store.connect() as db:
            segment = db.execute(
                "SELECT monitor_segments.*, camera_id, monitor_sessions.source AS kind"
                " FROM monitor_segments"
                " JOIN monitor_sessions ON monitor_sessions.id = session_id"
                " WHERE monitor_segments.id = ?",
                (segment_id,),
            ).fetchone()
            if segment is None:
                raise LookupError(segment_id)
            end = segment["ended_at"] if segment["ended_at"] is not None else until or FOREVER
            # A video's times are places in it, so only one play of it is comparable with itself.
            if segment["kind"] == "video":
                same, place = "session_id = ?", segment["session_id"]
            else:
                same, place = (
                    "camera_id = ? AND monitor_sessions.source = 'camera'",
                    segment["camera_id"],
                )
            clash = db.execute(
                f"""
                SELECT monitor_segments.id FROM monitor_segments JOIN monitor_sessions
                    ON monitor_sessions.id = session_id
                WHERE person_id = ? AND {same} AND monitor_segments.id != ?
                  AND monitor_segments.started_at < ?
                  -- still going on: until the end of its session, if that has ended
                  AND COALESCE(monitor_segments.ended_at, monitor_sessions.ended_at, ?) > ?
                """,
                (person_id, place, segment_id, end, FOREVER, segment["started_at"]),
            ).fetchall()
        if any(row["id"] not in ignore for row in clash):
            raise Conflict("That person was already someone else in view at the same time")

    def assign(self, segment_id: str, person_id: int | None) -> dict | None:
        """The owner says who an ended segment was, or (None) that it was nobody in particular.

        None if there is no such segment. Raises Conflict as `check_free` does.
        """
        if person_id is not None:
            try:
                self.check_free(segment_id, person_id)
            except LookupError:
                return None
        with self.store.connect() as db:
            before = db.execute(
                "SELECT session_id, track_id, person_id FROM monitor_segments WHERE id = ?",
                (segment_id,),
            ).fetchone()
            if before is None:
                return None
            db.execute(
                "UPDATE monitor_segments SET person_id = ?, source = ?, status = ? WHERE id = ?",
                (person_id, MANUAL, ASSIGNED if person_id is not None else CLEARED, segment_id),
            )
            if person_id is None:
                kind = "identity_cleared"
            else:
                kind = "identity_assigned" if before["person_id"] is None else "identity_corrected"
            event = Event(
                _id(),
                before["session_id"],
                kind,
                _now(),
                before["track_id"],
                segment_id,
                person_id,
                before["person_id"],
                {"later": True},  # made afterwards, so timed by when it was made
            )
            _write(db, event)
        return self.segment(segment_id)

    # Deleting

    def delete_session(self, session_id: str) -> bool:
        with self.store.connect() as db:
            return (
                db.execute("DELETE FROM monitor_sessions WHERE id = ?", (session_id,)).rowcount > 0
            )

    def delete_all(self, keep: set[str] = frozenset()) -> int:
        """Delete every session but those in `keep`, being watched now."""
        marks = ", ".join("?" * len(keep))
        with self.store.connect() as db:
            return db.execute(
                f"DELETE FROM monitor_sessions WHERE id NOT IN ({marks})", tuple(keep)
            ).rowcount

    # Days

    def summary(self, day: date, zone: ZoneInfo, live: dict | None = None) -> dict:
        """Each person's postures and the room's coverage during one local day.

        Only cameras count, never recorded videos. `live` has what is still going on in the
        session being watched, which is saved only now and then: {"postures": [(Interval,
        person_id)], "room": RoomInterval}, for a camera.
        """
        start = _ms(datetime.combine(day, datetime.min.time(), zone))
        end = _ms(datetime.combine(day + timedelta(days=1), datetime.min.time(), zone))
        with self.store.connect() as db:
            postures = db.execute(
                """
                SELECT postures.id, posture, postures.started_at, postures.ended_at, person_id
                FROM monitor_postures AS postures
                JOIN monitor_segments AS segments ON segments.id = postures.segment_id
                JOIN monitor_sessions AS sessions ON sessions.id = segments.session_id
                WHERE sessions.source = 'camera'
                  AND postures.started_at < ? AND postures.ended_at > ?
                """,
                (end, start),
            ).fetchall()
            room = db.execute(
                """
                SELECT room.id, state, room.started_at, room.ended_at
                FROM monitor_room AS room
                JOIN monitor_sessions AS sessions ON sessions.id = room.session_id
                WHERE sessions.source = 'camera' AND room.started_at < ? AND room.ended_at > ?
                """,
                (end, start),
            ).fetchall()
        intervals = {row["id"]: dict(row) for row in postures}
        states = {row["id"]: dict(row) for row in room}
        if live:
            for interval, person_id in live.get("postures", []):
                intervals[interval.id] = {**asdict(interval), "person_id": person_id}
            if live.get("room") is not None:
                states[live["room"].id] = asdict(live["room"])

        people: dict[int | None, dict] = {}
        for row in intervals.values():
            seconds = _overlap(row, start, end)
            if seconds <= 0:
                continue
            totals = people.setdefault(
                row["person_id"], {posture: 0.0 for posture in POSTURES} | {"observed": 0.0}
            )
            totals[row["posture"]] += seconds
            totals["observed"] += seconds
        names = self.names({person for person in people if person is not None})
        room_seconds = {state: 0.0 for state in ROOM_STATES}
        gaps = 0
        for row in states.values():
            seconds = _overlap(row, start, end)
            if seconds > 0:
                room_seconds[row["state"]] += seconds
                gaps += row["state"] in GAPS
        covered = sum(v for state, v in room_seconds.items() if state not in GAPS)
        return {
            "date": day.isoformat(),
            "timezone": zone.key,
            "people": [
                {
                    "person_id": person,
                    "name": names.get(person) if person is not None else None,
                    "seconds": {p: round(totals[p], 1) for p in POSTURES},
                    "observed_seconds": round(totals["observed"], 1),
                }
                for person, totals in sorted(
                    people.items(), key=lambda item: (item[0] is None, names.get(item[0], ""))
                )
                if person is None or person in names
            ],
            "room": {f"{state}_seconds": round(v, 1) for state, v in room_seconds.items()}
            | {"covered_seconds": round(covered, 1), "gaps": gaps},
        }

    # People

    def presence(self, session_id: str, until: int) -> dict:
        """Who has been in view during a session, and who came and went, up to `until`."""
        with self.store.connect() as db:
            found = _visits(db, session_id, until)
        names = self.names({visit.person_id for visit in found})
        latest = {visit.person_id: visit for visit in found}  # they are in order of arrival
        moves = []
        for visit in found:
            who = {"person_id": visit.person_id, "name": names.get(visit.person_id)}
            arrived = {"at": visit.arrived, "at_start": visit.at_start}
            moves.append({"kind": "arrived", **who, **arrived})
            if visit.ended == LEFT:
                moves.append({"kind": "left", **who, "at": visit.last_seen, "at_start": False})
        return {
            "session_id": session_id,
            "at": until,
            "people": [
                {
                    "name": names.get(person_id),
                    "visits": sum(v.person_id == person_id for v in found),
                    **_visit(visit),
                }
                for person_id, visit in latest.items()
            ],
            "movements": sorted(moves, key=lambda move: move["at"])[-MAX_MOVEMENTS:],
        }

    def memory(self, person_id: int, source: str, live: dict | None = None) -> dict | None:
        """What is remembered of someone, from cameras or from recorded videos.

        None if there is no such person. `live` has what is still going on, as for `summary`,
        with its session and the time of its latest frame.
        """
        name = self.names({person_id}).get(person_id)
        if name is None:
            return None
        with self.store.connect() as db:
            sessions = db.execute(
                """
                SELECT * FROM monitor_sessions WHERE source = ? AND id IN
                    (SELECT session_id FROM monitor_segments WHERE person_id = ?)
                ORDER BY saved_at DESC, started_at DESC
                """,
                (source, person_id),
            ).fetchall()
            rows = db.execute(
                """
                SELECT postures.*, segments.session_id FROM monitor_postures AS postures
                JOIN monitor_segments AS segments ON segments.id = postures.segment_id
                JOIN monitor_sessions AS sessions ON sessions.id = segments.session_id
                WHERE segments.person_id = ? AND sessions.source = ?
                """,
                (person_id, source),
            ).fetchall()
            intervals = {row["id"]: dict(row) for row in rows}
            actions = db.execute(
                """
                SELECT actions.kind, actions.category, actions.hand, actions.started_at,
                    actions.ended_at, segments.session_id
                FROM monitor_actions AS actions
                JOIN monitor_segments AS segments ON segments.id = actions.segment_id
                JOIN monitor_sessions AS sessions ON sessions.id = segments.session_id
                WHERE segments.person_id = ? AND sessions.source = ?
                """,
                (person_id, source),
            ).fetchall()
            if live:
                for interval, who in live["postures"]:
                    if who == person_id:
                        intervals[interval.id] = asdict(interval) | {"session_id": live["session"]}
            told = []
            for row in sessions:
                going_on = live is not None and row["id"] == live["session"]
                until = live["at"] if going_on else row["last_seen_at"]
                mine = [v for v in _visits(db, row["id"], until) if v.person_id == person_id]
                seconds = _totals(i for i in intervals.values() if i["session_id"] == row["id"])
                told.append(
                    {
                        **_session(row),
                        "watched_at": row["saved_at"],  # a video's own times say nothing of when
                        "visits": [_visit(visit) for visit in mine],
                        **seconds,
                    }
                )
        seen = [visit for session in told for visit in session["visits"]]
        return {
            "person_id": person_id,
            "name": name,
            "source": source,
            "kept_days": RETENTION_DAYS,
            # Times in different videos can't be put in order
            "first_seen": min((v["arrived"] for v in seen), default=None)
            if source == "camera"
            else None,
            "last_seen": max((v["last_seen"] for v in seen), default=None)
            if source == "camera"
            else None,
            "visits": len(seen),
            **_totals(intervals.values()),
            "actions": _done(actions, source),
            "sessions": told[:MAX_REMEMBERED],
        }

    # Doorways (experimental)

    def doorway(self, camera_id: str) -> tuple | None:
        with self.store.connect() as db:
            row = db.execute(
                "SELECT x1, y1, x2, y2 FROM monitor_doorways WHERE camera_id = ?", (camera_id,)
            ).fetchone()
        return tuple(row) if row else None

    def set_doorway(self, camera_id: str, box: tuple | None) -> None:
        with self.store.connect() as db:
            if box is None:
                db.execute("DELETE FROM monitor_doorways WHERE camera_id = ?", (camera_id,))
            else:
                db.execute(
                    "INSERT OR REPLACE INTO monitor_doorways VALUES (?, ?, ?, ?, ?)",
                    (camera_id, *box),
                )


EVENT_COLUMNS = """
events.*, events.rowid AS rowid, named.name AS name, previous.name AS previous_name,
segments.person_id AS segment_person_id, segment_people.name AS segment_name
"""
EVENT_JOINS = """
LEFT JOIN people AS named ON named.id = events.person_id
LEFT JOIN people AS previous ON previous.id = events.previous_person_id
LEFT JOIN monitor_segments AS segments ON segments.id = events.segment_id
LEFT JOIN people AS segment_people ON segment_people.id = segments.person_id
"""


def _write(db, record) -> None:
    if isinstance(record, Segment):
        db.execute(
            """
            INSERT INTO monitor_segments VALUES
                (:id, :session_id, :track_id, :started_at, :ended_at, :reliable, :person_id,
                 :source, :status, :ended_by)
            ON CONFLICT (id) DO UPDATE SET
                ended_at = excluded.ended_at, reliable = excluded.reliable,
                person_id = excluded.person_id, source = excluded.source,
                status = excluded.status, ended_by = excluded.ended_by
            """,
            asdict(record),
        )
    elif isinstance(record, Interval):
        db.execute(
            """
            INSERT INTO monitor_postures VALUES
                (:id, :segment_id, :posture, :started_at, :ended_at)
            ON CONFLICT (id) DO UPDATE SET ended_at = excluded.ended_at
            """,
            asdict(record),
        )
    elif isinstance(record, Action):
        db.execute(
            """
            INSERT INTO monitor_actions VALUES
                (:id, :segment_id, :kind, :object, :category, :hand, :started_at, :ended_at,
                 :quality, :signs, :source)
            -- It may have become clearer what it is: from what, or that they eat and don't drink
            ON CONFLICT (id) DO UPDATE SET
                kind = excluded.kind, object = excluded.object, category = excluded.category,
                hand = excluded.hand, started_at = excluded.started_at,
                ended_at = excluded.ended_at, quality = excluded.quality,
                signs = excluded.signs, source = excluded.source
            """,
            {**asdict(record), "signs": json.dumps(record.signs)},
        )
    elif isinstance(record, RoomInterval):
        db.execute(
            """
            INSERT INTO monitor_room VALUES (:id, :session_id, :state, :started_at, :ended_at)
            ON CONFLICT (id) DO UPDATE SET ended_at = excluded.ended_at
            """,
            asdict(record),
        )
    elif isinstance(record, Event):
        db.execute(
            """
            INSERT OR IGNORE INTO monitor_events
                (id, session_id, kind, at, track_id, segment_id, person_id,
                 previous_person_id, detail)
            VALUES (:id, :session_id, :kind, :at, :track_id, :segment_id, :person_id,
                    :previous_person_id, :detail)
            """,
            {**asdict(record), "detail": json.dumps(record.detail)},
        )
    else:
        raise TypeError(f"Not a monitoring record: {type(record).__name__}")


def _seconds(db, where: str, values: tuple) -> dict[str, dict[str, float]]:
    found: dict[str, dict[str, float]] = {}
    rows = db.execute(
        f"""
        SELECT segment_id, posture, SUM(postures.ended_at - postures.started_at) AS ms
        FROM monitor_postures AS postures
        JOIN monitor_segments AS segments ON segments.id = postures.segment_id
        WHERE {where} GROUP BY segment_id, posture
        """,
        values,
    )
    for row in rows:
        found.setdefault(row["segment_id"], {})[row["posture"]] = round(row["ms"] / 1000, 1)
    return found


def _visits(db, session_id: str, until: int) -> list[Visit]:
    began = db.execute("SELECT started_at FROM monitor_sessions WHERE id = ?", (session_id,))
    found = began.fetchone()
    if found is None:  # nothing of it has been saved yet
        return []
    rows = db.execute(
        "SELECT id, started_at, ended_at, person_id, status, ended_by FROM monitor_segments"
        " WHERE session_id = ?",
        (session_id,),
    )
    return visits([dict(row) for row in rows], found["started_at"], until)


def _visit(visit: Visit) -> dict:
    return asdict(visit) | {"seconds": visit.seconds}


def _totals(intervals) -> dict:
    """Seconds in each posture, and altogether."""
    seconds = {posture: 0.0 for posture in POSTURES}
    for row in intervals:
        seconds[row["posture"]] += (row["ended_at"] - row["started_at"]) / 1000
    return {
        "seconds": {posture: round(value, 1) for posture, value in seconds.items()},
        "observed_seconds": round(sum(seconds.values()), 1),
    }


def _done(actions, source: str) -> list[dict]:
    """What somebody did, by what it was and the kind of thing it was done with, the most often
    first: how many times, for how long, and how they usually go about it. That is worked out from
    the actions as they are kept, so it changes when who somebody was is corrected."""
    kinds: dict[tuple, list] = {}
    for row in actions:
        kinds.setdefault((row["kind"], row["category"]), []).append(row)
    found = []
    for (kind, category), rows in kinds.items():
        seconds = [(row["ended_at"] - row["started_at"]) / 1000 for row in rows]
        hands = Counter(row["hand"] for row in rows if row["hand"])
        [(hand, with_it)] = hands.most_common(1) or [(None, 0)]
        found.append(
            {
                "kind": kind,
                "category": category,
                "times": len(rows),
                "seconds": round(sum(seconds), 1),
                "usual_seconds": round(median(seconds), 1),
                # The hand it was mostly done with, of the times a hand was told
                "hand": hand,
                "hand_times": with_it,
                "hand_known": sum(hands.values()),
                "sessions": len({row["session_id"] for row in rows}),
                # Times in different videos can't be put in order
                "last": max(row["ended_at"] for row in rows) if source == "camera" else None,
            }
        )
    return sorted(found, key=lambda done: (-done["times"], -done["seconds"], done["kind"]))


def _session(row) -> dict:
    session = dict(row)
    session.pop("saved_at")
    return session


def _segment(row, seconds: dict) -> dict:
    segment = dict(row)
    segment["reliable"] = bool(segment["reliable"])
    segment["seconds"] = seconds
    return segment


def _event(row) -> dict:
    event = dict(row)
    event.pop("rowid", None)
    event["detail"] = json.loads(event["detail"])
    # An event about a segment is about whoever that segment is now known to be.
    segment_person, segment_name = event.pop("segment_person_id"), event.pop("segment_name")
    if event["person_id"] is None and not event["kind"].startswith("identity"):
        event["person_id"], event["name"] = segment_person, segment_name
    return event


def _overlap(row: dict, start: int, end: int) -> float:
    return max(0, min(row["ended_at"], end) - max(row["started_at"], start)) / 1000


def _ms(moment: datetime) -> int:
    return round(moment.timestamp() * 1000)


def _now() -> int:
    return round(time.time() * 1000)


def _id() -> str:
    return uuid.uuid4().hex
