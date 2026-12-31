"""Room zones, exclusion masks, persistent object memory, and grounded timeline queries.

Follows the same privacy rules as `history.py`:
- No raw frames, clothes, or stranger face embeddings are ever stored.
- Camera memory (`source='camera'`) and test-video memory (`source='video'`) stay strictly apart.
- Owner corrections (`owner_confirmed = 1`) are never overwritten by automatic detections.
- Everything is local in the existing SQLite database, with 30-day retention for auto-discovered
  objects (owner-confirmed items and room zones stay until deleted).
"""

import json
import re
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone

from cvpipeline.zones import ZONE_KINDS, Zone, validate_polygon, zones_for_box

from .store import Store

RETENTION_DAYS = 30
MAX_OBJECTS_PER_CAMERA = 100
REUSE_IOU = 0.35

SCHEMA = """
CREATE TABLE IF NOT EXISTS room_zones (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('zone', 'mask', 'doorway')),
    polygon_json TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS room_zones_camera ON room_zones (camera_id);

CREATE TABLE IF NOT EXISTS object_memory (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('camera', 'video')),
    label TEXT NOT NULL,
    vlm_label TEXT,
    zone_id TEXT REFERENCES room_zones (id) ON DELETE SET NULL,
    zone_name TEXT,
    last_bbox_json TEXT NOT NULL,
    first_seen_at INTEGER NOT NULL,
    last_seen_at INTEGER NOT NULL,
    saved_at INTEGER NOT NULL,
    seen_count INTEGER NOT NULL DEFAULT 1,
    owner_confirmed INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS object_memory_lookup ON object_memory (camera_id, source, last_seen_at);
"""

KNOWN_OBJECTS = (
    "cell phone",
    "phone",
    "bottle",
    "cup",
    "mug",
    "wine glass",
    "glass",
    "book",
    "laptop",
    "mouse",
    "keyboard",
    "remote",
    "clock",
    "backpack",
    "handbag",
    "bag",
    "chair",
    "couch",
    "sofa",
    "bed",
    "dining table",
    "table",
    "tv",
    "refrigerator",
    "bowl",
    "spoon",
    "fork",
    "knife",
    "glasses",
    "pen",
    "keys",
    "wallet",
)

OBJECT_SYNONYMS = {
    "phone": "cell phone",
    "mug": "cup",
    "glass": "wine glass",
    "bag": "backpack",
    "sofa": "couch",
    "table": "dining table",
}


def _now_ms() -> int:
    return round(time.time() * 1000)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-6)


class MemoryStore:
    """SQLite storage for room zones, exclusion masks, and persistent object memory."""

    def __init__(self, store: Store):
        self.store = store
        with store.connect() as db:
            db.executescript(SCHEMA)

    def expire(self) -> int:
        cutoff = _now_ms() - RETENTION_DAYS * 86_400_000
        with self.store.connect() as db:
            cursor = db.execute(
                "DELETE FROM object_memory WHERE owner_confirmed = 0 AND saved_at < ?",
                (cutoff,),
            )
            return cursor.rowcount

    # Zones & exclusion masks

    def list_zones(self, camera_id: str | None = None) -> list[dict]:
        with self.store.connect() as db:
            if camera_id is None:
                rows = db.execute("SELECT * FROM room_zones ORDER BY created_at ASC").fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM room_zones WHERE camera_id = ? ORDER BY created_at ASC",
                    (camera_id,),
                ).fetchall()
        return [_zone_row(r) for r in rows]

    def zone_objects(self, camera_id: str) -> tuple[Zone, ...]:
        return tuple(
            Zone(z["id"], z["name"], z["kind"], tuple(tuple(p) for p in z["polygon"]))
            for z in self.list_zones(camera_id)
        )

    def add_zone(
        self, camera_id: str, name: str, kind: str, polygon: Sequence[Sequence[float]]
    ) -> dict:
        if kind not in ZONE_KINDS:
            raise ValueError(f"Unknown zone kind {kind!r}")
        pts = validate_polygon(polygon)
        clean_name = name.strip()[:48]
        if not clean_name:
            raise ValueError("Zone name is required")
        zone_id = uuid.uuid4().hex
        now = _now_ms()
        with self.store.connect() as db:
            db.execute(
                """
                INSERT INTO room_zones (id, camera_id, name, kind, polygon_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (zone_id, camera_id, clean_name, kind, json.dumps([list(p) for p in pts]), now),
            )
        return {
            "id": zone_id,
            "camera_id": camera_id,
            "name": clean_name,
            "kind": kind,
            "polygon": [list(p) for p in pts],
            "created_at": now,
        }

    def delete_zone(self, zone_id: str) -> bool:
        with self.store.connect() as db:
            return db.execute("DELETE FROM room_zones WHERE id = ?", (zone_id,)).rowcount > 0

    # Object memory

    def record_objects(
        self,
        camera_id: str,
        source: str,
        items: Sequence[dict],
        frame_size: tuple[int, int],
        at_ms: int,
        zones: Sequence[Zone] = (),
        vlm_verdicts: dict[str, dict] | None = None,
        session_id: str | None = None,
    ) -> None:
        """Upsert observed objects into `object_memory` with their current room zone.

        Clips boxes to the frame and reuses an existing row for the same `(session_id, obj_id)`
        or same `(label, zone)` / overlapping box, so carrying one book across a room updates one
        memory entry instead of creating duplicates.
        """
        if not items or source not in ("camera", "video"):
            return
        fw, fh = frame_size
        vlm_verdicts = vlm_verdicts or {}
        zone_by_name = {z.name: z.id for z in zones if z.kind != "mask"}
        now = _now_ms()
        with self.store.connect() as db:
            existing = [
                _memory_row(r)
                for r in db.execute(
                    "SELECT * FROM object_memory WHERE camera_id = ? AND source = ?",
                    (camera_id, source),
                ).fetchall()
            ]
            for item in items:
                label = str(item.get("label") or item.get("category") or "").strip().lower()
                raw_bbox = item.get("bbox")
                if not label or label in ("unknown object", "unknown", "object") or not raw_bbox or len(raw_bbox) != 4:
                    continue
                bbox = _clip_bbox(raw_bbox, fw, fh)
                if bbox is None:
                    continue
                matched_zones = zones_for_box(bbox, frame_size, zones, label=label)
                zone_name = matched_zones[0] if matched_zones else None
                zone_id = zone_by_name.get(zone_name) if zone_name else None
                obj_id = str(item.get("id") or "")
                session_tag = f"sid:{session_id}:{obj_id}" if session_id and obj_id else ""
                track_key = f"obj:{obj_id}" if obj_id else ""
                vlm_info = vlm_verdicts.get(track_key) or item.get("vlm")
                vlm_label = (
                    str(vlm_info.get("label")).strip().lower()
                    if isinstance(vlm_info, dict) and vlm_info.get("label")
                    else None
                )
                match = _find_match(existing, label, zone_id, bbox, session_tag)
                if match is not None:
                    new_note = match["note"] or session_tag
                    db.execute(
                        """
                        UPDATE object_memory
                        SET last_bbox_json = ?,
                            last_seen_at = MAX(last_seen_at, ?),
                            saved_at = ?,
                            seen_count = seen_count + 1,
                            zone_id = COALESCE(?, zone_id),
                            zone_name = COALESCE(?, zone_name),
                            vlm_label = COALESCE(?, vlm_label),
                            note = ?
                        WHERE id = ?
                        """,
                        (
                            json.dumps(bbox),
                            at_ms,
                            now,
                            zone_id,
                            zone_name,
                            vlm_label,
                            new_note,
                            match["id"],
                        ),
                    )
                    match["last_bbox"] = bbox
                    match["last_seen_at"] = max(match["last_seen_at"], at_ms)
                    match["seen_count"] += 1
                    match["note"] = new_note
                    if zone_id is not None:
                        match["zone_id"] = zone_id
                        match["zone_name"] = zone_name
                else:
                    mem_id = uuid.uuid4().hex
                    row = {
                        "id": mem_id,
                        "camera_id": camera_id,
                        "source": source,
                        "label": label,
                        "vlm_label": vlm_label,
                        "zone_id": zone_id,
                        "zone_name": zone_name,
                        "last_bbox": bbox,
                        "first_seen_at": at_ms,
                        "last_seen_at": at_ms,
                        "saved_at": now,
                        "seen_count": 1,
                        "owner_confirmed": False,
                        "note": session_tag,
                    }
                    db.execute(
                        """
                        INSERT INTO object_memory (
                            id, camera_id, source, label, vlm_label, zone_id, zone_name,
                            last_bbox_json, first_seen_at, last_seen_at, saved_at,
                            seen_count, owner_confirmed, note
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                        """,
                        (
                            mem_id,
                            camera_id,
                            source,
                            label,
                            vlm_label,
                            zone_id,
                            zone_name,
                            json.dumps(bbox),
                            at_ms,
                            at_ms,
                            now,
                            1,
                            session_tag,
                        ),
                    )
                    existing.append(row)
            # Keep memory bounded per camera & source (never drop owner-confirmed items)
            db.execute(
                """
                DELETE FROM object_memory
                WHERE camera_id = ? AND source = ? AND owner_confirmed = 0
                  AND id NOT IN (
                      SELECT id FROM object_memory
                      WHERE camera_id = ? AND source = ?
                      ORDER BY owner_confirmed DESC, last_seen_at DESC
                      LIMIT ?
                  )
                """,
                (camera_id, source, camera_id, source, MAX_OBJECTS_PER_CAMERA),
            )

    def list_objects(
        self,
        camera_id: str | None = None,
        source: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        clauses, params = [], []
        if camera_id is not None:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.store.connect() as db:
            rows = db.execute(
                f"""
                SELECT * FROM object_memory {where}
                ORDER BY owner_confirmed DESC, last_seen_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [_memory_row(r) for r in rows]

    def update_object(
        self,
        object_id: str,
        label: str | None = None,
        owner_confirmed: bool | None = None,
        note: str | None = None,
    ) -> dict | None:
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM object_memory WHERE id = ?", (object_id,)).fetchone()
            if row is None:
                return None
            new_label = label.strip().lower()[:48] if label is not None else row["label"]
            new_confirmed = (
                int(owner_confirmed) if owner_confirmed is not None else row["owner_confirmed"]
            )
            new_note = note.strip()[:200] if note is not None else row["note"]
            db.execute(
                """
                UPDATE object_memory
                SET label = ?, owner_confirmed = ?, note = ?, saved_at = ?
                WHERE id = ?
                """,
                (new_label, new_confirmed, new_note, _now_ms(), object_id),
            )
            updated = db.execute("SELECT * FROM object_memory WHERE id = ?", (object_id,)).fetchone()
        return _memory_row(updated)

    def delete_object(self, object_id: str) -> bool:
        with self.store.connect() as db:
            return db.execute("DELETE FROM object_memory WHERE id = ?", (object_id,)).rowcount > 0

    def delete_all_objects(self, source: str | None = None) -> int:
        with self.store.connect() as db:
            if source is None:
                return db.execute("DELETE FROM object_memory").rowcount
            return db.execute("DELETE FROM object_memory WHERE source = ?", (source,)).rowcount

    # Timekeeper-style grounded query API

    def query(
        self,
        question: str,
        camera_id: str | None = None,
        source: str = "camera",
        hours: int = 24,
        summarize: Callable[[str, dict], str] | None = None,
    ) -> dict:
        """Answer a natural-language question using strictly grounded SQLite facts."""
        q = question.strip().lower()
        cutoff_ms = _now_ms() - max(1, hours) * 3_600_000
        objects = self.list_objects(camera_id=camera_id, source=source, limit=50)
        zones = self.list_zones(camera_id=camera_id)

        facts: dict = {"source": source, "hours": hours, "zones": [z["name"] for z in zones if z["kind"] != "mask"]}
        intent = "summary"
        answer = ""

        target_obj = _extract_object_term(q)
        if ("where" in q or "find" in q or "last saw" in q or "left my" in q) and target_obj:
            intent = "object_location"
            aliases = {target_obj, OBJECT_SYNONYMS.get(target_obj, target_obj)}
            matches = [
                o
                for o in objects
                if o["label"] in aliases
                or (o["vlm_label"] and o["vlm_label"] in aliases)
                or any(a in o["label"] for a in aliases)
            ]
            facts["target_object"] = target_obj
            facts["matches"] = [
                {
                    "label": o["label"],
                    "vlm_label": o["vlm_label"],
                    "zone": o["zone_name"] or "unassigned area",
                    "seen_count": o["seen_count"],
                    "owner_confirmed": o["owner_confirmed"],
                    "last_seen_at": o["last_seen_at"],
                }
                for o in matches[:5]
            ]
            if matches:
                top = matches[0]
                where = top["zone_name"] or "an unzoned part of the view"
                confirmed = " (confirmed by owner)" if top["owner_confirmed"] else ""
                vlm_note = (
                    f" [VLM thought: {top['vlm_label']}]"
                    if top["vlm_label"] and top["vlm_label"] != top["label"]
                    else ""
                )
                answer = (
                    f"Last saw {top['label']}{confirmed} in {where} "
                    f"({top['seen_count']} sightings){vlm_note}."
                )
            else:
                answer = f"No {target_obj} recorded in {source} memory."
        else:
            timeline = _recent_timeline(self.store, camera_id, source, cutoff_ms)
            facts["recent_sessions"] = timeline["sessions"]
            facts["people_seen"] = timeline["people"]
            facts["posture_seconds"] = timeline["posture_seconds"]
            facts["actions"] = timeline["actions"]
            facts["remembered_objects"] = [
                {
                    "label": o["label"],
                    "vlm_label": o["vlm_label"],
                    "zone": o["zone_name"],
                    "seen_count": o["seen_count"],
                    "owner_confirmed": o["owner_confirmed"],
                }
                for o in objects[:10]
            ]
            if "who" in q or "visit" in q or "arriv" in q:
                intent = "people"
                if timeline["people"]:
                    answer = f"People seen ({source}): {', '.join(timeline['people'])}."
                else:
                    answer = f"No named people seen in {source} history for that window."
            elif any(w in q for w in ("did", "action", "drink", "eat", "comb", "phone", "hold")):
                intent = "actions"
                if timeline["actions"]:
                    parts = [
                        f"{a['person'] or 'someone'}: {a['kind']}"
                        + (f" ({a['category']})" if a["category"] else "")
                        + f" x{a['count']}"
                        for a in timeline["actions"][:6]
                    ]
                    answer = "Recorded actions: " + "; ".join(parts) + "."
                else:
                    answer = f"No actions recorded in {source} history for that window."
            elif any(w in q for w in ("sit", "stand", "walk", "lie", "lying", "posture", "long")):
                intent = "postures"
                if timeline["posture_seconds"]:
                    parts = [
                        f"{k} {_fmt_dur(v)}" for k, v in timeline["posture_seconds"].items() if v > 0
                    ]
                    answer = "Posture totals: " + ", ".join(parts) + "."
                else:
                    answer = f"No posture intervals recorded in {source} history for that window."
            else:
                intent = "summary"
                parts = []
                if timeline["people"]:
                    parts.append(f"people: {', '.join(timeline['people'])}")
                if timeline["actions"]:
                    parts.append(f"{sum(a['count'] for a in timeline['actions'])} actions")
                if objects:
                    top_labels = ", ".join(dict.fromkeys(o["label"] for o in objects[:5]))
                    parts.append(f"remembered objects: {top_labels}")
                if zones:
                    parts.append(f"{len([z for z in zones if z['kind'] != 'mask'])} zones")
                answer = (
                    f"Summary ({source}): " + "; ".join(parts) + "."
                    if parts
                    else f"No {source} memory recorded yet."
                )

        used_llm = False
        if summarize is not None:
            try:
                generated = summarize(question, facts).strip()
                if generated:
                    answer = generated
                    used_llm = True
            except Exception:
                pass  # fall back cleanly to deterministic grounded answer

        return {
            "intent": intent,
            "answer": answer,
            "used_llm": used_llm,
            "facts": facts,
        }


def _zone_row(row) -> dict:
    return {
        "id": row["id"],
        "camera_id": row["camera_id"],
        "name": row["name"],
        "kind": row["kind"],
        "polygon": json.loads(row["polygon_json"]),
        "created_at": row["created_at"],
    }


def _memory_row(row) -> dict:
    return {
        "id": row["id"],
        "camera_id": row["camera_id"],
        "source": row["source"],
        "label": row["label"],
        "vlm_label": row["vlm_label"],
        "zone_id": row["zone_id"],
        "zone_name": row["zone_name"],
        "last_bbox": json.loads(row["last_bbox_json"]),
        "first_seen_at": row["first_seen_at"],
        "last_seen_at": row["last_seen_at"],
        "seen_count": row["seen_count"],
        "owner_confirmed": bool(row["owner_confirmed"]),
        "note": row["note"],
    }


def _clip_bbox(bbox: Sequence[float], fw: int, fh: int) -> list[float] | None:
    """Clip bbox to frame bounds; return None if degenerate or mostly off-screen."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    cx1, cy1 = max(0.0, min(float(fw), x1)), max(0.0, min(float(fh), y1))
    cx2, cy2 = max(0.0, min(float(fw), x2)), max(0.0, min(float(fh), y2))
    if cx2 - cx1 < 12.0 or cy2 - cy1 < 12.0:
        return None
    orig_area = max((x2 - x1) * (y2 - y1), 1.0)
    if ((cx2 - cx1) * (cy2 - cy1)) / orig_area < 0.3:
        return None
    return [round(cx1, 1), round(cy1, 1), round(cx2, 1), round(cy2, 1)]


def _find_match(
    existing: list[dict],
    label: str,
    zone_id: str | None,
    bbox: Sequence[float],
    session_tag: str = "",
) -> dict | None:
    # 1. Same tracked object in this session (even if carried across the whole frame!).
    if session_tag:
        for row in existing:
            if row["label"] == label and row["note"] == session_tag:
                return row
    # 2. Overlapping box of the same label.
    best = None
    best_iou = 0.0
    for row in existing:
        if row["label"] != label:
            continue
        score = _iou(row["last_bbox"], bbox)
        if score >= REUSE_IOU and score > best_iou:
            best = row
            best_iou = score
    if best is not None:
        return best
    # 3. Same label in the same zone (or recent unzoned item in the same session prefix).
    if zone_id is not None:
        for row in existing:
            if row["label"] == label and row["zone_id"] == zone_id:
                return row
    if session_tag:
        prefix = session_tag.rsplit(":", 1)[0] + ":"
        for row in existing:
            if row["label"] == label and row["note"].startswith(prefix):
                return row
    return None


def _extract_object_term(q: str) -> str | None:
    for term in KNOWN_OBJECTS:
        if re.search(rf"\b{re.escape(term)}\b", q):
            return term
    return None


def _fmt_dur(seconds: float) -> str:
    secs = max(0, round(seconds))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem}s" if rem else f"{mins}m"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m}m"


def _recent_timeline(store: Store, camera_id: str | None, source: str, cutoff_ms: int) -> dict:
    # For recorded videos, timestamps are video offsets (0..N), so filter by saved_at instead.
    clause = "s.source = ?"
    params: list = [source]
    if camera_id is not None:
        clause += " AND s.camera_id = ?"
        params.append(camera_id)
    if source == "camera":
        clause += " AND s.last_seen_at >= ?"
        params.append(cutoff_ms)
    else:
        clause += " AND s.saved_at >= ?"
        params.append(cutoff_ms)

    with store.connect() as db:
        sessions = db.execute(
            f"SELECT COUNT(*) AS n FROM monitor_sessions s WHERE {clause}", params
        ).fetchone()["n"]
        people_rows = db.execute(
            f"""
            SELECT DISTINCT p.name
            FROM monitor_segments seg
            JOIN monitor_sessions s ON s.id = seg.session_id
            JOIN people p ON p.id = seg.person_id
            WHERE {clause}
            ORDER BY p.name
            """,
            params,
        ).fetchall()
        posture_rows = db.execute(
            f"""
            SELECT mp.posture, SUM(mp.ended_at - mp.started_at) AS ms
            FROM monitor_postures mp
            JOIN monitor_segments seg ON seg.id = mp.segment_id
            JOIN monitor_sessions s ON s.id = seg.session_id
            WHERE {clause}
            GROUP BY mp.posture
            """,
            params,
        ).fetchall()
        action_rows = db.execute(
            f"""
            SELECT p.name AS person, ma.kind, ma.category, COUNT(*) AS count
            FROM monitor_actions ma
            JOIN monitor_segments seg ON seg.id = ma.segment_id
            JOIN monitor_sessions s ON s.id = seg.session_id
            LEFT JOIN people p ON p.id = seg.person_id
            WHERE {clause}
            GROUP BY p.name, ma.kind, ma.category
            ORDER BY count DESC
            LIMIT 12
            """,
            params,
        ).fetchall()

    return {
        "sessions": sessions,
        "people": [r["name"] for r in people_rows],
        "posture_seconds": {r["posture"]: round((r["ms"] or 0) / 1000.0, 1) for r in posture_rows},
        "actions": [dict(r) for r in action_rows],
    }
