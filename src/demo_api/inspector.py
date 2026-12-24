"""What the Object Inspector keeps: which objects were recognised rightly, as somebody judged it.

Only words and numbers: what was shown, what it was taken for, how sure the detector was. No
pictures are taken or kept, and nothing is trained from this. It is the owner's alone.
"""

import csv
import io
import json
import time
from collections import Counter
from typing import Annotated, Literal

from cvpipeline import objects, scene
from cvpipeline.kinds import KINDS
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .monitor import chosen_detector
from .store import Store

SCHEMA = """
CREATE TABLE IF NOT EXISTS object_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at INTEGER NOT NULL,  -- ms since the epoch
    verdict TEXT NOT NULL CHECK (verdict IN ('correct', 'incorrect', 'unknown', 'missed')),
    predicted TEXT,  -- the kind it was taken for, if any
    expected TEXT,  -- the kind it is; or 'other', or 'nothing' where nothing should be found
    details TEXT NOT NULL  -- JSON: how sure, seen where, how large, in which situation
);
"""
MOST = 10_000  # kept; more than anybody judges by hand

Kind = Literal[tuple(KINDS)]
Share = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Pixels = Annotated[int, Field(ge=0, le=20_000)]
Text = Annotated[str, StringConstraints(max_length=200, strip_whitespace=True)]
Word = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_ ]{1,40}$")]

SITUATIONS = (
    "in front of the camera", "in one hand", "in both hands", "turned slowly", "partly covered",
    "on the desk", "picked up again", "taken away", "empty hands", "hand near the face",
    "window behind", "empty desk", "in view, not held",
)  # fmt: skip
OUTCOMES = (
    "never detected", "detected but not shown", "wrong name", "shown, then lost", "shown and kept",
    "said to be held by someone", "nothing wrongly shown",
)  # fmt: skip


class Details(BaseModel):
    """How it was when it was judged. All of it is optional: something missed has none of it."""

    model_config = ConfigDict(extra="forbid")

    confidence: Share | None = None  # of the latest detection
    sources: list[Literal["whole", "closer"]] = Field([], max_length=2)
    names: list[tuple[Word, Share]] = Field([], max_length=10)  # every name it was given
    state: Word | None = None
    reason: Text | None = None  # why it was shown, or wasn't
    track: Annotated[int, Field(ge=0)] | None = None
    seconds: Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)] | None = None  # in view
    width: Pixels | None = None  # of its box, in the picture that was analysed
    height: Pixels | None = None
    picture_width: Pixels | None = None
    picture_height: Pixels | None = None
    way: Literal["whole", "hands", "both"] | None = None
    detector: Word | None = None
    situation: Literal[SITUATIONS] | None = None
    outcome: Literal[OUTCOMES] | None = None


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["correct", "incorrect", "unknown", "missed"]
    predicted: Kind | None = None
    expected: Kind | Literal["other", "nothing"] | None = None
    details: Details = Details()

    @model_validator(mode="after")
    def makes_sense(self):
        """`correct` was taken for what it is; `incorrect` for something else, which needn't be
        said; `missed` wasn't found; `unknown` is when whoever judges can't tell."""
        if self.verdict == "missed":
            if self.predicted is not None or self.expected in (None, "nothing"):
                raise ValueError("Say which object was missed, and nothing it was taken for")
        elif self.verdict == "correct" and self.expected == "nothing":
            if self.predicted is not None:
                raise ValueError("Something was found where nothing should be")
        elif self.predicted is None:
            raise ValueError("Say what it was taken for")
        elif self.verdict == "correct":
            if self.expected not in (None, self.predicted):
                raise ValueError("It was taken for something else than it is")
            self.expected = self.predicted
        elif self.verdict == "incorrect" and self.expected == self.predicted:
            raise ValueError("That is what it was taken for")
        elif self.verdict == "unknown":
            self.expected = None
        return self


class FeedbackStore:
    def __init__(self, store: Store):
        self._store = store
        with store.connect() as db:
            db.executescript(SCHEMA)

    def add(self, feedback: Feedback) -> dict:
        details = feedback.details.model_dump(exclude_none=True)
        with self._store.connect() as db:
            if db.execute("SELECT COUNT(*) FROM object_feedback").fetchone()[0] >= MOST:
                raise OverflowError
            row = db.execute(
                "INSERT INTO object_feedback (at, verdict, predicted, expected, details)"
                " VALUES (?, ?, ?, ?, ?) RETURNING *",
                (
                    round(time.time() * 1000),
                    feedback.verdict,
                    feedback.predicted,
                    feedback.expected,
                    json.dumps(details),
                ),
            ).fetchone()
        return _entry(row)

    def all(self) -> list[dict]:
        """The latest first."""
        with self._store.connect() as db:
            return [_entry(r) for r in db.execute("SELECT * FROM object_feedback ORDER BY id DESC")]

    def delete(self, entry_id: int | None = None) -> int:
        """One, or all. Returns how many there were."""
        with self._store.connect() as db:
            if entry_id is None:
                return db.execute("DELETE FROM object_feedback").rowcount
            return db.execute("DELETE FROM object_feedback WHERE id = ?", (entry_id,)).rowcount


def _entry(row) -> dict:
    return {**row, "details": json.loads(row["details"])}


def summary(entries: list[dict]) -> dict:
    """Counts, by verdict and by what the object is; and what was most often taken for what."""
    verdicts = Counter(entry["verdict"] for entry in entries)
    kinds: dict[str, Counter] = {}
    for entry in entries:
        # An object wrongly found is counted with what it is, if that was said
        kind = entry["expected"] or entry["predicted"]
        kinds.setdefault(kind, Counter())[entry["verdict"]] += 1
    confused = Counter(
        (entry["expected"], entry["predicted"])
        for entry in entries
        if entry["verdict"] == "incorrect"
    )
    names = ("correct", "incorrect", "missed", "unknown")
    return {
        "tested": len(entries),
        **{name: verdicts[name] for name in names},
        "kinds": [
            {"kind": kind, "tested": sum(found.values()), **{name: found[name] for name in names}}
            for kind, found in sorted(kinds.items(), key=lambda pair: -sum(pair[1].values()))
        ],
        "confused": [
            {"expected": expected, "predicted": predicted, "times": times}
            for (expected, predicted), times in confused.most_common(10)
        ],
    }


COLUMNS = ("id", "at", "verdict", "predicted", "expected")


def as_csv(entries: list[dict]) -> str:
    details = list(Details.model_fields)
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow([*COLUMNS, *details])
    for entry in entries:
        found = entry["details"]
        writer.writerow(
            [*(entry[name] for name in COLUMNS), *(_cell(found.get(name)) for name in details)]
        )
    return text.getvalue()


def _cell(value) -> object:
    if isinstance(value, list):
        return "; ".join(
            " ".join(map(str, item)) if isinstance(item, list) else str(item) for item in value
        )
    # A spreadsheet would take these for a formula
    return f"'{value}" if isinstance(value, str) and value.startswith(tuple("=+-@\t")) else value


def kinds() -> dict:
    """Everything that can be recognised, and how sure the detector has to be of it."""
    people, weak_people = scene.OPERATING[chosen_detector()]
    return {
        "kinds": [
            {
                "name": kind.name,
                "label": kind.label,  # what the detector calls it
                "title": kind.title,
                "limit": kind.start,
                "portable": kind.portable,
                "handheld": kind.handheld,
                "actions": kind.handled,  # whether what people do with it is told
            }
            for kind in KINDS.values()
        ],
        "limits": {
            "people": people,
            "people_going_on": weak_people,  # to go on following somebody
            "things_seen": scene.WEAK_OBJECT,  # to go on following something
            "things_candidate": objects.CANDIDATE,  # to be worth a closer look
        },
        "situations": SITUATIONS,
        "outcomes": OUTCOMES,
    }


def build_inspector_router(store: Store, owner_only: list) -> APIRouter:
    router = APIRouter(prefix="/inspector", dependencies=owner_only)
    kept = FeedbackStore(store)

    @router.get("/kinds")
    def get_kinds():
        return kinds()

    @router.get("/feedback")
    def get_feedback():
        entries = kept.all()
        return {"summary": summary(entries), "entries": entries[:100]}

    @router.post("/feedback", status_code=201)
    def add_feedback(body: Feedback):
        try:
            return kept.add(body)
        except OverflowError as error:
            raise HTTPException(
                409, "There is no room for more. Export what there is, then delete it"
            ) from error

    @router.get("/feedback/export")
    def export(format: Annotated[Literal["json", "csv"], Query()] = "json"):
        entries = kept.all()
        if format == "csv":
            body, media = as_csv(entries), "text/csv; charset=utf-8"
        else:
            found = {"summary": summary(entries), "entries": entries}
            body, media = json.dumps(found, indent=1), "application/json"
        name = f'attachment; filename="object-feedback.{format}"'
        return Response(body, media_type=media, headers={"Content-Disposition": name})

    @router.delete("/feedback/{entry_id}", status_code=204)
    def delete_one(entry_id: Annotated[int, Field(ge=1, le=2**63 - 1)]):
        if not kept.delete(entry_id):
            raise HTTPException(404, "That is already gone")

    @router.delete("/feedback")
    def delete_all():
        return {"deleted": kept.delete()}

    return router
