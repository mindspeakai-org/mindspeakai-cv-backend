"""When someone was in the room, worked out from the stretches they were followed for.

A visit goes on while they are followed, and across a gap too short to have left in. It also goes
on where they were lost in a crowd or behind someone, if a person nobody has identified was
followed from then until they were recognised again: that was most likely them. Nothing of this is
stored, so naming or correcting a stretch corrects every visit made of it.

A session's times are only comparable within it, so each session is worked out by itself.
"""

from dataclasses import dataclass

from cvpipeline.room import CLEARED, STRANGER
from cvpipeline.tracking import LOST_SECONDS

SAME_VISIT = round(LOST_SECONDS * 1000)  # ms: until then someone out of sight is still followed
AT_START = 1000  # ms: in view this soon, they were there before watching began
# Why a stretch ended when it is no longer sure which of the people in view is who
LOST_TRACK = {
    "crowded",
    "separated",
    "beside_hidden",
    "was_hidden",
    "appeared_beside",
    "moved_during_gap",
    "was_away",
}
NOT_WATCHED = {"stopped", "interrupted", "coverage"}  # watching ended before they did
LEFT, UNSURE, UNWATCHED = "left", "unsure", "not_watched"


@dataclass
class Visit:
    person_id: int
    arrived: int  # ms, in the frames' clock
    last_seen: int  # when it was last known to be them
    at_start: bool  # they were in view when watching began: when they arrived isn't known
    ended: str | None = None  # LEFT, UNSURE or UNWATCHED; None while they are here

    @property
    def seconds(self) -> float:
        return round((self.last_seen - self.arrived) / 1000, 1)


def visits(segments: list[dict], began: int, until: int) -> list[Visit]:
    """Everyone's visits in one session, by arrival.

    `segments` are all of the session's, `began` its first frame and `until` its latest.
    """
    ends = {s["id"]: until if s["ended_at"] is None else s["ended_at"] for s in segments}
    unknown = sorted(
        (s["started_at"], ends[s["id"]])
        for s in segments
        if s["person_id"] is None and s["status"] not in (STRANGER, CLEARED)
    )
    found: list[Visit] = []
    for person_id in {s["person_id"] for s in segments} - {None}:
        mine = sorted(
            (s for s in segments if s["person_id"] == person_id), key=lambda s: s["started_at"]
        )
        visit = reason = None
        for segment in mine:
            start = segment["started_at"]
            if visit is None or not _went_on(visit, reason, unknown, start):
                if visit is not None:
                    visit.ended = LEFT
                visit = Visit(person_id, start, start, start - began <= AT_START)
                found.append(visit)
            visit.last_seen = max(visit.last_seen, ends[segment["id"]])
            reason = segment["ended_by"]
        if mine[-1]["ended_at"] is None:
            continue
        if reason in NOT_WATCHED:
            visit.ended = UNWATCHED
        elif reason in LOST_TRACK and _went_on(visit, reason, unknown, until):
            visit.ended = UNSURE
        else:
            visit.ended = LEFT
    return sorted(found, key=lambda v: v.arrived)


def _went_on(visit: Visit, reason: str | None, unknown: list, until: int) -> bool:
    """Whether someone last known at the end of a visit may have been there until then."""
    reached = visit.last_seen
    if reason in LOST_TRACK:
        for start, end in unknown:  # only people lost track of at the same moment, or since
            if visit.last_seen <= start <= reached + SAME_VISIT:
                reached = max(reached, end)
    return until - reached <= SAME_VISIT
