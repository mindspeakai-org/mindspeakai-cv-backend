from demo_api.visits import LEFT, UNSURE, UNWATCHED, visits

SAM, ALEX = 1, 2


def stretch(start, end, person=None, ended_by="left_view", status="unidentified"):
    """Times in seconds. No end: still going on."""
    return {
        "id": f"{person}-{start}",
        "started_at": start * 1000,
        "ended_at": None if end is None else end * 1000,
        "person_id": person,
        "status": status if person is None else "recognised",
        "ended_by": None if end is None else ended_by,
    }


def told(segments, until):
    return [
        (v.person_id, v.arrived / 1000, v.last_seen / 1000, v.ended)
        for v in visits(segments, 0, until * 1000)
    ]


def test_leaving_and_coming_back_are_two_visits():
    found = [stretch(10, 40, SAM), stretch(60, None, SAM)]
    assert told(found, 90) == [(SAM, 10, 40, LEFT), (SAM, 60, 90, None)]


def test_a_moment_out_of_sight_is_the_same_visit():
    found = [stretch(10, 40, SAM), stretch(44, None, SAM)]
    assert told(found, 90) == [(SAM, 10, 90, None)]


def test_a_visit_goes_on_through_a_crossing():
    """Both are nobody for 20 seconds after they cross, until their faces are seen."""
    found = [
        stretch(0, 30, SAM, "crowded"),
        stretch(5, 30, ALEX, "crowded"),
        stretch(30, 32, None, "separated"),
        stretch(30.5, 32, None, "separated"),
        stretch(32, 50, None, "crowded"),
        stretch(50, None, SAM),
        stretch(32, None, ALEX),
    ]
    assert told(found, 60) == [(SAM, 0, 60, None), (ALEX, 5, 60, None)]


def test_someone_lost_in_a_crossing_may_still_be_here():
    crossing = [stretch(0, 30, SAM, "crowded"), stretch(30, 32, None, "separated")]
    assert told([*crossing, stretch(32, None)], 60) == [(SAM, 0, 30, UNSURE)]
    # Whoever that was has gone too
    assert told([*crossing, stretch(32, 40)], 60) == [(SAM, 0, 30, LEFT)]
    # Their face, or the owner, said it was someone else
    for status in ("unknown", "cleared"):
        assert told([*crossing, stretch(32, None, status=status)], 60) == [(SAM, 0, 30, LEFT)]


def test_a_visitor_there_all_along_is_not_them():
    found = [stretch(0, 30, SAM, "beside_hidden"), stretch(5, None)]
    assert told(found, 60) == [(SAM, 0, 30, LEFT)]


def test_when_watching_stops_nobody_has_left():
    assert told([stretch(0, 30, SAM, "stopped")], 30) == [(SAM, 0, 30, UNWATCHED)]
    assert told([stretch(0, 30, SAM, "coverage")], 90) == [(SAM, 0, 30, UNWATCHED)]


def test_someone_there_from_the_start_was_not_seen_arriving():
    sam, alex = visits([stretch(1, 30, SAM), stretch(3, 30, ALEX)], 0, 60_000)
    assert sam.at_start and not alex.at_start
