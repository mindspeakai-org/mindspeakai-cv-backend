import pytest

from demo_api.history import History
from demo_api.memory import MemoryStore
from demo_api.store import Store


def _setup(tmp_path):
    store = Store(tmp_path)
    history = History(store)
    memory = MemoryStore(store)
    return store, history, memory


def test_zone_crud_and_validation(tmp_path):
    _, _, memory = _setup(tmp_path)
    desk = memory.add_zone("cam1", "desk", "zone", [[0.1, 0.2], [0.5, 0.2], [0.5, 0.8], [0.1, 0.8]])
    mask = memory.add_zone("cam1", "window", "mask", [[0.0, 0.0], [0.2, 0.0], [0.2, 1.0], [0.0, 1.0]])
    assert len(memory.list_zones("cam1")) == 2
    assert len(memory.zone_objects("cam1")) == 2
    assert memory.delete_zone(mask["id"]) is True
    assert memory.delete_zone(mask["id"]) is False
    assert [z["id"] for z in memory.list_zones("cam1")] == [desk["id"]]
    with pytest.raises(ValueError):
        memory.add_zone("cam1", "bad", "zone", [[0.1, 0.1], [0.2, 0.2]])


def test_object_memory_separates_sources_and_preserves_owner_confirmation(tmp_path):
    _, _, memory = _setup(tmp_path)
    desk = memory.add_zone("cam1", "desk", "zone", [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    zones = memory.zone_objects("cam1")

    memory.record_objects(
        "cam1",
        "camera",
        [{"id": 1, "label": "cup", "bbox": [100, 100, 160, 160]}],
        (640, 480),
        1000,
        zones=zones,
        vlm_verdicts={"obj:1": {"label": "mug"}},
    )
    memory.record_objects(
        "cam1",
        "video",
        [{"id": 2, "label": "bottle", "bbox": [200, 200, 260, 320]}],
        (640, 480),
        1000,
        zones=zones,
    )

    cam_items = memory.list_objects("cam1", "camera")
    vid_items = memory.list_objects("cam1", "video")
    assert len(cam_items) == 1
    assert cam_items[0]["label"] == "cup"
    assert cam_items[0]["vlm_label"] == "mug"
    assert cam_items[0]["zone_id"] == desk["id"]
    assert cam_items[0]["zone_name"] == "desk"
    assert len(vid_items) == 1
    assert vid_items[0]["label"] == "bottle"

    # Owner confirms & renames; subsequent sightings do not overwrite label
    updated = memory.update_object(cam_items[0]["id"], label="ceramic mug", owner_confirmed=True)
    assert updated["owner_confirmed"] is True
    assert updated["label"] == "ceramic mug"

    # Query finds the object by zone
    reply = memory.query("Where was the mug?", camera_id="cam1", source="camera")
    assert reply["intent"] == "object_location"
    assert "desk" in reply["answer"]
    assert reply["used_llm"] is False


def test_memory_query_uses_optional_summarizer_and_falls_back(tmp_path):
    _, _, memory = _setup(tmp_path)
    memory.add_zone("cam1", "kitchen", "zone", [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    memory.record_objects(
        "cam1",
        "camera",
        [{"id": 1, "label": "bottle", "bbox": [100, 100, 150, 220]}],
        (640, 480),
        1000,
        zones=memory.zone_objects("cam1"),
    )

    res = memory.query(
        "Where is my bottle?",
        camera_id="cam1",
        source="camera",
        summarize=lambda q, facts: "Your bottle was last seen in the kitchen.",
    )
    assert res["used_llm"] is True
    assert res["answer"] == "Your bottle was last seen in the kitchen."

    def boom(q, facts):
        raise RuntimeError("offline")

    res2 = memory.query("Where is my bottle?", camera_id="cam1", source="camera", summarize=boom)
    assert res2["used_llm"] is False
    assert "kitchen" in res2["answer"]


def test_moving_book_in_same_session_stays_one_memory_entry_and_clips_offscreen(tmp_path):
    _, _, memory = _setup(tmp_path)
    # Carried across the frame in the same session: should stay ONE row, not two!
    memory.record_objects(
        "cam1",
        "camera",
        [{"id": "book_01", "label": "book", "bbox": [100, 100, 220, 260]}],
        (1280, 720),
        1000,
        session_id="sess1",
    )
    memory.record_objects(
        "cam1",
        "camera",
        [{"id": "book_02", "label": "book", "bbox": [800, 300, 960, 480]}],
        (1280, 720),
        4000,
        session_id="sess1",
    )
    # Mostly offscreen box (e.g. y=-80..20) should be ignored.
    memory.record_objects(
        "cam1",
        "camera",
        [{"id": "book_03", "label": "book", "bbox": [300, -120, 420, 15]}],
        (1280, 720),
        5000,
        session_id="sess1",
    )
    items = memory.list_objects("cam1", "camera")
    assert len(items) == 1
    assert items[0]["label"] == "book"
    assert items[0]["seen_count"] == 2
    assert items[0]["last_bbox"][1] >= 0.0
