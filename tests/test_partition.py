import pytest

from ego_pipeline.partition import assign_sessions


def rows():
    return [{"session_id": str(i), "fingerprint": str(i), "duration_s": d, "fps": 60,
             "width": 1920, "height": 1080} for i, d in enumerate([1, 2, 3, 4, 5])]


def test_assignment_is_deterministic_disjoint_and_balanced():
    first = assign_sessions(rows(), ["node-a", "node-b"])
    assert first == assign_sessions(list(reversed(rows())), ["node-a", "node-b"])
    groups = first["assignments"].values()
    assert sorted(x["session_id"] for group in groups for x in group) == list("01234")
    assert max(first["estimated_load"].values()) / min(first["estimated_load"].values()) <= 8 / 7


def test_duplicate_content_rejected_even_if_session_ids_differ():
    data = rows()
    data[1]["fingerprint"] = data[0]["fingerprint"]
    with pytest.raises(ValueError, match="重复"):
        assign_sessions(data, ["node-a", "node-b"])
