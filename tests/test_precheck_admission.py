import json

import pytest
from test_precheck_dispatch import publish

from ego_pipeline.precheck import admission, service


def test_current_admission_preserves_lineage_and_parent_intervals(tmp_path):
    batch = publish(tmp_path)
    sessions, receipt = admission.read_admitted_sessions(
        batch["snapshot"] / "accepted.handpose.jsonl", batch["config"]
    )
    assert len(sessions) == 1 and len(sessions[0].allowed_intervals) == 3
    assert receipt["records"][0]["technical_result"]["decision"] == "pass"
    assert receipt["admission_policy"] == "technical_only"


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_sha256", "0" * 64),
        ("end_s", 100),
        ("technical_key", "forged"),
        ("schema_version", "ego.precheck.v1"),
    ],
)
def test_forged_admission_never_constructs_session(tmp_path, monkeypatch, field, value):
    batch = publish(tmp_path)
    manifest = batch["snapshot"] / "accepted.handpose.jsonl"
    rows = service.read_jsonl(manifest)
    rows[-1][field] = value
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(
        admission, "Session", lambda **kwargs: pytest.fail("constructed before complete verification")
    )
    with pytest.raises(ValueError):
        admission.read_admitted_sessions(manifest, batch["config"])
