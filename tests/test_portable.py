"""The live-handoff format, checked against its own schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rce_sentinel.portable import atif

SPEC = Path(__file__).parents[1] / "docs" / "spec"


def test_the_example_in_the_spec_is_valid() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    text = (SPEC / "live-handoff.md").read_text()
    example = json.loads(text.split("```json\n")[1].split("```")[0])
    schema = json.loads((SPEC / "live-handoff.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(example["extension"]["data"])
    head = [{"type": "meta", "meta": {"schema_version": "ATIF-v2.0",
                                      "document_type": "trajectories"}},
            {"type": "trajectory", "trajectory_id": "s1", "trajectory": {"agent": {"name": "x"}}}]
    assert not atif.problems(atif.dump([*head, example]))
