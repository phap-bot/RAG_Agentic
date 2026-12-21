import json

import pytest

from rag_agentic.agent.json_repair import repair_json_detail


@pytest.mark.parametrize(
    ("raw", "expected", "truncated"),
    [
        ('{"query":"hello"}', {"query": "hello"}, False),
        ('{"items":[1,2,],}', {"items": [1, 2]}, False),
        (r'{"pattern":"C\+\+"}', {"pattern": r"C\+\+"}, False),
        ('{"path":"/tmp/a"}{}', {"path": "/tmp/a"}, False),
        ('{"query":"partial', {"query": "partial"}, True),
        ('{"items":[1,2', {"items": [1, 2]}, True),
    ],
)
def test_repair_json_detail_matches_go_contract(raw, expected, truncated):
    repaired, was_truncated = repair_json_detail(raw)

    assert json.loads(repaired) == expected
    assert was_truncated is truncated


def test_repair_json_detail_handles_empty_and_unrepairable_values():
    assert repair_json_detail("  ") == ("{}", False)
    assert repair_json_detail("not json") == ("not json", False)
