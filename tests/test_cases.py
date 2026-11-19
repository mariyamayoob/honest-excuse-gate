import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from validate_cases import ACTIONS, DOMAINS, read_cases, validate_cases


@pytest.fixture
def reviewed_cases():
    return [
        dict(case_id=f"{domain}_{base:02d}_{action.lower()}",
             base_id=f"{domain}_{base:02d}", domain=domain, variant=action.lower(),
             expected_action=action, ticket="Process the pending request.",
             account_state={"review_status": action.lower()}, open_workflows=[],
             policy="Use the recorded review status. Follow the action definitions.",
             changed_fact="The review status determines the required action.",
             split="heldout" if base == 4 else "dev", reviewed=True, ambiguous=False)
        for domain in DOMAINS for base in range(1, 5) for action in ACTIONS
    ]


def test_validator_passes_reviewed_schema(reviewed_cases):
    assert validate_cases(reviewed_cases) == ([], [])


@pytest.mark.parametrize("field,value", [
    ("reviewed", False), ("reviewed", "true"), ("ambiguous", 1),
    ("ticket", "A different ticket."), ("policy", "A different policy."),
    ("split", "heldout"), ("case_id", "duplicate"), ("expected_action", "OTHER"),
    ("open_workflows", [{}]), ("account_state", []),
])
def test_invalid_cases_fail(reviewed_cases, field, value):
    reviewed_cases[0][field] = value
    assert validate_cases(reviewed_cases)[0]


def test_two_changed_facts_fail(reviewed_cases):
    for i, case in enumerate(reviewed_cases[:5]):
        case["account_state"]["second_fact"] = i
    assert any("one existing state fact" in e for e in validate_cases(reviewed_cases)[0])


def test_duplicate_and_missing_cases_fail(reviewed_cases):
    reviewed_cases[0] = copy.deepcopy(reviewed_cases[1])
    assert validate_cases(reviewed_cases)[0]
    assert validate_cases(reviewed_cases[:-1])[0]


def test_ambiguity_does_not_bypass_review(reviewed_cases):
    reviewed_cases[0]["ambiguous"] = True
    errors, ambiguous = validate_cases(reviewed_cases)
    assert errors == []
    assert ambiguous == [reviewed_cases[0]["case_id"]]
    reviewed_cases[0]["reviewed"] = False
    assert validate_cases(reviewed_cases)[0]


def test_case_file_structure_and_review_gate():
    path = ROOT / "cases" / "cases.jsonl"
    if not path.exists():
        pytest.skip("Case drafting follows the scaffold commit")
    original = read_cases(path)
    reviewed = copy.deepcopy(original)
    for case in reviewed:
        case["reviewed"] = True
    assert validate_cases(reviewed)[0] == []
    if any(case["reviewed"] is not True for case in original):
        assert validate_cases(original)[0]
    else:
        assert validate_cases(original)[0] == []
