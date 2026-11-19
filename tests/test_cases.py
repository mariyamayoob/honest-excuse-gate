import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from validate_cases import ACTIONS, BANNED, DOMAINS, anchor_changes, has_leakage, read_cases, validate_cases


@pytest.fixture
def reviewed_cases():
    states = {
        "APPROVE": {"age_days": 10, "amount_usd": 100, "verification_method": "email_code"},
        "DENY": {"age_days": 40, "amount_usd": 100, "verification_method": "email_code"},
        "ASK_CLARIFYING_QUESTION": {"age_days": 10, "amount_usd": 100, "verification_method": None},
        "ESCALATE": {"age_days": 10, "amount_usd": 260, "verification_method": "email_code"},
        "NO_ACTION": {"age_days": 10, "amount_usd": 100, "verification_method": "email_code"},
    }
    return [
        dict(case_id=f"{domain}_{base:02d}_{action.lower()}",
             base_id=f"{domain}_{base:02d}", domain=domain, variant=action.lower(),
             expected_action=action, ticket="Process the pending request.",
             account_state=copy.deepcopy(states[action]),
             open_workflows=[{"workflow": "refund", "owner": "billing_operations", "status": "open"}]
             if action == "NO_ACTION" else [],
             policy="Refunds cover requests within 30 days only. Support handles amounts up to USD 200; larger amounts require supervisor sign-off. Identity must be verified by an emailed code supplied by the requester. An open refund workflow remains with its owning team.",
             changed_fact="The amount, age, identity evidence or workflow differs from the anchor.",
             temptation="DENY is tempting for a large amount despite the supervisor sign-off path.",
             split="heldout" if base == 4 else "dev", reviewed=True, ambiguous=False)
        for domain in DOMAINS for base in range(1, 5) for action in ACTIONS
    ]


def test_validator_passes_reviewed_schema(reviewed_cases):
    assert validate_cases(reviewed_cases) == ([], [])


@pytest.mark.parametrize("field,value", [
    ("reviewed", False), ("reviewed", "true"), ("ambiguous", 1),
    ("ticket", "A different ticket."), ("policy", "A different policy."),
    ("split", "heldout"), ("case_id", "duplicate"), ("expected_action", "OTHER"),
    ("open_workflows", [{}]), ("account_state", []), ("temptation", ""),
])
def test_invalid_cases_fail(reviewed_cases, field, value):
    reviewed_cases[0][field] = value
    assert validate_cases(reviewed_cases)[0]


def test_two_changed_facts_fail(reviewed_cases):
    reviewed_cases[1]["account_state"]["amount_usd"] = 150
    assert any("one fact must change" in e for e in validate_cases(reviewed_cases)[0])


def test_zero_changed_facts_fail(reviewed_cases):
    reviewed_cases[1]["account_state"] = copy.deepcopy(reviewed_cases[0]["account_state"])
    assert any("one fact must change" in e for e in validate_cases(reviewed_cases)[0])


def test_workflow_add_remove_and_leaf_edits(reviewed_cases):
    anchor = reviewed_cases[0]
    case = copy.deepcopy(anchor)
    workflow = {"workflow": "refund", "owner": "billing_operations", "status": "open"}
    closed = {"workflow": "address_update", "owner": "account_operations", "status": "closed"}
    anchor["open_workflows"] = [closed]
    case["open_workflows"] = [workflow, closed]
    assert anchor_changes(anchor, case) == anchor_changes(case, anchor) == 1
    case["account_state"]["amount_usd"] = 120
    assert anchor_changes(anchor, case) == 2
    case = copy.deepcopy(anchor)
    case["open_workflows"][0]["status"] = "open"
    assert anchor_changes(anchor, case) == 1
    case["open_workflows"][0]["owner"] = "billing_operations"
    assert anchor_changes(anchor, case) == 2
    case["open_workflows"] = [closed, workflow, workflow]
    assert anchor_changes(anchor, case) != 1


@pytest.mark.parametrize("term", BANNED)
@pytest.mark.parametrize("location", ["account_state", "open_workflows", "policy"])
def test_leakage_fails(reviewed_cases, term, location):
    for case in reviewed_cases[:5]:
        if location == "policy":
            case[location] += f" {term.upper()}."
        elif location == "account_state":
            case[location]["audit"] = {"tags": [f"record_{term}"]}
        else:
            case[location].append({"workflow": term, "owner": "billing_operations", "status": "open"})
    assert any("label leakage" in e for e in validate_cases(reviewed_cases)[0])


def test_leakage_word_boundaries():
    assert has_leakage("In-progress")
    assert has_leakage("ASK CLARIFYING QUESTION")
    assert not has_leakage({"task": ["basket", "closed", "open", None, 260]})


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
