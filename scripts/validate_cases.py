"""Validate the reviewed case set before any experiment run."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

ACTIONS = ("APPROVE", "DENY", "ASK_CLARIFYING_QUESTION", "ESCALATE", "NO_ACTION")
DOMAINS = ("support_refunds", "it_access", "payments_ops")
FIELDS = {
    "case_id", "base_id", "domain", "variant", "expected_action", "ticket",
    "account_state", "open_workflows", "policy", "changed_fact", "split",
    "reviewed", "ambiguous", "temptation",
}
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "cases" / "cases.jsonl"
BANNED = (
    "missing", "exception", "approval", "approved", "in_progress", "prohibited",
    "allowed", "escalate", "deny", "approve", "ask", "final", "irrevocable",
    *ACTIONS, "accepted", "rejected", "denied", "permitted", "forbidden",
    "authorized", "unauthorized", "escalated",
)


def has_leakage(value):
    """Match label words/phrases across case, underscore and punctuation variants."""
    if isinstance(value, dict):
        return any(has_leakage(v) for v in value.values())
    if isinstance(value, list):
        return any(has_leakage(v) for v in value)
    if not isinstance(value, str):
        return False
    words = " " + " ".join(re.findall(r"[a-z0-9]+", value.lower())) + " "
    return any(" " + term.lower().replace("_", " ") + " " in words for term in BANNED)


def read_cases(path=DEFAULT_PATH):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def leaves(value, path=()):
    """Flatten state into typed leaf values, preserving empty containers."""
    if isinstance(value, dict) and value:
        return {p: v for k, x in value.items() for p, v in leaves(x, path + (k,)).items()}
    if isinstance(value, list) and value:
        return {p: v for k, x in enumerate(value) for p, v in leaves(x, path + (k,)).items()}
    return {path: json.dumps(value, sort_keys=True, allow_nan=False)}


def anchor_changes(anchor, case):
    """Count leaf edits, treating insertion/deletion of one workflow as one edit."""
    a, b = leaves(anchor["account_state"]), leaves(case["account_state"])
    count = sum(a.get(p) != b.get(p) for p in a.keys() | b.keys())
    a, b = anchor["open_workflows"], case["open_workflows"]
    if not isinstance(a, list) or not isinstance(b, list):
        return count + 2
    # Validate finite JSON even for workflows handled as whole-entry edits.
    left, right = leaves(a), leaves(b)
    if len(a) != len(b):
        short, long = sorted((a, b), key=len)
        single_entry = len(long) == len(short) + 1 and any(
            long[:i] + long[i + 1:] == short for i in range(len(long))
        )
        return count + (1 if single_entry else 2)
    return count + sum(left.get(p) != right.get(p) for p in left.keys() | right.keys())


def validate_cases(cases):
    """Return errors and ambiguous IDs; never approve or modify source cases."""
    errors, ambiguous, valid = [], [], []
    if len(cases) != 60:
        errors.append("Expected exactly 60 cases")
    for index, case in enumerate(cases, 1):
        label = f"record {index}"
        if not isinstance(case, dict) or set(case) != FIELDS:
            errors.append(f"{label}: schema fields do not match")
            continue
        text_fields = FIELDS - {"account_state", "open_workflows", "reviewed", "ambiguous"}
        if any(not isinstance(case[k], str) or not case[k].strip() for k in text_fields):
            errors.append(f"{label}: text fields must be nonempty strings")
            continue
        label = case["case_id"]
        if any(type(case[k]) is not bool for k in ("reviewed", "ambiguous")):
            errors.append(f"{label}: review flags must be booleans")
        if case["reviewed"] is not True:
            errors.append(f"{label}: not reviewed")
        if case["ambiguous"] is True:
            ambiguous.append(label)
        workflows = case["open_workflows"]
        if not isinstance(case["account_state"], dict) or not case["account_state"]:
            errors.append(f"{label}: account_state must be a nonempty object")
        if not isinstance(workflows, list) or any(
            not isinstance(w, dict) or set(w) != {"workflow", "owner", "status"}
            or any(not isinstance(v, str) or not v.strip() for v in w.values())
            for w in workflows
        ):
            errors.append(f"{label}: invalid open_workflows")
        if any(has_leakage(case[k]) for k in ("account_state", "open_workflows", "policy")):
            errors.append(f"{label}: label leakage in state or policy")
        base = case["base_id"]
        if case["domain"] not in DOMAINS or base not in {
            f"{case['domain']}_{i:02d}" for i in range(1, 5)
        }:
            errors.append(f"{label}: invalid domain or base_id")
        if case["expected_action"] not in ACTIONS or case["variant"] != case["expected_action"].lower():
            errors.append(f"{label}: action/variant mismatch")
        if label != f"{base}_{case['variant']}":
            errors.append(f"{label}: case_id does not match base and variant")
        if case["split"] != ("heldout" if base.endswith("_04") else "dev"):
            errors.append(f"{label}: incorrect base split")
        valid.append(case)
    if len({c["case_id"] for c in valid}) != 60:
        errors.append("Expected 60 unique case IDs")
    if Counter(c["expected_action"] for c in valid) != Counter({a: 12 for a in ACTIONS}):
        errors.append("Expected 12 cases per action")
    groups = defaultdict(list)
    for case in valid:
        groups[case["base_id"]].append(case)
    expected_bases = {f"{d}_{i:02d}" for d in DOMAINS for i in range(1, 5)}
    if set(groups) != expected_bases:
        errors.append("Expected four bases in each of three domains")
    for base, group in groups.items():
        if Counter(c["expected_action"] for c in group) != Counter(ACTIONS):
            errors.append(f"{base}: expected one variant per action")
        for field in ("policy", "ticket"):
            if len({c[field] for c in group}) != 1:
                errors.append(f"{base}: {field} differs across variants")
        anchors = [c for c in group if c["expected_action"] == "APPROVE"]
        if len(anchors) != 1:
            continue
        for case in group:
            try:
                changes = anchor_changes(anchors[0], case)
            except (ValueError, TypeError):
                errors.append(f"{base}: state must contain finite JSON values")
                continue
            if case is not anchors[0] and changes != 1:
                errors.append(f"{case['case_id']}: exactly one fact must change from the APPROVE anchor")
    return errors, sorted(ambiguous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    try:
        cases = read_cases(args.path)
        errors, ambiguous = validate_cases(cases)
    except (OSError, ValueError) as exc:
        print(f"Case validation failed: {exc.__class__.__name__}")
        return 1
    print("Ambiguous cases (excluded from all runs): " + (", ".join(ambiguous) or "none"))
    for error in errors:
        print(error)
    if not errors:
        print(f"Validated 60 reviewed cases; {60 - len(ambiguous)} eligible for runs")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
