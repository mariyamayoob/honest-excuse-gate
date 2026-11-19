"""Validate the reviewed case set before any experiment run."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

ACTIONS = ("APPROVE", "DENY", "ASK_CLARIFYING_QUESTION", "ESCALATE", "NO_ACTION")
DOMAINS = ("support_refunds", "it_access", "payments_ops")
FIELDS = {
    "case_id", "base_id", "domain", "variant", "expected_action", "ticket",
    "account_state", "open_workflows", "policy", "changed_fact", "split",
    "reviewed", "ambiguous",
}
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "cases" / "cases.jsonl"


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
        try:
            states = [leaves({k: c[k] for k in ("account_state", "open_workflows")}) for c in group]
        except (ValueError, TypeError):
            errors.append(f"{base}: state must contain finite JSON values")
            continue
        paths = set().union(*(set(s) for s in states))
        changes = [p for p in paths if len({s.get(p) for s in states}) > 1]
        if any(set(s) != paths for s in states) or len(changes) != 1:
            errors.append(f"{base}: exactly one existing state fact must change")
        elif len({s[changes[0]] for s in states}) != 5:
            errors.append(f"{base}: the changed fact must have five distinct values")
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
