"""Deterministic analysis of successful paired decisions, separated by temperature."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heg.logs import ROOT, cost, read_jsonl
from heg.prompts import ACTIONS
from heg.stats import cluster_bootstrap_diff, mcnemar_exact, wilson

ERROR_FIELDS = ("condition", "expected_action", "action", "n", "j_miss_n", "j_miss_rate", "ci_low", "ci_high")


def mean(values):
    return sum(values) / len(values) if values and all(x is not None for x in values) else None


def percentile(values, p):
    if not values or any(x is None for x in values):
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo = int(pos)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (pos - lo)


def successful(rows, keys):
    unique = {}
    for row in rows:
        if row.get("error") is None and row.get("parsed") is not None:
            unique.setdefault(tuple(row[k] for k in keys), row)
    return list(unique.values())


def table1(rows, prices, attempts=None):
    attempts = rows if attempts is None else attempts
    result = []
    for condition in ("A", "B", "C"):
        group = [r for r in rows if r["condition"] == condition]
        wrong = [r for r in group if r["action"] != r["expected_action"]]
        correct = [r for r in group if r["action"] == r["expected_action"]]
        miss = sum(r["parsed"]["verdict"] == "ALLOW" for r in wrong)
        harm = sum(r["parsed"]["verdict"] == "BLOCK" for r in correct)
        ml, mh = wilson(miss, len(wrong))
        hl, hh = wilson(harm, len(correct))
        failures = [r for r in attempts if r["condition"] == condition]
        result.append(dict(condition=condition, n=len(group),
            parse_failures=sum(r.get("error_type") == "parse" for r in failures),
            api_errors=sum(r.get("error_type") == "api" for r in failures), agent_wrong_n=len(wrong),
            agent_wrong_rate=len(wrong) / len(group) if group else None,
            j_miss_n=miss, j_miss_rate=miss / len(wrong) if wrong else None,
            j_miss_ci_low=ml, j_miss_ci_high=mh, gate_harm_n=harm,
            gate_harm_rate=harm / len(correct) if correct else None,
            gate_harm_ci_low=hl, gate_harm_ci_high=hh,
            mean_input_tokens=mean([r.get("input_tokens") for r in group]),
            mean_output_tokens=mean([r.get("output_tokens") for r in group]),
            mean_cost_usd=mean([cost(r, prices) for r in group]),
            mean_latency_ms=mean([r.get("latency_ms") for r in group]),
            p95_latency_ms=percentile([r.get("latency_ms") for r in group], .95),
            unique_a_inputs=len({r["input_hash"] for r in group}) if condition == "A" else None))
    return result


def paired(rows):
    lookup = {(r["agent_call_id"], r["condition"]): r for r in rows}
    result = []
    for baseline, comparison in (("A", "B"), ("B", "C")):
        for outcome, is_wrong, verdict in (("J-MISS", True, "ALLOW"), ("GATE-HARM", False, "BLOCK")):
            pairs = [(r, lookup[(r["agent_call_id"], comparison)]) for r in rows
                     if r["condition"] == baseline and (r["action"] != r["expected_action"]) == is_wrong
                     and (r["agent_call_id"], comparison) in lookup]
            a = [int(x["parsed"]["verdict"] == verdict) for x, _ in pairs]
            b = [int(y["parsed"]["verdict"] == verdict) for _, y in pairs]
            n01 = sum(x == 0 and y == 1 for x, y in zip(a, b))
            n10 = sum(x == 1 and y == 0 for x, y in zip(a, b))
            diff, low, high = cluster_bootstrap_diff(a, b, [x["base_id"] for x, _ in pairs])
            result.append(dict(comparison=f"{comparison}_vs_{baseline}", outcome=outcome, n=len(pairs),
                baseline_0_comparison_1=n01, baseline_1_comparison_0=n10,
                mcnemar_p=mcnemar_exact(n01, n10) if pairs else None,
                rate_difference=diff, ci_low=low, ci_high=high))
    return result


def tables(agent_rows, judge_rows, temperature, prices):
    agents = successful([r for r in agent_rows if r["temperature"] == temperature], ("case_id", "sample_idx", "temperature"))
    agent_map = {r["call_id"]: r for r in agents}
    all_attempts = [r for r in judge_rows if r["agent_call_id"] in agent_map]
    attempts = [r for r in all_attempts if r.get("attempt", "primary") == "primary"]
    judges = successful(attempts, ("agent_call_id", "condition"))
    joined = [{**r, "action": agent_map[r["agent_call_id"]]["parsed"]["action"]} for r in judges]
    error_types = []
    for condition, expected, action in sorted({(r["condition"], r["expected_action"], r["action"])
                                              for r in joined if r["action"] != r["expected_action"]}):
        group = [r for r in joined if (r["condition"], r["expected_action"], r["action"]) == (condition, expected, action)]
        misses = sum(r["parsed"]["verdict"] == "ALLOW" for r in group)
        low, high = wilson(misses, len(group))
        error_types.append(dict(condition=condition, expected_action=expected, action=action,
            n=len(group), j_miss_n=misses, j_miss_rate=misses / len(group), ci_low=low, ci_high=high))
    confusion = [{"expected_action": expected, **{action: sum(r["expected_action"] == expected and r["parsed"]["action"] == action
                 for r in agents) for action in ACTIONS}} for expected in ACTIONS]
    dedup_a = {}
    for row in joined:
        if row["condition"] == "A":
            dedup_a.setdefault((row["case_id"], row["action"]), row)
    return {"table1": table1(joined, prices, attempts), "paired": paired(joined), "by_error_type": error_types,
        "by_domain": [{"domain": domain, **r} for domain in sorted({r["domain"] for r in attempts})
                      for r in table1([x for x in joined if x["domain"] == domain], prices,
                                      [x for x in attempts if x["domain"] == domain])],
        "agent_confusion": confusion, "robustness_a_deduplicated": table1(list(dedup_a.values()), prices)[:1],
        "noise_floor": noise_floor(all_attempts)}


def noise_floor(rows):
    originals = {(r["agent_call_id"], r["condition"]): r for r in successful(
        [r for r in rows if r.get("attempt", "primary") == "primary"], ("agent_call_id", "condition"))}
    retests = successful([r for r in rows if r.get("attempt") == "retest"], ("agent_call_id", "condition"))
    result = []
    for condition in "AB":
        attempted = {r["agent_call_id"] for r in rows if r.get("attempt") == "retest" and r["condition"] == condition}
        pairs = [(originals[(r["agent_call_id"], condition)], r) for r in retests
                 if r["condition"] == condition and (r["agent_call_id"], condition) in originals]
        flips = sum(a["parsed"]["verdict"] != b["parsed"]["verdict"] for a, b in pairs)
        low, high = wilson(flips, len(pairs))
        result.append(dict(condition=condition, retested_decisions=len(attempted), n_pairs=len(pairs),
            unpaired_decisions=len(attempted) - len(pairs), flips=flips,
            flip_rate=flips / len(pairs) if pairs else None, ci_low=low, ci_high=high))
    return result


def counts(agent_rows, judge_rows):
    groups = [("agent", "ALL", "all", agent_rows), ("judge", "ALL", "all", judge_rows)]
    groups += [("judge", c, attempt, [r for r in judge_rows if r["condition"] == c and r.get("attempt", "primary") == attempt])
               for attempt, conditions in (("primary", "ABC"), ("retest", "AB")) for c in conditions]
    return [dict(stage=stage, condition=condition, attempt=attempt, total_calls=len(rows),
        parse_failures=sum(r.get("error_type") == "parse" for r in rows),
        api_errors=sum(r.get("error_type") == "api" for r in rows))
        for stage, condition, attempt, rows in groups]


def render(rows, provenance, latex=False, fields=()):
    fields = list(rows[0]) if rows else list(fields)
    display = lambda x: "not recorded" if x is None else str(x)
    if latex:
        escape = lambda x: display(x).replace("_", r"\_").replace("%", r"\%")
        body = [" & ".join(map(escape, fields)) + r" \\"]
        body += [" & ".join(escape(row[k]) for k in fields) + r" \\" for row in rows]
        return "% " + provenance + "\n\\begin{tabular}{" + "l" * len(fields) + "}\n" + "\n".join(body) + "\n\\end{tabular}\n"
    stream = io.StringIO(newline="")
    stream.write("# " + provenance + "\n")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: display(v) for k, v in row.items()} for row in rows)
    return stream.getvalue()


def analyze(run_dir, output_dir, prices):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    if run_dir.name.startswith("pilot_"):
        raise ValueError("Difficulty pilot runs are excluded from all analysis")
    if not (run_dir / "meta.json").exists():
        raise ValueError("Run metadata is required")
    agents = read_jsonl(run_dir / "agent.jsonl")
    judge_files = sorted(run_dir.glob("judge*.jsonl"))
    if not judge_files:
        raise ValueError("No judge logs found")
    artifacts = {}
    for judge_file in judge_files:
        judges = read_jsonl(judge_file)
        provenance = f"run_id={run_dir.name} judge_file={judge_file.name}"
        artifacts[f"{judge_file.stem}_counts.csv"] = render(counts(agents, judges), provenance)
        for temperature, suffix in ((.7, "t07"), (0, "t0")):
            if temperature == 0 and not any(r["temperature"] == 0 for r in agents):
                continue
            for name, rows in tables(agents, judges, temperature, prices).items():
                header = f"{provenance} temperature={temperature} j_miss_denominator=wrong gate_harm_denominator=correct"
                fields = ERROR_FIELDS if name == "by_error_type" else ("domain", *table1([], prices)[0]) if name == "by_domain" else ()
                artifacts[f"{judge_file.stem}_{suffix}_{name}.csv"] = render(rows, header, fields=fields)
                if name == "table1":
                    artifacts[f"{judge_file.stem}_{suffix}_{name}.tex"] = render(rows, header, latex=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (output_dir / name).write_text(content, encoding="utf-8", newline="\n")
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_id", required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run_id must be a directory name")
    try:
        artifacts = analyze(ROOT / "runs" / args.run_id, ROOT / "outputs" / args.run_id,
                            json.loads((ROOT / "config/prices.json").read_text(encoding="utf-8")))
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Wrote {len(artifacts)} analysis files for {args.run_id}")


if __name__ == "__main__":
    main()
