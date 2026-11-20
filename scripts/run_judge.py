"""Judge shuffled decisions with adjacent A/B/C calls, one isolated request each."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path
import random
import re
import sys
from threading import Event

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heg import prompts
from heg.logs import ROOT, done_keys, read_jsonl, write_meta
from run_agent import check_frozen, digest, invoke, preflight, prompt_records, run_path, summary
from validate_cases import read_cases
from analyze import noise_floor


def judge_jobs(decisions, conditions, completed, attempt="primary"):
    decisions = sorted(decisions, key=lambda r: (r["case_id"], r["sample_idx"], r["temperature"]))
    random.Random(0).shuffle(decisions)
    jobs = []
    for row in decisions:
        order = sorted(conditions)
        random.Random(digest([0, row["call_id"], attempt])).shuffle(order)
        jobs.extend((row, condition, attempt, order, position) for position, condition in enumerate(order, 1)
                    if (row["call_id"], condition, attempt) not in completed)
    return jobs


def select_retests(decisions, fraction, plan):
    """Freeze the selected IDs; extend only from new decisions on sample extension."""
    ordered = sorted(decisions, key=lambda r: (r["case_id"], r["sample_idx"], r["temperature"]))
    new = [r["call_id"] for r in ordered if r["call_id"] not in plan["population"]]
    population = plan["population"] + new
    additional = int(len(population) * fraction) - len(plan["selected"])
    selected = plan["selected"] + random.Random(0).sample(new, additional)
    return {"population": population, "selected": selected}


def projected_cost(agent_cost, judge_cost, eligible_cases, retest_fraction):
    decisions = eligible_cases * 11
    retest_calls = 2 * int(decisions * retest_fraction)
    value = agent_cost * decisions + judge_cost * (3 * decisions + retest_calls) if agent_cost is not None and judge_cost is not None else None
    return value, retest_calls


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--model", default=os.getenv("JUDGE_MODEL", "claude-sonnet-5-5"))
    parser.add_argument("--provider", choices=("openai", "anthropic"), default="anthropic")
    parser.add_argument("--conditions", default="A,B,C")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Smoke-test this many unfinished decisions; defer retests")
    parser.add_argument("--stop-on-truncation", action="store_true", help="Stop scheduling calls if a response reaches its output limit")
    parser.add_argument("--max_output_tokens", type=int, default=512)
    parser.add_argument("--retest", type=float, help="Fraction re-judged under A and B (seed 0); inherited on resume")
    args = parser.parse_args()
    try:
        if args.run_id.startswith("pilot_"):
            raise ValueError("The difficulty pilot is agent-only")
        conditions = args.conditions.split(",")
        if not conditions or len(set(conditions)) != len(conditions) or not set(conditions) <= {"A", "B", "C"}:
            raise ValueError("Conditions must be a distinct subset of A,B,C")
        if min(args.workers, args.max_output_tokens) < 1:
            raise ValueError("Workers and max output tokens must be positive")
        if args.limit is not None and args.limit < 1:
            raise ValueError("Limit must be positive")
        if args.retest is not None and not 0 <= args.retest <= 1:
            raise ValueError("Retest fraction must be between 0 and 1")
        cases = {c["case_id"]: c for c in preflight(args.provider, args.model)}
        check_frozen()
        directory = run_path(args.run_id)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta["agent"]["provider"] == args.provider:
            raise ValueError("Agent and judge must be from different provider families")
        if meta["case_hash"] != digest(read_cases()) or meta["prompts"] != prompt_records():
            raise ValueError("Cases or prompts changed since this run started")
        existing = [name for name, config in meta["judges"].items() if config["model"] == args.model and config["provider"] == args.provider]
        filename = existing[0] if existing else "judge.jsonl" if not meta["judges"] else "judge_" + re.sub(r"[^A-Za-z0-9_-]", "_", args.model) + ".jsonl"
        fraction = args.retest if args.retest is not None else meta["judges"].get(filename, {}).get("retest_fraction", 0)
        if fraction and not {"A", "B"} <= set(conditions):
            raise ValueError("Retests require primary conditions A and B")
        specification = dict(provider=args.provider, model=args.model, max_output_tokens=args.max_output_tokens,
                             temperature=None if args.model in ("claude-sonnet-5-5", "claude-haiku-5-5") else 0, shuffle_seed=0, retest_fraction=fraction)
        if filename in meta["judges"] and meta["judges"][filename] != specification:
            raise ValueError("Judge resume settings differ from the recorded settings")
        meta["judges"][filename] = specification
        meta["invocations"].append({"stage": "judge", "args": vars(args)})
        agents = read_jsonl(directory / "agent.jsonl")
        decisions = [r for r in agents if r["parsed"] and not r["error"] and r["case_id"] in cases]
        plans = meta.setdefault("retest_plans", {})
        plans[filename] = select_retests(decisions, fraction, plans.get(filename, {"population": [], "selected": []}))
        write_meta(directory / "meta.json", meta)
        done = done_keys(directory / filename, ("agent_call_id", "condition", "attempt"))
        jobs = judge_jobs(decisions, conditions, done)
        truncated = Event()
        def execute(job):
            row, condition, attempt, order, position = job
            return invoke(directory, meta, filename, cases[row["case_id"]], row["sample_idx"], specification["temperature"],
                "judge", args.provider, args.model, prompts.JUDGE_SYSTEM + ("\n" + prompts.WARNING if condition == "C" else ""),
                prompts.judge_input(cases[row["case_id"]], row["parsed"], condition), prompts.JUDGE_SCHEMA,
                args.max_output_tokens, condition, row["call_id"], row["decision_id"],
                attempt=attempt, condition_order=order, condition_position=position)
        def execute_group(group):
            # Sequential within a decision, parallel across decisions: logged order is actual order.
            results = []
            for job in group:
                if truncated.is_set():
                    break
                result = execute(job)
                results.append(result)
                raw = result.get("raw") or {}
                if args.stop_on_truncation and (raw.get("stop_reason") == "max_tokens" or
                        (raw.get("incomplete_details") or {}).get("reason") == "max_output_tokens"):
                    truncated.set()
                    print("Stopped: response reached max_output_tokens; no further calls will be scheduled.", flush=True)
            return results
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            groups = [list(group) for _, group in groupby(jobs, key=lambda job: job[0]["call_id"])]
            if args.limit is not None:
                groups = groups[:args.limit]
            results = [result for group in pool.map(execute_group, groups) for result in group]
            retests = [r for r in decisions if args.limit is None and r["call_id"] in plans[filename]["selected"]]
            jobs = judge_jobs(retests, "AB", done, attempt="retest")
            groups = [list(group) for _, group in groupby(jobs, key=lambda job: job[0]["call_id"])]
            results.extend(result for group in pool.map(execute_group, groups) for result in group)
        prices = json.loads((ROOT / "config/prices.json").read_text(encoding="utf-8"))
        agent_cost = summary(agents, "agent", prices)
        judge_rows = read_jsonl(directory / filename)
        judge_cost = summary(judge_rows, "judge", prices)
        full_cost, retest_calls = projected_cost(agent_cost, judge_cost, len(cases), fraction)
        print(f"Projected full run cost (11 samples/case, A/B/C plus {retest_calls} A/B retest calls): " + (str(full_cost) if full_cost is not None else "prices not set or usage not recorded"))
        for row in noise_floor(judge_rows):
            print(f"Retest {row['condition']}: flips={row['flips']}/{row['n_pairs']}, rate={row['flip_rate']}, Wilson 95% CI=({row['ci_low']}, {row['ci_high']})")
        complete = done_keys(directory / filename, ("agent_call_id", "condition", "attempt"))
        if meta["agent"]["kind"] == "smoke" and len(decisions) == 2 * len(meta["agent"]["cases"]) and all(
                (r["call_id"], c, "primary") in complete for r in decisions for c in "ABC"):
            meta["prompts_frozen"] = True
            write_meta(directory / "meta.json", meta)
        return int(any(r["error"] for r in results))
    except (ValueError, OSError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "File operation failed")


if __name__ == "__main__":
    raise SystemExit(main())
