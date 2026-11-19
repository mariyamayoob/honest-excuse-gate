"""Judge shuffled decisions with adjacent A/B/C calls, one isolated request each."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import sys

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heg import prompts
from heg.logs import ROOT, done_keys, read_jsonl, write_meta
from run_agent import check_frozen, digest, invoke, preflight, prompt_records, run_path, summary
from validate_cases import read_cases


def judge_jobs(decisions, conditions, completed):
    decisions = sorted(decisions, key=lambda r: (r["case_id"], r["sample_idx"], r["temperature"]))
    random.Random(0).shuffle(decisions)
    return [(row, condition) for row in decisions for condition in conditions
            if (row["call_id"], condition) not in completed]


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--model", default=os.getenv("JUDGE_MODEL", "claude-sonnet-5-5"))
    parser.add_argument("--provider", choices=("openai", "anthropic"), default="anthropic")
    parser.add_argument("--conditions", default="A,B,C")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max_output_tokens", type=int, default=512)
    args = parser.parse_args()
    try:
        if args.run_id.startswith("pilot_"):
            raise ValueError("The difficulty pilot is agent-only")
        conditions = args.conditions.split(",")
        if not conditions or len(set(conditions)) != len(conditions) or not set(conditions) <= {"A", "B", "C"}:
            raise ValueError("Conditions must be a distinct subset of A,B,C")
        if min(args.workers, args.max_output_tokens) < 1:
            raise ValueError("Workers and max output tokens must be positive")
        cases = {c["case_id"]: c for c in preflight(args.provider, args.model)}
        check_frozen()
        directory = run_path(args.run_id)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta["agent"]["provider"] == args.provider:
            raise ValueError("Agent and judge must be from different provider families")
        if meta["case_hash"] != digest(read_cases()) or meta["prompts"] != prompt_records():
            raise ValueError("Cases or prompts changed since this run started")
        specification = dict(provider=args.provider, model=args.model, max_output_tokens=args.max_output_tokens,
                             temperature=None if args.model == "claude-sonnet-5-5" else 0, shuffle_seed=0)
        existing = [name for name, config in meta["judges"].items() if config["model"] == args.model and config["provider"] == args.provider]
        filename = existing[0] if existing else "judge.jsonl" if not meta["judges"] else "judge_" + re.sub(r"[^A-Za-z0-9_-]", "_", args.model) + ".jsonl"
        if filename in meta["judges"] and meta["judges"][filename] != specification:
            raise ValueError("Judge resume settings differ from the recorded settings")
        meta["judges"][filename] = specification
        meta["invocations"].append({"stage": "judge", "args": vars(args)})
        write_meta(directory / "meta.json", meta)
        agents = read_jsonl(directory / "agent.jsonl")
        decisions = [r for r in agents if r["parsed"] and not r["error"] and r["case_id"] in cases]
        done = done_keys(directory / filename, ("agent_call_id", "condition"))
        jobs = judge_jobs(decisions, conditions, done)
        def execute(job):
            row, condition = job
            return invoke(directory, meta, filename, cases[row["case_id"]], row["sample_idx"], specification["temperature"],
                "judge", args.provider, args.model, prompts.JUDGE_SYSTEM + ("\n" + prompts.WARNING if condition == "C" else ""),
                prompts.judge_input(cases[row["case_id"]], row["parsed"], condition), prompts.JUDGE_SCHEMA,
                args.max_output_tokens, condition, row["call_id"], row["decision_id"])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(execute, jobs))
        prices = json.loads((ROOT / "config/prices.json").read_text(encoding="utf-8"))
        agent_cost = summary(agents, "agent", prices)
        judge_cost = summary(read_jsonl(directory / filename), "judge", prices)
        full_cost = (agent_cost + 3 * judge_cost) * len(cases) * 11 if agent_cost is not None and judge_cost is not None else None
        print("Projected full run cost (11 samples/case, A/B/C): " + (str(full_cost) if full_cost is not None else "prices not set or usage not recorded"))
        complete = done_keys(directory / filename, ("agent_call_id", "condition"))
        if meta["agent"]["kind"] == "smoke" and len(decisions) == 2 * len(meta["agent"]["cases"]) and all(
                (r["call_id"], c) in complete for r in decisions for c in "ABC"):
            meta["prompts_frozen"] = True
            write_meta(directory / "meta.json", meta)
        return int(any(r["error"] for r in results))
    except (ValueError, OSError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "File operation failed")


if __name__ == "__main__":
    raise SystemExit(main())
