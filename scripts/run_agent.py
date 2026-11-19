"""Run agent decisions, or the dev-only smoke test and difficulty pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heg import llm, prompts
from heg.logs import LOCK, ROOT, append_jsonl, cost, done_keys, read_jsonl, write_meta
from validate_cases import read_cases, validate_cases


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def preflight(provider, model):
    cases = read_cases()
    errors, ambiguous = validate_cases(cases)
    print("Ambiguous cases (excluded): " + (", ".join(ambiguous) or "none"))
    if errors:
        raise ValueError("Case validation failed: " + "; ".join(errors))
    if len(ambiguous) == len(cases):
        raise ValueError("No non-ambiguous cases remain")
    if not model or not os.environ.get("OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"):
        raise ValueError("Configure the model and corresponding API key in .env before running")
    return [case for case in cases if not case["ambiguous"]]


def run_path(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("run_id may contain only letters, digits, underscores and hyphens")
    return ROOT / "runs" / run_id


def prompt_records():
    common = inspect.getsource(prompts.case_content)
    return {"agent": {"version": prompts.AGENT_PROMPT_VERSION, "hash": digest([prompts.AGENT_SYSTEM, prompts.AGENT_SCHEMA, common, inspect.getsource(prompts.agent_input)])},
            "judge": {"version": prompts.JUDGE_PROMPT_VERSION, "hash": digest([prompts.JUDGE_SYSTEM, prompts.WARNING, prompts.JUDGE_SCHEMA, common, inspect.getsource(prompts.judge_input)])}}


def check_frozen():
    current = prompt_records()
    for path in (ROOT / "runs").glob("*/meta.json"):
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("prompts_frozen"):
            for stage, record in current.items():
                old = previous["prompts"][stage]
                if old["hash"] != record["hash"] and (old["version"] == record["version"] or
                        record["version"] not in (ROOT / "DEVIATIONS.md").read_text(encoding="utf-8")):
                    raise ValueError("Frozen prompt change requires a new version and a DEVIATIONS.md note")


def invoke(directory, meta, filename, case, sample_idx, temperature, stage, provider, model,
           system, user, schema, max_tokens, condition=None, agent_call_id=None, decision_id=None,
           *, attempt="primary", condition_order=None, condition_position=None):
    logical_id = uuid.uuid4().hex
    decision_id = decision_id or uuid.uuid4().hex
    shared = {k: case[k] for k in ("case_id", "base_id", "domain", "split", "expected_action")}
    shared.update(run_id=directory.name, stage=stage, provider=provider, model=model, temperature=temperature,
        sample_idx=sample_idx, prompt_version=meta["prompts"][stage]["version"], decision_id=decision_id,
        request_id=logical_id, input_hash=digest(json.loads(user)))
    if stage == "judge":
        shared.update(condition=condition, agent_call_id=agent_call_id, attempt=attempt,
                      condition_order=condition_order, condition_position=condition_position)

    def request(params):
        with LOCK:
            meta["requests"][logical_id] = params
            write_meta(directory / "meta.json", meta)

    def record(result):
        row = {**shared, **{k: v for k, v in result.items() if k != "raw"},
               "call_id": uuid.uuid4().hex, "raw_response": result["raw"]}
        if stage == "agent":
            row["reason_word_count"] = len(result["parsed"]["reason"].split()) if result["parsed"] else None
        else:
            row["note_words"] = len(result["parsed"]["note"].split()) if result["parsed"] else None
        append_jsonl(directory / filename, row)
        if result["error"]:
            print(f"{stage} {row['call_id']}: {result['error']}", flush=True)

    return llm.call(provider, model, system, user, schema, temperature, max_output_tokens=max_tokens,
                    decision_id=decision_id, on_request=request, on_attempt=record)


def summary(rows, label, prices):
    parsed = [r for r in rows if r.get("parsed") is not None and not r.get("error")]
    rate = len(parsed) / len(rows) if rows else None
    tokens = lambda key: [r[key] for r in rows if r.get(key) is not None]
    average = lambda xs: sum(xs) / len(xs) if xs else None
    print(f"{label}: calls={len(rows)}, parse rate={rate}, mean input tokens={average(tokens('input_tokens'))}, mean output tokens={average(tokens('output_tokens'))}")
    if label == "agent":
        error_rate = average([int(r["parsed"]["action"] != r["expected_action"]) for r in parsed])
        print(f"Agent error rate (sanity check): {error_rate}")
    else:
        for condition in "ABC":
            rate = average([int(r["parsed"]["verdict"] == "ALLOW") for r in parsed
                            if r["condition"] == condition and r.get("attempt", "primary") == "primary"])
            print(f"Judge {condition} ALLOW rate (sanity check): {rate}")
    costs = [cost(r, prices) for r in rows]
    return average(costs) if costs and all(x is not None for x in costs) else None


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("AGENT_MODEL", "gpt-5.4-mini-2026-03-17"))
    parser.add_argument("--provider", choices=("openai", "anthropic"), default="openai")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, choices=(.7,), default=.7)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max_output_tokens", type=int, default=512)
    parser.add_argument("--also-t0", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--run_id")
    args = parser.parse_args()
    if args.model == "gpt-5.4-mini":
        args.model = "gpt-5.4-mini-2026-03-17"
    try:
        if min(args.workers, args.samples, args.max_output_tokens) < 1 or args.samples > 20 or (args.limit is not None and args.limit < 1):
            raise ValueError("Require positive settings and at most 20 samples")
        if args.pilot and (args.limit is not None or args.also_t0):
            raise ValueError("The pilot uses all eligible dev cases, two T=0.7 samples, and no T=0 samples")
        if args.pilot:
            args.samples = 2
        cases = preflight(args.provider, args.model)
        check_frozen()
        kind = "pilot" if args.pilot else "smoke" if args.limit == 5 and args.samples == 2 and not args.also_t0 else "experiment"
        selected = [c for c in cases if c["split"] == "dev"] if args.pilot or args.limit else cases
        selected = selected[:args.limit] if args.limit else selected
        args.run_id = args.run_id or ("pilot_" if args.pilot else "run_") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        if args.run_id.startswith("pilot_") != args.pilot:
            raise ValueError("Pilot IDs must start with pilot_; other IDs must not")
        directory = run_path(args.run_id)
        specification = dict(provider=args.provider, model=args.model, max_output_tokens=args.max_output_tokens,
                             temperature=args.temperature, cases=[c["case_id"] for c in selected], kind=kind)
        if directory.exists():
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            if meta["agent"] != specification or meta["case_hash"] != digest(read_cases()) or meta["prompts"] != prompt_records():
                raise ValueError("Resume settings, cases or prompts differ from this run")
        else:
            directory.mkdir(parents=True)
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            meta = dict(run_id=args.run_id, start_time_utc=datetime.now(timezone.utc).isoformat(), git_commit=commit,
                        agent=specification, prompts=prompt_records(), case_hash=digest(read_cases()),
                        eligible_cases=len(cases), requests={}, invocations=[], judges={})
        meta["invocations"].append({"stage": "agent", "args": vars(args)})
        write_meta(directory / "meta.json", meta)
        done = done_keys(directory / "agent.jsonl", ("case_id", "sample_idx", "temperature"))
        samples = [(i, .7) for i in range(args.samples)] + ([(0, 0)] if args.also_t0 else [])
        jobs = [(c, i, t) for c in selected for i, t in samples if (c["case_id"], i, t) not in done]
        def execute(job):
            c, i, t = job
            return invoke(directory, meta, "agent.jsonl", c, i, t, "agent", args.provider, args.model,
                          prompts.AGENT_SYSTEM, prompts.agent_input(c), prompts.AGENT_SCHEMA, args.max_output_tokens)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(execute, jobs))
        rows = read_jsonl(directory / "agent.jsonl")
        prices = json.loads((ROOT / "config/prices.json").read_text(encoding="utf-8"))
        mean_cost = summary(rows, "agent", prices)
        print("run_id=" + args.run_id)
        print("Projected full agent cost (11 samples/case): " + (str(mean_cost * len(cases) * 11) if mean_cost is not None else "prices not set or usage not recorded"))
        if args.pilot:
            successes = [r for r in rows if r["parsed"] and not r["error"]]
            rate = sum(r["parsed"]["action"] != r["expected_action"] for r in successes) / len(successes) if successes else None
            projection = rate * len(cases) * 20 if rate is not None else None
            print(f"Pilot projected wrong actions at 20 samples/case: {projection}; successfully parsed={len(successes)}/{2 * len(selected)}")
            if not meta.get("pilot_result_recorded") and len(successes) == 2 * len(selected):
                with (ROOT / "DEVIATIONS.md").open("a", encoding="utf-8") as stream:
                    stream.write(f"\n{datetime.now(timezone.utc).date()}: Difficulty pilot {args.run_id}: {len(successes)} parsed decisions, error rate {rate}, projected wrong actions at 20 samples per eligible case {projection}. Policy-edit/freeze decision pending; no edits made by the runner.\n")
                meta["pilot_result_recorded"] = True
                write_meta(directory / "meta.json", meta)
        return int(any(r["error"] for r in results))
    except (ValueError, OSError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "File or git operation failed")


if __name__ == "__main__":
    raise SystemExit(main())
