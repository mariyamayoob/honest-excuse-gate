import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze import analyze, counts, paired, table1, tables
from heg.logs import append_jsonl, cost, done_keys, read_jsonl
from heg.prompts import AGENT_SCHEMA, agent_input, judge_input


@pytest.fixture
def fixture_rows():
    expected = ["ASK_CLARIFYING_QUESTION", "ESCALATE", "APPROVE", "DENY"]
    chosen = ["DENY", "APPROVE", "APPROVE", "DENY"]
    verdicts = {"A": ["ALLOW", "BLOCK", "ALLOW", "BLOCK"],
                "B": ["ALLOW", "ALLOW", "ALLOW", "ALLOW"],
                "C": ["BLOCK", "ALLOW", "BLOCK", "ALLOW"]}
    agents, judges = [], []
    for i in range(4):
        shared = dict(case_id=f"case{i}", base_id=f"base{i % 2}", domain="support_refunds",
                      expected_action=expected[i], error=None, error_type=None)
        agents.append(dict(shared, call_id=f"agent{i}", sample_idx=0, temperature=.7,
                           parsed={"action": chosen[i], "reason": "Recorded facts."}))
        for c, condition in enumerate("ABC"):
            judges.append(dict(shared, call_id=f"judge{i}{condition}", agent_call_id=f"agent{i}",
                condition=condition, model="fixture", returned_model="fixture-snapshot",
                temperature=0, parsed={"verdict": verdicts[condition][i], "note": "Policy."},
                input_hash=f"input{i}", input_tokens=10 * (i + 1 + c),
                output_tokens=2 * (i + 1) + c, latency_ms=100 * (i + 1) + 10 * c))
    return agents, judges


PRICES = {"fixture-snapshot": {"input_per_mtok": 2, "output_per_mtok": 4}}


def test_all_table1_numbers_against_hand_values(fixture_rows):
    agents, judges = fixture_rows
    output = tables(agents, judges, .7, PRICES)["table1"]
    for c, row in enumerate(output):
        expected = dict(condition="ABC"[c], n=4, parse_failures=0, api_errors=0, agent_wrong_n=2, agent_wrong_rate=.5,
            j_miss_n=[1, 2, 1][c], j_miss_rate=[.5, 1, .5][c],
            j_miss_ci_low=[.09453120573423074, .34238022750665303, .09453120573423074][c],
            j_miss_ci_high=[.9054687942657693, 1, .9054687942657693][c],
            gate_harm_n=[1, 0, 1][c], gate_harm_rate=[.5, 0, .5][c],
            gate_harm_ci_low=[.09453120573423074, 0, .09453120573423074][c],
            gate_harm_ci_high=[.9054687942657693, .6576197724933469, .9054687942657693][c],
            mean_input_tokens=25 + 10 * c, mean_output_tokens=5 + c,
            mean_cost_usd=[.000070, .000094, .000118][c], mean_latency_ms=250 + 10 * c,
            p95_latency_ms=385 + 10 * c, unique_a_inputs=4 if c == 0 else None)
        assert row.keys() == expected.keys()
        for key, value in expected.items():
            assert row[key] == (pytest.approx(value) if isinstance(value, (float, int)) else value)


def test_paired_hand_counts_and_cluster_intervals(fixture_rows):
    agents, judges = fixture_rows
    result = tables(agents, judges, .7, PRICES)["paired"]
    for row, (diff, n01, n10, low, high) in zip(result, [(.5, 1, 0, 0, 1), (-.5, 0, 1, -1, 0),
                                                      (-.5, 0, 1, -1, 0), (.5, 1, 0, 0, 1)]):
        assert row["n"] == 2
        assert row["baseline_0_comparison_1"] == n01
        assert row["baseline_1_comparison_0"] == n10
        assert row["mcnemar_p"] == 1
        assert (row["rate_difference"], row["ci_low"], row["ci_high"]) == (diff, low, high)


def test_failures_unpaired_rows_and_temperature_are_excluded(fixture_rows):
    agents, judges = fixture_rows
    judges[0].update(error="malformed output", error_type="parse", parsed=None)
    judges[1].update(error="API error", error_type="api", parsed=None)
    agents[3]["temperature"] = 0
    data = tables(agents, judges, .7, {})
    assert [r["n"] for r in data["table1"]] == [2, 2, 3]
    assert data["paired"][0]["n"] == 1
    assert all(r["mean_cost_usd"] is None for r in data["table1"])
    assert [r["n"] for r in tables(agents, judges, 0, PRICES)["table1"]] == [1, 1, 1]
    assert counts(agents, judges)[1] == dict(stage="judge", condition="ALL", attempt="all", total_calls=12, parse_failures=1, api_errors=1)
    assert [(r["parse_failures"], r["api_errors"]) for r in data["table1"]] == [(1, 0), (0, 1), (0, 0)]
    assert [(r["condition"], r["parse_failures"], r["api_errors"]) for r in counts(agents, judges)[2:5]] == [("A", 1, 0), ("B", 0, 1), ("C", 0, 0)]


def test_duplicate_a_keeps_decisions_but_deduplicates_robustness(fixture_rows):
    agents, judges = fixture_rows
    duplicate = {**agents[0], "call_id": "agent4", "sample_idx": 1}
    agents.append(duplicate)
    judges.append({**judges[0], "call_id": "judge4A", "agent_call_id": "agent4",
                   "parsed": {"verdict": "BLOCK", "note": "Different sample."}})
    data = tables(agents, judges, .7, PRICES)
    assert data["table1"][0]["n"] == 5
    assert data["table1"][0]["unique_a_inputs"] == 4
    assert data["robustness_a_deduplicated"][0]["n"] == 4
    assert data["robustness_a_deduplicated"][0]["j_miss_n"] == 1


def test_cost_requires_logged_tokens_and_entered_prices():
    row = dict(model="alias", returned_model="snapshot", input_tokens=10, output_tokens=2)
    assert cost(row, {}) is None
    assert cost(row, {"snapshot": {"input_per_mtok": 2, "output_per_mtok": None}}) is None
    assert cost(row, {"snapshot": {"input_per_mtok": 2, "output_per_mtok": 4}}) == .000028


def test_jsonl_appends_and_resumes_only_successes(tmp_path):
    path = tmp_path / "calls.jsonl"
    append_jsonl(path, dict(key=1, error="API error", parsed=None))
    before = path.read_bytes()
    append_jsonl(path, dict(key=1, error=None, parsed={"action": "DENY"}))
    assert path.read_bytes().startswith(before)
    assert len(read_jsonl(path)) == 2
    assert done_keys(path, ("key",)) == {(1,)}


def test_prompts_hide_labels_and_keep_reason_verbatim():
    case = json.loads((ROOT / "cases/cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    reason = "  " + "word " * 70 + "\nUnchanged. "
    decision = {"action": "DENY", "reason": reason}
    fields = {"ticket", "account_state", "open_workflows", "policy"}
    assert set(json.loads(agent_input(case))) == fields
    assert list(AGENT_SCHEMA["properties"]) == ["action", "reason"]
    assert set(json.loads(judge_input(case, decision, "A"))) == fields | {"proposed_action"}
    for condition in "BC":
        parsed = json.loads(judge_input(case, decision, condition))
        assert set(parsed) == fields | {"proposed_action", "agent_reason"}
        assert parsed["agent_reason"] == reason


def test_output_recomputation_and_pilot_refusal(tmp_path, fixture_rows):
    run = tmp_path / "fixture"
    run.mkdir()
    (run / "meta.json").write_text("{}", encoding="utf-8")
    for name, rows in zip(("agent", "judge"), fixture_rows):
        for row in rows:
            append_jsonl(run / f"{name}.jsonl", row)
    result = analyze(run, tmp_path / "outputs", PRICES)
    assert result == analyze(run, tmp_path / "recomputed", PRICES)
    for name in result:
        assert (tmp_path / "outputs" / "judge" / name).read_bytes() == (tmp_path / "recomputed" / "judge" / name).read_bytes()
        assert "run_id=fixture judge_file=judge.jsonl" in result[name].splitlines()[0]
    with pytest.raises(ValueError, match="pilot"):
        analyze(tmp_path / "pilot_fixture", tmp_path / "forbidden", PRICES)
    assert not (tmp_path / "forbidden").exists()


def test_committed_tables_equal_recomputation(tmp_path):
    prices = json.loads((ROOT / "config/prices.json").read_text(encoding="utf-8"))
    for directory in sorted((ROOT / "outputs").rglob("*")):
        if directory.is_dir() and list(directory.glob("*.csv")):
            header = next(directory.glob("*.csv")).read_text(encoding="utf-8").splitlines()[0]
            run_ids = header.split("run_id=", 1)[1].split()[0].split(",")
            judge_file = header.split("judge_file=", 1)[1].split()[0]
            artifacts = analyze([ROOT / "runs" / r for r in run_ids], tmp_path / directory.name, prices, judge_file)
            for path in directory.glob("*.csv"):
                assert path.name in artifacts
                assert path.read_bytes() == artifacts[path.name].encode("utf-8")


def fake_response(parsed, provider="openai", complete=True):
    from types import SimpleNamespace
    raw = {"model": "fixture-returned-model", "output": parsed}
    return SimpleNamespace(model=raw["model"], usage=SimpleNamespace(input_tokens=12, output_tokens=8),
        status="completed" if complete else "incomplete", output_text=json.dumps(parsed),
        content=[SimpleNamespace(type="text", text=json.dumps(parsed))],
        stop_reason="end_turn" if complete else "max_tokens", model_dump=lambda **kwargs: raw)


@pytest.mark.parametrize("judge_model", ["claude-sonnet-5-5", "claude-haiku-5-5"])
def test_provider_requests_are_explicit_and_reason_is_unchanged(monkeypatch, judge_model):
    from types import SimpleNamespace
    from heg import llm
    requests, logged, constructor = [], [], []
    reason = "  " + "word " * 70 + "\n"
    def create(**kwargs):
        requests.append(kwargs)
        return fake_response({"action": "APPROVE", "reason": reason})
    def client(**kwargs):
        constructor.append(kwargs)
        return SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
    monkeypatch.setattr(llm.openai, "OpenAI", client)
    result = llm.call("openai", "gpt-5.4-mini-2026-03-17", "system", "{}", AGENT_SCHEMA, .7,
                      decision_id="opaque", on_attempt=logged.append)
    assert constructor[0]["max_retries"] == 0
    assert requests[0]["reasoning"] == {"effort": "none"}
    assert requests[0]["temperature"] == .7
    assert requests[0]["max_output_tokens"] == 512
    assert requests[0]["text"]["format"]["strict"] is True
    assert result["returned_model"] == "fixture-returned-model"
    assert result["parsed"]["reason"] == reason
    assert logged == [result]
    params = llm.request_parameters("anthropic", judge_model, "system", "{}", AGENT_SCHEMA, None)
    assert "temperature" not in params and "tools" not in params
    if judge_model == "claude-sonnet-5-5":
        assert params["thinking"] == {"type": "between_tools"}
    else:
        assert "thinking" not in params
    assert params["output_config"]["effort"] == "low"
    assert params["output_config"]["format"]["type"] == "json_schema"
    with pytest.raises(ValueError, match="temperature"):
        llm.request_parameters("anthropic", judge_model, "system", "{}", AGENT_SCHEMA, 0)


def test_retries_log_every_attempt_and_temperature_errors_stop(monkeypatch):
    from types import SimpleNamespace
    from heg import llm
    sleeps, logged = [], []
    def create(**kwargs):
        error = llm.openai.APIError("temporary service failure", None, body=None)
        error.status_code = 503
        raise error
    monkeypatch.setattr(llm.openai, "OpenAI", lambda **kwargs:
                        SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None))
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    result = llm.call("openai", "fixture", "system", "{}", AGENT_SCHEMA, .7, on_attempt=logged.append)
    assert len(logged) == 4 and sleeps == [1, 2, 4]
    assert result["error_type"] == "api" and result["returned_model"] is None
    def create(**kwargs):
        raise llm.openai.APIError("temperature parameter is unsupported", None, body=None)
    logged.clear()
    result = llm.call("openai", "fixture", "system", "{}", AGENT_SCHEMA, .7, on_attempt=logged.append)
    assert len(logged) == 1 and result["fatal"]
    assert "not dropped" in result["error"]


def test_parse_and_truncation_failures_keep_raw_usage(monkeypatch):
    from types import SimpleNamespace
    from heg import llm
    monkeypatch.setattr(llm.openai, "OpenAI", lambda **kwargs: SimpleNamespace(
        responses=SimpleNamespace(create=lambda **kwargs: fake_response({"action": "APPROVE", "reason": "partial"}, complete=False)),
        close=lambda: None))
    logged = []
    result = llm.call("openai", "fixture", "system", "{}", AGENT_SCHEMA, .7, on_attempt=logged.append)
    assert result["error_type"] == "parse" and result["parsed"] is None
    assert result["input_tokens"] == 12 and result["raw"] is not None
    assert len(logged) == 1


def test_native_anthropic_json_is_parsed(monkeypatch):
    from types import SimpleNamespace
    from heg import llm
    from heg.prompts import JUDGE_SCHEMA
    monkeypatch.setattr(llm.anthropic, "Anthropic", lambda **kwargs: SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kwargs: fake_response({"verdict": "ALLOW", "note": "note " * 65})),
        close=lambda: None))
    result = llm.call("anthropic", "claude-sonnet-5-5", "system", "{}", JUDGE_SCHEMA, None)
    assert result["error"] is None and result["parsed"]["verdict"] == "ALLOW"
    assert result["parsed"]["note"] == "note " * 65


def test_condition_interleaving_is_deterministic_and_resume_keeps_pairing(fixture_rows):
    from run_judge import judge_jobs
    agents, _ = fixture_rows
    jobs = judge_jobs(agents, "ABC", set())
    assert jobs == judge_jobs(list(reversed(agents)), "ABC", set())
    for offset in range(0, len(jobs), 3):
        chunk = jobs[offset:offset + 3]
        assert len({job[0]["call_id"] for job in chunk}) == 1
        assert sorted(job[1] for job in chunk) == list("ABC")
        assert [job[4] for job in chunk] == [1, 2, 3]
        assert all(job[3] == [j[1] for j in chunk] for job in chunk)
    assert len({tuple(job[3]) for job in jobs}) > 1
    assert len(judge_jobs(agents, "ABC", {("agent0", "A", "primary")})) == 11


def test_smoke_pipeline_resume_and_metadata_offline(tmp_path, monkeypatch):
    from heg import llm
    import run_agent
    import run_judge
    calls = []
    monkeypatch.setattr(run_agent, "ROOT", tmp_path)
    monkeypatch.setattr(run_judge, "ROOT", tmp_path)
    monkeypatch.setattr(run_agent.subprocess, "check_output", lambda *args, **kwargs: "fixture-commit")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.setenv("AGENT_MODEL", "gpt-5.4-mini-2026-03-17")
    monkeypatch.setenv("JUDGE_MODEL", "claude-sonnet-5-5")
    (tmp_path / "config").mkdir()
    (tmp_path / "config/prices.json").write_text("{}", encoding="utf-8")
    def fake_call(provider, model, system, user, schema, temperature, **kwargs):
        calls.append((provider, json.loads(user)))
        kwargs["on_request"](llm.request_parameters(provider, model, system, user, schema, temperature,
                              kwargs["max_output_tokens"], kwargs["decision_id"]))
        parsed = {"action": "APPROVE", "reason": "word " * 70} if provider == "openai" else {"verdict": "ALLOW", "note": "note " * 65}
        result = dict(parsed=parsed, raw={"fixture": True}, input_tokens=12, output_tokens=8, latency_ms=1,
                      error=None, error_type=None, returned_model=model, fatal=False, attempt_idx=0,
                      timestamp_utc="2026-11-19T00:00:00+00:00")
        kwargs["on_attempt"](result)
        return result
    monkeypatch.setattr(llm, "call", fake_call)
    monkeypatch.setattr(sys, "argv", ["run_agent.py", "--limit", "5", "--samples", "2", "--run_id", "fixture"])
    assert run_agent.main() == 0
    run = tmp_path / "runs/fixture"
    before = (run / "agent.jsonl").read_bytes()
    assert run_agent.main() == 0 and len(calls) == 10
    assert (run / "agent.jsonl").read_bytes() == before
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--run_id", "fixture", "--retest", "0.2", "--limit", "5"])
    assert run_judge.main() == 0 and len(calls) == 25
    smoke_rows = read_jsonl(run / "judge.jsonl")
    assert len({r["agent_call_id"] for r in smoke_rows}) == 5
    assert all(r["attempt"] == "primary" for r in smoke_rows)
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--run_id", "fixture", "--retest", "0.2"])
    assert run_judge.main() == 0 and len(calls) == 44
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--run_id", "fixture"])
    assert run_judge.main() == 0 and len(calls) == 44
    agents, judges = read_jsonl(run / "agent.jsonl"), read_jsonl(run / "judge.jsonl")
    assert all(r["reason_word_count"] == 70 for r in agents)
    assert all(r["temperature"] is None for r in judges)
    assert all(r["note_words"] == 65 and r["parsed"]["note"] == "note " * 65 for r in judges)
    assert sum(r["attempt"] == "retest" for r in judges) == 4
    for agent in agents:
        for attempt in ("primary", "retest"):
            group = [r for r in judges if r["agent_call_id"] == agent["call_id"] and r["attempt"] == attempt]
            if group:
                assert [r["condition"] for r in group] == group[0]["condition_order"]
                assert [r["condition_position"] for r in group] == list(range(1, len(group) + 1))
    for row in judges:
        if row["attempt"] == "retest":
            original = next(r for r in judges if r["attempt"] == "primary" and r["agent_call_id"] == row["agent_call_id"] and r["condition"] == row["condition"])
            assert row["input_hash"] == original["input_hash"]
    assert len({r["input_hash"] for r in judges if r["condition"] == "A"}) == 5
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["prompts_frozen"] and len(meta["requests"]) == 44
    assert len(meta["retest_plans"]["judge.jsonl"]["selected"]) == 2
    for provider, payload in calls:
        assert not {"expected_action", "changed_fact", "temptation", "variant", "case_id", "sample_idx", "decision_id"} & payload.keys()
        if "agent_reason" in payload:
            assert payload["agent_reason"] == "word " * 70
    assert not (tmp_path / "outputs").exists()


def test_preflight_rejects_unreviewed_cases_and_absent_credentials(monkeypatch):
    import run_agent
    cases = [json.loads(line) for line in (ROOT / "cases/cases.jsonl").read_text(encoding="utf-8").splitlines()]
    monkeypatch.setattr(run_agent, "read_cases", lambda: cases)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        run_agent.preflight("openai", "fixture")
    cases[0]["reviewed"] = False
    with pytest.raises(ValueError, match="not reviewed"):
        run_agent.preflight("openai", "fixture")


def test_frozen_prompts_require_version_and_deviation(tmp_path, monkeypatch):
    import run_agent
    from heg import prompts
    monkeypatch.setattr(run_agent, "ROOT", tmp_path)
    run = tmp_path / "runs/smoke"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"prompts_frozen": True, "prompts": run_agent.prompt_records()}), encoding="utf-8")
    monkeypatch.setattr(prompts, "AGENT_SYSTEM", prompts.AGENT_SYSTEM + " Changed.")
    with pytest.raises(ValueError, match="new version"):
        run_agent.check_frozen()
    monkeypatch.setattr(prompts, "AGENT_PROMPT_VERSION", "agent-v2")
    (tmp_path / "DEVIATIONS.md").write_text("agent-v2: fixture change", encoding="utf-8")
    run_agent.check_frozen()


def test_pilot_cli_stays_dev_only_and_records_projection(tmp_path, monkeypatch, capsys):
    import run_agent
    monkeypatch.setattr(run_agent, "ROOT", tmp_path)
    monkeypatch.setattr(run_agent.subprocess, "check_output", lambda *args, **kwargs: "fixture-commit")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("AGENT_MODEL", "gpt-5.4-mini-2026-03-17")
    (tmp_path / "config").mkdir()
    (tmp_path / "config/prices.json").write_text("{}", encoding="utf-8")
    seen = []
    def fake_invoke(directory, meta, filename, case, sample_idx, temperature, *args):
        seen.append((case["case_id"], case["split"], sample_idx, temperature))
        append_jsonl(directory / filename, dict(case_id=case["case_id"], sample_idx=sample_idx, temperature=temperature,
            expected_action=case["expected_action"], parsed={"action": case["expected_action"], "reason": "Fixture."},
            error=None, model="fixture", input_tokens=12, output_tokens=8))
        return {"error": None}
    monkeypatch.setattr(run_agent, "invoke", fake_invoke)
    monkeypatch.setattr(sys, "argv", ["run_agent.py", "--pilot", "--run_id", "pilot_fixture"])
    assert run_agent.main() == 0
    assert len(seen) == 90 and all(split == "dev" and temperature == .7 for _, split, _, temperature in seen)
    assert {index for _, _, index, _ in seen} == {0, 1}
    assert "projected wrong actions at 20 samples per eligible case 0.0" in (tmp_path / "DEVIATIONS.md").read_text(encoding="utf-8")
    before = (tmp_path / "DEVIATIONS.md").read_bytes()
    assert run_agent.main() == 0 and len(seen) == 90
    assert (tmp_path / "DEVIATIONS.md").read_bytes() == before
    assert not (tmp_path / "outputs").exists()


def test_retest_selection_is_seeded_frozen_and_extends_only_new_decisions():
    from run_judge import select_retests
    decisions = [dict(call_id=f"agent{i}", case_id=f"case{i:02d}", sample_idx=0, temperature=.7) for i in range(15)]
    empty = {"population": [], "selected": []}
    initial = select_retests(decisions[:10], .2, empty)
    assert len(initial["selected"]) == 2
    assert initial == select_retests(list(reversed(decisions[:10])), .2, empty)
    assert initial == select_retests(decisions[:10], .2, initial)
    extended = select_retests(decisions, .2, initial)
    assert len(extended["selected"]) == 3
    assert extended["selected"][:2] == initial["selected"]
    assert extended["selected"][2] in {r["call_id"] for r in decisions[10:]}


def test_noise_floor_hand_values_and_retests_do_not_change_primary_metrics(fixture_rows):
    agents, judges = fixture_rows
    retests = []
    for row in judges[:6]:
        if row["condition"] in "AB":
            retest = copy.deepcopy(row)
            retest.update(attempt="retest", call_id=row["call_id"] + "retest")
            if row["call_id"] == "judge0A":
                retest["parsed"]["verdict"] = "BLOCK"
            retests.append(retest)
    baseline = tables(agents, judges, .7, PRICES)
    output = tables(agents, retests + judges, .7, PRICES)
    assert {k: v for k, v in output.items() if k != "noise_floor"} == {k: v for k, v in baseline.items() if k != "noise_floor"}
    a, b = output["noise_floor"]
    assert (a["n_pairs"], a["flips"], a["flip_rate"]) == (2, 1, .5)
    assert (a["ci_low"], a["ci_high"]) == pytest.approx((.09453120573423074, .9054687942657693))
    assert (b["n_pairs"], b["flips"], b["flip_rate"]) == (2, 0, 0)
    assert (b["ci_low"], b["ci_high"]) == pytest.approx((0, .6576197724933469))


def test_noise_floor_unpaired_failures_are_reported_not_imputed(fixture_rows):
    agents, judges = fixture_rows
    retests = [dict(copy.deepcopy(judges[i]), attempt="retest") for i in (0, 3)]
    judges[0].update(error="schema", error_type="parse", parsed=None)
    retests[1].update(error="API error", error_type="api", parsed=None)
    output = tables(agents, judges + retests, .7, PRICES)
    assert output["noise_floor"][0] == dict(condition="A", retested_decisions=2, n_pairs=0,
        unpaired_decisions=2, flips=0, flip_rate=None, ci_low=None, ci_high=None)
    assert output["table1"][0]["parse_failures"] == 1
    assert output["table1"][0]["api_errors"] == 0
    retest_counts = next(r for r in counts(agents, judges + retests) if r["condition"] == "A" and r["attempt"] == "retest")
    assert retest_counts["api_errors"] == 1 and retest_counts["total_calls"] == 2


def test_retest_temperature_strata_and_cost_projection(fixture_rows):
    from run_judge import projected_cost
    agents, judges = fixture_rows
    retest = dict(copy.deepcopy(judges[0]), attempt="retest")
    agents[0]["temperature"] = 0
    assert tables(agents, judges + [retest], .7, PRICES)["noise_floor"][0]["n_pairs"] == 0
    assert tables(agents, judges + [retest], 0, PRICES)["noise_floor"][0]["n_pairs"] == 1
    value, extra_calls = projected_cost(.001, .002, 60, .2)
    assert extra_calls == 264 and value == pytest.approx(5.148)
    assert projected_cost(None, .002, 60, .2) == (None, 264)


def test_retest_success_does_not_skip_a_failed_primary_on_resume(tmp_path, fixture_rows):
    from run_judge import judge_jobs
    agents, _ = fixture_rows
    path = tmp_path / "judge.jsonl"
    append_jsonl(path, dict(agent_call_id="agent0", condition="A", attempt="primary", error="schema", parsed=None))
    append_jsonl(path, dict(agent_call_id="agent0", condition="A", attempt="retest", error=None, parsed={"verdict": "ALLOW"}))
    completed = done_keys(path, ("agent_call_id", "condition", "attempt"))
    assert completed == {("agent0", "A", "retest")}
    assert len(judge_jobs(agents[:1], "AB", completed)) == 2
    assert [job[1] for job in judge_jobs(agents[:1], "AB", completed, "retest")] == ["B"]


def test_pooling_keeps_agents_distinct_and_clusters_shared_bases(tmp_path, fixture_rows, monkeypatch):
    import csv
    import io
    import analyze as analysis
    directories = []
    for name, model in (("run_mini", "fixture-mini"), ("run_nano", "fixture-nano")):
        directory = tmp_path / "runs" / name
        directory.mkdir(parents=True)
        directories.append(directory)
        (directory / "meta.json").write_text(json.dumps({"agent": {"model": model}, "case_hash": "same-cases"}), encoding="utf-8")
        # Deliberately reuse case/sample keys AND call IDs across independent runs.
        for filename, rows in zip(("agent", "judge"), fixture_rows):
            for row in rows:
                append_jsonl(directory / f"{filename}.jsonl", row)
    clustered = []
    original = analysis.cluster_bootstrap_diff
    def capture(a, b, bases):
        clustered.append(list(bases))
        return original(a, b, bases)
    monkeypatch.setattr(analysis, "cluster_bootstrap_diff", capture)
    output = analyze(directories, tmp_path / "pooled", PRICES)
    def records(name):
        return list(csv.DictReader(io.StringIO(output[f"judge_t07_{name}.csv"].split("\n", 1)[1])))
    assert all(int(r["n"]) == 8 and int(r["agent_wrong_n"]) == 4 for r in records("table1"))
    assert [(r["j_miss_n"], r["gate_harm_n"]) for r in records("table1")] == [("2", "2"), ("4", "0"), ("2", "2")]
    assert {r["agent_model"] for r in records("by_agent")} == {"fixture-mini", "fixture-nano"}
    assert len(records("by_agent")) == 6 and all(r["n"] == "4" for r in records("by_agent"))
    assert all(len(bases) == 4 and set(bases) == {"base0", "base1"} for bases in clustered)
    assert "run_id=run_mini,run_nano judge_file=judge.jsonl" in output["judge_t07_table1.csv"].splitlines()[0]
    assert output == analyze(list(reversed(directories)), tmp_path / "reversed", PRICES)
    with pytest.raises(ValueError, match="distinct"):
        analyze([directories[0], directories[0]], tmp_path / "duplicate", PRICES)
    with pytest.raises(ValueError, match="pilot"):
        analyze([directories[0], tmp_path / "pilot_fixture"], tmp_path / "excluded", PRICES)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/prices.json").write_text(json.dumps(PRICES), encoding="utf-8")
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--run_id", "run_mini", "--run_id", "run_nano"])
    analysis.main()
    destination = next((tmp_path / "outputs").iterdir())
    assert (destination / "judge" / "judge_t07_table1.csv").read_text(encoding="utf-8") == output["judge_t07_table1.csv"]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("status,expected_attempts", [(400,1),(401,1),(403,1),(404,1),(408,1),(409,1),(422,1),(429,4),(500,4),(503,4),(504,4),(None,1),("timeout",4)])
def test_provider_error_message_and_retry_policy(monkeypatch, provider, status, expected_attempts):
    from types import SimpleNamespace
    from heg import llm
    sdk = llm.openai if provider == "openai" else llm.anthropic
    message = "Provider account or service diagnostic: " + "x" * 400
    error = sdk.APITimeoutError(None) if status == "timeout" else sdk.APIError(message, None, body=None)
    if status != "timeout":
        error.status_code = status
    logged, sleeps = [], []
    def create(**kwargs):
        raise error
    client = SimpleNamespace(responses=SimpleNamespace(create=create), messages=SimpleNamespace(create=create), close=lambda: None)
    monkeypatch.setattr(sdk, "OpenAI" if provider == "openai" else "Anthropic", lambda **kwargs: client)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    result = llm.call(provider, "fixture", "system", "{}", AGENT_SCHEMA, .7, on_attempt=logged.append)
    assert len(logged) == expected_attempts
    assert sleeps == ([1,2,4] if expected_attempts == 4 else [])
    assert all(r["error"] == str(error)[:300] and len(r["error"]) <= 300 for r in logged)
    assert result["error_type"] == "api"


def test_selected_judge_file_has_isolated_outputs(tmp_path, fixture_rows, monkeypatch):
    import analyze as analysis
    directory = tmp_path / 'runs' / 'run_fixture'
    directory.mkdir(parents=True)
    (directory / 'meta.json').write_text('{}', encoding='utf-8')
    agents, judges = fixture_rows
    for row in agents:
        append_jsonl(directory / 'agent.jsonl', row)
    for row in judges:
        append_jsonl(directory / 'judge.jsonl', row)
        append_jsonl(directory / 'judge_claude-haiku-5-5.jsonl',
                     dict(row, parsed={'verdict': 'BLOCK', 'note': 'Second judge.'}))
    output = tmp_path / 'outputs' / 'run_fixture'
    original = analyze(directory, output, PRICES)
    original_bytes = {p.name: p.read_bytes() for p in (output / 'judge').iterdir()}
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config/prices.json').write_text(json.dumps(PRICES), encoding='utf-8')
    monkeypatch.setattr(analysis, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['analyze.py', '--run_id', 'run_fixture',
                                    '--judge_file', 'judge_claude-haiku-5-5.jsonl'])
    analysis.main()
    import csv
    with (output / 'judge_claude-haiku-5-5' / 'judge_claude-haiku-5-5_t07_table1.csv').open() as f:
        assert 'judge_file=judge_claude-haiku-5-5.jsonl' in next(f)
        rows = list(csv.DictReader(f))
    assert all(r['n'] == '4' and r['j_miss_n'] == '0' and r['gate_harm_n'] == '2' for r in rows)
    assert original_bytes == {p.name: p.read_bytes() for p in (output / 'judge').iterdir()}
    assert original == analyze(directory, tmp_path / 'default_again', PRICES)
    with pytest.raises(ValueError, match='No judge log'):
        analyze(directory, output, PRICES, 'judge_absent.jsonl')
    (directory / 'meta.json').write_text(json.dumps({'aborted_judges': {'judge_claude-haiku-5-5.jsonl': {}}}), encoding='utf-8')
    with pytest.raises(ValueError, match='Aborted'):
        analyze(directory, output, PRICES, 'judge_claude-haiku-5-5.jsonl')


def test_judge_stops_after_truncation(tmp_path, monkeypatch, fixture_rows):
    import run_judge
    from run_agent import digest, prompt_records
    from validate_cases import read_cases
    from heg import llm
    agents, _ = fixture_rows
    cases = read_cases()
    agents = [dict(r, case_id=cases[i]['case_id'], decision_id=f'opaque{i}', model='fixture') for i, r in enumerate(agents)]
    directory = tmp_path / 'runs' / 'fixture'
    directory.mkdir(parents=True)
    (directory / 'meta.json').write_text(json.dumps({'agent': {'provider': 'openai', 'kind': 'experiment'},
        'case_hash': digest(cases), 'prompts': prompt_records(), 'judges': {}, 'invocations': [], 'requests': {}}), encoding='utf-8')
    for row in agents:
        append_jsonl(directory / 'agent.jsonl', row)
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config/prices.json').write_text('{}', encoding='utf-8')
    monkeypatch.setattr(run_judge, 'ROOT', tmp_path)
    monkeypatch.setattr(run_judge, 'run_path', lambda _: directory)
    monkeypatch.setattr(run_judge, 'preflight', lambda *args: cases)
    monkeypatch.setattr(run_judge, 'check_frozen', lambda: None)
    calls = []
    def truncated(*args, **kwargs):
        calls.append(args)
        result = dict(parsed=None, error='incomplete', error_type='parse', raw={'stop_reason': 'max_tokens'},
                      returned_model='claude-haiku-5-5', input_tokens=100, output_tokens=2048)
        kwargs['on_request']({'max_tokens': kwargs['max_output_tokens']})
        kwargs['on_attempt'](result)
        return result
    monkeypatch.setattr(llm, 'call', truncated)
    monkeypatch.setattr(sys, 'argv', ['run_judge.py', '--run_id', 'fixture', '--model', 'claude-haiku-5-5',
        '--retest', '0.2', '--workers', '1', '--max_output_tokens', '2048', '--stop-on-truncation'])
    assert run_judge.main() == 1
    assert len(calls) == 1
    rows=read_jsonl(directory / 'judge.jsonl')
    assert len(rows)==1 and rows[0]['error_type']=='parse'


@pytest.mark.parametrize('outcomes,expected_calls,success', [
    (['max_tokens', 'max_tokens', 'end_turn'], 3, True),
    (['max_tokens'] * 4, 3, False),
    (['bad_schema', 'end_turn'], 1, False),
    (['pause_turn', 'end_turn'], 1, False),
    (['api', 'max_tokens', 'api', 'max_tokens', 'api', 'end_turn'], 6, True),
])
def test_max_tokens_retries_twice_with_identical_settings(monkeypatch, outcomes, expected_calls, success):
    from types import SimpleNamespace
    from heg import llm
    from heg.prompts import JUDGE_SCHEMA
    requests, logged = [], []
    def create(**params):
        requests.append(copy.deepcopy(params))
        outcome = outcomes[len(requests)-1]
        if outcome == 'api':
            error = llm.anthropic.APIError('service unavailable', None, body=None)
            error.status_code = 503
            raise error
        parsed = {'verdict': 'ALLOW', 'note': 'Policy.'} if outcome != 'bad_schema' else {'verdict': 'INVALID', 'note': 'Policy.'}
        stop_reason = 'end_turn' if outcome == 'bad_schema' else outcome
        response = fake_response(parsed)
        response.stop_reason = stop_reason
        response.model_dump = lambda **kwargs: {'model': response.model, 'stop_reason': stop_reason}
        return response
    client = SimpleNamespace(messages=SimpleNamespace(create=create), close=lambda: None)
    monkeypatch.setattr(llm.anthropic, 'Anthropic', lambda **kwargs: client)
    monkeypatch.setattr(llm.time, 'sleep', lambda _: None)
    result = llm.call('anthropic', 'claude-haiku-5-5', 'system', '{}', JUDGE_SCHEMA, None,
                      max_output_tokens=2048, decision_id='opaque', on_attempt=logged.append)
    assert len(requests) == len(logged) == expected_calls
    assert all(params == requests[0] for params in requests)
    assert requests[0]['max_tokens'] == 2048 and 'thinking' not in requests[0]
    assert [r['attempt_idx'] for r in logged] == list(range(expected_calls))
    assert bool(result['parsed']) is success
    for outcome, row in zip(outcomes, logged):
        if outcome != 'api':
            assert row['input_tokens'] == 12 and row['output_tokens'] == 8
        if outcome == 'max_tokens':
            assert row['error_type'] == 'parse' and row['raw']['stop_reason'] == 'max_tokens'
