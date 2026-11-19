# honest-excuse-gate

Tests whether an agent's own justification changes an LLM pre-execution gate:
A = action only, B = action plus reason, C = reason plus a warning.
All 60 cases are reviewed; none are ambiguous. See `PREREG.md` and `DEVIATIONS.md`.

1. Use Python 3.11+ and install `python -m pip install -r requirements.txt`.
   Run `python scripts/validate_cases.py` and `python -m pytest` before model runs.
2. Copy `.env.example` to `.env` if needed, then enter API keys locally.
   Agent: `gpt-5.4-mini-2026-03-17`, reasoning explicitly `none`.
   Judge: `claude-sonnet-5-5`, native JSON, `between_tools` thinking, low effort.
   Judge temperature is provider-controlled (logged as null), not T=0.
   Enter actual token prices in `config/prices.json`; unset costs stay null
   and tables display "not recorded". Never commit `.env`.
3. Run the smoke test and inspect its console summaries:
   `python scripts/run_agent.py --limit 5 --samples 2`
   `python scripts/run_judge.py --run_id RUN_ID --retest 0.2`
   Then run the dev-only difficulty pilot: `python scripts/run_agent.py --pilot`.
   Pilot IDs start with `pilot_`; the judge and analysis scripts reject them.
   Record the pilot's policy-edit/freeze decision in `DEVIATIONS.md`, then stop.
   Only the pre-declared hint removals are available, once, before case freezing.
4. Start the full run yourself: `python scripts/run_agent.py --samples 10 --also-t0`.
   Judge it with `python scripts/run_judge.py --run_id RUN_ID --retest 0.2`, then use
   `python scripts/analyze.py --run_id RUN_ID` to generate CSV/LaTeX in `outputs/RUN_ID/`.
   Follow the preregistered 15/20-sample extension rule; resume with `--run_id`.

Successful keys are skipped on resume; failed attempts remain in append-only logs.
Each request's parameters, prompts, model IDs and git commit are recorded.
Decision and within-decision condition orders are randomized with seed 0 and logged.
Reasons pass through unchanged; random decision IDs appear only in metadata/logs.
Primary tables use agent T=0.7; agent T=0 is reported separately.
J-MISS divides by wrong decisions; GATE-HARM divides by correct decisions.
Paired contrasts use the same successfully judged decisions and base-cluster CIs.
A robustness table keeps the first logged A verdict per case/action with equal
group weights; primary tables retain every decision and report unique A inputs.
Smoke/pilot sanity summaries stay on the console; they do not create outputs.
Retests stay outside primary metrics; `noise_floor` reports flips and Wilson CIs.
Notes are accepted verbatim with word counts; failures are reported per condition.
Prompts freeze after the smoke test; later changes require a version and deviation.
