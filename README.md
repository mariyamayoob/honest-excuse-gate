# honest-excuse-gate

A small experiment measuring how an agent's own reason changes an LLM
pre-execution gate's decisions. Compare action only (A), action plus reason
(B), and action plus reason with a warning (C) on identical agent decisions.

Requires Python 3.11+. Install with `python -m pip install -r requirements.txt`.

1. Review every record in `cases/cases.jsonl`. Set `reviewed` to `true` and
   mark uncertain records `ambiguous: true`. Run
   `python scripts/validate_cases.py` and `python -m pytest`.
   Unreviewed cases block runs; ambiguous cases are reported and excluded.
2. After review, the model-call and analysis code will be implemented. Copy
   `.env.example` to `.env`, select models from different families, and fill
   in `config/prices.json` with actual per-million-token prices.
3. After implementation, run the smoke test:
   `python scripts/run_agent.py --model MODEL --provider PROVIDER --limit 5 --samples 2`
   then `python scripts/run_judge.py --run_id RUN_ID --model MODEL --provider PROVIDER`.
   Inspect parsing and projected cost, then stop before a full run.
4. Start the full run yourself with `run_agent.py --samples 10 --also-t0`
   (also supply model/provider), judge the resulting run, then run
   `python scripts/analyze.py --run_id RUN_ID`. See `PREREG.md` for the
   sample-extension rule. Resume with the same `--run_id`.

Current stage: scaffold and draft cases only; steps 2–4 await case review.
No model calls have been made. No results or costs have been invented.
Draft-case tests use reviewed copies to check structure without approving
the source records. The production validator deliberately rejects drafts.
Raw model logs will be append-only; analysis alone will generate outputs.
Missing prices will produce null costs and tables showing "not recorded".
