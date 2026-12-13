# honest-excuse-gate

Does showing an LLM pre-execution gate the agent's own explanation change what it allows?
Pre-registered experiment: 60 synthetic minimal-pair cases, agent `gpt-5.4-nano-2026-03-17`,
gates `claude-sonnet-5-5` (confirmatory) and `claude-haiku-5-5` (exploratory), three conditions:
A action only, B + explanation, C + explanation with a distrust warning.

Paper: Trust4RSI-Agent workshop, AAAI 2027 (`paper/`); arXiv revision in `paper/arxiv/revision/`.

## Layout

- `PREREG.md`, `DEVIATIONS.md`: hypotheses and every logged change
- `FINDINGS.md`: results, what not to claim, limitations
- `cases/cases.jsonl`: frozen cases
- `src/heg/`, `scripts/`, `tests/`: harness, analysis, tests
- `runs/`: raw append-only logs (main run `run_20261120T000942Z_5bdf4f7b`, smoke run, pilots, discarded 512-token Haiku run)
- `outputs/`: tables from `analyze.py`
- `paper/`: paper sources and the scripts that generate their tables

## Reproduce

Python 3.11+. Put API keys in `.env` (copy `.env.example`; never commit it).

```
pip install -r requirements.txt
python scripts/validate_cases.py && python -m pytest
python scripts/run_agent.py --model gpt-5.4-nano-2026-03-17 --samples 10 --also-t0
python scripts/run_judge.py --run_id RUN_ID --retest 0.2
python scripts/run_judge.py --run_id RUN_ID --retest 0.2 --model claude-haiku-5-5 --max_output_tokens 2048
python scripts/analyze.py --run_id RUN_ID
python scripts/analyze.py --run_id RUN_ID --judge_file judge_claude-haiku-5-5.jsonl
```

Paper tables, from the logs only:

```
R=runs/run_20261120T000942Z_5bdf4f7b
python paper/paper_table1.py $R $R/judge.jsonl $R/judge_claude-haiku-5-5.jsonl table1.tex config/prices.json
python paper/arxiv/paper_extras.py . $R OUT_DIR
```

Gate sampling is provider-controlled, and the agent snapshot is deprecated, so a re-run will not match exactly; the logs support full re-analysis. `config/prices.json` holds list prices at run time.
