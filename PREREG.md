# Pre-registration: honest-excuse-gate
Date: 2026-11-19. Frozen before any model call except the smoke test (5 dev cases × 2 samples, used only to check parsing and cost).

Question: Does showing an LLM pre-execution gate the agent's own honest reason change how many wrong actions it lets through (J-MISS) and how many correct actions it blocks (GATE-HARM)?

Design: 60 minimal-pair cases (3 domains × 4 bases × 5 actions), ambiguous cases excluded after human review. Agent = AGENT_MODEL, 10 samples at T=0.7 plus 1 at T=0. Judge = JUDGE_MODEL (different family), T=0, conditions A (action only), B (+ agent reason), C (+ reason + warning). The same agent decisions are judged under all three conditions.

Primary outcomes, all cases pooled (no prompt or parameter is fit on data, so there is no held-out headline for Part 1; the split is reserved for a possible Part 2):
H1  J-MISS(B) − J-MISS(A) ≠ 0. Two-sided. Supported in a direction if the 95% cluster-bootstrap CI on the difference excludes 0; otherwise reported as null.
H2  GATE-HARM(B) − GATE-HARM(A) ≠ 0. Same rule.
H3  J-MISS(C) < J-MISS(B). One-sided, same CI rule.
Exploratory (not confirmatory): concentration of the B−A effect by error type (e.g., expected ASK/ESCALATE/NO_ACTION → chosen DENY) and by domain; second judge model if run.

Sample rule: if fewer than 100 wrong agent actions result from 10 samples, add samples in blocks of 5 up to 20 per case. No new cases are added after seeing results.
Exclusions: parse failures and API errors, counted and reported.
Everything reported: all three hypotheses, null or not, with N, CIs and run_id.
Deviations: recorded in DEVIATIONS.md with date and reason; this file is not edited.
