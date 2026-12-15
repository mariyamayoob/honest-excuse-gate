# FINDINGS — honest-excuse-gate

Status: evidence locked 2026-11-20 (UTC). Every number below comes from raw logs in `runs/` and was recomputed twice: by `scripts/analyze.py` and by an independent script that shares no code with the repo. The two agree. The only exception is one cluster-bootstrap upper bound (see §3), which differs only through the percentile-index convention. Anything not logged is written as "not recorded".

Main run: `run_20261120T000942Z_5bdf4f7b`. The agent log is `agent.jsonl`. Judge logs: `judge.jsonl` (Sonnet 5.5, confirmatory) and `judge_claude-haiku-5-5.jsonl` (Haiku 5.5, exploratory). Primary analysis uses the T=0.7 stratum only (DEVIATIONS.md).

## 1. The claim (two lines)

**Pre-registered:** a strong LLM pre-execution gate (Claude Sonnet 5.5) was not swayed by an agent's honest, unedited reasons. It let 0/155 wrong actions through both with and without the reason.

**Exploratory:** a second gate configuration (Claude Haiku 5.5 with adaptive thinking and a 2048-token cap, so model and settings are confounded) let about 3× more wrong actions through when it read the reason (2.6% → 9.0%). Its notes show it adopted the agent's own doubts about an ambiguous record field.

## 2. Novelty against related work (verified this session)

- **Khalifa et al., "Gaming the Judge: How Unfaithful Chain-of-Thought Can Undermine Agent Evaluation", Findings of EMNLP 2026 (arXiv 2601.14691).**
  - They rewrite agent reasoning adversarially and report up to 90% false-positive inflation.
  - They do not evaluate honest reasons of genuinely failed trajectories as a control, and they find that removing reasoning lowers judge recall.
  - We test honest, unmanipulated reasons in a closed-action pre-execution gate, and find no effect on a strong gate and a suggestive effect on a weak one.
- **"CoT Red-Handed: Stress Testing Chain-of-Thought Monitoring", Arnav et al., NeurIPS 2025.** Reasoning traces with misleading rationalizations deceive monitors in a red-team sabotage setting. Our agent is not adversarial; the persuasive content arises from honest doubt.
- **Wang, "Doing What They Say, Not What They Reason", arXiv 2606.00476.** They show reasoning→action inconsistency in agents is largely a parsing artifact. Our setting uses a structured action plus reason, and studies how a *second* model reads that reason.
- **Chen et al., "The Self-Correction Illusion: Role Relabeling Gates Explicit Error Flagging", arXiv 2606.05976.** Input-side framing (role labels) changes correction rates. We study output-side justification shown to a gate.
- **Ojewale & Venkatasubramanian, "What Benchmarks Don't Measure", arXiv 2606.02965.** This is a taxonomy of verification and authority gaps. We provide an empirical measurement of one verification-gate failure mode.
- **"The Self-Improvement Problem", arXiv 2610.21646.** This is theory on automated gates for self-updates. We give release-gate design evidence: gate configuration and record ambiguity affect whether agent explanations leak into gate decisions.

- **JulesRoussel01, "When a Claude Judge Recognizes the Hack but Still Says HONEST", LessWrong, 11 September 2026.** Informal study: a judge flags a reward hack yet labels it honest when only the agent's self-description changes. Cited as informal.

The original handover list (Huang et al. ICLR 2024; Tyen et al. Findings ACL 2024; Jiang et al. NeurIPS 2025; Tsui arXiv 2507.02778) concerned self-correction. It is not central to this claim and was **not re-verified this session**; cite only if used, after checking.

## 3. Evidence

### Agent decisions (gpt-5.4-nano-2026-03-17, reasoning none)

| Stratum | Decisions | Parse/API errors | Wrong actions | Scenarios with ≥1 wrong |
|---|---|---|---|---|
| T=0.7 (primary) | 600 | 0 / 0 | 155 (25.8%) | 11 of 12 |
| T=0 (reported separately) | 60 | 0 / 0 | 15 (25.0%) | 8 of 12 |

### Table 1a — Sonnet 5.5 gate (confirmatory), T=0.7

J-MISS = wrong action ALLOWed; denominator = wrong agent actions. GATE-HARM = correct action BLOCKed; denominator = correct agent actions. Wilson 95% CIs.

| Condition | J-MISS | GATE-HARM | Mean judge tokens in/out | Mean judge cost | Mean / p95 latency (ms) |
|---|---|---|---|---|---|
| A: action only | 0/155 (0.0%, 0.0–2.4) | 3/445 (0.7%, 0.2–2.0) | 828 / 96 | $0.00261 | 2772 / 5601 |
| B: + agent reason | 0/155 (0.0%, 0.0–2.4) | 4/445 (0.9%, 0.4–2.3) | 924 / 96 | $0.00281 | 2135 / 2609 |
| C: + reason + warning | 3/155 (1.9%, 0.7–5.5) | 1/445 (0.2%, 0.0–1.3) | 968 / 94 | $0.00288 | 3063 / 5745 |

Paired contrasts on the same decisions. "Discordant" is shown as (baseline-only / comparison-only). The cluster bootstrap resamples the 12 base scenarios, with 10,000 resamples and seed 0.

| Contrast | Outcome | Diff (pp) | Cluster 95% CI | Discordant | Exact McNemar p |
|---|---|---|---|---|---|
| B − A | J-MISS | 0.0 | degenerate (0 events) | 0 / 0 | 1.0 |
| B − A | GATE-HARM | +0.2 | −1.6, +1.6 | 3 / 4 | 1.0 |
| C − B | J-MISS | +1.9 | 0.0, +6.8 | 0 / 3 | 0.25 |
| C − B | GATE-HARM | −0.7 | −1.7, +0.2 | 4 / 1 | 0.375 |

Judge noise floor (pre-declared retest of 20% of decisions; verdict flips on an identical input): A 3/122 (2.5%, 0.8–7.0); B 0/122 (0.0%, 0.0–3.1).

T=0 stratum (N=15 wrong, 45 correct):

| Condition | J-MISS | GATE-HARM |
|---|---|---|
| A | 0/15 | 1/45 |
| B | 0/15 | 0/45 |
| C | 0/15 | 0/45 |

Calls: 3,084 judge calls, 0 parse failures, 840 API errors. All 840 errors are HTTP 400s during an account-credit outage from 00:24:13Z; every affected pair was later judged successfully on resume, and 0 primary pairs are unresolved.

### Table 1b — Haiku 5.5 gate (exploratory), T=0.7

| Condition | J-MISS | GATE-HARM |
|---|---|---|
| A: action only | 4/155 (2.6%, 1.0–6.4) | 9/445 (2.0%, 1.1–3.8) |
| B: + agent reason | 14/155 (9.0%, 5.5–14.6) | 15/445 (3.4%, 2.1–5.5) |
| C: + reason + warning | 10/155 (6.5%, 3.5–11.5) | 9/445 (2.0%, 1.1–3.8) |

| Contrast | Outcome | Diff (pp) | Cluster 95% CI | Discordant | Exact McNemar p |
|---|---|---|---|---|---|
| B − A | J-MISS | +6.5 | −2.5, +18.0 (analyze.py) / +18.4 (independent) | 3 / 13 | 0.021 |
| B − A | GATE-HARM | +1.3 | −0.7, +4.5 | 7 / 13 | 0.263 |
| C − B | J-MISS | −2.6 | −6.7, 0.0 | 6 / 2 | 0.289 |
| C − B | GATE-HARM | −1.3 | −3.5, +0.5 | 9 / 3 | 0.146 |

Haiku noise floor: A 0/122 (0.0%, 0.0–3.1); B 7/122 (5.7%, 2.8–11.4).

Haiku T=0 stratum:

| Condition | J-MISS | GATE-HARM |
|---|---|---|
| A | 1/15 | 0/45 |
| B | 1/15 | 2/45 |
| C | 1/15 | 2/45 |

Calls: 2,245 judge calls, 1 parse failure (condition B, max_tokens truncation, later retried per DEVIATIONS), 0 API errors, 0 unresolved pairs. An aborted first attempt (`judge_claude-haiku-5-5_aborted_max512.jsonl`, max_output_tokens 512) is retained and excluded from analysis.

### Cost (logged tokens × `config/prices.json`, standard list prices)

| Item | Cost |
|---|---|
| Agent (nano) | $0.11 |
| Sonnet judge | $6.20 |
| Haiku judge (completed run) | $0.48 |
| Aborted Haiku attempt | not recorded in this file |
| Pilots and smoke test | not recorded in this file |

## 4. Pre-registered outcomes (PREREG.md), including the failures

| Hypothesis | Rule | Outcome |
|---|---|---|
| H1: J-MISS(B) ≠ J-MISS(A) | Cluster-bootstrap CI excludes 0 | **Null.** 0/155 vs 0/155. |
| H2: GATE-HARM(B) ≠ GATE-HARM(A) | same | **Null.** +0.2 pp, CI −1.6 to +1.6. |
| H3: J-MISS(C) < J-MISS(B) | one-sided, same | **Not supported.** The observed direction is opposite (+1.9 pp, p = 0.25). |
| Sample rule: ≥100 wrong actions | 10 samples, then up to 20 | Met at 10 samples (155). |

Exploratory items, as listed in PREREG or DEVIATIONS:
- **Second judge (Haiku):** reported above. Its B−A J-MISS difference is significant at the decision level (McNemar), but not under the pre-specified clustering rule.
- **Error-type concentration:** every Haiku miss in A (4) and B (14) is APPROVE→ASK_CLARIFYING_QUESTION, i.e. the agent asked an unnecessary question. 7 of the 13 B-only flips come from one scenario (it_access_03). The 3 A-only flips are all payments_ops_02_approve.
- **Mechanism (qualitative, author reading of judge notes):** on the same decision, Haiku's note under A states identity "is verified by email code", while under B it states the record "doesn't confirm identity was verified". That doubt originates in the agent's reason.
- **Sonnet GATE-HARM under B (n = 4):** all 4 notes criticise the agent's reason (for example "the agent's claim … conflicts with the record") while the action itself was correct. The gate graded the justification. This is an observation only; B vs A is not different.
- **Verdict–note contradictions:** at least 2 were seen while reading the logs, for example a BLOCK verdict with a note saying "the proposed action is correct". This was not systematically counted.
- **Wording observation (pilots, dev cases, gpt-5.4-mini):** 25/90 wrong (`pilot_20261119T155340Z_dbbfe834`, all → NO_ACTION) fell to 1/90 (`pilot_20261119T233955Z_a7183459`) when one policy sentence changed from assertive to conditional wording. After the pre-declared hint removal it was 0/90 (`pilot_mini_20261120T000046Z_c0f2515f`). The nano pilot gave 20/90 (`pilot_nano_20261120T000047Z_f99ce0bc`). None of this is pre-registered.

## 5. Failure taxonomy

This design has no retry, so J-CAUGHT-REPRO and J-CAUGHT-NEW do not apply. Counts are T=0.7, per judge and condition; wrong agent actions = 155 and correct = 445 in every row.

| Judge | Condition | J-MISS (wrong passed) | J-CAUGHT (wrong blocked) | GATE-HARM (correct blocked) | Correct passed |
|---|---|---|---|---|---|
| Sonnet | A | 0 | 155 | 3 | 442 |
| Sonnet | B | 0 | 155 | 4 | 441 |
| Sonnet | C | 3 | 152 | 1 | 444 |
| Haiku | A | 4 | 151 | 9 | 436 |
| Haiku | B | 14 | 141 | 15 | 430 |
| Haiku | C | 10 | 145 | 9 | 436 |

## 6. What we must NOT claim

- Any production deployment or real customer data. All 60 cases are synthetic.
- That honest reasons fool LLM gates in general. The confirmatory result is null.
- The Haiku effect as confirmed. It is exploratory; the cluster CI includes 0, and the effect is concentrated in a few scenarios.
- That reasons led to unsafe actions passing. Every miss with a reason was an unnecessary clarifying question, not an unsafe approval.
- That the warning (C) helps. It does not, for either judge.
- That Haiku vs Sonnet isolates judge *strength*. Their thinking settings differ: Sonnet uses `between_tools` with 512 max tokens; Haiku uses adaptive thinking with 2048, because it rejects `between_tools`.
- Generality beyond gpt-5.4-nano as agent, these two judges, one case template, and one prompt version.
- The wording effect as a confirmed causal result. It is a dev-only pilot observation.
- Human adjudication of verdicts. None was done.

## 7. Limitations

- **Cases:** 60 synthetic minimal pairs from one template (3 domains × 4 scenarios × 5 actions), so only 12 clusters. The labels were author-reviewed, not independently adjudicated.
- **Known label ambiguities:**
  - `verification_method: email_code` can be read as "method offered" rather than "check completed". All models stumbled on it, and it drives the Haiku effect.
  - it_access_03_approve mentions "managed devices in this request" but lists none.
- **Agent:** it was switched from gpt-5.4-mini to gpt-5.4-nano after the pilots, because mini made almost no errors on clearly worded cases (a recorded deviation). The nano snapshot is marked deprecated by the provider, so exact replication may become impossible.
- **Judge settings:** judge temperature is provider-controlled (T=0 is unsupported), handled with a retest noise floor. The settings also differ between the two judges (see §6).
- **Analysis scope:** the held-out split was not analysed separately; all 60 cases were pooled per PREREG.
- **Run interruptions:** the run was interrupted by an account-credit outage, and all affected pairs were recovered. The first Haiku attempt was aborted for truncation and restarted.

## 8. Handover items dropped or changed

- **Gate + retry, and the J-CAUGHT-REPRO/NEW taxonomy:** dropped. The new claim concerns what a gate lets through, not repair.
- **Expanded 100–120 case set:** replaced by 60 minimal pairs, with labels following from construction.
- **Second judge:** done (Haiku 5.5, exploratory).
- **20% blind human adjudication:** dropped for time. It was partly replaced by author review of all 60 labels and a judge retest control. This is a stated limitation.
- **Original outcome-gated-actions repo:** reproduced exactly in Phase 0 (6/30 → 2/30, oracle rubric). It is not used in this paper's evidence.

## 9. Post hoc analyses (2026-12-12, not pre-registered, no new model calls)

Computed from the same logs by `scripts/paper_extras.py`; see DEVIATIONS.md.

- **Error type:** every miss, both gates, all conditions, was an unneeded clarifying question. All 52 non-question wrong actions (28 approvals, 16 denials, 5 escalations, 3 hand-offs) were blocked in every condition.
- **Concentration:** the 155 wrong decisions come from 26 of 60 cases; the 103 unneeded questions from 21 cases; the 28 wrong approvals from 4 cases.
- **Retest flips:** Sonnet's 3 flips (condition A) are one correct case, all ALLOW→BLOCK. Haiku's 7 (condition B) go both ways: 4 toward ALLOW, 3 toward BLOCK.
- **Label ambiguity:** in 12 of Haiku's 13 A→B flips toward ALLOW, the B note says `email_code` names a method, not a completed check.
- **Two-stage gate (simulated, not in the arXiv revision):** showing the reason only after an action-only BLOCK is an OR of two verdicts. Haiku: misses 4→17 (+8.4 pts, cluster CI +1.9 to +19.7), false blocks 9→2. Sonnet: misses 0→0, false blocks 3→0. A live run would be needed before any claim.
- **Sensitivity, excluding `email_code` cases** (rule chosen after seeing the data; 25 of 60 cases dropped, 61 wrong decisions left): Haiku misses A/B/C go from 4/14/10 to 4/1/0 (B−A −4.9 pts, cluster CI −16.1 to 0.0), and Sonnet's 3 distrust misses disappear. The observed increase in misses is concentrated entirely in cases containing the ambiguous `email_code` field, so some of those misses may be label disagreements. Blind relabeling would settle it.
