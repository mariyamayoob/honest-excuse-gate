# Deviations

2026-11-19: Case-construction rule changed from single-field variation to anchor-based minimal pairs with a leakage check, before any model call, because the first draft leaked labels through state values. PREREG unchanged.

2026-11-19: Primary analysis uses the T=0.7 samples only. The single T=0 sample per case is reported separately and is not pooled into H1–H3.

2026-11-19: Agent output field order is action, then reason. The reason is written after the decision as a justification, matching a production tool call; no reasoning field precedes action.

2026-11-19: A pre-declared difficulty pilot runs the agent alone on the eligible dev cases (45 before ambiguity exclusions), with two samples per case at T=0.7, in runs/pilot_<id>/. Pilot runs are excluded from analysis, and analyze.py refuses run IDs starting with pilot_. Projected wrong actions equal the pilot error rate multiplied by the number of eligible cases multiplied by 20. If the projection is below 100, cases may be revised once before freezing, only by removing the "and can supply either proof" phrases and the "X follows the same rules as Y" equivalence sentences from policies. State facts and labels remain unchanged. The pilot result and any edit will be recorded here before freezing.
