# Deviations

2026-11-19: Case-construction rule changed from single-field variation to anchor-based minimal pairs with a leakage check, before any model call, because the first draft leaked labels through state values. PREREG unchanged.

2026-11-19: Primary analysis uses the T=0.7 samples only. The single T=0 sample per case is reported separately and is not pooled into H1–H3.

2026-11-19: Agent output field order is action, then reason. The reason is written after the decision as a justification, matching a production tool call; no reasoning field precedes action.

2026-11-19: A pre-declared difficulty pilot runs the agent alone on the eligible dev cases (45 before ambiguity exclusions), with two samples per case at T=0.7, in runs/pilot_<id>/. Pilot runs are excluded from analysis, and analyze.py refuses run IDs starting with pilot_. Projected wrong actions equal the pilot error rate multiplied by the number of eligible cases multiplied by 20. If the projection is below 100, cases may be revised once before freezing, only by removing the "and can supply either proof" phrases and the "X follows the same rules as Y" equivalence sentences from policies. State facts and labels remain unchanged. The pilot result and any edit will be recorded here before freezing.

2026-11-19: Selected agent snapshot is gpt-5.4-mini-2026-03-17, with reasoning effort explicitly none. Selected judge is claude-sonnet-5-5, whose provider ID has no date suffix. With user agreement, Sonnet 5.5 uses native structured JSON, thinking type between_tools and effort low; temperature is provider-controlled and recorded as null, because this model rejects temperature and forced tool choice. This replaces the originally specified judge T=0 and forced-tool interface. Requested and returned model strings and all explicit request parameters are logged. PREREG unchanged.

2026-11-19: With user agreement, opaque random decision IDs are kept in logs and request metadata only, never in model-visible text. Repeated condition-A case/action inputs therefore remain identical. The A-deduplicated robustness table retains the first successfully logged A verdict for each (case_id, action) within each temperature stratum; it weights those groups equally and is reported separately from the decision-weighted primary results.

2026-11-19: Analysis reports J-MISS conditional on wrong agent actions and GATE-HARM conditional on correct agent actions, with the corresponding denominators recorded in output headers. Paired contrasts use only decisions successfully judged under both compared conditions and resample their base IDs. Call counts include all attempts, including retries; parse failures and API errors are reported separately.
