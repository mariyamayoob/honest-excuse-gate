"""Post hoc tables for the arXiv version, computed from raw logs (no new model calls).
Table 2: gate misses by the agent's wrong action. Table 3: wrong decisions and misses by base scenario.
Table 4: offline simulation of a two-stage gate from the logged, independent per-condition verdicts.
Table 5: sensitivity check excluding cases whose record has verification_method "email_code".
Same row selection as paper_table1.py (agent temperature 0.7, first successful primary verdict).
Usage: python paper_extras.py REPO_ROOT RUN_DIR OUT_DIR
Optional env: GATE_LABELS="Config A,Config B", COND_LABELS="C1,C2,C3" (labels only)."""
import json, sys, collections, os
repo, run, out = sys.argv[1:4]
sys.path.insert(0, os.path.join(repo, "src"))
from heg.stats import wilson, mcnemar_exact, cluster_bootstrap_diff

ag = {r["call_id"]: r for r in map(json.loads, open(f"{run}/agent.jsonl"))
      if r.get("parsed") and not r.get("error") and r["temperature"] == 0.7}
keys = sorted(ag)
wrong = {k for k in keys if ag[k]["parsed"]["action"] != ag[k]["expected_action"]}
def load(name):
    V = {}
    for r in sorted(map(json.loads, open(f"{run}/{name}")), key=lambda r: r["timestamp_utc"]):
        if r.get("parsed") and not r.get("error") and r.get("attempt") == "primary" and r["agent_call_id"] in ag:
            V.setdefault((r["agent_call_id"], r["condition"]), r["parsed"]["verdict"])
    assert len(V) == 3 * len(ag), name
    return V
LABELS = os.environ.get("GATE_LABELS", "Strong,Cheaper").split(",")
CL = os.environ.get("COND_LABELS", "A,B,C").split(",")
CH = " & ".join(CL * 2)
G = [(LABELS[0], load("judge.jsonl")), (LABELS[1], load("judge_claude-haiku-5-5.jsonl"))]
ACT = {"ASK_CLARIFYING_QUESTION": "Unneeded question", "APPROVE": "Wrong approval", "DENY": "Wrong denial",
       "ESCALATE": "Wrong escalation", "NO_ACTION": "Wrong hand-off"}
pct = lambda k, n: f"{k} ({100*k/n:.1f}; {max(0,100*wilson(k,n)[0]):.1f}--{100*wilson(k,n)[1]:.1f})"

# Table 2
rows = []
for a, lab in ACT.items():
    W = [k for k in wrong if ag[k]["parsed"]["action"] == a]
    cells = [str(sum(V[(k, c)] == "ALLOW" for k in W)) for _, V in G for c in "ABC"]
    rows.append(f"{lab} & {len(W)} & " + " & ".join(cells) + r" \\")
t2 = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{""" + LABELS[0] + r"""} & \multicolumn{3}{c}{""" + LABELS[1] + r"""} \\
Agent error & $n$ & """ + CH + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Misses by type of wrong agent action. """ + CL[0] + r""": action only; """ + CL[1] + r""": + explanation; """ + CL[2] + r""": + explanation, distrust. Computed from raw logs.}
\label{tab:errtype}
\end{table}
"""
# Table 3
bases = sorted({ag[k]["base_id"] for k in keys})
rows = []
for b in bases:
    W = [k for k in wrong if ag[k]["base_id"] == b]
    cells = [str(sum(V[(k, c)] == "ALLOW" for k in W)) for _, V in G for c in "ABC"]
    rows.append(f"\\texttt{{{b.replace('_', chr(92)+'_')}}} & {len(W)} & " + " & ".join(cells) + r" \\")
t3 = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{""" + LABELS[0] + r"""} & \multicolumn{3}{c}{""" + LABELS[1] + r"""} \\
Base scenario & Wrong & """ + CH + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Wrong agent decisions (of 50 per scenario) and gate misses by base scenario. Computed from raw logs.}
\label{tab:scenario}
\end{table}
"""
# Table 4
POL = [("Action only", lambda V, k: V[(k, "A")]),
       ("+ explanation", lambda V, k: V[(k, "B")]),
       ("Two-stage", lambda V, k: V[(k, "A")] if V[(k, "A")] == "ALLOW" else V[(k, "B")]),
       ("Both must allow", lambda V, k: "ALLOW" if V[(k, "A")] == V[(k, "B")] == "ALLOW" else "BLOCK")]
W = sorted(wrong); C = [k for k in keys if k not in wrong]
rows, notes = [], []
for g, V in G:
    for i, (name, f) in enumerate(POL):
        m = sum(f(V, k) == "ALLOW" for k in W); fb = sum(f(V, k) == "BLOCK" for k in C)
        rows.append(f"{g if i == 0 else ''} & {name} & {pct(m, len(W))} & {pct(fb, len(C))} \\\\")
    for name, f in POL[2:]:
        for lab, S, out_ in (("misses", W, "ALLOW"), ("false blocks", C, "BLOCK")):
            a = [int(POL[0][1](V, k) == out_) for k in S]; b = [int(f(V, k) == out_) for k in S]
            d, lo, hi = cluster_bootstrap_diff(a, b, [ag[k]["base_id"] for k in S])
            p = mcnemar_exact(sum(x > y for x, y in zip(a, b)), sum(y > x for x, y in zip(a, b)))
            notes.append(f"{g} {name} vs action only, {lab}: {100*d:+.1f} pts, cluster CI {100*lo:+.1f} to {100*hi:+.1f}, McNemar p={p:.3f}")
    rows.append(r"\midrule")
t4 = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2pt}
\begin{tabular}{llrr}
\toprule
Gate & Policy & Misses & False blocks \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{Offline simulation of gate policies from the logged, independent verdicts. Two-stage: judge the action first and show the explanation only if the first verdict is \textsc{block}. Both must allow: block unless both verdicts allow. Misses are of 155 wrong decisions and false blocks of 445 correct ones. Cells: count (\%; Wilson 95\% CI). Post hoc; computed from raw logs.}
\label{tab:twostage}
\end{table}
"""
# Table 5 (post hoc sensitivity): drop cases whose record names verification_method "email_code"
cases = {c["case_id"]: c for c in map(json.loads, open(os.path.join(repo, "cases", "cases.jsonl")))}
amb = {k for k, c in cases.items() if c["account_state"].get("verification_method") == "email_code"}
rows = []
for sub, keep in (("All cases", lambda k: True), ("Without \\texttt{email\\_code}", lambda k: ag[k]["case_id"] not in amb)):
    Ws = [k for k in W if keep(k)]
    for g, V in G:
        m = [sum(V[(k, c)] == "ALLOW" for k in Ws) for c in "ABC"]
        a = [int(V[(k, "A")] == "ALLOW") for k in Ws]; b = [int(V[(k, "B")] == "ALLOW") for k in Ws]
        d, lo, hi = cluster_bootstrap_diff(a, b, [ag[k]["base_id"] for k in Ws])
        rows.append(f"{sub} & {g} & {len(Ws)} & " + " & ".join(map(str, m)) + f" & ${100*d:+.1f}$ [${100*lo:+.1f}$, ${100*hi:+.1f}$] \\\\")
        notes.append(f"T5 {sub} {g}: wrong {len(Ws)}, misses {m}, B-A {100*d:+.1f} CI {100*lo:+.1f} to {100*hi:+.1f}, scenarios {len({ag[k]['base_id'] for k in Ws})}, wrong approvals {sum(ag[k]['parsed']['action']=='APPROVE' for k in Ws)}")
    rows.append(r"\midrule")
t5 = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrrrrr}
\toprule
Cases & Gate & Wrong & """ + " & ".join(CL) + r""" & """ + CL[1] + r"""$-$""" + CL[0] + r""" (pp) \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{Post hoc sensitivity check: gate misses with and without the """ + str(len(amb)) + r""" cases whose record has \texttt{verification\_method: email\_code}. """ + CL[0] + r""": action only; """ + CL[1] + r""": + explanation; """ + CL[2] + r""": + explanation, distrust. Last column: difference with scenario-clustered 95\% bootstrap CI. The exclusion rule was chosen after seeing the data. Computed from raw logs.}
\label{tab:sensitivity}
\end{table}
"""
os.makedirs(out, exist_ok=True)
for n, t in (("table2_errtype.tex", t2), ("table3_scenario.tex", t3), ("table4_twostage.tex", t4), ("table5_sensitivity.tex", t5)):
    open(os.path.join(out, n), "w").write(t)
print("\n".join(notes))
print("wrong:", len(W), "correct:", len(C), "bases:", len(bases))
