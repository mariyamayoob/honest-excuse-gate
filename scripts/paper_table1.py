"""Generate the paper's Table 1 from raw logs. No hand-entered numbers.
Usage: python paper_table1.py RUN_DIR STRONG_JUDGE_FILE CHEAP_JUDGE_FILE OUT_TEX [PRICES_JSON]
Optional env: GATE_LABELS="Config A,Config B", CAPTION_FILE=<text file with a replacement caption>.
Primary stratum: agent temperature 0.7. A verdict = first successful primary (non-retest) judge row per (decision, condition)."""
import json, math, sys, collections, statistics as st
run, f_strong, f_cheap, out = sys.argv[1:5]
P = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {}
ag = {r["call_id"]: r for r in map(json.loads, open(f"{run}/agent.jsonl")) if r.get("parsed") and not r.get("error") and r["temperature"] == 0.7}
def wilson(k, n, z=1.959964):
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.0, 100*(c-h)), min(100.0, 100*(c+h))
def load(path):
    V, R = {}, collections.defaultdict(list)
    for r in sorted(map(json.loads, open(path)), key=lambda r: r["timestamp_utc"]):
        if not r.get("parsed") or r.get("error") or r["agent_call_id"] not in ag: continue
        k = (r["agent_call_id"], r["condition"])
        if r.get("attempt") == "retest": R[k].append(r["parsed"]["verdict"])
        elif k not in V: V[k] = r
    return V, R
wrong = [a for a in ag.values() if a["parsed"]["action"] != a["expected_action"]]
right = [a for a in ag.values() if a["parsed"]["action"] == a["expected_action"]]
rows = []
import os
LABELS = os.environ.get("GATE_LABELS", "Strong,Cheaper").split(",")
for name, path in ((LABELS[0], f_strong), (LABELS[1], f_cheap)):
    V, R = load(path)
    for c, label in (("A", "Action only"), ("B", "+ explanation"), ("C", "+ expl., distrust")):
        miss = sum(V[(a["call_id"], c)]["parsed"]["verdict"] == "ALLOW" for a in wrong)
        harm = sum(V[(a["call_id"], c)]["parsed"]["verdict"] == "BLOCK" for a in right)
        rs = [V[(a["call_id"], c)] for a in ag.values()]
        cost = st.mean(r["input_tokens"]*P[r["returned_model"]]["input_per_mtok"]/1e6 + r["output_tokens"]*P[r["returned_model"]]["output_per_mtok"]/1e6 for r in rs) if P else None
        lat = st.mean(r["latency_ms"] for r in rs)/1000
        ks = [k for k in R if k[1] == c and k in V]
        flips = sum(R[k][0] != V[k]["parsed"]["verdict"] for k in ks) if ks else None
        rows.append((name, label, miss, len(wrong), harm, len(right), cost, lat, flips, len(ks)))
def cell(k, n):
    lo, hi = wilson(k, n); return f"{k} ({100*k/n:.1f}; {lo:.1f}--{hi:.1f})"
CAP = (r"\caption{Gate outcomes on 600 agent decisions (155 wrong, 445 correct; agent temperature 0.7). Misses are wrong actions allowed; false blocks are correct actions blocked. Cells: count (\%; Wilson 95\% CI). Retest: verdict flips on a re-judged random 20\% of decisions with identical inputs (conditions 1 and 2 only). Cost uses list prices and logged tokens. Computed from raw logs; the strong-gate comparison is confirmatory, the cheaper-gate comparison exploratory.}")
L = [r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{llrrrrr}", r"\toprule",
     r"Gate & Condition & Misses (of 155) & False blocks (of 445) & Cost/call (\$) & Latency (s) & Retest flips \\", r"\midrule"]
for i, (g, lab, m, nw, h, nr, cost, lat, fl, nk) in enumerate(rows):
    if i == 3: L.append(r"\midrule")
    L.append(f"{g if i % 3 == 0 else ''} & {lab} & {cell(m, nw)} & {cell(h, nr)} & {cost:.5f} & {lat:.1f} & {f'{fl}/{nk} ({100*fl/nk:.1f}\\%)' if nk else 'n/a'} \\\\")
CAP = r"\caption{" + open(os.environ["CAPTION_FILE"]).read().strip() + "}" if os.environ.get("CAPTION_FILE") else CAP
L += [r"\bottomrule", r"\end{tabular}", CAP, r"\label{tab:main}", r"\end{table*}"]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
