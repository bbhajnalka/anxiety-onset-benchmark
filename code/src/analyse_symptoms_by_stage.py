"""Compare predicted symptom rates across onset stages.
Usage: python3 analyse_symptoms_by_stage.py predictions.csv out_table.csv
For each label: % of posts with the label per stage, 95% Wilson interval, and a chi-square test across the 3 stages
(Holm-corrected over labels)."""
import csv, sys, math
import numpy as np
from scipy.stats import chi2_contingency
csv.field_size_limit(10**8)
STAGES = ["childhood (<13)", "adolescence (13-19)", "adult (20+)"]
src, out = sys.argv[1:3]
rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
L = [c for c in rows[0] if c.isupper() and not c.startswith("p_")]
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c - h, c + h)
res = []
n = {s: sum(r["onset_stage"] == s for r in rows) for s in STAGES}
for l in L:
    k = {s: sum(r["onset_stage"] == s and r[l] == "1" for r in rows) for s in STAGES}
    chi2, p, _, _ = chi2_contingency([[k[s], n[s] - k[s]] for s in STAGES])
    res.append([l, k, p, chi2])
order = sorted(range(len(res)), key=lambda i: res[i][2]); m = len(res); holm = [0]*m; prev = 0
for rank, i in enumerate(order):
    prev = max(prev, min(1, res[i][2] * (m - rank))); holm[i] = prev
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label"] + [f"{s} % (n={n[s]})" for s in STAGES] + [f"{s} 95% CI" for s in STAGES] + ["chi2", "p", "p_holm"])
    print(f"{'label':15s}" + "".join(f"{s[:12]:>16s}" for s in STAGES) + "   p_holm")
    for (l, k, p, chi2), ph in zip(res, holm):
        pct = [100 * k[s] / n[s] for s in STAGES]; ci = [wilson(k[s], n[s]) for s in STAGES]
        w.writerow([l] + [f"{x:.1f}" for x in pct] + [f"{100*a:.1f}-{100*b:.1f}" for a, b in ci] + [f"{chi2:.1f}", f"{p:.2g}", f"{ph:.2g}"])
        print(f"{l:15s}" + "".join(f"{x:16.1f}" for x in pct) + f"   {ph:.2g}")
print(f"wrote {out}")
