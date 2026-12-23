"""Compare symptom rates by onset stage with and without the onset sentence.
Usage: python3 compare_masking.py unmasked_pred.csv masked_pred.csv out.csv
For each label: % per stage in both versions, the stage chi-square p (Holm) in both, and the overall drop in % when masked."""
import csv, sys
import numpy as np
from scipy.stats import chi2_contingency
csv.field_size_limit(10**8)
ST = ["childhood (<13)", "adolescence (13-19)", "adult (20+)"]
def load(f): return {r["post_id"]: r for r in csv.DictReader(open(f, encoding="utf-8-sig"))}
U, M = load(sys.argv[1]), load(sys.argv[2]); ids = list(U)
L = [c for c in next(iter(U.values())) if c.isupper() and not c.startswith("p_") and c != "NONE"]
def holm(ps):
    o = np.argsort(ps); m = len(ps); h = np.zeros(m); prev = 0
    for rank, i in enumerate(o): prev = max(prev, min(1, ps[i] * (m - rank))); h[i] = prev
    return h
out = {}
for tag, D in (("full", U), ("masked", M)):
    ps = []
    for l in L:
        k = [sum(D[i][l] == "1" for i in ids if U[i]["onset_stage"] == s) for s in ST]
        n = [sum(U[i]["onset_stage"] == s for i in ids) for s in ST]
        ps.append(chi2_contingency([[a, b - a] for a, b in zip(k, n)])[1])
        out.setdefault(l, {})[tag] = [100 * a / b for a, b in zip(k, n)]
    for l, p in zip(L, holm(np.array(ps))): out[l][tag].append(p)
with open(sys.argv[3], "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label"] + [f"full {s} %" for s in ST] + ["full p_holm"] + [f"masked {s} %" for s in ST] + ["masked p_holm", "changed labels %"])
    print(f"{'label':15s} {'full child/adol/adult':>26s} {'p':>8s}   {'masked child/adol/adult':>26s} {'p':>8s}  changed%")
    for l in L:
        a, b = out[l]["full"], out[l]["masked"]
        ch = 100 * np.mean([U[i][l] != M[i][l] for i in ids])
        w.writerow([l] + [f"{x:.1f}" for x in a[:3]] + [f"{a[3]:.2g}"] + [f"{x:.1f}" for x in b[:3]] + [f"{b[3]:.2g}", f"{ch:.1f}"])
        print(f"{l:15s} {' / '.join(f'{x:5.1f}' for x in a[:3]):>26s} {a[3]:8.2g}   {' / '.join(f'{x:5.1f}' for x in b[:3]):>26s} {b[3]:8.2g}  {ch:5.1f}")
