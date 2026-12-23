"""Robustness of the stage comparison to where the age boundaries are drawn.
Uses posts with a numeric onset age (stage-only posts such as "since middle school" have no age).
Schemes: main (<13 / 13-19 / 20+), school-legal (<12 / 12-17 / 18+), Solmi-style (<14 / 14-24 / 25+),
plus a boundary-free test: point-biserial correlation between onset age and each label.
Holm correction over the 13 labels within each scheme.
Usage: python3 analyse_age_boundaries.py predictions.csv out.csv"""
import csv, sys
import numpy as np
from scipy.stats import chi2_contingency, pointbiserialr
csv.field_size_limit(10**8)
src, out = sys.argv[1:3]
rows = [r for r in csv.DictReader(open(src, encoding="utf-8-sig")) if r["onset_age"].strip()]
L = [c for c in rows[0] if c.isupper() and not c.startswith("p_") and c != "NONE"]
age = np.array([float(r["onset_age"]) for r in rows])
SCHEMES = {"main <13/13-19/20+": (13, 20), "school <12/12-17/18+": (12, 18), "Solmi <14/14-24/25+": (14, 25)}
def holm(ps):
    o = np.argsort(ps); m = len(ps); h = np.zeros(m); prev = 0
    for rank, i in enumerate(o): prev = max(prev, min(1, ps[i] * (m - rank))); h[i] = prev
    return h
res = {l: {} for l in L}
for name, (a, b) in SCHEMES.items():
    g = np.where(age < a, 0, np.where(age < b, 1, 2)); ps = []
    for l in L:
        y = np.array([r[l] == "1" for r in rows])
        tab = [[(y & (g == k)).sum(), ((~y) & (g == k)).sum()] for k in range(3)]
        ps.append(chi2_contingency(tab)[1])
        res[l][name] = [100 * y[g == k].mean() for k in range(3)]
    for l, p in zip(L, holm(np.array(ps))): res[l][name].append(p)
ps, rs = [], []
for l in L:
    y = np.array([r[l] == "1" for r in rows], dtype=float); rr, p = pointbiserialr(y, age); rs.append(rr); ps.append(p)
for l, rr, p in zip(L, rs, holm(np.array(ps))): res[l]["age_r"] = (rr, p)
counts = {name: [int((np.where(age < a, 0, np.where(age < b, 1, 2)) == k).sum()) for k in range(3)] for name, (a, b) in SCHEMES.items()}
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); hdr = ["label"]
    for name in SCHEMES: hdr += [f"{name} % stage1 (n={counts[name][0]})", f"% stage2 (n={counts[name][1]})", f"% stage3 (n={counts[name][2]})", "p_holm"]
    w.writerow(hdr + ["r with onset age", "p_holm (r)"])
    for l in L:
        row = [l]
        for name in SCHEMES: row += [f"{x:.1f}" for x in res[l][name][:3]] + [f"{res[l][name][3]:.2g}"]
        w.writerow(row + [f"{res[l]['age_r'][0]:.3f}", f"{res[l]['age_r'][1]:.2g}"])
print(f"{len(rows)} posts with numeric onset age; group sizes {counts}")
print(f"{'label':15s}" + "".join(f"{n[:12]:>30s}" for n in SCHEMES) + "      r   p_holm")
for l in L:
    print(f"{l:15s}" + "".join(f"{' / '.join(f'{x:4.1f}' for x in res[l][n][:3])} p={res[l][n][3]:.2g}".rjust(30) for n in SCHEMES) + f"  {res[l]['age_r'][0]:+.3f}  {res[l]['age_r'][1]:.2g}")
