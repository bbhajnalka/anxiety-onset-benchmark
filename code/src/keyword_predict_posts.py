"""Run the keyword baseline on a posts CSV and keep all non-text columns (same layout as predict_symptoms.py output).
Usage: python3 keyword_predict_posts.py posts.csv out.csv"""
import csv, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from symptom_keyword_baseline import predict, LABELS
csv.field_size_limit(10**8)
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
keep = [c for c in rows[0] if c not in ("title", "text")]
with open(sys.argv[2], "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(keep + LABELS + ["NONE"])
    for r in rows:
        s = predict(r.get("title"), r.get("text"))
        w.writerow([r[c] for c in keep] + [1 if l in s else "" for l in LABELS] + ["" if s else 1])
print(f"wrote {len(rows)} rows")
