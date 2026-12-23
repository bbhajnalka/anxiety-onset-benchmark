"""Convert a Claude silver-label TSV (sample_id, labels, panic_mentioned, evidence) to the 0/1 CSV the scorer reads."""
import csv, sys
LABELS = ["WORRY","DREAD","RESTLESS_TENSE","IRRITABLE","FATIGUE","CONCENTRATION","SLEEP",
          "HEART","BREATHING","OTHER_BODY","DEREAL","AVOIDANCE","PANIC"]
src, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src, encoding="utf-8"), delimiter="\t"))
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["sample_id"] + LABELS + ["NONE", "panic_mentioned", "evidence"])
    for r in rows:
        s = {x.strip() for x in r["labels"].split(",")} - {"NONE", ""}
        if r["panic_mentioned"] == "1": s.add("PANIC")   # PANIC = the poster reports panic attacks
        bad = s - set(LABELS)
        if bad: sys.exit(f"unknown label {bad} in row {r['sample_id']}")
        w.writerow([r["sample_id"]] + [1 if l in s else "" for l in LABELS] + ["" if s else 1, r["panic_mentioned"], r["evidence"]])
print(f"wrote {len(rows)} rows to {out}")
