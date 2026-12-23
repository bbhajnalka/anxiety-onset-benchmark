"""Draw the 150-post symptom labelling sample from r/Anxiety onset posts (regex v4).

Usage (Mac Terminal, in the folder that holds the scripts and the data):
  python3 make_symptom_sample.py Anxiety_submissions.zst --gold gold/Anxiety_gold_200_key.csv --out symptom_label

What it does:
- Runs regex v4 (onset_regex_scan_v4.py, same folder) over every post.
- Keeps posts whose onset stage is clear: childhood, adolescence or adult.
- Drops posts with under 30 words of body text, and every post in the onset gold set
  (all 200 rows, so rows 153-200, the held-out onset test set, never appear here).
- Draws 50 posts per stage (seed 2027), then shuffles them so stage is not visible by order.

Writes (UTF-8 with BOM, opens cleanly in Excel / Numbers):
  <out>_annotator_A.csv, <out>_annotator_B.csv  identical blank labelling sheets (no onset info, so labels stay blind)
  <out>_key.csv                                  sample_id -> onset stage, age, regex pattern (for the analysis later)
"""
import sys, os, io, json, csv, random, argparse, datetime, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zstandard
import onset_regex_scan_v4 as v4

STAGES = ["childhood (<13)", "adolescence (13-19)", "adult (20+)"]
LABELS = ["WORRY", "DREAD", "RESTLESS_TENSE", "IRRITABLE", "FATIGUE", "CONCENTRATION", "SLEEP",
          "HEART", "BREATHING", "OTHER_BODY", "DEREAL", "AVOIDANCE", "NONE", "SKIP",
          "panic_mentioned", "unsure", "notes"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zst")
    ap.add_argument("--gold", required=True, help="CSV with a post_id column: posts to leave out")
    ap.add_argument("--out", default="symptom_label")
    ap.add_argument("--per-stage", type=int, default=50)
    ap.add_argument("--min-words", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-words", type=int, default=0, help="0 = no limit; 350 keeps posts inside RoBERTa's 512-token window")
    a = ap.parse_args()

    with open(a.gold, encoding="utf-8-sig") as f:
        gold_ids = {r["post_id"] for r in csv.DictReader(f)}
    pools = collections.defaultdict(list)
    seen = 0
    with open(a.zst, "rb") as f:
        r = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(f)
        for line in io.BufferedReader(r, 1 << 20):
            if not line.strip():
                continue
            seen += 1
            if seen % 100000 == 0:
                print(f"  read {seen:,} posts...", flush=True)
            d = json.loads(line)
            body = (d.get("selftext") or "").strip()
            if not body or body in ("[removed]", "[deleted]") or len(body.split()) < a.min_words or (a.max_words and len(body.split()) > a.max_words):
                continue
            if d.get("id") in gold_ids:
                continue
            cu = d.get("created_utc")
            py = datetime.datetime.fromtimestamp(int(float(cu)), datetime.timezone.utc).year if cu else None
            cur, hits = v4.analyse(d.get("title") or "", body, py)
            if not hits:
                continue
            st = v4.post_stage(hits)
            if st in STAGES:
                pools[st].append((d, cur, hits, st))

    print(f"read {seen:,} posts; pool sizes: " + ", ".join(f"{s}: {len(pools[s])}" for s in STAGES))
    random.seed(a.seed)
    picked = []
    for s in STAGES:
        picked += random.sample(pools[s], min(a.per_stage, len(pools[s])))
    random.shuffle(picked)

    sheet, key = [], []
    for i, (d, cur, hits, st) in enumerate(picked, 1):
        h = sorted(hits, key=lambda x: v4.RANK.get(x[4], 3))[0]
        cu = d.get("created_utc")
        date = datetime.datetime.fromtimestamp(int(float(cu)), datetime.timezone.utc).strftime("%Y-%m-%d") if cu else ""
        pl = d.get("permalink") or ""
        if pl.startswith("/"):
            pl = "https://www.reddit.com" + pl
        sheet.append([i, d.get("id", ""), date, d.get("title", ""), d.get("selftext", "").strip(), pl] + [""] * len(LABELS))
        key.append([i, d.get("id", ""), st, "" if h[3] is None else h[3], "" if cur is None else cur,
                    h[0], h[1], len(pools[st])])

    head = ["sample_id", "post_id", "date", "title", "text", "permalink"] + LABELS
    for who in ("A", "B"):
        with open(f"{a.out}_annotator_{who}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(head); w.writerows(sheet)
    with open(f"{a.out}_key.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "post_id", "onset_stage", "onset_age", "current_age",
                    "regex_pattern", "regex_matched_text", "stage_pool_size"])
        w.writerows(key)
    print(f"wrote {len(sheet)} rows: {a.out}_annotator_A.csv, {a.out}_annotator_B.csv, {a.out}_key.csv")

if __name__ == "__main__":
    main()
