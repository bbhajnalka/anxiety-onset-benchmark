"""Extract every r/Anxiety post whose self-reported onset stage is clear (regex v4), for the symptom analysis.
Usage: python3 extract_onset_posts.py Anxiety_submissions.zst out.csv --exclude ids1.csv ids2.csv ...
Keeps posts with >= 30 body words and a clear stage (childhood <13, adolescence 13-19, adult 20+).
Posts listed in --exclude files (column post_id) are dropped: human test sets and silver training posts.
Writes: post_id, date, year, onset_stage, onset_age, current_age, title, text (UTF-8 with BOM)."""
import sys, os, io, json, csv, argparse, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zstandard
import onset_regex_scan_v4 as v4
STAGES = ["childhood (<13)", "adolescence (13-19)", "adult (20+)"]
ap = argparse.ArgumentParser(); ap.add_argument("zst"); ap.add_argument("out")
ap.add_argument("--exclude", nargs="*", default=[]); ap.add_argument("--min-words", type=int, default=30)
a = ap.parse_args()
skip = set()
for p in a.exclude:
    skip |= {r["post_id"] for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
n = kept = dropped = 0
with open(a.zst, "rb") as f, open(a.out, "w", encoding="utf-8-sig", newline="") as fo:
    w = csv.writer(fo); w.writerow(["post_id", "date", "year", "onset_stage", "onset_age", "current_age", "title", "text"])
    r = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(f)
    for line in io.BufferedReader(r, 1 << 20):
        if not line.strip(): continue
        n += 1
        d = json.loads(line); body = (d.get("selftext") or "").strip()
        if not body or body in ("[removed]", "[deleted]") or len(body.split()) < a.min_words: continue
        cu = d.get("created_utc")
        dt = datetime.datetime.fromtimestamp(int(float(cu)), datetime.timezone.utc) if cu else None
        cur, hits = v4.analyse(d.get("title") or "", body, dt.year if dt else None)
        if not hits: continue
        st = v4.post_stage(hits)
        if st not in STAGES: continue
        if d.get("id") in skip: dropped += 1; continue
        h = sorted(hits, key=lambda x: v4.RANK.get(x[4], 3))[0]
        w.writerow([d.get("id"), dt.strftime("%Y-%m-%d") if dt else "", dt.year if dt else "", st,
                    "" if h[3] is None else h[3], "" if cur is None else cur, d.get("title") or "", body])
        kept += 1
print(f"read {n:,} posts; kept {kept:,} clear-stage posts; dropped {dropped} excluded posts")
