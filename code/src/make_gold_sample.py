"""Draw the gold-set sample: 200 regex matches + 200 non-matches (150 'hint' posts
that contain onset-like words near an anxiety word, 50 fully random).
Writes a blind labelling sheet (no regex output) and a separate key file with
strata, pool sizes (for re-weighting) and the regex predictions."""
import sys, io, json, re, csv, random, datetime, argparse, importlib.util
import zstandard
ap = argparse.ArgumentParser()
ap.add_argument("zst"); ap.add_argument("scanner"); ap.add_argument("outdir")
ap.add_argument("--exclude-csv"); ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("scan", a.scanner); v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
excl = set()
if a.exclude_csv:
    excl = {r["post_id"] for r in csv.DictReader(open(a.exclude_csv, encoding="utf-8-sig"))}
HINT = re.compile(r"\b(start(?:ed|s)?|began|begin|since|first|onset|kicked in|develop(?:ed)?|when i was|years? old|ago|grew up|growing up|childhood|teen|young)\b", re.I)
def hinted(title, body):
    for sm in v.SENT.finditer(title + ". " + body):
        s = sm.group(0)
        if v.ANX.search(s) and HINT.search(s): return True
    return False
K = {"regex_match": 200, "no_match_hint": 150, "no_match_random": 50}
pools = {k: [] for k in K}; sizes = {k: 0 for k in K}
rng = random.Random(a.seed)
def reservoir(k, item):
    sizes[k] += 1; n = sizes[k]
    if len(pools[k]) < K[k]: pools[k].append(item)
    else:
        j = rng.randrange(n)
        if j < K[k]: pools[k][j] = item
with open(a.zst, "rb") as f:
    r = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(f)
    for line in io.BufferedReader(r, 1 << 20):
        if not line.strip(): continue
        d = json.loads(line)
        body = (d.get("selftext") or "").strip()
        if not body or body in ("[removed]", "[deleted]") or d.get("id") in excl: continue
        title = d.get("title") or ""
        cu = d.get("created_utc"); py = datetime.datetime.fromtimestamp(int(float(cu)), datetime.timezone.utc).year if cu else None
        cur, hits = v.analyse(title, body, py)
        if hits:
            h = sorted(hits, key=lambda x: v.RANK.get(x[4], 3))[0]
            pred = dict(pattern=h[0], matched_text=h[1], onset_age=h[3], current_age=cur, onset_stage=v.post_stage(hits),
                        all_patterns="; ".join(sorted({x[0] for x in hits})))
            reservoir("regex_match", (d, pred))
        else:
            # every non-match goes to the random pool's size count; hinted ones also to the hint pool
            if hinted(title, body): reservoir("no_match_hint", (d, None))
            else: reservoir("no_match_random", (d, None))
items = [(k, d, p) for k in K for d, p in pools[k]]
rng.shuffle(items)
def date(d):
    cu = d.get("created_utc"); return datetime.datetime.fromtimestamp(int(float(cu)), datetime.timezone.utc).strftime("%Y-%m-%d") if cu else ""
def link(d):
    pl = d.get("permalink") or ""; return "https://www.reddit.com" + pl if pl.startswith("/") else pl
with open(f"{a.outdir}/Anxiety_gold_400_to_label.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_id", "post_id", "date", "title", "text", "permalink",
                "onset_mentioned", "onset_age", "onset_stage", "onset_timing", "evidence", "notes"])
    for i, (k, d, p) in enumerate(items, 1):
        w.writerow([i, d.get("id"), date(d), d.get("title", ""), (d.get("selftext") or "")[:30000], link(d), "", "", "", "", "", ""])
with open(f"{a.outdir}/Anxiety_gold_400_key.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_id", "post_id", "stratum", "stratum_pool_size", "stratum_weight",
                "regex_pattern", "regex_matched_text", "regex_onset_age", "regex_current_age", "regex_onset_stage", "regex_all_patterns"])
    for i, (k, d, p) in enumerate(items, 1):
        p = p or {}
        w.writerow([i, d.get("id"), k, sizes[k], round(sizes[k] / K[k], 2), p.get("pattern", ""), p.get("matched_text", ""),
                    "" if p.get("onset_age") is None else p["onset_age"], "" if p.get("current_age") is None else p["current_age"],
                    p.get("onset_stage", ""), p.get("all_patterns", "")])
print("pool sizes", sizes)
