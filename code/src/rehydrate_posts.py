"""Rebuild post text for a released CSV from the public r/Anxiety submissions archive (zstandard JSON lines).
Usage: python3 rehydrate_posts.py Anxiety_submissions.zst released.csv out.csv"""
import csv, io, json, sys
import zstandard
zst, src, out = sys.argv[1:4]
want = {r['post_id']: r for r in csv.DictReader(open(src, encoding='utf-8'))}
found = {}
with open(zst, 'rb') as fh:
    for line in io.TextIOWrapper(zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(fh), encoding='utf-8'):
        d = json.loads(line)
        if d.get('id') in want: found[d['id']] = (d.get('title', ''), d.get('selftext', ''))
with open(out, 'w', encoding='utf-8', newline='') as f:
    rows = list(want.values()); w = csv.DictWriter(f, fieldnames=list(rows[0]) + ['title', 'text']); w.writeheader()
    for r in rows: t = found.get(r['post_id'], ('', '')); w.writerow({**r, 'title': t[0], 'text': t[1]})
print(f'{len(found)}/{len(want)} posts found')
