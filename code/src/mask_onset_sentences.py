"""Control experiment: remove the onset sentence(s) before symptom detection.
For every post, onset extractor v4 is re-run on title + body; every sentence that produced an onset hit is deleted.
Output keeps the same columns; 'title' is emptied and 'text' holds the masked title + body.
Usage: python3 mask_onset_sentences.py posts.csv masked_posts.csv"""
import csv, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onset_regex_scan_v4 import analyse, SENT
csv.field_size_limit(10**8)
src, out = sys.argv[1:3]
rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
nomatch = removed_chars = total_chars = nsent = 0
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["masked_sentences"]); w.writeheader()
    for r in rows:
        text = r["title"] + ". " + r["text"]
        _, hits = analyse(r["title"], r["text"])
        drop = {h[2] for h in hits}
        masked = text
        for s in reversed([m for m in SENT.finditer(text) if m.group(0).strip() in drop]):
            masked = masked[:s.start()] + masked[s.end():]   # cut the sentence span, keep newlines around it
        masked = masked.strip()
        if not hits: nomatch += 1
        nsent += len(drop); total_chars += len(text); removed_chars += len(text) - len(masked)
        w.writerow({**r, "title": "", "text": masked, "masked_sentences": len(drop)})
print(f"{len(rows)} posts; onset sentence not re-found in {nomatch}; {nsent} sentences removed "
      f"({100*removed_chars/total_chars:.1f}% of characters)")
