"""Run the saved RoBERTa symptom model on a CSV of posts (columns: post_id, title, text, plus any others).
Usage: python3 predict_symptoms.py MODEL_DIR posts.csv out.csv [--chunks]
Adds one 0/1 column per label (per-label thresholds from MODEL_DIR/thresholds.json) and p_<label> probabilities.
Default: posts longer than 320 tokens are truncated. With --chunks, long posts are split into overlapping
320-token windows (overlap 64) and each label takes its highest probability over the windows."""
import csv, sys, json, os, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
csv.field_size_limit(10**8)
mdir, src, out = sys.argv[1:4]; CHUNKS = "--chunks" in sys.argv
torch.set_num_threads(4)
cfg = json.load(open(os.path.join(mdir, "thresholds.json"))); L, TH = cfg["labels"], np.array(cfg["thresholds"])
tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForSequenceClassification.from_pretrained(mdir).eval()
rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
keep = [c for c in rows[0].keys() if c not in ("title", "text")]
t0 = time.time()
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(keep + L + ["NONE"] + [f"p_{l}" for l in L])
    for i in range(0, len(rows), 32):
        b = rows[i:i+32]
        texts = [(r["title"] or "") + "\n" + (r["text"] or "") for r in b]
        if CHUNKS:
            x = tok(texts, truncation=True, max_length=320, stride=64, return_overflowing_tokens=True, padding=True, return_tensors="pt")
            owner = x.pop("overflow_to_sample_mapping").numpy()
            with torch.no_grad():   # windows in slices of 32 to keep memory flat
                Pc = np.concatenate([torch.sigmoid(model(**{k: v[j:j+32] for k, v in x.items()}).logits).numpy() for j in range(0, len(owner), 32)])
            P = np.stack([Pc[owner == k].max(0) for k in range(len(b))])
        else:
            x = tok(texts, truncation=True, max_length=320, padding=True, return_tensors="pt")
            with torch.no_grad(): P = torch.sigmoid(model(**x).logits).numpy()
        for r, p in zip(b, P):
            s = (p >= TH).astype(int)
            w.writerow([r[c] for c in keep] + list(s) + [int(not s.any())] + [f"{v:.3f}" for v in p])
        if (i // 32) % 20 == 0: print(f"{i+len(b):,}/{len(rows):,} posts, {time.time()-t0:.0f}s", flush=True)
print(f"wrote {len(rows):,} rows to {out}")
