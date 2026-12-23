"""Fine-tune roberta-base for multi-label anxiety symptom detection on Claude's silver labels.

Usage: python3 train_roberta_symptoms.py SILVER.csv POSTS_A.csv TEST_POSTS.csv OUT_PRED.csv [--model DIR]
  SILVER.csv      0/1 labels with sample_id (claude_labels_train600.csv)
  POSTS_A.csv     the posts the silver labels refer to (train600_annotator_A.csv: sample_id, title, text)
  TEST_POSTS.csv  posts to predict (Anxiety_symptoms_150_annotator_A.csv)
Holds out 10% of the silver posts as validation to pick the epoch and one decision threshold.
"""
import csv, sys, random, time, argparse
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

LABELS = ["WORRY","DREAD","RESTLESS_TENSE","IRRITABLE","FATIGUE","CONCENTRATION","SLEEP",
          "HEART","BREATHING","OTHER_BODY","DEREAL","AVOIDANCE","PANIC"]
ap = argparse.ArgumentParser()
ap.add_argument("silver"); ap.add_argument("posts"); ap.add_argument("test"); ap.add_argument("out")
ap.add_argument("--model", default="/tmp/models/roberta-base")
ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--max-len", type=int, default=320)
ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--save-model", default="", help="folder to save the fine-tuned model and thresholds")
ap.add_argument("--per-label", action="store_true", help="tune one threshold per label on validation (labels with >=4 val positives)")
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(4)

rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
posts = {r["sample_id"]: r for r in rd(a.posts)}
txt = lambda r: (r.get("title") or "") + "\n" + (r.get("text") or "")
data = [(txt(posts[r["sample_id"]]), [1.0 if r[l] == "1" else 0.0 for l in LABELS]) for r in rd(a.silver)]
random.shuffle(data)
nval = len(data) // 10
val, train = data[:nval], data[nval:]
print(f"train {len(train)}  val {len(val)}", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(
    a.model, num_labels=len(LABELS), problem_type="multi_label_classification")
enc = lambda texts: tok(texts, truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")

Y = np.array([y for _, y in train]); pos = Y.sum(0)
pos_weight = torch.tensor(np.clip((len(Y) - pos) / np.maximum(pos, 1), 1, 10), dtype=torch.float)
lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

def predict(texts):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            out.append(torch.sigmoid(model(**enc(texts[i:i+32])).logits).numpy())
    return np.vstack(out)

def micro_f1(P, Yt, th):
    pr = P >= th; tp = (pr & (Yt == 1)).sum(); fp = (pr & (Yt == 0)).sum(); fn = (~pr & (Yt == 1)).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

Yv = np.array([y for _, y in val]); best = (-1, None, 0.5)
for ep in range(a.epochs):
    model.train(); random.shuffle(train); t0 = time.time(); tot = 0
    for i in range(0, len(train), a.bs):
        b = train[i:i+a.bs]
        logits = model(**enc([t for t, _ in b])).logits
        loss = lossf(logits, torch.tensor([y for _, y in b]))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(); tot += loss.item() * len(b)
    Pv = predict([t for t, _ in val])
    th, f = max(((t, micro_f1(Pv, Yv, t)) for t in np.arange(0.2, 0.85, 0.05)), key=lambda x: x[1])
    print(f"epoch {ep+1}: loss {tot/len(train):.3f}  val micro-F1 {f:.3f} at threshold {th:.2f}  ({time.time()-t0:.0f}s)", flush=True)
    if f > best[0]:
        best = (f, {k: v.clone() for k, v in model.state_dict().items()}, th)

print(f"best val micro-F1 {best[0]:.3f}, threshold {best[2]:.2f}", flush=True)
model.load_state_dict(best[1])
ths = np.full(len(LABELS), best[2])
if a.per_label:
    Pv = predict([t for t, _ in val])
    for j, l in enumerate(LABELS):
        if Yv[:, j].sum() < 4: continue
        def f1j(t):
            pr = Pv[:, j] >= t; tp = (pr & (Yv[:, j] == 1)).sum(); fp = (pr & (Yv[:, j] == 0)).sum(); fn = (~pr & (Yv[:, j] == 1)).sum()
            return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        ths[j] = max(np.arange(0.1, 0.9, 0.05), key=lambda t: (f1j(t), -abs(t - best[2])))
    print("per-label thresholds:", {l: round(float(t), 2) for l, t in zip(LABELS, ths)}, flush=True)
    print(f"val micro-F1 with per-label thresholds: {micro_f1(Pv, Yv, ths):.3f}", flush=True)
if a.save_model:
    import json, os
    model.save_pretrained(a.save_model); tok.save_pretrained(a.save_model)
    json.dump({"labels": LABELS, "thresholds": [float(t) for t in ths]}, open(os.path.join(a.save_model, "thresholds.json"), "w"), indent=1)
    print(f"saved model to {a.save_model}", flush=True)
test = rd(a.test)
P = predict([txt(r) for r in test])
with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["sample_id"] + LABELS + ["NONE"] + [f"p_{l}" for l in LABELS])
    for r, p in zip(test, P):
        s = [1 if x >= t else "" for x, t in zip(p, ths)]
        w.writerow([r["sample_id"]] + s + ["" if any(s) else 1] + [f"{x:.3f}" for x in p])
print(f"wrote {len(test)} predictions to {a.out}", flush=True)
