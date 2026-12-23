"""Stage comparison on ALL clear-stage onset posts labelled by Claude in chat (sample + rest),
and agreement of RoBERTa (windowed) and keyword baseline with Claude's labels on the same posts."""
import csv, sys
from collections import defaultdict
from scipy.stats import chi2_contingency
csv.field_size_limit(10**8)
B = "/mnt/project-files/symptom_labels/"
LABELS = ["WORRY","DREAD","RESTLESS_TENSE","IRRITABLE","FATIGUE","CONCENTRATION","SLEEP",
          "HEART","BREATHING","OTHER_BODY","DEREAL","AVOIDANCE","PANIC"]
STAGES = ["childhood (<13)", "adolescence (13-19)", "adult (20+)"]
posts = {}
for fn in ["sample1000_posts.csv", "rest_posts.csv"]:
    for r in csv.DictReader(open(B+"llm_full/"+fn, encoding="utf-8-sig")): posts[r["sample_id"]] = r
claude = {}
for r in [x for fn in ["claude_sample1000.tsv", "claude_rest.tsv"] for x in csv.DictReader(open(B+"llm_full/"+fn, encoding="utf-8"), delimiter="\t")]:
    s = {x.strip() for x in r["labels"].split(",")} - {"NONE", ""}
    if r["panic_mentioned"] == "1": s.add("PANIC")
    assert not s - set(LABELS), r
    claude[r["sample_id"]] = s
def load(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        out[r["post_id"]] = {l for l in LABELS if r[l] in ("1", "1.0")}
    return out
rob = load(B+"onset_posts_all_pred_chunks.csv"); kw = load(B+"onset_posts_all_kw_pred.csv")
ids = sorted(claude, key=int)
# 0/1 CSV of Claude labels with post metadata
with open(B+"llm_full/claude_all_labels.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["sample_id","post_id","onset_stage"]+LABELS+["NONE"])
    for i in ids:
        s = claude[i]; w.writerow([i, posts[i]["post_id"], posts[i]["onset_stage"]]+[int(l in s) for l in LABELS]+[int(not s)])
missing = [i for i in ids if posts[i]["post_id"] not in rob or posts[i]["post_id"] not in kw]
print("posts:", len(ids), "missing model preds:", len(missing))
def prf(gold, pred, labels):
    tp=fp=fn=0; per={}
    for l in labels:
        a=b=c=0
        for i in ids:
            g = l in gold[i]; p = l in pred[i]
            a += g and p; b += p and not g; c += g and not p
        per[l] = 2*a/(2*a+b+c) if (2*a+b+c) else float("nan"); tp+=a; fp+=b; fn+=c
    P = tp/(tp+fp) if tp+fp else 0; R = tp/(tp+fn) if tp+fn else 0
    macro = [v for v in per.values() if v == v]
    return P, R, 2*P*R/(P+R), sum(macro)/len(macro), per
gold = {i: claude[i] for i in ids}
res = {}
for name, src in [("roberta_windowed", rob), ("keyword", kw)]:
    pred = {i: src[posts[i]["post_id"]] for i in ids}
    res[name] = prf(gold, pred, LABELS)
    P,R,F,M,_ = res[name]; print(f"{name} vs Claude: P {P:.2f} R {R:.2f} micro F1 {F:.2f} macro {M:.2f}")
with open(B+"llm_full/models_vs_claude_all.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["label","n_claude","f1_roberta_vs_claude","f1_keyword_vs_claude"])
    for l in LABELS:
        w.writerow([l, sum(l in gold[i] for i in ids), f"{res['roberta_windowed'][4][l]:.2f}", f"{res['keyword'][4][l]:.2f}"])
    for k, j in [("micro", 2), ("macro", 3), ("precision", 0), ("recall", 1)]:
        w.writerow([k.upper(), "", f"{res['roberta_windowed'][j]:.2f}", f"{res['keyword'][j]:.2f}"])
# stage prevalence per source, chi-square 3x2 with Holm
def stage_table(lab, ids=ids):
    rows = []
    for l in LABELS:
        cnt = []
        for st in STAGES:
            sub = [i for i in ids if posts[i]["onset_stage"] == st]
            k = sum(l in lab[i] for i in sub); cnt.append((k, len(sub)))
        table = [[k, n-k] for k, n in cnt]
        p = chi2_contingency(table)[1] if all(sum(c) for c in zip(*table)) else 1.0
        rows.append([l] + [100*k/n for k, n in cnt] + [p])
    order = sorted(range(len(rows)), key=lambda j: rows[j][-1]); m = len(rows); run = 0
    for rank, j in enumerate(order):
        run = max(run, min(1, (m-rank)*rows[j][-1])); rows[j].append(run)
    return rows
out = []
for name, lab in [("claude", gold), ("roberta_windowed", {i: rob[posts[i]["post_id"]] for i in ids}),
                  ("keyword", {i: kw[posts[i]["post_id"]] for i in ids})]:
    for r in stage_table(lab): out.append([name] + r)
# Time-matched subset: adult-onset posts run out at sample_id ~2992, so only ids <= MATCH_MAX were labelled
# with all three stages interleaved (round-robin). Later ids contain no adult posts, and labelling drift over
# the run would otherwise be confounded with stage. This subset is the primary stage comparison.
MATCH_MAX = max(int(i) for i in ids if posts[i]["onset_stage"] == STAGES[2])
ids_m = [i for i in ids if int(i) <= MATCH_MAX]
for name, lab in [("claude_matched", gold), ("roberta_windowed_matched", {i: rob[posts[i]["post_id"]] for i in ids_m}),
                  ("keyword_matched", {i: kw[posts[i]["post_id"]] for i in ids_m})]:
    for r in stage_table(lab, ids_m): out.append([name] + r)
print("matched subset: ids <=", MATCH_MAX, {st: sum(posts[i]['onset_stage']==st for i in ids_m) for st in STAGES})
with open(B+"llm_full/symptoms_by_stage_claude_all.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["labeller","label","childhood_%","adolescence_%","adult_%","p","p_holm"])
    for r in out: w.writerow([r[0], r[1]] + [f"{x:.1f}" for x in r[2:5]] + [f"{r[5]:.4f}", f"{r[6]:.4f}"])
for r in out:
    if r[0].startswith("claude") or r[1] in ("PANIC","HEART","WORRY"):
        print(f"{r[0]:17s} {r[1]:15s} {r[2]:5.1f} {r[3]:5.1f} {r[4]:5.1f}  p={r[5]:.4f} holm={r[6]:.4f}")
print("stage sizes:", {st: sum(posts[i]['onset_stage']==st for i in ids) for st in STAGES})
