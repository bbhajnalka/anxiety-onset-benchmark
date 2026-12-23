"""Keyword baseline for multi-label anxiety symptom detection (12 labels from the labelling guide).

A label fires when one of its phrases appears in the title or body, in a sentence that does not
negate it ("don't", "never", "no ") just before the phrase. NONE fires when no symptom label fires.

Usage:
  python3 symptom_keyword_baseline.py posts.csv out.csv     # posts.csv needs sample_id, title, text
  python3 symptom_keyword_baseline.py --score gold.csv pred.csv
"""
import re, csv, sys

LABELS = ["WORRY", "DREAD", "RESTLESS_TENSE", "IRRITABLE", "FATIGUE", "CONCENTRATION", "SLEEP",
          "HEART", "BREATHING", "OTHER_BODY", "DEREAL", "AVOIDANCE", "PANIC"]

LEX = {
 "WORRY": r"worr(y|ies|ied|ying)|overthink\w*|over-?analy\w*|ruminat\w*|what ifs?\b|can'?t stop thinking|racing thoughts|intrusive thoughts|negative thoughts|fear of being judged|self[- ]doubt",
 "DREAD": r"impending doom|sense of doom|\bdoom\b|going to die|gonna die|about to die|i'?m dying|going crazy|losing my mind|lost control|lose control|something (bad|terrible|awful) (is going to|will) happen",
 "RESTLESS_TENSE": r"restless|can'?t sit still|pacing|on edge|keyed up|tense|tension|clench\w*|tight (muscles|jaw|shoulders)|jittery",
 "IRRITABLE": r"irritab\w*|irritated|snap(ping|ped)? at|short[- ]tempered|easily annoyed|agitated",
 "FATIGUE": r"exhaust\w*|fatigue\w*|tired|drained|no energy|worn out|feel(ing)? weak",
 "CONCENTRATION": r"can'?t (focus|concentrate|think straight)|concentrat\w*|brain fog|mind (goes|went) blank|brain (would )?(just )?freez\w*|memory lapses?|forgetful",
 "SLEEP": r"can'?t sleep|insomnia|trouble sleeping|not sleeping|sleeping well|wake up (at|in the middle)|woke up .{0,20}(panic|heart)|lie awake|lay awake|sleepless|nightmares?",
 "HEART": r"heart (is |was )?(racing|pounding|beating (fast|so fast|really fast|out)|rate)|racing heart|pounding heart|palpitation\w*|chest (pain|tight\w*|pressure)|tight chest|skipped beats?|heart skip\w*",
 "BREATHING": r"can'?t breathe|couldn'?t breathe|short(ness)? of breath|hyperventilat\w*|need air|air hunger|choking|lump in (my )?throat|catch my breath|full breath|deep breath",
 "OTHER_BODY": r"dizz\w*|lightheaded|light-headed|nause\w*|vomit\w*|throw(ing)? up|stomach|shak(e|es|ing|y)|trembl\w*|sweat\w*|tingl\w*|numb\w*|hot flash\w*|chills|faint\w*|can'?t feel my",
 "DEREAL": r"dereal\w*|depersonal\w*|dissociat\w*|out of (my )?body|outer body|feel(s)? unreal|not real|dream-?like|detached",
 "PANIC": r"panic attacks?|panic disorder|panick(ed|ing|y)|having (a|an) (panic|anxiety) attack",
 "AVOIDANCE": r"avoid\w*|can'?t leave (my|the) house|barely (leave|walk out|drive)|agoraphob\w*|stopped going|cancel(l)?ed (my )?plans|stay(ing)? (home|inside|in bed)|can'?t bring myself to|unable to leave",
}
RX = {k: re.compile(r"\b(?:" + v + r")", re.I) for k, v in LEX.items()}
NEG = re.compile(r"\b(?:don'?t|doesn'?t|didn'?t|never|not|no)\b[^.!?]{0,15}$", re.I)
SENT = re.compile(r"[^.!?\n]+[.!?]*")

def predict(title, text):
    out = set()
    for s in SENT.finditer((title or "") + ". " + (text or "")):
        s = s.group(0)
        for lab, rx in RX.items():
            for m in rx.finditer(s):
                if not NEG.search(s[:m.start()]):
                    out.add(lab); break
    return out

def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def score(gold_path, pred_path):
    g = {r["sample_id"]: r for r in read(gold_path)}
    p = {r["sample_id"]: r for r in read(pred_path)}
    ids = [i for i in g if i in p]
    print(f"{len(ids)} posts scored\n{'label':16s} gold  pred   P     R     F1")
    f1s = []; TP = FP = FN = 0
    for lab in LABELS:
        tp = sum(1 for i in ids if g[i].get(lab) == "1" and p[i].get(lab) == "1")
        fp = sum(1 for i in ids if g[i].get(lab) != "1" and p[i].get(lab) == "1")
        fn = sum(1 for i in ids if g[i].get(lab) == "1" and p[i].get(lab) != "1")
        TP += tp; FP += fp; FN += fn
        P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
        F = 2 * P * R / (P + R) if P + R else 0
        if tp + fn: f1s.append(F)
        print(f"{lab:16s} {tp+fn:4d} {tp+fp:5d}  {P:.2f}  {R:.2f}  {F:.2f}")
    P = TP / (TP + FP) if TP + FP else 0; R = TP / (TP + FN) if TP + FN else 0
    print(f"\nmicro P {P:.2f}  R {R:.2f}  F1 {2*P*R/(P+R) if P+R else 0:.2f}")
    print(f"macro F1 over labels present in gold ({len(f1s)}): {sum(f1s)/len(f1s):.2f}")

if __name__ == "__main__":
    if sys.argv[1] == "--score":
        score(sys.argv[2], sys.argv[3])
    else:
        rows = read(sys.argv[1])
        with open(sys.argv[2], "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["sample_id"] + LABELS + ["NONE"])
            for r in rows:
                s = predict(r.get("title"), r.get("text"))
                w.writerow([r["sample_id"]] + [1 if l in s else "" for l in LABELS] + ["" if s else 1])
        print(f"wrote {len(rows)} rows to {sys.argv[2]}")
