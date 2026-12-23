"""Score a scanner version against gold v2 (annotator A's 150 labels), weighting each row by its stratum."""
import csv, sys, collections, datetime, importlib.util
spec = importlib.util.spec_from_file_location("v", sys.argv[1]); v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
gold = {r['sample_id']: r for r in csv.DictReader(open('gold/Anxiety_gold_150_v2.csv', encoding='utf-8-sig'))}
lab = {r['sample_id']: r for r in csv.DictReader(open(sys.argv[2], encoding='utf-8-sig'))}
key = {r['sample_id']: r for r in csv.DictReader(open('gold/Anxiety_gold_200_key.csv', encoding='utf-8-sig'))}
RX = {'childhood (<13)': 'childhood', 'adolescence (13-19)': 'adolescence', 'adult (20+)': 'adult', 'early, unspecified': 'early_unclear', 'onset mentioned, stage unclear': 'unknown'}
TP = FP = FN = 0.0; agree = n_both = 0; fams = collections.defaultdict(lambda: [0, 0]); errs = []
for sid, g in gold.items():
    w = float(key[sid]['stratum_weight']); L = lab[sid]
    yr = int(L['date'][:4]) if L['date'] else None
    cur, hits = v.analyse(L['title'] or '', L['text'] or '', yr)
    pred = bool(hits); truth = g['gold_onset'] == 'yes'
    if pred and truth: TP += w
    elif pred: FP += w; errs.append(('FP', sid, hits[0][0], hits[0][1][:70]))
    elif truth: FN += w; errs.append(('FN', sid, g['gold_stage'], g.get('annotator_A_evidence','')[:50]))
    if pred:
        f = sorted(hits, key=lambda x: v.RANK.get(x[4], 3))[0][0]; fams[f][0] += 1; fams[f][1] += truth
    if pred and truth:
        n_both += 1; agree += RX[v.post_stage(hits)] == g['gold_stage']
P = TP / (TP + FP); R = TP / (TP + FN)
print(f"weighted precision {P:.2f}  weighted recall {R:.2f}  F1 {2*P*R/(P+R):.2f}  stage agreement {agree}/{n_both}")
for f, (n, t) in sorted(fams.items(), key=lambda x: -x[1][0]): print(f"  {f:16s} {t}/{n}")
for e in errs: print(*e)
