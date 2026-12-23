"""Error analysis on test posts 37-150: errors of a system against labels BOTH annotators agree on.
Usage: python3 error_analysis.py pred.csv out.csv   (pred keyed by sample_id, 0/1 label columns)"""
import csv, re, sys, collections
L = ['WORRY','DREAD','RESTLESS_TENSE','IRRITABLE','FATIGUE','CONCENTRATION','SLEEP','HEART','BREATHING','OTHER_BODY','DEREAL','AVOIDANCE','PANIC']
rd = lambda f: {r['sample_id']: r for r in csv.DictReader(open(f, encoding='utf-8-sig'))}
A = rd('symptom_labels/annotator_A_labels_150.csv'); B = rd('annotator_B/symptoms_150_CB_annotator_B.csv'); P = rd(sys.argv[1])
T = rd('symptom_labels/Anxiety_symptoms_150_annotator_B.csv')
la = lambda r: {l for l in L[:-1] if r[l] == '1'} | ({'PANIC'} if r['panic_mentioned'] == '1' else set())
lb = lambda r: {x.strip().upper() for x in re.split(r'[;,]', r['labels']) if x.strip()} & set(L)
fp, fn, rows = collections.Counter(), collections.Counter(), []
for i in map(str, range(37, 151)):
    a, b = la(A[i]), lb(B[i]); p = {l for l in L if P[i].get(l, '') in ('1', '1.0')}
    for l in L:
        if l in a and l in b and l not in p: fn[l] += 1; rows.append([i, l, 'missed', A[i]['notes'], B[i]['notes'], T[i]['title'], T[i]['text'][:600]])
        if l not in a and l not in b and l in p: fp[l] += 1; rows.append([i, l, 'false alarm', A[i]['notes'], B[i]['notes'], T[i]['title'], T[i]['text'][:600]])
with open(sys.argv[2], 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f); w.writerow(['sample_id', 'label', 'error', 'A notes', 'B notes', 'title', 'text (first 600 chars)']); w.writerows(rows)
print('label            missed  false_alarms')
for l in L: print(f'{l:16s} {fn[l]:6d} {fp[l]:6d}')
print('total', sum(fn.values()), sum(fp.values()))
