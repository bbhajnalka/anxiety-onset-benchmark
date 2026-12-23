"""Score the keyword baseline and RoBERTa (run 4) against annotator A and B on posts 37-150
(posts 1-36 are left out: the keyword lexicon and the agreed set were built from them)."""
import csv, re
L = ['WORRY','DREAD','RESTLESS_TENSE','IRRITABLE','FATIGUE','CONCENTRATION','SLEEP','HEART','BREATHING','OTHER_BODY','DEREAL','AVOIDANCE','PANIC']
rd = lambda f: {r['sample_id']: r for r in csv.DictReader(open(f, encoding='utf-8-sig'))}
A = rd('symptom_labels/annotator_A_labels_150.csv'); B = rd('annotator_B/symptoms_150_CB_annotator_B.csv')
gA = {i: {l for l in L[:-1] if r[l] == '1'} | ({'PANIC'} if r['panic_mentioned'] == '1' else set()) for i, r in A.items()}
gB = {i: {x.strip().upper() for x in re.split(r'[;,]', r['labels']) if x.strip()} & set(L) for i, r in B.items()}
ids = [str(i) for i in range(37, 151)]
def sc(gold, pred):
    tp=fp=fn=0; f1s=[]
    for l in L:
        t=sum(l in gold[i] and l in pred[i] for i in ids); p=sum(l in pred[i] for i in ids); g=sum(l in gold[i] for i in ids)
        tp+=t; fp+=p-t; fn+=g-t
        if g: f1s.append(2*t/(p+g))
    return 2*tp/(2*tp+fp+fn), sum(f1s)/len(f1s)
out=['| System | micro F1 vs A | macro F1 vs A | micro F1 vs B | macro F1 vs B |','|---|---|---|---|---|']
systems = {'Annotator B (as a system)': gB, 'Annotator A (as a system)': gA}
for name, f in [('Keyword baseline','symptom_labels/baseline_keyword_pred_150.csv'),('RoBERTa (run 4)','symptom_labels/roberta765pl_pred_150.csv'),('RoBERTa, chunked long posts','symptom_labels/roberta_chunks_pred_150.csv')]:
    P = rd(f); systems[name] = {i: {l for l in L if P[i].get(l,'') in ('1','1.0')} for i in P}
for name, pred in systems.items():
    ma, Ma = sc(gA, pred); mb, Mb = sc(gB, pred)
    out.append(f'| {name} | {ma:.2f} | {Ma:.2f} | {mb:.2f} | {Mb:.2f} |')
txt='\n## Models vs each annotator (posts 37-150, n=114)\n\n'+'\n'.join(out)+'\n'
print(txt); open('annotator_B/agreement_report.md','a').write(txt)
