import csv, collections, sys
P='gold/Anxiety_gold_150_clean.csv'
c=list(csv.DictReader(open(P,encoding='utf-8-sig')))
# annotator A's rule (2026-12-17): onset = when the anxiety FIRST began; current episodes and triggers are not onset.
KEEP = {'38':('adolescence','recent'),
        '39':('unknown','recent'),
        '43':('unknown','earlier'),
        '52':('unknown','recent'),
        '66':('unknown','recent'),
        '87':('adolescence','earlier'),
        '101':('unknown','recent'),
        '136':('unknown','recent'),
        '152':('unknown','earlier')}  # sample_id: (stage, timing)
for x in c:
    x['annotator_A_onset']=x['gold_onset']; x['relabel_note']=''
    if x['gold_onset']=='yes' and x['gold_stage']=='unknown':
        if x['sample_id'] in KEEP:
            st,tm=KEEP[x['sample_id']]; x['gold_stage']=st; x['gold_timing']=tm; x['relabel_note']='kept: first onset'
        else:
            x['gold_onset']='no'; x['gold_stage']=''; x['gold_timing']=''; x['relabel_note']='set to no: episode, trigger, diagnosis date or someone else'
f=list(c[0].keys())
with open('gold/Anxiety_gold_150_v2.csv','w',encoding='utf-8-sig',newline='') as o:
    w=csv.DictWriter(o,f); w.writeheader(); w.writerows(c)
key={r['sample_id']:r for r in csv.DictReader(open('gold/Anxiety_gold_200_key.csv',encoding='utf-8-sig'))}
by=collections.defaultdict(list)
for x in c: by[x['stratum']].append(x)
est={}
for s,xs in by.items():
    p=sum(x['gold_onset']=='yes' for x in xs); pool=int(key[xs[0]['sample_id']]['stratum_pool_size']); est[s]=p/len(xs)*pool
    print(s,len(xs),p,f"{100*p/len(xs):.0f}%", f"est {est[s]:,.0f}")
rm=by['regex_match']; tp=[x for x in rm if x['gold_onset']=='yes']
print(f"precision {len(tp)/len(rm):.2f}  recall {est['regex_match']/sum(est.values()):.2f}  stage agree {sum(x['regex_stage']==x['gold_stage'] for x in tp)}/{len(tp)}")
print("gold stages:", collections.Counter(x['gold_stage'] for x in c if x['gold_onset']=='yes'))
print("relabelled to no:", sum(x['relabel_note'].startswith('set') for x in c))
for x in c:
    if x['gold_onset']=='yes' and x['stratum']!='regex_match': print('MISS',x['sample_id'],x['gold_stage'],x['gold_timing'],x['annotator_A_evidence'][:50])
