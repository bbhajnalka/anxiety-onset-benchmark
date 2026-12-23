"""Inter-annotator agreement: annotator A vs annotator B (colleague).
Onset: gold/Anxiety_gold_150_clean.csv (A original) and gold/Anxiety_gold_150_v2.csv (A + first-onset rule) vs annotator_B/onset_150_CB_annotator_B.csv.
Symptoms: symptom_labels/annotator_A_labels_150.csv (A original; PANIC = panic_mentioned) vs annotator_B/symptoms_150_CB_annotator_B.csv.
Writes annotator_B/agreement_report.md and annotator_B/onset_disagreements.csv / symptom_disagreements.csv."""
import csv, re, collections
rd = lambda f: list(csv.DictReader(open(f, encoding='utf-8-sig')))
def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float('nan'), po
out = ['# Inter-annotator agreement (annotator A vs annotator B)\n']
B = {r['post_id']: r for r in rd('annotator_B/onset_150_CB_annotator_B.csv')}
dis = []
for name, f in [('A original', 'gold/Anxiety_gold_150_clean.csv'), ('A + first-onset rule (gold v2)', 'gold/Anxiety_gold_150_v2.csv')]:
    A = {r['post_id']: r for r in rd(f)}
    ids = [i for i in A if i in B]
    a = [A[i]['gold_onset'].strip().lower() for i in ids]; b = [B[i]['onset_mentioned'].strip().lower() for i in ids]
    k, po = kappa(a, b)
    both = [i for i in ids if A[i]['gold_onset'].lower() == 'yes' and B[i]['onset_mentioned'].lower() == 'yes']
    sa = [A[i]['gold_stage'].strip() or 'blank' for i in both]; sb = [B[i]['onset_stage'].strip() or 'blank' for i in both]
    ks, pos = kappa(sa, sb)
    out += [f'## Onset vs {name}\n', f'- Posts compared: {len(ids)}',
            f'- Onset mentioned yes/no: agreement {po:.0%}, Cohen kappa {k:.2f} (A yes {a.count("yes")}, B yes {b.count("yes")})',
            f'- Stage, on the {len(both)} posts both marked yes: agreement {pos:.0%}, kappa {ks:.2f}',
            f'- Stage pairs (A -> B): ' + ', '.join(f'{x}->{y}: {c}' for (x, y), c in collections.Counter(zip(sa, sb)).most_common()), '']
    if 'v2' in f:
        for i in ids:
            sa_, sb_ = A[i]['gold_stage'].strip(), B[i]['onset_stage'].strip()
            if A[i]['gold_onset'].lower() != B[i]['onset_mentioned'].lower() or (A[i]['gold_onset'].lower() == 'yes' and sa_ != sb_):
                dis.append({'sample_id': B[i]['sample_id'], 'post_id': i, 'A_onset': A[i]['gold_onset'], 'A_stage': sa_, 'B_onset': B[i]['onset_mentioned'], 'B_stage': sb_,
                            'A_evidence': A[i].get('annotator_A_evidence',''), 'B_evidence': B[i]['evidence'], 'B_notes': B[i]['notes'], 'relabel_note': A[i].get('relabel_note', '')})
with open('annotator_B/onset_disagreements.csv', 'w', encoding='utf-8-sig', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(dis[0])); w.writeheader(); w.writerows(dis)
L = ['WORRY', 'DREAD', 'RESTLESS_TENSE', 'IRRITABLE', 'FATIGUE', 'CONCENTRATION', 'SLEEP', 'HEART', 'BREATHING', 'OTHER_BODY', 'DEREAL', 'AVOIDANCE', 'PANIC']
def labs_b(r): return {x.strip().upper() for x in re.split(r'[;,]', r['labels']) if x.strip()} & set(L)
def labs_a(r): return {l for l in L[:-1] if r[l].strip() == '1'} | ({'PANIC'} if r['panic_mentioned'].strip() == '1' else set())
SB = {r['post_id']: r for r in rd('annotator_B/symptoms_150_CB_annotator_B.csv')}
SA = {r['post_id']: r for r in rd('symptom_labels/annotator_A_labels_150.csv')}
ids = [i for i in SA if i in SB]
out += [f'## Symptoms ({len(ids)} posts both labelled)\n', '| Label | A positives | B positives | Agreement | Kappa |', '|---|---|---|---|---|']
tp = fa = fb = 0; ks = []; sdis = []
for l in L:
    a = [int(l in labs_a(SA[i])) for i in ids]; b = [int(l in labs_b(SB[i])) for i in ids]
    k, po = kappa(a, b); ks.append(k) if sum(a) + sum(b) else None
    tp += sum(x and y for x, y in zip(a, b)); fa += sum(x and not y for x, y in zip(a, b)); fb += sum(y and not x for x, y in zip(a, b))
    out.append(f'| {l} | {sum(a)} | {sum(b)} | {po:.0%} | {k:.2f} |' if k == k else f'| {l} | {sum(a)} | {sum(b)} | {po:.0%} | n/a |')
for i in ids:
    a, b = labs_a(SA[i]), labs_b(SB[i])
    if a != b: sdis.append({'sample_id': SB[i]['sample_id'], 'post_id': i, 'A_labels': ', '.join(sorted(a)) or 'NONE', 'B_labels': ', '.join(sorted(b)) or 'NONE', 'only_A': ', '.join(sorted(a - b)), 'only_B': ', '.join(sorted(b - a)), 'B_notes': SB[i]['notes']})
with open('annotator_B/symptom_disagreements.csv', 'w', encoding='utf-8-sig', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(sdis[0])); w.writeheader(); w.writerows(sdis)
valid = [k for k in ks if k == k]
out += ['', f'- Pairwise micro F1 (A as reference): {2*tp/(2*tp+fa+fb):.2f}; labels both gave {tp}, only A {fa}, only B {fb}',
        f'- Mean kappa over labels: {sum(valid)/len(valid):.2f}',
        f'- Exact same label set on {len(ids)-len(sdis)} of {len(ids)} posts', '',
        '- Kappa is unstable for labels with very few positives; agreement on frequent labels is the more reliable figure.']
open('annotator_B/agreement_report.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
