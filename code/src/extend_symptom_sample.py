"""Add 50 new posts (rows 151-200) to the 150-post symptom sheet, stratified by onset stage.
Pool: symptom_labels/onset_posts_all.csv (already excludes gold, sheet-150, silver posts);
also excludes every post drawn for the train900 silver set. Seed 2028."""
import csv, random, sys
B = 'symptom_labels/'
pool = list(csv.DictReader(open(B + 'onset_posts_all.csv', encoding='utf-8-sig')))
excl = {r['post_id'] for r in csv.DictReader(open(B + 'silver/train900_key.csv', encoding='utf-8-sig'))}
excl |= {r['post_id'] for r in csv.DictReader(open(B + 'Anxiety_symptoms_150_key.csv', encoding='utf-8-sig'))}
pool = [r for r in pool if r['post_id'] not in excl and len(r['text'].split()) >= 30]
rng = random.Random(2028)
want = {'childhood': 17, 'adolescence': 17, 'adult': 16}
new = []
for st, n in want.items():
    cand = sorted([r for r in pool if r['onset_stage'].startswith(st)], key=lambda r: r['post_id'])
    print(st, len(cand)); new += rng.sample(cand, n)
rng.shuffle(new)
old = list(csv.DictReader(open(B + 'Anxiety_symptoms_150_annotator_B.csv', encoding='utf-8-sig')))
keep = ['sample_id', 'post_id', 'date', 'title', 'text', 'permalink']
out = [[r[k] for k in keep] for r in old]
key = list(csv.DictReader(open(B + 'Anxiety_symptoms_150_key.csv', encoding='utf-8-sig')))
for i, r in enumerate(new, 151):
    out.append([i, r['post_id'], r['date'], r['title'], r['text'], f"https://www.reddit.com/r/Anxiety/comments/{r['post_id']}/"])
    key.append({'sample_id': i, 'post_id': r['post_id'], 'onset_stage': r['onset_stage'], 'onset_age': r['onset_age'], 'current_age': r['current_age']})
for who in ('A', 'B'):
    with open(f'{B}Anxiety_symptoms_200_annotator_{who}.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(keep + ['labels', 'unsure', 'notes']); [w.writerow(o + ['', '', '']) for o in out]
with open(B + 'Anxiety_symptoms_200_key.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(key[0]), extrasaction='ignore'); w.writeheader(); w.writerows(key)
print('rows', len(out))
