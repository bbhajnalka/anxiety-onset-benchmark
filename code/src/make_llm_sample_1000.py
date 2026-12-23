"""Stratified sample for in-chat LLM labelling: 334 childhood, 333 adolescence, 333 adult from the 8,416 analysis posts (seed 2029)."""
import csv, random
csv.field_size_limit(10**8)
rows = list(csv.DictReader(open('symptom_labels/onset_posts_all.csv', encoding='utf-8-sig')))
rng = random.Random(2029); out = []
for st, n in [('childhood (<13)', 334), ('adolescence (13-19)', 333), ('adult (20+)', 333)]:
    out += rng.sample(sorted([r for r in rows if r['onset_stage'] == st], key=lambda r: r['post_id']), n)
rng.shuffle(out)
with open('symptom_labels/llm_full/sample1000_posts.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['sample_id'] + list(rows[0])); w.writeheader()
    for i, r in enumerate(out, 1): w.writerow({'sample_id': i, **r})
print(len(out))
