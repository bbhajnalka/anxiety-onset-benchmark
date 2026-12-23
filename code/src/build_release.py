"""Build the public release folder (post IDs + labels, no post text) in release/anxiety-onset-benchmark/."""
import csv, os, re, shutil
csv.field_size_limit(10**8)
R = 'release/anxiety-onset-benchmark'
for d in ('onset', 'symptoms', 'silver', 'llm_labels', 'predictions', 'code'): os.makedirs(f'{R}/{d}', exist_ok=True)
rd = lambda f: list(csv.DictReader(open(f, encoding='utf-8-sig')))
def write(path, hdr, rows):
    with open(f'{R}/{path}', 'w', encoding='utf-8', newline='') as f: w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
L = ['WORRY','DREAD','RESTLESS_TENSE','IRRITABLE','FATIGUE','CONCENTRATION','SLEEP','HEART','BREATHING','OTHER_BODY','DEREAL','AVOIDANCE','PANIC']
# onset benchmark
key = {r['post_id']: r for r in rd('gold/Anxiety_gold_200_key.csv')}
A = {r['post_id']: r for r in rd('gold/Anxiety_gold_150_v2.csv')}
B = {r['post_id']: r for r in rd('annotator_B/onset_150_CB_annotator_B.csv')}
rows = []
for pid in sorted(set(A) & set(B), key=lambda p: int(B[p]['sample_id'])):
    k, a, b = key[pid], A[pid], B[pid]
    rows.append([pid, k['stratum'], k['stratum_pool_size'], k['stratum_weight'], a['gold_onset'], a['gold_stage'], a['gold_timing'],
                 b['onset_mentioned'], b['onset_stage'], b['onset_age'], b['onset_timing'], k['regex_onset_stage'] if k['regex_pattern'] else ''])
write('onset/onset_benchmark.csv', ['post_id','stratum','stratum_pool_size','stratum_weight','A_onset','A_stage','A_timing',
      'B_onset','B_stage','B_age','B_timing','regex_stage_at_sampling'], rows)
# symptom test set
key = {r['post_id']: r for r in rd('symptom_labels/Anxiety_symptoms_150_key.csv')}
SA = {r['post_id']: r for r in rd('symptom_labels/annotator_A_labels_150.csv')}
SB = {r['post_id']: r for r in rd('annotator_B/symptoms_150_CB_annotator_B.csv')}
la = lambda r: {l for l in L[:-1] if r[l] == '1'} | ({'PANIC'} if r['panic_mentioned'] == '1' else set())
lb = lambda r: {x.strip().upper() for x in re.split(r'[;,]', r['labels']) if x.strip()} & set(L)
rows = [[pid, int(SB[pid]['sample_id']) <= 36, key[pid]['onset_stage'], ';'.join(sorted(la(SA[pid]), key=L.index)), ';'.join(sorted(lb(SB[pid]), key=L.index))]
        for pid in sorted(SA, key=lambda p: int(SA[p]['sample_id']))]
write('symptoms/symptom_test_set.csv', ['post_id', 'used_in_development', 'onset_stage', 'A_labels', 'B_labels'], rows)
# silver labels
P = rd('symptom_labels/silver/silver765_posts.csv'); S = {r['sample_id']: r for r in rd('symptom_labels/silver/silver765_labels.csv')}
rows = [[p['post_id'], ';'.join(l for l in L if S[p['sample_id']].get(l) == '1')] for p in P]
write('silver/llm_silver_labels_765.csv', ['post_id', 'labels'], rows)
# in-chat LLM labels for all 8,416 clear-stage onset posts (labels only; evidence quotes left out because they copy post text)
C = rd('symptom_labels/llm_full/claude_all_labels.csv')
rows = [[r['post_id'], r['sample_id'], int(r['sample_id']) <= 2992, r['onset_stage'], ';'.join(l for l in L if r[l] == '1')] for r in C]
write('llm_labels/llm_labels_8416.csv', ['post_id', 'labelling_order', 'in_time_matched_subset', 'onset_stage', 'labels'], rows)
# predictions for the analysis set
for name, f in [('roberta_windowed', 'symptom_labels/onset_posts_all_pred_chunks.csv'), ('keyword', 'symptom_labels/onset_posts_all_kw_pred.csv')]:
    rows = [[r['post_id'], r['onset_stage'], r['onset_age'], ';'.join(l for l in L if r.get(l) == '1')] for r in rd(f)]
    write(f'predictions/analysis_set_{name}.csv', ['post_id', 'onset_stage', 'onset_age', 'labels'], rows)
for s in ['onset_regex_scan_v4.py','predict_symptoms.py','symptom_keyword_baseline.py','train_roberta_symptoms.py','analyse_symptoms_by_stage.py',
          'analyse_age_boundaries.py','mask_onset_sentences.py','compare_masking.py','interannotator_agreement.py','score_models_vs_annotators.py','rehydrate_posts.py','claude_all_analysis.py']:
    if os.path.exists('scripts/' + s): shutil.copy('scripts/' + s, f'{R}/code/')
print('done')
