"""One xlsx to settle annotator A/B disagreements.
Sheet 1 'Symptoms': one row per disputed label (one annotator said yes, the other no). Fill 'final' with yes/no.
Sheet 2 'Onset': one row per disputed post. Fill final_onset (yes/no) and final_stage.
Output: annotator_B/adjudication_sheet.xlsx"""
import csv, re
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
L = ['WORRY','DREAD','RESTLESS_TENSE','IRRITABLE','FATIGUE','CONCENTRATION','SLEEP','HEART','BREATHING','OTHER_BODY','DEREAL','AVOIDANCE','PANIC']
rd = lambda f: list(csv.DictReader(open(f, encoding='utf-8-sig')))
posts = {r['post_id']: r for r in rd('symptom_labels/Anxiety_symptoms_150_annotator_B.csv')}
A = {r['post_id']: r for r in rd('symptom_labels/annotator_A_labels_150.csv')}
B = {r['post_id']: r for r in rd('annotator_B/symptoms_150_CB_annotator_B.csv')}
la = lambda r: {l for l in L[:-1] if r[l] == '1'} | ({'PANIC'} if r['panic_mentioned'] == '1' else set())
lb = lambda r: {x.strip().upper() for x in re.split(r'[;,]', r['labels']) if x.strip()} & set(L)
wb = Workbook(); ws = wb.active; ws.title = 'Symptoms'
hdr = ['sample_id','post_id','title','text','agreed labels','disputed label','said yes','final (yes/no)','A notes','B notes']
ws.append(hdr); n = 0
for pid, p in sorted(posts.items(), key=lambda x: int(x[1]['sample_id'])):
    a, b = la(A[pid]), lb(B[pid])
    for l in sorted(a ^ b, key=L.index):
        ws.append([int(p['sample_id']), pid, p['title'], p['text'][:32000], ', '.join(sorted(a & b, key=L.index)) or '-', l,
                   'A (you)' if l in a else 'B (colleague)', '', A[pid]['notes'], B[pid]['notes']]); n += 1
ws2 = wb.create_sheet('Onset')
go = {r['post_id']: r for r in rd('gold/Anxiety_gold_200_to_label.csv')}
ws2.append(['sample_id','post_id','title','text','A onset','A stage','A evidence','B onset','B stage','B evidence','B notes','final_onset (yes/no)','final_stage'])
m = 0
for r in rd('annotator_B/onset_disagreements.csv'):
    p = go[r['post_id']]
    ws2.append([int(r['sample_id']), r['post_id'], p['title'], p['text'][:32000], r['A_onset'], r['A_stage'], r['A_evidence'], r['B_onset'], r['B_stage'], r['B_evidence'], r['B_notes'], '', '']); m += 1
ws3 = wb.create_sheet('How to fill')
for line in ['Symptoms: each row is one label that only one of you gave. Read the post and write yes (keep the label) or no in "final".',
             'Labels you both gave are already accepted (column "agreed labels").',
             'Onset: write yes/no in final_onset and, if yes, the stage: childhood, adolescence, adult, early_unclear or unknown.',
             'Rule reminder: onset = when the anxiety FIRST began; phobias, triggers and diagnosis dates do not count.']:
    ws3.append([line])
ws3.column_dimensions['A'].width = 120
yellow = PatternFill('solid', fgColor='FFF2CC')
for s, widths, fill_cols in [(ws, [8,10,30,80,22,18,14,14,30,30], [8]), (ws2, [8,10,30,80,8,14,30,8,14,30,30,14,14], [12,13])]:
    for i, w in enumerate(widths, 1): s.column_dimensions[chr(64+i)].width = w
    for c in s[1]: c.font = Font(bold=True)
    for row in s.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical='top')
        for col in fill_cols: row[col-1].fill = yellow
    s.freeze_panes = 'A2'
    for row in s.iter_rows(min_row=2): s.row_dimensions[row[0].row].height = 120
wb.save('annotator_B/adjudication_sheet.xlsx'); print('symptom rows', n, 'onset rows', m)
