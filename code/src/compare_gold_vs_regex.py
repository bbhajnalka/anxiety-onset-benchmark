import csv, sys, re, collections
lab = {r['sample_id']: r for r in csv.DictReader(open(sys.argv[1], encoding='utf-8-sig'))}
key = {r['sample_id']: r for r in csv.DictReader(open(sys.argv[2], encoding='utf-8-sig'))}
LAST = 152; SKIP = {'104', '141'}   # annotator A stopped at 152; 104 = "??", 141 = "too long to read"
FORCE_YES = {'1', '135', '137'}     # trigger flagged / childhood written in the onset column
FORCE_NO = {'26', '31', '111'}      # notes say onset can't be determined
def age_stage(n): return 'childhood' if n < 13 else 'adolescence' if n < 20 else 'adult'
def gold(r):
    sid = r['sample_id']; ev = (r['evidence'] + ' ' + r['notes'] + ' ' + r['onset_mentioned']).lower()
    yes = (r['onset_mentioned'].strip().lower() == 'yes' or sid in FORCE_YES) and sid not in FORCE_NO
    if not yes: return dict(yes=False, stage='', timing='', trigger='')
    stage = 'unknown'; timing = ''
    if re.search(r"whole|entire|all my life|as long as|can remember|always|most of my life|ehole|enitre|lfie|entir", ev): stage = 'early_unclear'
    if re.search(r"child|kid|little|young|elementary|school so childhood", ev) and not re.search(r"middle|high|gih", ev): stage = 'childhood'
    if re.search(r"teen|high school|gih school|middle s", ev): stage = 'adolescence'
    m = re.search(r"(?:since i was|at|when i was|since)?\s*\b(\d{1,2})\b(?! ?(?:months?|monyhs|motnhs|years?|yeras|weeks?|m\b))", ev)
    if r['onset_age'].strip().lower() == 'yes' and m: stage = age_stage(int(m.group(1)))
    if r['onset_timing'].strip().lower() == 'yes' and stage in ('unknown',):
        if re.search(r"week|month|monyh|motnh|yesterday|past year|december|\b\d ?m\b|6m", ev): timing = 'recent'
        elif re.search(r"year|yera|2015|\d+ years?", ev): timing = 'earlier'
    if sid == '2': stage = 'early_unclear'   # stage flagged, evidence blank; text says 'as long as I remember'
    trig = r['evidence'] if r['onset_trigger'].strip().lower() == 'yes' else ''
    return dict(yes=True, stage=stage, timing=timing, trigger=trig)
RX = {'childhood (<13)': 'childhood', 'adolescence (13-19)': 'adolescence', 'adult (20+)': 'adult',
      'early, unspecified': 'early_unclear', 'onset mentioned, stage unclear': 'unknown'}
rows = []
for sid in map(str, range(1, LAST + 1)):
    if sid in SKIP: continue
    g = gold(lab[sid]); k = key[sid]
    rows.append(dict(sid=sid, stratum=k['stratum'], pool=int(k['stratum_pool_size']), g=g,
                     rx_yes=k['stratum'] == 'regex_match', rx_stage=RX.get(k['regex_onset_stage'], ''),
                     rx_pat=k['regex_pattern'], rx_txt=k['regex_matched_text'], ev=lab[sid]['evidence'], title=lab[sid]['title']))
print("labelled rows used:", len(rows))
by = collections.defaultdict(list)
for x in rows: by[x['stratum']].append(x)
est = {}
for s, xs in by.items():
    p = sum(x['g']['yes'] for x in xs); est[s] = p / len(xs) * xs[0]['pool']
    print(f"{s:16s} n={len(xs):3d} gold yes={p:3d} ({100*p/len(xs):.0f}%)  pool={xs[0]['pool']:,}  est. onset posts={est[s]:,.0f}")
prec = sum(x['g']['yes'] for x in by['regex_match']) / len(by['regex_match'])
rec = est['regex_match'] / sum(est.values())
print(f"precision {prec:.2f}   weighted recall {rec:.2f}   est. onset posts in corpus {sum(est.values()):,.0f}")
both = [x for x in by['regex_match'] if x['g']['yes']]
agree = sum(x['rx_stage'] == x['g']['stage'] for x in both)
print(f"stage agreement on {len(both)} true matches: {agree} ({100*agree/len(both):.0f}%)")
print(collections.Counter((x['rx_stage'], x['g']['stage']) for x in both if x['rx_stage'] != x['g']['stage']).most_common())
print("\nGOLD stage counts (all yes):", collections.Counter(x['g']['stage'] for x in rows if x['g']['yes']))
print("gold timing:", collections.Counter(x['g']['timing'] for x in rows if x['g']['yes'] and x['g']['timing']))
print("\n== FALSE POSITIVES"); [print(x['sid'], x['rx_pat'], '|', x['rx_txt'][:90]) for x in by['regex_match'] if not x['g']['yes']]
print("\n== MISSES (gold yes, no regex)"); [print(x['sid'], x['stratum'], x['g']['stage'], x['g']['timing'], '|', x['ev'][:60], '|', x['title'][:60]) for x in rows if x['g']['yes'] and not x['rx_yes']]
print("\n== STAGE DISAGREEMENTS"); [print(x['sid'], x['rx_stage'], '->', x['g']['stage'], '|', x['rx_txt'][:70], '|', x['ev'][:50]) for x in both if x['rx_stage'] != x['g']['stage']]

print("\n== Lifetime-onset view (gold stage is childhood/adolescence/adult/early_unclear)")
LT = {'childhood','adolescence','adult','early_unclear'}
est2 = {}
for s_, xs in by.items():
    p = sum(x['g']['yes'] and x['g']['stage'] in LT for x in xs); est2[s_] = p/len(xs)*xs[0]['pool']
    print(s_, p, len(xs))
print(f"weighted recall (lifetime onset) {est2['regex_match']/sum(est2.values()):.2f}")
with open('gold/Anxiety_gold_150_clean.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f); w.writerow(['sample_id','post_id','stratum','gold_onset','gold_stage','gold_timing','gold_trigger','annotator_A_evidence','regex_pattern','regex_matched_text','regex_stage'])
    for x in rows:
        g=x['g']; w.writerow([x['sid'],key[x['sid']]['post_id'],x['stratum'],'yes' if g['yes'] else 'no',g['stage'],g['timing'],g['trigger'],x['ev'],x['rx_pat'],x['rx_txt'],x['rx_stage']])
