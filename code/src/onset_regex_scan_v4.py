"""Estimate self-reported anxiety onset in r/Anxiety submissions (v4).

v4 changes (after annotator A's 150 gold labels; onset = when anxiety FIRST began, phobias excluded):
- Fear/phobia words no longer count as anxiety words; sentences about a phobia are skipped.
- event/recent/earlier onset need a "new" cue (first time, never had, developed, suddenly, started having ...).
- started_stage needs an anxiety word near the verb.
- New: stage_mention ("anxiety in high school", "panic attacks at 16") and "I've always been anxious".

v3 changes (after annotator A's hand check of 100 rows):
- Time-based onset ("N days/weeks/months/years ago", "since 2010", "since last
  year") is split in two: recent_onset (within the last 12 months / 1 year) and
  earlier_onset (more than a year ago). "since YEAR" uses the post's own year
  to work out how long ago it was.
- These families are skipped when the sentence is about medication, or when
  the matched text is about a diagnosis rather than onset.

Usage:
  python3 onset_regex_scan_v2.py Anxiety_submissions.zst --sample-csv sample.csv --n 100

Changes from v1:
- Matching works per sentence, and the sentence itself must mention anxiety
  (anxiety, panic, worry, OCD, phobia, fear, nervous ...), not just text nearby.
- Age patterns need an onset word (since / started / began / first ... when I was N);
  bare "at N" is gone (it caught times like "at 9am").
- "since ..." is dropped when it is about therapy, medication, a job, a
  relationship, smoking, knowing someone, and similar.
- New families: recent onset ("started 3 months ago", "since last year",
  "since 2020") and life events ("after giving birth", "since covid").
- The poster's current age ("I'm 23", "(23F)", "24M") is extracted and used
  to reject impossible onset ages and to place recent/event onsets in a stage.
"""
import sys, io, json, re, csv, random, argparse, collections, datetime
import zstandard

NUMW = dict(one=1,two=2,three=3,four=4,five=5,six=6,seven=7,eight=8,nine=9,ten=10,
            eleven=11,twelve=12,thirteen=13,fourteen=14,fifteen=15,sixteen=16,
            seventeen=17,eighteen=18,nineteen=19,twenty=20)
NUM = r"(\d{1,2}|" + "|".join(NUMW) + r")(?! (?:point|time|day|night|of|another))"
APPROX = r"(?:about |around |like |maybe |roughly |approximately )?"
def to_int(s):
    s = s.lower()
    return int(s) if s.isdigit() else NUMW.get(s)

ANX = re.compile(r"anxi|panic|worr|nervous|\bocd\b|\bgad\b|"
                 r"intrusive thoughts|derealiz|depersonaliz|hypochondri|health anxiety|overthink", re.I)

STAGE = (r"(early childhood|childhood|birth|i was born|"
         r"i was (?:a |very |really |quite |pretty )?(?:little|young|younger|small|tiny|kid|child|toddler|baby|teen|teenager)|"
         r"(?:a |very |really )?(?:young age|early age)|"
         r"(?:a |little )?(?:kid|child|teen|teenager)|"
         r"(?:elementary|primary|grade|middle|junior high|high|secondary) school|"
         r"(?:freshman|sophomore|junior|senior) year|"
         r"puberty|college|uni(?:versity)?|grad school|"
         r"my (?:early |mid |late |mid-|early-|late-)?(?:teens|20s|twenties|30s|thirties|40s|forties))")

ONSET_VERB = (r"(?:start(?:ed|s)?|began|begun|develop(?:ed)?|kicked in|came on|showed up|appeared|"
              r"first (?:got|had|noticed|experienced|felt|started)|got (?:my )?(?:anxiety|panic)|onset)")

EXCL_BEFORE = re.compile(
    r"(therap|counsel|psychiatr|medicat|\bmeds?\b|pills?|ssri|sertraline|zoloft|prozac|lexapro|"
    r"escitalopram|fluoxetine|xanax|klonopin|wellbutrin|effexor|buspar|\bon \w+$|prescribed|"
    r"\bjob|worked|working|\bknown|\bknew|friends?|dat(?:ed|ing)|together|married|boyfriend|girlfriend|"
    r"smok|vap|drink|weed|glasses|contacts|lived|living|moved|haven'?t (?:seen|been|had|done|flown)|"
    r"first time|diet|weigh|exercis|play(?:ed|ing)?|bull(?:ied|y)|abus)[^.!?]{0,40}$", re.I)

P = collections.OrderedDict([
 ("since_age", re.compile(r"\bsince (?:i was|i was " + APPROX.strip() + r"|age|the age of|around age|about age)\s+" + APPROX + NUM + r"\b(?! ?(?:am|pm|mg|%|:))", re.I)),
 ("since_stage", re.compile(r"\bsince " + STAGE + r"\b", re.I)),
 ("started_age", re.compile(r"\b" + ONSET_VERB + r"\b[^.!?\n]{0,60}?\b(?:when i was|at age|at the age of|around age|at around|age)\s+" + APPROX + NUM + r"\b(?! ?(?:am|pm|mg|%|:|th|st|nd|rd))", re.I)),
 ("started_stage", re.compile(r"\b" + ONSET_VERB + r"\b[^.!?\n]{0,60}?\b(?:in|during|when i was in|when i was|when i started|in my|at)\s+" + STAGE + r"\b", re.I)),
 ("first_attack_age", re.compile(r"\bfirst (?:ever )?(?:real )?(?:panic|anxiety) attack\b[^.!?\n]{0,60}?\b(?:when i was|at age|at the age of|at|age)\s+" + APPROX + NUM + r"\b(?! ?(?:am|pm|mg|%|:|th|st|nd|rd))", re.I)),
 ("years_old_when", re.compile(r"\b" + NUM + r" ?(?:years? old|yrs? old|y/?o)\b,? when (?:it|this|my anxiety|the anxiety|the panic|i (?:had|got|started|first|began))", re.I)),
 ("recent_onset", re.compile(
    r"\b(?:" + ONSET_VERB + r"|(?:have|has|i'?ve|been) (?:had|having|dealt with|dealing with|struggled with|struggling with|suffered from|suffering from))\b[^.!?\n]{0,60}?"
    r"(?:\b(\d{1,2}|a|one|two|three|four|five|six|a few|a couple(?: of)?|several|few) (day|week|month|year)s? ago\b"
    r"|\bsince (?:last (?:week|month|year|summer|winter|spring|fall|autumn)|(?:january|february|march|april|may|june|july|august|september|october|november|december)\b|(?:19|20)\d\d\b))", re.I)),
 ("event_onset", re.compile(
    r"\b(?:since|after|following|ever since|started after|began after|started when|began when)\s+(?:i |my |the |a |having |giving |getting )?[^.!?\n]{0,25}?"
    r"(gave birth|giving birth|had my (?:baby|son|daughter|first child|kid)|having my (?:baby|son|daughter)|pregnan|postpartum|"
    r"covid|the pandemic|lockdown|quarantine|bad trip|edible|smoking weed|took (?:acid|lsd|shrooms|mdma)|"
    r"(?:dad|mom|mum|father|mother|brother|sister|grandma|grandpa|grandmother|grandfather|husband|wife|partner|friend)(?:'s)? (?:died|death|passed|passing|suicide)|"
    r"break ?up|broke up|divorce|car (?:accident|crash)|surgery|got sick|concussion|miscarriage|lost my job|got fired)", re.I)),
 ("stage_mention", re.compile(r"\b(?:anxi\w*|panic(?: attacks?)?|ocd|gad)\b[^.!?\n]{0,40}?\b(?:in|during|back in|at)\s+" + STAGE + r"\b", re.I)),
 ("age_mention", re.compile(r"\b(?:anxi\w*|panic(?: attacks?)?|ocd|gad)\b[^.!?\n]{0,40}?\bat (?:age |the age of )?" + NUM + r"\b(?! ?(?:am|pm|mg|%|:|th|st|nd|rd|times?|percent|bpm|minutes?|hours?))", re.I)),
 ("whole_life", re.compile(r"\bi(?:'ve| have|ve)? always (?:been|had|struggled|suffered|dealt)\b(?=[^.!?\n]{0,40}(?:anxi|nervous|worr|panic))|\b(?:my (?:whole|entire) life|all my life|as long as i (?:can )?remember|since i can remember|since birth|since i was born|as a (?:child|kid|little (?:kid|girl|boy)))\b", re.I)),
])
MED = re.compile(r"\d+ ?mg|alprazolam|risperidone|benzo|taper|medicat|\bmeds?\b|pills?|ssri|snri|sertraline|zoloft|prozac|lexapro|escitalopram|fluoxetine|duloxetine|cymbalta|xanax|klonopin|wellbutrin|effexor|buspar|propranolol|hydroxyzine|therap|counsel|dose|dosage|taking", re.I)
NOT_SELF = re.compile(r"\b(?:my|her|his) (?:dad|mom|mum|father|mother|wife|husband|partner|boyfriend|girlfriend|son|daughter|friend|sister|brother)\b[^.!?]{0,30}(?:has|had|have|is|was|been|suffer|struggl)", re.I)
WL_VERB = re.compile(r"\b(?:had|have|has|'ve|ve|been|struggl\w*|suffer\w*|dealt|dealing|diagnosed|always|lived with|living with|battl\w*|fight\w*|fought)\b", re.I)
WL_BAD_BEFORE = re.compile(r"(?:\bin|\bof|rest of|worst|best|ruin\w*|destroy\w*|tak\w+ over|control\w*|affect\w*|consum\w*)\s+(?:\w+\s+){0,2}$", re.I)
AGE_FAM = {"since_age", "started_age", "first_attack_age", "years_old_when", "age_mention"}
STAGE_FAM = {"since_stage", "started_stage", "stage_mention"}

CUR_AGE = [
 re.compile(r"\b(?:i'?m|i am|im)\s+(?:a\s+)?(\d{2})\b(?:\s*(?:y/?o|yo|years?|yrs?|[mf]\b|male|female|guy|girl|man|woman|now)|[\s,.)!])", re.I),
 re.compile(r"[\(\[]\s*(\d{2})\s*[/,]?\s*[mfMF]\s*[\)\]]"),
 re.compile(r"[\(\[]\s*[mfMF]\s*[/,]?\s*(\d{2})\s*[\)\]]"),
 re.compile(r"\b(\d{2})\s?(?:[mf]|yo|y/o)\b", re.I),
 re.compile(r"\b(\d{2}) (?:years?|yrs?) old\b(?! when)", re.I),
]
def current_age(text):
    for rx in CUR_AGE:
        m = rx.search(text)
        if m:
            n = int(m.group(1))
            if 12 <= n <= 80: return n
    return None

def stage_of_age(n):
    if n < 13: return "childhood (<13)"
    if n < 20: return "adolescence (13-19)"
    return "adult (20+)"
def stage_of_text(s):
    s = s.lower()
    if re.search(r"teen|puberty|high school|middle school|junior high|secondary|freshman|sophomore|junior year|senior year", s): return "adolescence (13-19)"
    if re.search(r"child|kid|little|young|small|tiny|toddler|baby|born|birth|elementary|grade school|primary|early age", s): return "childhood (<13)"
    if re.search(r"college|uni|grad school|20s|twenties|30s|thirties|40s|forties", s): return "adult (20+)"
    return None
RANK = {"childhood (<13)": 0, "adolescence (13-19)": 1, "adult (20+)": 2}

PHOBIA = re.compile(r"phobi|fear of (?!anxiety|panic)|afraid of|scared of", re.I)
NEW = re.compile(r"first time|never (?:had|experienced|felt|been|struggled|dealt)|develop|out of nowhere|suddenly|randomly|"
                 r"(?:start|began|begin)\w* (?:having|to have|getting|to get|feeling|to feel|experiencing|to experience|suffering|to suffer|struggling)|"
                 r"(?:it|this) all (?:start|began)|didn'?t (?:have|used? to)|used to be (?:fine|normal|calm|happy)|before (?:that|this|then) i (?:was|had|never)|"
                 r"(?:have|'ve|has) been (?:having|suffering|struggling|dealing)|after \d+ (?:years?|months?) of", re.I)
SENT = re.compile(r"[^.!?\n]+[.!?]*")

def analyse(title, body, post_year=None):
    text = title + ". " + body
    cur = current_age(text)
    hits = []  # (family, match_text, sentence, onset_age, stage)
    for sm in SENT.finditer(text):
        sent = sm.group(0)
        if len(sent) < 8 or not ANX.search(sent): continue
        if NOT_SELF.search(sent): continue
        if PHOBIA.search(sent): continue
        for fam, rx in P.items():
            for m in rx.finditer(sent):
                before = sent[:m.start()] + sent[m.start():m.start()+6]
                if fam in ("since_age", "since_stage") and EXCL_BEFORE.search(sent[:m.start()]):
                    continue
                if fam in ("started_age", "started_stage") and MED.search(m.group(0)):
                    continue
                if fam == "recent_onset" and (MED.search(sent) or re.search(r"diagnos", m.group(0), re.I) or not NEW.search(sent)):
                    continue
                if fam == "event_onset" and (MED.search(sent) or not NEW.search(sent)):
                    continue
                if fam == "started_stage" and not ANX.search(sent[max(0, m.start()-50):m.end()]):
                    continue
                if fam == "whole_life":
                    pre = sent[:m.start()]
                    always = re.match(r"i(?:'ve| have|ve)? always", m.group(0), re.I)
                    if not always and (not WL_VERB.search(pre + " " + sent[m.end():m.end()+40]) or WL_BAD_BEFORE.search(pre)):
                        continue
                age = stage = None
                if fam in AGE_FAM:
                    age = to_int(m.group(1))
                    if age is None or not (1 <= age <= 70): continue
                    if cur is not None and age > cur: continue
                    stage = stage_of_age(age)
                elif fam in STAGE_FAM:
                    stage = stage_of_text(m.group(1))
                elif fam == "recent_onset":
                    unit = (m.group(2) or "").lower()
                    yrs = None
                    q = (m.group(1) or "").lower()
                    qn = int(q) if q.isdigit() else {"a":1,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"a couple":2,"a couple of":2,"a few":3,"few":3,"several":4}.get(q, 2)
                    if unit in ("day", "week"):
                        yrs = 0
                    elif unit == "month":
                        yrs = 0 if qn <= 12 else qn / 12
                    elif unit == "year":
                        yrs = qn
                    else:
                        y = re.search(r"(?:19|20)\d\d", m.group(0))
                        if y and post_year: yrs = max(0, post_year - int(y.group(0)))
                        elif re.search(r"last year", m.group(0), re.I): yrs = 1
                        elif not y: yrs = 0
                    # recent = within the last 12 months (1 year); everything older is earlier_onset
                    fam = "recent_onset" if yrs is not None and yrs <= 1 else "earlier_onset"
                    if yrs is not None: yrs = int(yrs)
                    if cur is not None and yrs is not None:
                        age = cur - yrs
                        stage = stage_of_age(age) if age > 0 else None
                elif fam == "event_onset":
                    ev = m.group(1).lower()
                    ea = re.search(r"when i was (?:about |around )?" + NUM, sent[m.start():m.end()+40], re.I)
                    if ea and to_int(ea.group(1)):
                        age = to_int(ea.group(1)); stage = stage_of_age(age)
                        hits.append((fam, m.group(0), sent.strip(), age, stage)); continue
                    if re.search(r"birth|baby|son|daughter|child|kid|pregnan|postpartum|miscarriage|divorce|lost my job|fired", ev):
                        stage = "adult (20+)"
                    elif cur is not None:
                        age = cur; stage = stage_of_age(cur)
                elif fam == "whole_life":
                    stage = "early, unspecified"
                hits.append((fam, m.group(0), sent.strip(), age, stage))
    return cur, hits

def post_stage(hits):
    specific = [h[4] for h in hits if h[4] in RANK]
    if specific: return min(specific, key=RANK.get)
    if any(h[4] == "early, unspecified" for h in hits): return "early, unspecified"
    return "onset mentioned, stage unclear"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zst")
    ap.add_argument("--sample-csv")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    total = usable = matched = 0
    fam_c = collections.Counter(); stage_c = collections.Counter(); keep = []
    with open(a.zst, "rb") as f:
        r = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(f)
        for line in io.BufferedReader(r, 1 << 20):
            if not line.strip(): continue
            total += 1
            d = json.loads(line)
            body = (d.get("selftext") or "").strip()
            if not body or body in ("[removed]", "[deleted]"): continue
            usable += 1
            title = d.get("title") or ""
            cu = d.get("created_utc")
            py = datetime.datetime.fromtimestamp(int(float(cu)), datetime.timezone.utc).year if cu else None
            cur, hits = analyse(title, body, py)
            if not hits: continue
            matched += 1
            for fam in {h[0] for h in hits}: fam_c[fam] += 1
            st = post_stage(hits); stage_c[st] += 1
            keep.append((d, cur, hits, st))
    print(f"total {total}  usable {usable}  matched {matched} ({100*matched/usable:.1f}% of usable)")
    print("\nPosts per pattern family (a post can match several):")
    for fam in [f for f in P if f not in ("recent_onset",)] [:6] + ["stage_mention", "age_mention", "recent_onset", "earlier_onset", "event_onset", "whole_life"]:
        print(f"  {fam:18s} {fam_c[fam]}")
    print("\nPosts per onset stage (earliest specific stage in the post):")
    for k, v in stage_c.most_common(): print(f"  {k:32s} {v}")
    if a.sample_csv:
        random.seed(a.seed)
        rows = []
        for d, cur, hits, st in random.sample(keep, min(a.n, len(keep))):
            h = sorted(hits, key=lambda x: RANK.get(x[4], 3))[0]
            cu = d.get("created_utc")
            date = datetime.datetime.fromtimestamp(int(float(cu)), datetime.timezone.utc).strftime("%Y-%m-%d") if cu else ""
            pl = d.get("permalink") or ""
            if pl.startswith("/"): pl = "https://www.reddit.com" + pl
            rows.append([d.get("id", ""), date, d.get("title", ""), h[0], h[1], h[2][:400],
                         "" if h[3] is None else h[3], "" if cur is None else cur, st,
                         "; ".join(sorted({x[0] for x in hits})), pl, ""])
        with open(a.sample_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["post_id", "date", "title", "pattern", "matched_text", "sentence",
                        "onset_age", "current_age", "onset_stage", "all_patterns", "permalink", "correct?"])
            w.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {a.sample_csv}")

if __name__ == "__main__":
    main()
