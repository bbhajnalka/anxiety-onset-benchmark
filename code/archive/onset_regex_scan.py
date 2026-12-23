import sys, zstandard, io, json, re, random, collections
NUM = r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
W = dict(one=1,two=2,three=3,four=4,five=5,six=6,seven=7,eight=8,nine=9,ten=10,eleven=11,twelve=12,thirteen=13,fourteen=14,fifteen=15,sixteen=16,seventeen=17,eighteen=18,nineteen=19,twenty=20)
STAGE = r"(childhood|i was (?:a |very |really )?(?:little|young|small|kid|child|teen|teenager|toddler|baby)|(?:high|middle|elementary|grade|primary|secondary|junior high) school|puberty|college|uni(?:versity)?|my (?:early |mid |late )?(?:teens|20s|twenties|30s|thirties)|(?:i was )?(?:a |little )?(?:kid|child|teen|teenager))"
P = {
 "since_age": re.compile(r"\b(?:ever )?since (?:i was|i was about|i was around|i was like|age|the age of|around age|about age)\s+" + NUM + r"\b", re.I),
 "since_stage": re.compile(r"\b(?:ever )?since " + STAGE + r"\b", re.I),
 "started_when": re.compile(r"\b(?:start(?:ed)?|began|begun|develop(?:ed)?|first (?:got|had|noticed|experienced)|onset)\b[^.!?\n]{0,60}?\b(?:when i was|at age|at the age of|around age|at)\s+(?:about |around |like )?" + NUM + r"\b", re.I),
 "started_stage": re.compile(r"\b(?:start(?:ed)?|began|begun|develop(?:ed)?|first (?:got|had|noticed|experienced))\b[^.!?\n]{0,60}?\b(?:in|during|when i was in|when i was|when i started|in my)\s+" + STAGE + r"\b", re.I),
 "first_attack_age": re.compile(r"\bfirst (?:ever )?(?:panic|anxiety) attack\b[^.!?\n]{0,60}?\b(?:when i was|at age|at the age of|at|age)\s+(?:about |around |like )?" + NUM + r"\b", re.I),
 "years_old_when": re.compile(r"\b" + NUM + r" ?(?:years? old|yrs? old|y/?o)\b,? when (?:it|this|my anxiety|the anxiety|i (?:had|got|started|first))", re.I),
 "as_child": re.compile(r"\b(?:as a (?:child|kid|teen|teenager|little (?:kid|girl|boy))|since childhood|in my childhood|during my childhood|my whole life|all my life|my entire life)\b", re.I),
}
KW = re.compile(r"anxi|panic|worr|nervous|\\bocd\\b|phobi|\\bgad\\b|fear|scared|afraid|depress|mental health", re.I)
FAM_KIND = {"since_age":"age","started_when":"age","first_attack_age":"age","years_old_when":"age"}
def age_bucket(n):
    if n < 13: return "childhood (<13)"
    if n < 20: return "adolescence (13-19)"
    return "adult (20+)"
def stage_bucket(s):
    s=s.lower()
    if re.search(r"teen|puberty|high school|middle school|junior high|secondary", s): return "adolescence (13-19)"
    if re.search(r"child|kid|little|young|small|toddler|baby|elementary|grade school|primary", s): return "childhood (<13)"
    if re.search(r"college|uni|20s|twenties|30s|thirties", s): return "adult (20+)"
    return "unclear"
tot=usable=0; any_m=0; fam=collections.Counter(); split=collections.Counter(); matches=[]
random.seed(1)
with open(sys.argv[1],'rb') as f:
    r = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(f)
    for line in io.BufferedReader(r, 1<<20):
        if not line.strip(): continue
        tot+=1
        d=json.loads(line); t=(d.get("selftext") or "").strip()
        if not t or t in ("[removed]","[deleted]"): continue
        usable+=1
        text = (d.get("title") or "") + "\n" + t
        hit=None; buckets=set()
        for k,rx in P.items():
            m=None
            for mm in rx.finditer(text):
                ctx=text[max(0,mm.start()-150):mm.end()+150]
                if KW.search(ctx): m=mm; break
            if m:
                fam[k]+=1
                if hit is None: hit=(k,m)
                if k=="as_child": continue
                g=m.group(1) if m.lastindex else ""
                if FAM_KIND.get(k)=="age":
                    n=int(g) if g.isdigit() else W.get(g.lower())
                    if n is not None and 1<=n<=80: buckets.add(age_bucket(n))
                else: buckets.add(stage_bucket(g))
        if hit:
            any_m+=1
            core = {b for b in buckets if b!="unclear"}
            split[ "/".join(sorted(core)) if len(core)==1 else ("mixed" if core else "no clear stage (as_child/whole life only or unclear)")]+=1
            k,m=hit; s=max(0,m.start()-120); snip=text[s:m.end()+80].replace("\n"," ")
            matches.append((k,snip))
print("total",tot,"usable",usable,"any match",any_m)
for k in P: print(k, fam[k])
for k,v in split.most_common(): print("SPLIT",k,v)
json.dump([random.sample(matches,60), random.sample([x for x in matches if x[0]!="as_child"],40)], open("/tmp/scripts/sample2.json","w"))
