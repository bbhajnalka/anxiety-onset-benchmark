"""LLM labeller for the 12 anxiety symptom labels, following the labelling guide.

Sign in first (once):  ant auth login      # or: export ANTHROPIC_API_KEY=...
Install:               pip install anthropic

Pilot on the 150-post sheet (about $1-2):
  python3 symptom_llm_labeller.py symptom_labels/Anxiety_symptoms_150_annotator_A.csv symptom_labels/llm_pred_150.csv
Score against annotator A's labels with the baseline's scorer:
  python3 symptom_keyword_baseline.py --score symptom_labels/annotator_A_labels_1-36.csv symptom_labels/llm_pred_150.csv

Input CSV needs sample_id, title, text. Output: one row per post, 1 in each label column,
plus panic_mentioned and the model's evidence quotes. Rows already in the output file are
skipped, so a stopped run can be restarted.
"""
import csv, json, os, sys, argparse
import anthropic

LABELS = ["WORRY", "DREAD", "RESTLESS_TENSE", "IRRITABLE", "FATIGUE", "CONCENTRATION", "SLEEP",
          "HEART", "BREATHING", "OTHER_BODY", "DEREAL", "AVOIDANCE"]

GUIDE = """You label Reddit posts from r/Anxiety for anxiety symptoms. Tick every symptom the POSTER says they
themselves have or had (now or in the past). Use only these 12 labels:

WORRY: worrying too much or about many things, can't control worry, overthinking, rumination, what-if spirals.
DREAD: sense that something terrible is about to happen, fear of dying, of going crazy or losing control.
RESTLESS_TENSE: restless, can't sit still, pacing, keyed up, on edge, tense or clenched or aching muscles from tension.
IRRITABLE: easily annoyed, short-tempered, snapping at people.
FATIGUE: tired, exhausted, drained, no energy, feeling weak.
CONCENTRATION: can't focus, mind goes blank, brain fog, can't follow conversations, memory lapses from anxiety.
SLEEP: trouble falling or staying asleep, waking at night or too early, restless or unrefreshing sleep, anxiety nightmares.
HEART: racing, pounding, fluttering or skipping heart, palpitations, chest pain, chest tightness or pressure.
BREATHING: short of breath, can't get a full breath, air hunger, choking or lump in throat, hyperventilating.
OTHER_BODY: dizziness, lightheadedness, nausea, vomiting, stomach upset, trembling, shaking, sweating, tingling, numbness, hot flushes, chills.
DEREAL: feeling unreal, dreamlike, world looks fake, out of body, detached from self (not mere emotional numbness).
AVOIDANCE: avoiding, escaping or stopping places, people, travel, work, social events, driving, leaving the house because of anxiety.

Rules:
1. Only the poster's own symptoms. Symptoms of family or friends do not count.
2. Any time counts: past and present symptoms both count.
3. A symptom must be described, not just named: "I have GAD", "social anxiety", "panic disorder" alone give no label.
4. Negated symptoms do not count ("my heart doesn't race").
5. Fears and hypotheticals are not symptoms ("I'm scared I'll faint" is not OTHER_BODY; the fear itself may be WORRY or DREAD).
6. If the poster gives a clear non-anxiety cause (flu, asthma, a long shift, an injury), skip that symptom. If a doctor found nothing and they blame anxiety, label it.
7. Medication or caffeine effects count when presented as part of their anxiety.
8. A question describing the poster's own experience counts ("does anyone else get a tight chest at night?" gives HEART).
9. Do not infer: label only what is written.
panic_mentioned is true when the poster says they had a panic attack, with or without symptoms.
For each label you tick, give one short quote from the post as evidence."""

SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {"type": "array", "items": {"type": "string", "enum": LABELS}},
        "panic_mentioned": {"type": "boolean"},
        "evidence": {"type": "array", "items": {
            "type": "object",
            "properties": {"label": {"type": "string", "enum": LABELS}, "quote": {"type": "string"}},
            "required": ["label", "quote"], "additionalProperties": False}},
    },
    "required": ["labels", "panic_mentioned", "evidence"],
    "additionalProperties": False,
}

def label_post(client, model, effort, title, text):
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # on a safety decline, the API retries on a fallback model
        system=[{"type": "text", "text": GUIDE, "cache_control": {"type": "ephemeral"}}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": f"Title: {title}\n\nPost:\n{text}"}],
    )
    if resp.stop_reason == "refusal":
        return None, "refusal"
    out = next(b.text for b in resp.content if b.type == "text")
    return json.loads(out), resp.stop_reason

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("posts"); ap.add_argument("out")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low", help="low | medium | high")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    with open(a.posts, encoding="utf-8-sig") as f:
        posts = list(csv.DictReader(f))[: a.limit]
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8-sig") as f:
            done = {r["sample_id"] for r in csv.DictReader(f)}
    new = not done
    client = anthropic.Anthropic()
    with open(a.out, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["sample_id"] + LABELS + ["NONE", "panic_mentioned", "evidence", "status"])
        for i, p in enumerate(posts, 1):
            if p["sample_id"] in done:
                continue
            try:
                res, status = label_post(client, a.model, a.effort, p.get("title", ""), p.get("text", ""))
            except anthropic.APIStatusError as e:
                print(f"#{p['sample_id']}: API error {e.status_code}, skipped (rerun to retry)"); continue
            except anthropic.APIConnectionError:
                print(f"#{p['sample_id']}: connection error, skipped (rerun to retry)"); continue
            labs = set(res["labels"]) if res else set()
            ev = "; ".join(f"{e['label']}: {e['quote']}" for e in res["evidence"]) if res else ""
            w.writerow([p["sample_id"]] + [1 if l in labs else "" for l in LABELS]
                       + ["" if labs else 1, 1 if res and res["panic_mentioned"] else "", ev, status])
            f.flush()
            print(f"{i}/{len(posts)} #{p['sample_id']}: {', '.join(sorted(labs)) or 'NONE'}")

if __name__ == "__main__":
    main()
