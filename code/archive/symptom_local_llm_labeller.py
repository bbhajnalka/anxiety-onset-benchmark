"""Free, local LLM labeller (no API account): an open-weights model run with llama.cpp on the CPU.

Uses the same guide text, labels and output format as symptom_llm_labeller.py.
Model: Qwen2.5-7B-Instruct, 4-bit GGUF (open weights, Apache-2.0), temperature 0, JSON output forced by a schema.

  pip install llama-cpp-python huggingface_hub jinja2
  python3 symptom_local_llm_labeller.py posts.csv out.csv [--model-path model.gguf] [--limit N]

Rows already in out.csv are skipped, so a stopped run can be restarted.
"""
import csv, json, os, sys, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from symptom_llm_labeller import GUIDE, LABELS, SCHEMA
from llama_cpp import Llama

REPO, FILE = "Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m*.gguf"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("posts"); ap.add_argument("out")
    ap.add_argument("--model-path")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-words", type=int, default=1200, help="longer posts are cut to this many words")
    a = ap.parse_args()
    kw = dict(n_ctx=6144, n_threads=os.cpu_count(), verbose=False, seed=0)
    llm = Llama(model_path=a.model_path, **kw) if a.model_path else Llama.from_pretrained(REPO, FILE, **kw)

    with open(a.posts, encoding="utf-8-sig") as f:
        posts = list(csv.DictReader(f))[: a.limit]
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8-sig") as f:
            done = {r["sample_id"] for r in csv.DictReader(f)}
    new = not done
    with open(a.out, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["sample_id"] + LABELS + ["NONE", "panic_mentioned", "evidence", "status", "seconds"])
        for i, p in enumerate(posts, 1):
            if p["sample_id"] in done:
                continue
            words = (p.get("text") or "").split()
            text = " ".join(words[: a.max_words]) + (" [...]" if len(words) > a.max_words else "")
            t0 = time.time()
            r = llm.create_chat_completion(
                messages=[{"role": "system", "content": GUIDE},
                          {"role": "user", "content": f"Title: {p.get('title','')}\n\nPost:\n{text}"}],
                response_format={"type": "json_object", "schema": SCHEMA},
                temperature=0, max_tokens=600)
            try:
                res = json.loads(r["choices"][0]["message"]["content"]); status = "ok"
            except Exception:
                res = {"labels": [], "panic_mentioned": False, "evidence": []}; status = "bad_json"
            labs = set(res["labels"])
            ev = "; ".join(f"{e['label']}: {e['quote']}" for e in res["evidence"])
            w.writerow([p["sample_id"]] + [1 if l in labs else "" for l in LABELS]
                       + ["" if labs else 1, 1 if res["panic_mentioned"] else "", ev, status, round(time.time() - t0)])
            f.flush()
            print(f"{i}/{len(posts)} #{p['sample_id']} {round(time.time()-t0)}s: {', '.join(sorted(labs)) or 'NONE'}", flush=True)

if __name__ == "__main__":
    main()
