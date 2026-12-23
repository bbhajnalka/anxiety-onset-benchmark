# Anxiety onset and symptom detection on r/Anxiety: code

Python 3.11+. Install with `pip install -r requirements.txt`.
Data: the Reddit dump `Anxiety_submissions.zst` (zstd JSON lines, not scraped). It is not included.

## Part 1: self-reported onset (regex)
| Step | Script | Run |
|---|---|---|
| Scan all posts for onset mentions (final version) | `src/onset_regex_scan_v4.py` | `python src/onset_regex_scan_v4.py Anxiety_submissions.zst --sample-csv check.csv --n 100` |
| Draw the gold sample (blind sheet + key) | `src/make_gold_sample.py` | `python src/make_gold_sample.py Anxiety_submissions.zst src/onset_regex_scan_v4.py gold/ --seed 2026` |
| Clean annotator A's gold labels, compare with regex | `src/compare_gold_vs_regex.py` | `python src/compare_gold_vs_regex.py labels.csv key.csv` |
| Apply the "first onset only" rule to gold | `src/gold_relabel_first_onset.py` | (one-off; paths are inside the script) |
| Weighted precision/recall of a scanner vs gold v2 | `src/score_regex_vs_gold.py` | `python src/score_regex_vs_gold.py src/onset_regex_scan_v4.py gold_key.csv` |

## Part 2: symptom detection (13 labels)
| Step | Script | Run |
|---|---|---|
| Draw onset posts per stage (blind sheet + key) | `src/make_symptom_sample.py` | `python src/make_symptom_sample.py Anxiety_submissions.zst --gold exclude.csv --out train600 --per-stage 200 --max-words 350 --seed 7` |
| Keyword baseline: predict / score | `src/symptom_keyword_baseline.py` | `python src/symptom_keyword_baseline.py posts.csv pred.csv`, then `--score gold.csv pred.csv` |
| Turn silver-label TSV into 0/1 CSV | `src/tsv_labels_to_csv.py` | `python src/tsv_labels_to_csv.py labels.tsv labels.csv` |
| Fine-tune RoBERTa on silver labels, predict test posts | `src/train_roberta_symptoms.py` | `python src/train_roberta_symptoms.py silver.csv train600_annotator_A.csv test_posts.csv pred.csv --model roberta-base` |

| Extract all clear-stage onset posts | `src/extract_onset_posts.py` | `python src/extract_onset_posts.py Anxiety_submissions.zst onset_posts_all.csv --exclude labelled_ids.csv` |
| Predict symptoms with the saved model | `src/predict_symptoms.py` | `python src/predict_symptoms.py models/roberta_symptoms_v1 onset_posts_all.csv pred.csv` |
| Symptom rates by onset stage (chi-square, Holm) | `src/analyse_symptoms_by_stage.py` | `python src/analyse_symptoms_by_stage.py pred.csv symptoms_by_onset_stage.csv` |

Labels: 12 symptoms plus PANIC (the poster reports panic attacks). `train_roberta_symptoms.py --per-label --save-model DIR` tunes one threshold per label and saves the model.

The same `--score` command scores every method (baseline, Claude labels, RoBERTa) against the human test labels.

Silver labels: the 600 training labels were written by Claude (Anthropic, Opus 5.5) following the project's symptom guide, one evidence quote per post. The paper discloses this.

Leakage: the human-labelled posts (200 onset gold, 150 symptom sheet) are excluded from every training sample via `--gold`.

Notes
- Some one-off scripts (`gold_relabel_first_onset.py`, `score_regex_vs_gold.py`) have file paths written inside them. Change those paths to where your files are.
- `archive/` holds earlier regex versions (v1-v3) and two LLM labellers that were never run (one needs an Anthropic API key, one a local Qwen model). They are kept for the record.
