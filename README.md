# Anxiety onset benchmark (r/Anxiety)

This release holds the labels and code for a study of self-reported anxiety onset age and anxiety symptoms in r/Anxiety posts. It contains **Reddit post IDs and labels only, with no post text**. To get the text back, use `code/src/rehydrate_posts.py` together with the public r/Anxiety submissions archive (zstandard JSON lines).

## Contents

| File | Rows | What it holds |
| --- | --- | --- |
| `onset/onset_benchmark.csv` | 148 | Onset benchmark labelled by two annotators (A and B). For each post: whether it reports when anxiety first began, the onset stage, and recent/earlier timing. The sampling stratum, its pool size and its weight are included so recall can be estimated with weights. |
| `symptoms/symptom_test_set.csv` | 150 | Symptom test set labelled by two annotators. `used_in_development` = True for posts 1–36, which were looked at while the system was being built; leave them out when scoring. |
| `silver/llm_silver_labels_765.csv` | 765 | LLM (Claude Opus 5.5) silver symptom labels used to train RoBERTa. |
| `llm_labels/llm_labels_8416.csv` | 8,416 | LLM symptom labels for every clear-stage onset post, made in a chat session from the same labelling guide. `labelling_order` is the order in which posts were labelled. `in_time_matched_subset` = True for the first 2,992 posts, where the three onset stages were labelled interleaved (see the note below). |
| `predictions/analysis_set_roberta_windowed.csv` | 8,416 | RoBERTa predictions (windowed over the full post) for the analysis set. |
| `predictions/analysis_set_keyword.csv` | 8,416 | Keyword-baseline predictions for the analysis set. |
| `guides/` | | The two annotation guides (onset, symptoms) as PDF. |
| `code/` | | All scripts: onset extractor (regex v4), symptom detectors, analysis scripts and the rehydration script in `code/src/`, earlier versions in `code/archive/`. `code/README.md` lists what each script does. |

## Labels

Onset stage: `childhood (<13)`, `adolescence (13-19)`, `adult (20+)`. Onset means the time anxiety *first* began. Current episodes, triggers, diagnosis dates and specific phobias do not count as onset.

Symptom labels, separated by `;` in each row: WORRY, DREAD, RESTLESS_TENSE, IRRITABLE, FATIGUE, CONCENTRATION, SLEEP, HEART, BREATHING, OTHER_BODY, DEREAL, AVOIDANCE, PANIC. An empty field means no symptom label. Labels cover only the poster's own symptoms. A diagnosis name alone, or a fear of something that has not happened, gets no label.

## Note on the LLM labels

The LLM's labelling style drifted over the 8,416 posts: later posts got DREAD more often and WORRY less often. Adult-onset posts all fall within the first 2,992, so for stage comparisons use only the rows where `in_time_matched_subset` is True.

## Ethics

The posts are public, but they discuss mental health. Use them only for research, do not try to identify or contact posters, and do not quote posts word for word in published work. Posts that were deleted from Reddit should not be rehydrated.

## Licence

Labels: CC BY 4.0. Code: MIT.
