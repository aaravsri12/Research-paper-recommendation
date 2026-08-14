# Machine Learning Module

This adds the ML half of the project (Phases 4 & 5 of the WBS) on top of
your existing IR pipeline (`preprocess.py`, `tfidf.py`,
`inverted_index.py`, `engine.py`). Everything is built with
**scikit-learn** and plugs straight into the artifacts your IR scripts
already produce in `dataset/` and `models/`.

## New files

| File | Purpose |
|---|---|
| `svm_classifier.py` | Trains an SVM (`LinearSVC` + `CalibratedClassifierCV` for confidence scores) on the TF-IDF matrix to classify papers into `major_topic` domains. Saves `models/svm_classifier.pkl`, `models/label_encoder.pkl`, and a confusion matrix plot. |
| `keyword_extraction.py` | Pulls the top TF-IDF-weighted terms per paper (and exposes `extract_keywords()` for arbitrary text/queries). No extra model needed — reuses the fitted vectorizer. |
| `learning_roadmap.py` | Orders a set of papers Beginner → Advanced using an "average IDF of terms present" specificity score, and exposes `generate_roadmap(paper_indices, ...)`. |
| `research_gap_analysis.py` | K-Means clusters the corpus (2 clusters per known domain) and flags small/less-recently-active clusters as potential research gaps. Saves `dataset/research_gap_report.csv`. |
| `trend_visualization.py` | Papers-per-year, papers-per-domain, and per-domain-over-time charts (matplotlib), saved as PNGs in `models/`. |
| `ml_pipeline.py` | Ties it all together: query → IR retrieval (reuses `engine.py`'s inverted-index + cosine-similarity logic) → SVM domain classification with confidence → keyword extraction → roadmap ordering → domain-scoped research gaps. Run this as the final, user-facing entry point. |

## Run order

```bash
# IR side (already built by your teammate)
python preprocess.py
python tfidf.py
python inverted_index.py

# ML side (new)
python svm_classifier.py          # trains + evaluates the classifier
python keyword_extraction.py      # optional standalone keyword export
python research_gap_analysis.py   # builds the gap report used by ml_pipeline
python trend_visualization.py     # optional standalone trend charts

# End-to-end query
python ml_pipeline.py
```

## Notes on the dataset schema

Everything assumes the same columns your `eda.py`/`engine.py` already
use: `pmid, title, abstract, journal, pub_month, month_year,
authors_count, keywords, major_topic, research_type, doi, open_access`,
plus the `processed_text` column created by `preprocess.py`.

- `svm_classifier.py` drops any `major_topic` class with fewer than 2
  papers (can't be split into train/test) — if your real dataset has
  rare categories, either merge them or increase your dataset size for
  those domains.
- `research_gap_analysis.py` picks `2 × number of major_topic values`
  as the number of K-Means clusters by default; tune `choose_num_clusters()`
  if you want finer- or coarser-grained sub-topics.
- I validated all six scripts end-to-end against a small synthetic CSV
  matching your schema (6 domains × 12 papers) — logic, column names,
  and file paths all line up with your existing `engine.py`/`tfidf.py`
  conventions. Swap in your real `dataset/processed_dataset.csv` and
  re-run in the order above.

## requirements.txt additions

```
scikit-learn
matplotlib
```
(`pandas`, `numpy` you already have from the IR side.)
