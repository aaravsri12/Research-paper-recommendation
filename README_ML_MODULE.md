# Machine Learning & Information Retrieval Module

This module combines Information Retrieval (IR) and Supervised Machine Learning (ML)
on top of your existing IR preprocessing pipeline (`preprocess.py`, `tfidf.py`, `inverted_index.py`, `engine.py`).
Everything is built with **scikit-learn** and integrates directly into the artifacts in `dataset/` and `models/`.

## Files

| File | Purpose |
|---|---|
| `svm_classifier.py` | Trains a Support Vector Machine (`LinearSVC` + `CalibratedClassifierCV` for confidence scores) on the TF-IDF matrix to classify papers into `major_topic` domains. Saves `models/svm_classifier.pkl`, `models/label_encoder.pkl`, and a confusion matrix plot. |
| `keyword_extraction.py` | Extracts top TF-IDF-weighted terms per paper (and exposes `extract_keywords()` for queries). Reuses the fitted vectorizer. |
| `trend_visualization.py` | Generates publication trends over time and across domain topics (matplotlib), saved as PNGs in `models/`. |
| `ml_pipeline.py` | Unified end-to-end entry point: query → IR retrieval (inverted index + cosine similarity) → SVM domain classification with confidence → keyword extraction. |
| `app.py` | Interactive Streamlit web application providing a full web UI for search, SVM domain predictions, and research trends. |

## Run order

```bash
# Phase 1: IR Preparation
python preprocess.py
python tfidf.py
python inverted_index.py

# Phase 2: ML Model Training & Analytics
python svm_classifier.py          # trains + evaluates the SVM classifier
python keyword_extraction.py      # extracts keywords for the dataset
python trend_visualization.py     # generates trend charts

# Phase 3: Run Engine / Pipeline / Web App
python ml_pipeline.py             # CLI intelligent query pipeline
streamlit run app.py              # Web application
```

## Dataset Schema

All scripts use the standard dataset columns:
`pmid, title, abstract, journal, pub_month, month_year, authors_count, keywords, major_topic, research_type, doi, open_access`,
and the `processed_text` column created by `preprocess.py`.
