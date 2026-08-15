# BioPaper AI — Streamlit UI

## Run locally

1. Install Python 3.10+.
2. Open Terminal in this folder.
3. Create/activate a virtual environment (recommended).
4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Start the website:

```bash
streamlit run app.py
```

The app uses `processed_dataset.csv` directly.

## Important

This version intentionally does not invent SVM predictions. It provides the
working retrieval/recommendation UI, roadmap, gap-analysis and trend pages.
Once the trained SVM model and label encoder from the project's final pipeline
are available, they can be connected to the Search page.
