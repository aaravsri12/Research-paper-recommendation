"""
Machine Learning Module - Keyword Extraction
----------------------------------------------
Extracts the most representative keywords for each paper directly from
the TF-IDF matrix already built by tfidf.py (no extra model needed).
For a document, the terms with the highest TF-IDF weight are the words
that best characterize it relative to the rest of the corpus.

Reuses:
    dataset/processed_dataset.csv
    models/tfidf_matrix.pkl
    models/tfidf_vectorizer.pkl

Produces:
    dataset/dataset_with_keywords.csv  (adds an "extracted_keywords" column)
"""

import pickle

import numpy as np
import pandas as pd

TOP_N_KEYWORDS = 8


def load_artifacts():
    df = pd.read_csv("dataset/processed_dataset.csv")

    with open("models/tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)
    with open("models/tfidf_matrix.pkl", "rb") as file:
        tfidf_matrix = pickle.load(file)

    return df, vectorizer, tfidf_matrix


def top_keywords_for_row(tfidf_row, feature_names, top_n=TOP_N_KEYWORDS):
    """Return the top_n highest-weighted terms for a single sparse TF-IDF row."""
    row = tfidf_row.toarray().ravel()
    if not row.any():
        return []
    top_indices = np.argsort(row)[::-1][:top_n]
    top_indices = [i for i in top_indices if row[i] > 0]
    return [feature_names[i] for i in top_indices]


def extract_keywords(text, vectorizer, top_n=TOP_N_KEYWORDS):
    """Extract keywords for an arbitrary piece of text (e.g. a user query)
    using the already-fitted TF-IDF vectorizer."""
    vector = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    return top_keywords_for_row(vector, feature_names, top_n)


def main():
    df, vectorizer, tfidf_matrix = load_artifacts()
    feature_names = vectorizer.get_feature_names_out()

    keywords_per_doc = [
        ", ".join(top_keywords_for_row(tfidf_matrix[i], feature_names))
        for i in range(tfidf_matrix.shape[0])
    ]
    df["extracted_keywords"] = keywords_per_doc

    df.to_csv("dataset/dataset_with_keywords.csv", index=False)

    print("Keyword extraction completed successfully!")
    print(df[["title", "extracted_keywords"]].head())


if __name__ == "__main__":
    main()
