"""
Machine Learning Module - Learning Roadmap Generation
--------------------------------------------------------
Orders a set of candidate papers (typically the results returned by
engine.py for a query, or all papers in a classified topic) from
Beginner -> Intermediate -> Advanced.

Difficulty is estimated with a "specificity score": the average IDF
(inverse document frequency, taken from the already-fitted TF-IDF
vectorizer) of the terms in a paper. Common, broadly-used terms have a
low IDF and tend to appear in introductory/survey-style papers, while
rare, highly-specific terminology (high IDF) tends to appear in
advanced, narrowly-focused research papers.

Reuses:
    dataset/processed_dataset.csv
    models/tfidf_vectorizer.pkl
    models/tfidf_matrix.pkl
"""

import pickle

import numpy as np
import pandas as pd


def load_artifacts():
    df = pd.read_csv("dataset/processed_dataset.csv")

    with open("models/tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)
    with open("models/tfidf_matrix.pkl", "rb") as file:
        tfidf_matrix = pickle.load(file)

    return df, vectorizer, tfidf_matrix


def compute_specificity_scores(tfidf_matrix, vectorizer):
    """Average IDF weight of the non-zero terms present in each document.
    Higher score => more specialized vocabulary => more advanced paper."""
    idf = vectorizer.idf_
    scores = np.zeros(tfidf_matrix.shape[0])

    for i in range(tfidf_matrix.shape[0]):
        row = tfidf_matrix[i]
        term_indices = row.indices  # non-zero term positions for this doc
        if len(term_indices) == 0:
            scores[i] = 0.0
            continue
        scores[i] = idf[term_indices].mean()

    return scores


def assign_difficulty_labels(scores):
    """Split scores into three difficulty tiers using tertiles."""
    if len(scores) == 0:
        return []
    lower, upper = np.percentile(scores, [33, 66])

    labels = []
    for score in scores:
        if score <= lower:
            labels.append("Beginner")
        elif score <= upper:
            labels.append("Intermediate")
        else:
            labels.append("Advanced")
    return labels


def generate_roadmap(paper_indices, df=None, vectorizer=None, tfidf_matrix=None):
    """
    Build a Beginner -> Advanced ordered roadmap for a subset of papers.

    paper_indices: iterable of row indices (into df / tfidf_matrix) to
                   include in the roadmap, e.g. the candidate papers
                   returned by the IR engine for a query, or all papers
                   belonging to one classified topic.
    """
    if df is None or vectorizer is None or tfidf_matrix is None:
        df, vectorizer, tfidf_matrix = load_artifacts()

    paper_indices = list(paper_indices)
    subset_matrix = tfidf_matrix[paper_indices]
    scores = compute_specificity_scores(subset_matrix, vectorizer)
    labels = assign_difficulty_labels(scores)

    order = np.argsort(scores)  # beginner (low score) -> advanced (high score)

    roadmap = []
    for rank, pos in enumerate(order, start=1):
        idx = paper_indices[pos]
        roadmap.append(
            {
                "step": rank,
                "level": labels[pos],
                "title": df.iloc[idx]["title"],
                "pmid": df.iloc[idx].get("pmid", ""),
                "specificity_score": round(float(scores[pos]), 4),
            }
        )
    return roadmap


def main():
    df, vectorizer, tfidf_matrix = load_artifacts()

    # Demo: build a roadmap using every paper in the dataset for a single
    # major_topic. In the full pipeline this would instead receive the
    # candidate paper indices returned by the IR engine for a user query.
    demo_topic = df["major_topic"].mode()[0]
    demo_indices = df.index[df["major_topic"] == demo_topic].tolist()

    roadmap = generate_roadmap(demo_indices, df, vectorizer, tfidf_matrix)

    print(f"Learning Roadmap for topic: {demo_topic}\n")
    for step in roadmap:
        print(
            f"Step {step['step']:>2} | {step['level']:<12} | "
            f"{step['title']} (score={step['specificity_score']})"
        )


if __name__ == "__main__":
    main()
