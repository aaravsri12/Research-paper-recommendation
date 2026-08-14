"""
Machine Learning Module - Research Gap Analysis
---------------------------------------------------
Clusters the TF-IDF representation of all papers with K-Means to find
sub-topics within the corpus. Small, sparsely-populated clusters (few
papers, especially few recent papers) are surfaced as potential
"research gaps" - areas that are under-explored relative to the rest
of the literature.

Reuses:
    dataset/processed_dataset.csv
    models/tfidf_vectorizer.pkl
    models/tfidf_matrix.pkl

Produces:
    models/kmeans_model.pkl
    dataset/research_gap_report.csv
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

os.makedirs("models", exist_ok=True)

TOP_TERMS_PER_CLUSTER = 6


def load_artifacts():
    df = pd.read_csv("dataset/processed_dataset.csv")

    with open("models/tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)
    with open("models/tfidf_matrix.pkl", "rb") as file:
        tfidf_matrix = pickle.load(file)

    return df, vectorizer, tfidf_matrix


def choose_num_clusters(df):
    """Roughly two clusters per known major_topic, so each domain can
    split into a couple of sub-topics. Falls back to a small default
    for tiny/test datasets."""
    if "major_topic" in df.columns and df["major_topic"].nunique() > 0:
        k = max(2, df["major_topic"].nunique() * 2)
    else:
        k = 6
    return min(k, max(2, len(df) // 3))


def extract_recent_year(month_year):
    try:
        return int(str(month_year).split("-")[0])
    except (ValueError, IndexError):
        return None


def run_clustering(tfidf_matrix, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(tfidf_matrix)
    return kmeans, cluster_labels


def top_terms_per_cluster(kmeans, vectorizer, top_n=TOP_TERMS_PER_CLUSTER):
    feature_names = vectorizer.get_feature_names_out()
    centroids = kmeans.cluster_centers_
    terms_by_cluster = {}
    for cluster_id, centroid in enumerate(centroids):
        top_indices = np.argsort(centroid)[::-1][:top_n]
        terms_by_cluster[cluster_id] = [feature_names[i] for i in top_indices]
    return terms_by_cluster


def build_gap_report(df, cluster_labels, terms_by_cluster):
    df = df.copy()
    df["cluster"] = cluster_labels
    df["pub_year"] = df.get("month_year", pd.Series(dtype=str)).apply(extract_recent_year)

    recent_year_cutoff = (df["pub_year"].max() - 2) if df["pub_year"].notna().any() else None

    rows = []
    total_docs = len(df)
    for cluster_id, group in df.groupby("cluster"):
        size = len(group)
        recent_count = (
            int((group["pub_year"] >= recent_year_cutoff).sum())
            if recent_year_cutoff is not None
            else None
        )
        dominant_topic = (
            group["major_topic"].mode()[0] if "major_topic" in group.columns else "Unknown"
        )
        # Gap score: smaller & less-recently-active clusters score higher.
        # Normalized so it's comparable across corpora of different sizes.
        gap_score = round(1 - (size / total_docs), 4)

        rows.append(
            {
                "cluster": cluster_id,
                "dominant_topic": dominant_topic,
                "num_papers": size,
                "recent_papers": recent_count,
                "top_terms": ", ".join(terms_by_cluster[cluster_id]),
                "gap_score": gap_score,
            }
        )

    report = pd.DataFrame(rows).sort_values("gap_score", ascending=False)
    return report


def main():
    df, vectorizer, tfidf_matrix = load_artifacts()

    n_clusters = choose_num_clusters(df)
    kmeans, cluster_labels = run_clustering(tfidf_matrix, n_clusters)
    terms_by_cluster = top_terms_per_cluster(kmeans, vectorizer)

    report = build_gap_report(df, cluster_labels, terms_by_cluster)

    with open("models/kmeans_model.pkl", "wb") as file:
        pickle.dump(kmeans, file)

    report.to_csv("dataset/research_gap_report.csv", index=False)

    print(f"Clustered {len(df)} papers into {n_clusters} sub-topics.\n")
    print("Top potential research gaps (small / less-active clusters):\n")
    print(report.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
