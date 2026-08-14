"""
Intelligent Recommendation Module (Phase 5)
------------------------------------------------
Wires the IR engine (engine.py: inverted index + TF-IDF + cosine
similarity) together with the ML module (svm_classifier.py,
keyword_extraction.py, learning_roadmap.py, research_gap_analysis.py)
into a single end-to-end query pipeline:

    user query
        -> IR retrieval & ranking (candidate papers)
        -> SVM domain classification (+ confidence) for each candidate
        -> keyword extraction for each candidate
        -> learning roadmap ordering (Beginner -> Advanced) within results
        -> research-gap lookup restricted to the predicted domain

Run this after preprocess.py, tfidf.py, inverted_index.py,
svm_classifier.py, and research_gap_analysis.py have all been run once
to build their model artifacts.
"""

import pickle
import re

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from keyword_extraction import extract_keywords
from learning_roadmap import generate_roadmap

TOP_K_RESULTS = 5


def clean_query(query):
    query = query.lower()
    query = re.sub(r"[^\w\s]", "", query)
    query = re.sub(r"\d+", "", query)
    query = re.sub(r"\s+", " ", query).strip()
    return query


def load_all_artifacts():
    df = pd.read_csv("dataset/processed_dataset.csv")

    with open("models/tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)
    with open("models/tfidf_matrix.pkl", "rb") as file:
        tfidf_matrix = pickle.load(file)
    with open("models/inverted_index.pkl", "rb") as file:
        inverted_index = pickle.load(file)
    with open("models/svm_classifier.pkl", "rb") as file:
        svm_model = pickle.load(file)
    with open("models/label_encoder.pkl", "rb") as file:
        label_encoder = pickle.load(file)

    gap_report = None
    try:
        gap_report = pd.read_csv("dataset/research_gap_report.csv")
    except FileNotFoundError:
        pass  # research_gap_analysis.py hasn't been run yet - gaps just won't be shown

    return {
        "df": df,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "inverted_index": inverted_index,
        "svm_model": svm_model,
        "label_encoder": label_encoder,
        "gap_report": gap_report,
    }


def retrieve_candidates(query, artifacts, top_k=TOP_K_RESULTS):
    """IR step: inverted index for candidate filtering + TF-IDF cosine
    similarity for ranking (same approach as engine.py)."""
    vectorizer = artifacts["vectorizer"]
    tfidf_matrix = artifacts["tfidf_matrix"]
    inverted_index = artifacts["inverted_index"]

    cleaned = clean_query(query)
    query_vector = vectorizer.transform([cleaned])

    candidate_docs = set()
    for word in cleaned.split():
        if word in inverted_index:
            candidate_docs.update(inverted_index[word])

    if not candidate_docs:
        return []

    candidate_docs = list(candidate_docs)
    candidate_matrix = tfidf_matrix[candidate_docs]
    similarity_scores = cosine_similarity(query_vector, candidate_matrix)[0]

    ranked = sorted(
        zip(candidate_docs, similarity_scores), key=lambda x: x[1], reverse=True
    )[:top_k]

    return ranked  # list of (doc_index, similarity_score)


def classify_candidates(ranked, artifacts):
    """ML step: predict domain + confidence for each retrieved paper."""
    svm_model = artifacts["svm_model"]
    label_encoder = artifacts["label_encoder"]
    tfidf_matrix = artifacts["tfidf_matrix"]

    doc_indices = [idx for idx, _ in ranked]
    subset_matrix = tfidf_matrix[doc_indices]

    predicted_labels = svm_model.predict(subset_matrix)
    predicted_probs = svm_model.predict_proba(subset_matrix)

    results = {}
    for pos, idx in enumerate(doc_indices):
        topic = label_encoder.inverse_transform([predicted_labels[pos]])[0]
        confidence = float(predicted_probs[pos].max())
        results[idx] = {"predicted_topic": topic, "confidence": round(confidence, 4)}
    return results


def recommend(query, top_k=TOP_K_RESULTS, artifacts=None):
    """Full pipeline: retrieval -> classification -> keywords -> roadmap -> gaps."""
    if artifacts is None:
        artifacts = load_all_artifacts()

    df = artifacts["df"]
    vectorizer = artifacts["vectorizer"]
    tfidf_matrix = artifacts["tfidf_matrix"]
    gap_report = artifacts["gap_report"]

    ranked = retrieve_candidates(query, artifacts, top_k)
    if not ranked:
        return {"query": query, "results": [], "roadmap": [], "research_gaps": []}

    classifications = classify_candidates(ranked, artifacts)
    doc_indices = [idx for idx, _ in ranked]

    results = []
    for idx, score in ranked:
        row = df.iloc[idx]
        keywords = extract_keywords(row["processed_text"], vectorizer)
        results.append(
            {
                "pmid": row.get("pmid", ""),
                "title": row["title"],
                "journal": row.get("journal", ""),
                "similarity_score": round(float(score), 4),
                "predicted_topic": classifications[idx]["predicted_topic"],
                "classification_confidence": classifications[idx]["confidence"],
                "keywords": keywords,
            }
        )

    roadmap = generate_roadmap(doc_indices, df, vectorizer, tfidf_matrix)

    research_gaps = []
    if gap_report is not None and results:
        top_topic = results[0]["predicted_topic"]
        matching = gap_report[gap_report["dominant_topic"] == top_topic]
        research_gaps = matching.sort_values("gap_score", ascending=False).head(3).to_dict(
            "records"
        )

    return {
        "query": query,
        "results": results,
        "roadmap": roadmap,
        "research_gaps": research_gaps,
    }


def print_report(report):
    print(f"\nQuery: {report['query']}\n")
    print("=" * 80)
    print("TOP RECOMMENDED PAPERS")
    print("=" * 80)
    for r in report["results"]:
        print(f"Title       : {r['title']}")
        print(f"Journal     : {r['journal']}")
        print(f"Similarity  : {r['similarity_score']}")
        print(f"Domain      : {r['predicted_topic']} (confidence={r['classification_confidence']})")
        print(f"Keywords    : {', '.join(r['keywords'])}")
        print("-" * 80)

    if report["roadmap"]:
        print("\nLEARNING ROADMAP (Beginner -> Advanced)")
        print("=" * 80)
        for step in report["roadmap"]:
            print(f"Step {step['step']} [{step['level']}]: {step['title']}")

    if report["research_gaps"]:
        print("\nPOTENTIAL RESEARCH GAPS IN THIS DOMAIN")
        print("=" * 80)
        for gap in report["research_gaps"]:
            print(f"- Top terms: {gap['top_terms']} (gap_score={gap['gap_score']}, papers={gap['num_papers']})")


if __name__ == "__main__":
    user_query = input("Enter your search query: ")
    report = recommend(user_query)
    print_report(report)
