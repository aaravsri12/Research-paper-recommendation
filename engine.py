import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
df = pd.read_csv("dataset/processed_dataset.csv")
# Load saved TF-IDF vectorizer
with open("models/tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)
# Load saved TF-IDF matrix
with open("models/tfidf_matrix.pkl", "rb") as file:
    tfidf_matrix = pickle.load(file)
with open("models/inverted_index.pkl", "rb") as file:
    inverted_index = pickle.load(file)
query = input("Enter your search query: ")
import re
query = query.lower()
query = re.sub(r"[^\w\s]", "", query)
query = re.sub(r"\d+", "", query)
query = re.sub(r"\s+", " ", query).strip()
# Convert query into TF-IDF vector
query_vector = vectorizer.transform([query])
# Find candidate documents using inverted index
candidate_docs = set()
for word in query.split():
    if word in inverted_index:
        candidate_docs.update(inverted_index[word])
if not candidate_docs:
    print("No matching papers found.")
    exit()
candidate_docs = list(candidate_docs)
# Compute similarity only for candidate documents
candidate_matrix = tfidf_matrix[candidate_docs]
similarity_scores = cosine_similarity(query_vector, candidate_matrix)
# Get top 5 candidate papers
top_positions = similarity_scores.argsort()[0][-5:][::-1]
top_indices = [candidate_docs[i] for i in top_positions]
print("\nTop 5 Recommended Papers:\n")
for pos, index in zip(top_positions, top_indices):
    print("PMID :", df.iloc[index]["pmid"])
    print("Title :", df.iloc[index]["title"])
    print("Journal :", df.iloc[index]["journal"])
    print("Publication :", df.iloc[index]["month_year"])
    print("Research Type :", df.iloc[index]["research_type"])
    print("Major Topic :", df.iloc[index]["major_topic"])
    print("DOI :", df.iloc[index]["doi"])
    print("Similarity Score :", round(similarity_scores[0][pos], 4))
    print("-" * 80)