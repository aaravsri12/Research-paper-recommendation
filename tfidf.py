import pandas as pd
import os
os.makedirs("models", exist_ok=True)
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
df = pd.read_csv("dataset/processed_dataset.csv")
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)
# Convert text into TF-IDF vectors
tfidf_matrix = vectorizer.fit_transform(df["processed_text"])
# Save the vectorizer
with open("models/tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)
# Save the TF-IDF matrix
with open("models/tfidf_matrix.pkl", "wb") as file:
    pickle.dump(tfidf_matrix, file)

print("TF-IDF Model Created Successfully!")
print("Shape of TF-IDF Matrix:", tfidf_matrix.shape)