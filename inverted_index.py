import pandas as pd
import pickle
df = pd.read_csv("dataset/processed_dataset.csv")
inverted_index = {}
for doc_id, text in enumerate(df["processed_text"]):
    # Split document into words
    words = text.split()
    # Remove duplicate words in same document
    unique_words = set(words)
    # Add every word to dictionary
    for word in unique_words:
        if word not in inverted_index:
            inverted_index[word] = []
        inverted_index[word].append(doc_id)
with open("models/inverted_index.pkl", "wb") as file:
    pickle.dump(inverted_index, file)
print("Inverted Index Created Successfully!")
print("Total Unique Words:", len(inverted_index))