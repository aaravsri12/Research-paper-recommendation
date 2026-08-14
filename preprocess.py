import pandas as pd
import re
def preprocess(text):
    text = str(text).lower()                    # Convert to lowercase
    text = re.sub(r"[^\w\s]", "", text)         # Remove punctuation
    text = re.sub(r"\d+", "", text)             # Remove numbers
    text = re.sub(r"\s+", " ", text).strip()    # Remove extra spaces
    return text
df = pd.read_csv("dataset/cleaned_dataset.csv")
# Combine title, abstract and keywords
df["processed_text"] = (
    df["title"].fillna("").astype(str)
    + " "
    + df["abstract"].fillna("").astype(str)
    + " "
    + df["keywords"].fillna("").astype(str)
)
df["processed_text"] = df["processed_text"].apply(preprocess)
df.to_csv("dataset/processed_dataset.csv", index=False)
print("Preprocessing completed successfully!")
print(df[["title", "processed_text"]].head())