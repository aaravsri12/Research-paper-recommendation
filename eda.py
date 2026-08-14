import pandas as pd
df = pd.read_csv("dataset/biomedical_research_subset.csv")
df = df[
    [
        "pmid",
        "title",
        "abstract",
        "journal",
        "pub_month",
        "month_year",
        "authors_count",
        "keywords",
        "major_topic",
        "research_type",
        "doi",
        "open_access",
    ]
]
print(df.head())
print(df.shape)
print("\nMissing Values:")
print(df.isnull().sum())
# cleaning data (missing values)
df["doi"] = df["doi"].fillna("Not Available")
df["keywords"] = df["keywords"].fillna("")
df["major_topic"] = df["major_topic"].fillna("Unknown")
df["journal"] = df["journal"].fillna("Unknown")
df["research_type"] = df["research_type"].fillna("Unknown")
# Removing duplicate papers 
df = df.drop_duplicates(subset=["title"])
df.to_csv("dataset/cleaned_dataset.csv", index=False)
print("\nCleaning completed successfully!")
print("Final Shape:", df.shape)