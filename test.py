import pandas as pd
# Read the reduced dataset
df = pd.read_csv("dataset/biomedical_research_subset.csv")
print("First 5 Papers",df.head())
print("\nDataset Shape", df.shape)
print("\nColumn Names", df.columns)