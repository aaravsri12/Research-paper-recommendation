"""
Machine Learning Module - Research Trend Visualization
-----------------------------------------------------------
Generates simple visual summaries of the corpus:
    1. Number of papers published per year
    2. Number of papers per biomedical domain (major_topic)
    3. Publication trend per domain over time

Reuses:
    dataset/processed_dataset.csv

Produces:
    models/trend_papers_per_year.png
    models/trend_papers_per_topic.png
    models/trend_topic_over_time.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("models", exist_ok=True)


def load_data():
    df = pd.read_csv("dataset/processed_dataset.csv")
    df["pub_year"] = df["month_year"].astype(str).str.split("-").str[0]
    df = df[df["pub_year"].str.isnumeric()]
    df["pub_year"] = df["pub_year"].astype(int)
    return df


def plot_papers_per_year(df):
    counts = df["pub_year"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    plt.plot(counts.index, counts.values, marker="o")
    plt.title("Number of Papers Published per Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Papers")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("models/trend_papers_per_year.png", dpi=150)
    plt.close()


def plot_papers_per_topic(df):
    counts = df["major_topic"].value_counts()
    plt.figure(figsize=(9, 5))
    plt.bar(counts.index, counts.values, color="#4c72b0")
    plt.title("Number of Papers per Biomedical Domain")
    plt.xlabel("Domain")
    plt.ylabel("Number of Papers")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("models/trend_papers_per_topic.png", dpi=150)
    plt.close()


def plot_topic_trend_over_time(df):
    pivot = (
        df.groupby(["pub_year", "major_topic"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    plt.figure(figsize=(10, 6))
    for topic in pivot.columns:
        plt.plot(pivot.index, pivot[topic], marker="o", label=topic)
    plt.title("Publication Trend per Domain Over Time")
    plt.xlabel("Year")
    plt.ylabel("Number of Papers")
    plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("models/trend_topic_over_time.png", dpi=150)
    plt.close()


def main():
    df = load_data()
    plot_papers_per_year(df)
    plot_papers_per_topic(df)
    plot_topic_trend_over_time(df)
    print("Trend visualizations saved to models/:")
    print(" - trend_papers_per_year.png")
    print(" - trend_papers_per_topic.png")
    print(" - trend_topic_over_time.png")


if __name__ == "__main__":
    main()
