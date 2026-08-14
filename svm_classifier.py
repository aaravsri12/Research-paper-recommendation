"""
Machine Learning Module - SVM Paper Classification
----------------------------------------------------
Trains a Support Vector Machine classifier on top of the TF-IDF
representation (already built by tfidf.py) to categorize research
papers into biomedical domains (major_topic).

Reuses:
    dataset/processed_dataset.csv
    models/tfidf_matrix.pkl
    models/tfidf_vectorizer.pkl

Produces:
    models/svm_classifier.pkl
    models/label_encoder.pkl
    models/confusion_matrix.png
"""

import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

os.makedirs("models", exist_ok=True)

LABEL_COLUMN = "major_topic"
MIN_CLASS_COUNT = 2  # a class needs >=2 samples to be stratified into train/test


def load_data():
    df = pd.read_csv("dataset/processed_dataset.csv")

    with open("models/tfidf_matrix.pkl", "rb") as file:
        tfidf_matrix = pickle.load(file)

    # Drop rows with missing/unknown labels and classes that are too rare
    # to be split into train and test sets.
    df[LABEL_COLUMN] = df[LABEL_COLUMN].fillna("Unknown")
    class_counts = df[LABEL_COLUMN].value_counts()
    valid_classes = class_counts[class_counts >= MIN_CLASS_COUNT].index
    keep_mask = df[LABEL_COLUMN].isin(valid_classes)

    df = df[keep_mask].reset_index(drop=True)
    tfidf_matrix = tfidf_matrix[keep_mask.values]

    return df, tfidf_matrix


def train_svm(X_train, y_train):
    # LinearSVC scales well for high-dimensional sparse TF-IDF data.
    # Wrapping with CalibratedClassifierCV gives us predict_proba, which
    # the recommendation pipeline uses as a classification confidence score.
    base_svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=10000)
    model = CalibratedClassifierCV(base_svm, cv=3)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test, label_encoder):
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("SVM Classification Performance")
    print("-" * 40)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}\n")
    print(
        classification_report(
            y_test, y_pred, target_names=label_encoder.classes_, zero_division=0
        )
    )

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=label_encoder.classes_)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    plt.title("SVM Classifier - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.close(fig)

    return accuracy, macro_f1


def main():
    df, tfidf_matrix = load_data()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[LABEL_COLUMN])
    X = tfidf_matrix

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = train_svm(X_train, y_train)
    evaluate(model, X_test, y_test, label_encoder)

    with open("models/svm_classifier.pkl", "wb") as file:
        pickle.dump(model, file)
    with open("models/label_encoder.pkl", "wb") as file:
        pickle.dump(label_encoder, file)

    print("\nSVM classifier and label encoder saved to models/")


if __name__ == "__main__":
    main()
