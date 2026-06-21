"""
train_model.py
---------------
Main pipeline for the Phishing Email Detection Model.

Steps:
1. Load dataset (data/emails.csv)
2. Extract features:
   - TF-IDF on subject+body text
   - Hand-crafted phishing-signal features (URLs, keywords, etc.)
3. Train/test split
4. Train a Logistic Regression classifier (fast, interpretable, strong
   baseline for text classification)
5. Evaluate: accuracy, precision, recall, F1, confusion matrix
6. Save confusion matrix plot to outputs/confusion_matrix.png
7. Save trained model + vectorizer to outputs/ for reuse

Run:
    python src/train_model.py
"""

import os
import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import matplotlib
matplotlib.use("Agg")  # no display needed, just save to file
import matplotlib.pyplot as plt

from features import extract_handcrafted_features, build_combined_features, FEATURE_NAMES


DATA_PATH = os.path.join("data", "emails.csv")
OUTPUT_DIR = "outputs"


def load_data(path):
    df = pd.read_csv(path)
    df["full_text"] = df["subject"].astype(str) + " " + df["body"].astype(str)
    return df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading dataset...")
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} emails "
          f"({(df['label']==1).sum()} phishing, {(df['label']==0).sum()} legitimate)")

    X_text = df["full_text"].tolist()
    y = df["label"].values

    # ---- Train/test split (stratified to keep class balance in both sets) ----
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---- TF-IDF features ----
    print("Extracting TF-IDF text features...")
    vectorizer = TfidfVectorizer(
        max_features=2000,
        stop_words="english",
        ngram_range=(1, 2),
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # ---- Hand-crafted features ----
    print("Extracting hand-crafted phishing signal features (URLs, keywords)...")
    X_train_hand = extract_handcrafted_features(X_train_text)
    X_test_hand = extract_handcrafted_features(X_test_text)

    # ---- Combine ----
    X_train = build_combined_features(X_train_tfidf, X_train_hand)
    X_test = build_combined_features(X_test_tfidf, X_test_hand)

    # ---- Train model ----
    print("Training Logistic Regression classifier...")
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)

    # ---- Evaluate ----
    print("Evaluating model on test set...")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Safe", "Phishing"])
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 50)
    print(f"ACCURACY: {acc:.4f} ({acc*100:.2f}%)")
    print("=" * 50)
    print("\nClassification Report:\n")
    print(report)
    print("Confusion Matrix:")
    print(cm)

    # ---- Save confusion matrix plot ----
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Safe", "Phishing"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix (Accuracy: {acc*100:.2f}%)")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    print(f"\nConfusion matrix saved to {cm_path}")

    # ---- Save metrics to text file ----
    metrics_path = os.path.join(OUTPUT_DIR, "metrics_report.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))
    print(f"Metrics report saved to {metrics_path}")

    # ---- Save model + vectorizer for reuse / inference ----
    joblib.dump(model, os.path.join(OUTPUT_DIR, "phishing_model.joblib"))
    joblib.dump(vectorizer, os.path.join(OUTPUT_DIR, "tfidf_vectorizer.joblib"))
    print(f"Model + vectorizer saved to {OUTPUT_DIR}/")

    # ---- Show top contributing words (interpretability) ----
    print("\nTop indicative words/features:")
    feature_names = list(vectorizer.get_feature_names_out()) + FEATURE_NAMES
    coefs = model.coef_[0]
    top_phishing_idx = np.argsort(coefs)[-10:][::-1]
    top_legit_idx = np.argsort(coefs)[:10]

    print("  Most associated with PHISHING:")
    for i in top_phishing_idx:
        print(f"    {feature_names[i]} ({coefs[i]:.3f})")

    print("  Most associated with SAFE:")
    for i in top_legit_idx:
        print(f"    {feature_names[i]} ({coefs[i]:.3f})")


if __name__ == "__main__":
    main()
