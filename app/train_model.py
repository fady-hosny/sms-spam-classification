"""Train and save the model the demo app loads.

This script repeats the notebook's recipe exactly: same data file, same
cleaning, same stratified 20% split with random_state=42, same TF-IDF settings
and the same MultinomialNB(alpha=1.0). It then checks the test-set metrics
against the numbers published in the README, and only writes the artifact if
they match. Run it from the repository root:

    python app/train_model.py
"""

import csv
import os
import urllib.request
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from spam_text import clean_text

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "SMSSpamCollection"
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
MODEL_PATH = Path(__file__).resolve().parent / "spam_model.joblib"

# What the README reports, so a drifting pipeline fails loudly instead of silently.
EXPECTED = {"accuracy": 0.9686, "precision": 1.0000, "recall": 0.7651, "f1": 0.8669}
EXPECTED_CM = [[965, 0], [35, 114]]


def load_data():
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Local copy not found, downloading from UCI ...")
        urllib.request.urlretrieve(UCI_URL, str(DATA_PATH.parent / "sms_spam_collection.zip"))
        with zipfile.ZipFile(DATA_PATH.parent / "sms_spam_collection.zip") as zf:
            zf.extract("SMSSpamCollection", str(DATA_PATH.parent))
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "message"],
                     quoting=csv.QUOTE_NONE)
    df["clean_message"] = df["message"].apply(clean_text)
    df = df[df["clean_message"].str.strip() != ""].reset_index(drop=True)
    return df


def main():
    df = load_data()
    print(f"Rows used: {len(df)}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=1.0)
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label="spam"),
        "recall": recall_score(y_test, y_pred, pos_label="spam"),
        "f1": f1_score(y_test, y_pred, pos_label="spam"),
    }
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"]).tolist()

    for name, value in metrics.items():
        print(f"{name:>9}: {value:.4f}  (README {EXPECTED[name]:.4f})")
    print("Confusion matrix [[ham->ham, ham->spam], [spam->ham, spam->spam]]:", cm)

    if any(abs(metrics[k] - EXPECTED[k]) > 0.0001 for k in EXPECTED) or cm != EXPECTED_CM:
        raise SystemExit("Metrics do not match the README. Not writing the artifact.")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "vectorizer": vectorizer,
        "model": model,
        "meta": {
            "train_messages": int(len(X_train)),
            "test_messages": int(len(X_test)),
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "random_state": 42,
            "alpha": 1.0,
            "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
            "confusion_matrix": cm,
        },
    }
    joblib.dump(artifact, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
