import argparse
import os
import re
import string
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

CUSTOM_STOPWORDS = list(
    ENGLISH_STOP_WORDS.union({"u", "ur", "4", "2", "im", "dont", "doin", "ure"})
)

SAMPLE_DATA = [
    ("ham", "Hey, are we still meeting for lunch at 1pm today?"),
    ("ham", "Please review the attached project report before Friday."),
    ("spam", "URGENT! You have won a $1,000 gift card. Click http://bit.ly/win-now to claim!"),
    ("spam", "FREE entry into our £2500 weekly cash prize draw! Text WIN to 85233 now!"),
]


def clean_text(text: str) -> str:
    """Normalize URLs, money, phone numbers, and strip punctuation."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(https?://\S+|www\.\S+)", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)
    text = re.sub(r"[$£€৳]\s?\d+(?:[.,]\d+)?", " moneytoken ", text)
    text = re.sub(r"\b\d{6,}\b", " phonetoken ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


class TextStatsExtractor(BaseEstimator, TransformerMixin):
    """Extract behavioral signals (length, caps ratio, URLs, digits, punctuation)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for raw in X:
            s = raw if isinstance(raw, str) else ""
            length = len(s)
            caps = sum(1 for c in s if c.isupper())
            digits = sum(1 for c in s if c.isdigit())
            exclam = s.count("!")
            urls = len(re.findall(r"(https?://\S+|www\.\S+)", s))
            caps_ratio = caps / length if length > 0 else 0.0
            rows.append([length, caps_ratio, digits, exclam, urls])
        return np.array(rows, dtype=float)


def load_dataset(csv_path: str | None, feedback_path: str | None) -> pd.DataFrame:
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path, encoding="latin-1")
        df = df.dropna(how="all", axis=1)
        if {"v1", "v2"}.issubset(df.columns):
            df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
        elif {"label", "message"}.issubset(df.columns):
            df = df[["label", "message"]]
        else:
            df = df.iloc[:, :2]
            df.columns = ["label", "message"]
        print(f"Loaded {len(df)} rows from {csv_path}")
    else:
        print(f"Dataset '{csv_path}' not found. Using built-in fallback samples.")
        df = pd.DataFrame(SAMPLE_DATA, columns=["label", "message"])

    if feedback_path and os.path.exists(feedback_path):
        fb = pd.read_csv(feedback_path)
        if {"label", "message"}.issubset(fb.columns) and len(fb) > 0:
            df = pd.concat([df, fb[["label", "message"]]], ignore_index=True)
            print(f"Merged {len(fb)} feedback rows from {feedback_path}")

    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["ham", "spam"])].dropna(subset=["message"])
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    stop_words=CUSTOM_STOPWORDS,
                    ngram_range=(1, 2),
                    max_df=0.95,
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=15000,
                ),
            ),
            (
                "stats",
                Pipeline([("extract", TextStatsExtractor()), ("scale", StandardScaler())]),
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("features", features),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description="Train NLP Spam Filter Pipeline")
    parser.add_argument("--data", type=str, default="spam_dataset.csv", help="Path to CSV dataset")
    parser.add_argument("--feedback", type=str, default="feedback.csv", help="Optional feedback CSV")
    parser.add_argument("--out", type=str, default="spam_filter_pipeline.joblib", help="Output model path")
    args = parser.parse_args()

    df = load_dataset(args.data, args.feedback)
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label_num"], test_size=0.25, random_state=42, stratify=df["label_num"]
    )

    nb_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    stop_words=CUSTOM_STOPWORDS,
                    ngram_range=(1, 2),
                ),
            ),
            ("nb", MultinomialNB()),
        ]
    )
    nb_pipe.fit(X_train, y_train)
    nb_preds = nb_pipe.predict(X_test)
    print("\n--- Baseline: Multinomial Naive Bayes ---")
    print(f"Accuracy: {accuracy_score(y_test, nb_preds):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, nb_preds))

    model = build_pipeline()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print("\n--- Upgraded: Hybrid NLP + Logistic Regression ---")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"ROC AUC:  {roc_auc_score(y_test, probs):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification Report:\n", classification_report(y_test, preds, target_names=["ham", "spam"]))

    joblib.dump(model, args.out)
    print(f"Saved trained pipeline to {args.out}")


if __name__ == "__main__":
    main()
