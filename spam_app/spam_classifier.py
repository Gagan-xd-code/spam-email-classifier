"""
Spam Email Classifier - Phase 1 (text-based classification)

Usage:
    python spam_classifier.py train data.csv      # CSV columns: subject, body, label (spam/ham or 1/0)
    python spam_classifier.py predict "Subject" "Body text..."

Pipeline: subject + body -> cleaning -> TF-IDF -> Logistic Regression -> label + risk score
"""
import re
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

MODEL_PATH = "spam_model.joblib"

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+")


def clean_text(text: str) -> str:
    """Lowercase, replace URLs/emails/numbers with tokens, strip punctuation."""
    text = str(text).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def combine(subject: str, body: str) -> str:
    # Repeat the subject so it carries a bit more weight than a single body word
    return clean_text(f"{subject} {subject} {body}")


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                                  stop_words="english", sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train(csv_path: str) -> None:
    # Load the UCI SMS Spam Collection dataset
    df = pd.read_csv(
        csv_path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8"
    ).fillna("")

    # Convert labels into binary values
    df["label"] = (
        df["label"]
        .astype(str)
        .str.lower()
        .map({
            "spam": 1,
            "1": 1,
            "ham": 0,
            "legitimate": 0,
            "0": 0
        })
    )

    # Remove rows with invalid labels
    df = df.dropna(subset=["label"])

    # Create the columns expected by the model
    df["subject"] = ""
    df["body"] = df["text"]

    # Prepare training data
    X = [
        combine(s, b)
        for s, b in zip(df["subject"], df["body"])
    ]

    y = df["label"].astype(int)

    # Split the dataset into training and testing sets
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # Train the machine learning model
    model = build_pipeline().fit(X_tr, y_tr)

    # Evaluate the model
    print(
        classification_report(
            y_te,
            model.predict(X_te),
            target_names=["legitimate", "spam"]
        )
    )

    # Save the trained model
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


def explain(model: Pipeline, text: str, top_n: int = 5):
    """Top words pushing the prediction toward spam (coef * tf-idf value)."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([text])
    names = vec.get_feature_names_out()
    contrib = x.toarray()[0] * clf.coef_[0]
    idx = contrib.argsort()[::-1][:top_n]
    return [(names[i], round(float(contrib[i]), 3)) for i in idx if contrib[i] > 0]


def predict(subject: str, body: str) -> dict:
    model = joblib.load(MODEL_PATH)
    text = combine(subject, body)
    risk = float(model.predict_proba([text])[0][1])
    return {
        "label": "Spam - potentially suspicious" if risk >= 0.5 else "Legitimate - likely safe",
        "risk_score": round(risk * 100, 1),
        "top_spam_signals": explain(model, text),
    }


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "train":
        train(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "predict":
        print(predict(sys.argv[2], sys.argv[3]))
    else:
        print(__doc__)
