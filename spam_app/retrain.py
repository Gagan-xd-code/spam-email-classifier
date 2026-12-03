"""Retrain using the original CSV plus user corrections: python retrain.py data.csv"""
import sqlite3, sys, joblib, pandas as pd
from spam_classifier import MODEL_PATH, build_pipeline, combine

df = pd.read_csv(sys.argv[1]).fillna("")
df["label"] = df["label"].astype(str).str.lower().map(
    {"spam": 1, "1": 1, "ham": 0, "legitimate": 0, "0": 0})
X = [combine(s, b) for s, b in zip(df["subject"], df["body"])]
y = list(df["label"].astype(int))
con = sqlite3.connect("spam_app.db")
for s, b, c in con.execute("SELECT subject, body, correct_label FROM classifications"
                           " WHERE correct_label IS NOT NULL"):
    X.append(combine(s, b)); y.append(1 if c == "spam" else 0)
joblib.dump(build_pipeline().fit(X, y), MODEL_PATH)
print(f"Retrained on {len(X)} emails. Restart the app to load the new model.")
