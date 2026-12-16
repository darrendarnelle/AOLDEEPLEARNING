"""Test the trained model on other email corpora it has never seen.

    py scripts/evaluate_external.py data/external

Put the CSV files (subject, body, label columns) in the folder given above.
Corpora with only spam (no ham) are reported as "share flagged as spam" (recall).
"""
import glob
import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spam_detector.predict import SpamClassifier  # noqa: E402
from spam_detector.preprocessing import clean_text  # noqa: E402

# Enron.csv overlaps with the training data, so it is skipped on purpose.
SKIP = {"enron.csv"}

clf = SpamClassifier()
folder = sys.argv[1] if len(sys.argv) > 1 else "data/external"
rows = []
for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
    name = os.path.basename(path)
    if name.lower() in SKIP or "phishing_email" in name.lower():
        print("skipping", name)
        continue
    df = pd.read_csv(path)
    text = (df["subject"].fillna("") + " " + df["body"].fillna("")).map(clean_text)
    keep = text.str.len() > 0
    X = clf.vectorizer.transform(text[keep])
    y = df.loc[keep, "label"].astype(int).values
    pred = clf.model.predict(X)
    if y.min() == y.max():   # only one class present
        rows.append({"dataset": name, "n": len(y), "accuracy": None,
                     "precision": None, "recall": float((pred == 1).mean()) if y[0] == 1 else None,
                     "f1": None, "note": "spam-only: recall = share flagged"})
    else:
        p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary")
        rows.append({"dataset": name, "n": len(y), "accuracy": accuracy_score(y, pred),
                     "precision": p, "recall": r, "f1": f1, "note": ""})
print(pd.DataFrame(rows).round(3).to_string(index=False))
