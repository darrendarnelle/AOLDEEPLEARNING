"""Leave-one-corpus-out test: does training on several corpora fix the shift problem?

    py scripts/cross_corpus.py data/external

Compares, for each held-out corpus:
  A) model trained on Enron only
  B) model trained on all the other corpora
"""
import glob
import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spam_detector.perceptron import SingleLayerPerceptron  # noqa: E402
from spam_detector.preprocessing import build_vectorizer, clean_text  # noqa: E402

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "data/external"
CAP = 6000        # max emails per corpus, to keep it fast
corpora = {}
for path in sorted(glob.glob(os.path.join(FOLDER, "*.csv"))):
    name = os.path.basename(path)[:-4]
    if name == "phishing_email":   # a mix that repeats the other files
        continue
    df = pd.read_csv(path, usecols=["subject", "body", "label"])
    df = df.sample(min(CAP, len(df)), random_state=42)
    df["text"] = (df["subject"].fillna("") + " " + df["body"].fillna("")).map(clean_text)
    corpora[name] = df[df["text"].str.len() > 0][["text", "label"]].reset_index(drop=True)
    print("loaded", name, len(corpora[name]))


def fit_eval(train_df, test_df):
    test_df = test_df[~test_df["text"].isin(set(train_df["text"]))]   # no shared emails
    vec = build_vectorizer()
    Xtr = vec.fit_transform(train_df["text"])
    m = SingleLayerPerceptron(lr=0.1, epochs=10).fit(Xtr, train_df["label"].values)
    pred = m.predict(vec.transform(test_df["text"]))
    p, r, f1, _ = precision_recall_fscore_support(test_df["label"], pred, average="binary")
    return accuracy_score(test_df["label"], pred), p, r, f1


rows = []
for held in ["CEAS_08", "SpamAssasin", "Ling", "Enron"]:
    if held not in corpora:
        continue
    others = pd.concat([d for n, d in corpora.items() if n != held])
    for setup, train_df in [("A: Enron only", corpora["Enron"]), ("B: all others", others)]:
        if held == "Enron" and setup.startswith("A"):
            continue
        a, p, r, f1 = fit_eval(train_df, corpora[held])
        rows.append({"held-out": held, "trained on": setup, "accuracy": a, "precision": p,
                     "recall": r, "f1": f1})
res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
os.makedirs("reports", exist_ok=True)
res.to_csv("reports/cross_corpus.csv", index=False)
