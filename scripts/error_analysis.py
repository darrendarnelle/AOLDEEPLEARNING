"""List the emails the model gets wrong.  Run after training:  py scripts/error_analysis.py"""
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spam_detector.preprocessing import load_dataset  # noqa: E402
from spam_detector.train import split_data  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/raw/enron_spam_data.csv"
os.makedirs("reports", exist_ok=True)
bundle = joblib.load("models/spam_slp.joblib")
vec, model = bundle["vectorizer"], bundle["model"]
_, _, Xte_t, _, _, yte = split_data(load_dataset(DATA))

score = model.predict_proba(vec.transform(Xte_t))
df = pd.DataFrame({"text": Xte_t.values, "actual": yte.values, "spam_score": score.round(4)})
df["predicted"] = (df["spam_score"] > 0.5).astype(int)
df["words"] = df["text"].str.split().str.len()
df["error"] = df["actual"] != df["predicted"]
errors = df[df["error"]].copy()
errors["kind"] = errors["actual"].map({0: "false alarm (ham marked spam)", 1: "missed spam"})
errors.sort_values("spam_score").to_csv("reports/errors.csv", index=False)

print(f"{len(errors)} errors out of {len(df)} test emails")
print(f"Median length: correct = {df[~df['error']]['words'].median():.0f} words, "
      f"errors = {errors['words'].median():.0f} words")
print("Share of emails under 20 words: correct = "
      f"{(df[~df['error']]['words'] < 20).mean():.1%}, errors = {(errors['words'] < 20).mean():.1%}")
for kind in errors["kind"].unique():
    print(f"\n=== {kind}: {len(errors[errors['kind'] == kind])} (most confident mistakes) ===")
    sub = errors[errors["kind"] == kind]
    sub = sub.sort_values("spam_score", ascending=(kind != "false alarm (ham marked spam)"))
    for _, r in sub.head(6).iterrows():
        print(f"[score {r['spam_score']:.2f}, {r['words']} words] {r['text'][:160]}")
print("\nSaved all errors to reports/errors.csv")
