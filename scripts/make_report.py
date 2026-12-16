"""Plots and baseline comparison. Run after training:  py scripts/make_report.py"""
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spam_detector.preprocessing import load_dataset  # noqa: E402
from spam_detector.train import split_data  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/raw/enron_spam_data.csv"
os.makedirs("reports", exist_ok=True)

bundle = joblib.load("models/spam_slp.joblib")
vec, slp = bundle["vectorizer"], bundle["model"]
Xtr_t, Xval_t, Xte_t, ytr, yval, yte = split_data(load_dataset(DATA))  # same seed as training
Xtr, Xte = vec.transform(Xtr_t), vec.transform(Xte_t)

# 1. training error curve
plt.figure(figsize=(6, 3.5))
plt.plot(range(1, len(slp.history) + 1), np.array(slp.history) * 100, marker="o")
plt.xlabel("epoch"); plt.ylabel("training error (%)"); plt.title("Perceptron training error")
plt.tight_layout(); plt.savefig("reports/training_error.png", dpi=150); plt.close()

# 2. confusion matrix
cm = confusion_matrix(yte, slp.predict(Xte))
plt.figure(figsize=(4.5, 4))
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
plt.xticks([0, 1], ["not spam", "spam"]); plt.yticks([0, 1], ["not spam", "spam"])
plt.xlabel("predicted"); plt.ylabel("actual"); plt.title("Confusion matrix (test set)")
plt.tight_layout(); plt.savefig("reports/confusion_matrix.png", dpi=150); plt.close()

# 3. baseline comparison on the same split and features
models = {"Our perceptron (NumPy)": slp,
          "scikit-learn Perceptron": Perceptron(random_state=42).fit(Xtr, ytr),
          "Logistic regression": LogisticRegression(max_iter=1000).fit(Xtr, ytr)}
rows = []
for name, m in models.items():
    pred = m.predict(Xte)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary")
    rows.append({"model": name, "accuracy": accuracy_score(yte, pred), "precision": p, "recall": r, "f1": f1})
res = pd.DataFrame(rows).round(4)
res.to_csv("reports/baseline_comparison.csv", index=False)
print(res.to_string(index=False))
print("Saved plots and table in reports/")
