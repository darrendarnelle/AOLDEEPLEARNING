"""Train the model.

    python -m spam_detector.train --data data/raw/enron_spam_data.csv

The data is split into train / validation / test:
  - train: the perceptron learns its weights here
  - validation: used ONLY to choose hyperparameters (learning rate, epochs)
  - test: scored once at the very end, so the final number is honest
"""
import argparse
import itertools
import json

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from .perceptron import SingleLayerPerceptron
from .preprocessing import build_vectorizer, load_dataset

LR_GRID = [0.01, 0.1, 1.0]
EPOCH_GRID = [5, 10, 20]


def evaluate(model, X, y):
    pred = model.predict(X)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary")
    return {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r, "f1": f1,
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


def split_data(df, val_size=0.15, test_size=0.15, seed=42):
    """Stratified train / validation / test split."""
    X_rest, X_te, y_rest, y_te = train_test_split(
        df["text"], df["label"], test_size=test_size, stratify=df["label"], random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size / (1 - test_size), stratify=y_rest, random_state=seed)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def train(data_path, model_path="models/spam_slp.joblib", epochs=None, lr=None,
          val_size=0.15, test_size=0.15, seed=42):
    """If `epochs` and `lr` are both given, tuning is skipped and they are used as is."""
    df = load_dataset(data_path)
    Xtr_t, Xval_t, Xte_t, ytr, yval, yte = split_data(df, val_size, test_size, seed)

    vec = build_vectorizer()
    Xtr = vec.fit_transform(Xtr_t)      # fit on train only, so nothing leaks
    Xval = vec.transform(Xval_t)
    Xte = vec.transform(Xte_t)

    tuning = []
    if epochs is None or lr is None:
        for lr_, ep_ in itertools.product(LR_GRID, EPOCH_GRID):
            m = SingleLayerPerceptron(lr=lr_, epochs=ep_, random_state=seed).fit(Xtr, ytr)
            tuning.append({"lr": lr_, "epochs": ep_, "val_f1": evaluate(m, Xval, yval)["f1"]})
        best = max(tuning, key=lambda t: t["val_f1"])
        lr, epochs = best["lr"], best["epochs"]

    model = SingleLayerPerceptron(lr=lr, epochs=epochs, random_state=seed).fit(Xtr, ytr)
    result = {"chosen": {"lr": lr, "epochs": epochs},
              "sizes": {"train": len(ytr), "validation": len(yval), "test": len(yte)},
              "validation": evaluate(model, Xval, yval),
              "test": evaluate(model, Xte, yte),   # scored once
              "tuning_results": tuning}
    joblib.dump({"vectorizer": vec, "model": model}, model_path)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="models/spam_slp.joblib")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    a = ap.parse_args()
    print(json.dumps(train(a.data, a.model, a.epochs, a.lr), indent=2))
