"""Train the model: python -m spam_detector.train --data data/raw/enron_spam_data.csv"""
import argparse
import json
import joblib
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

from .perceptron import SingleLayerPerceptron
from .preprocessing import build_vectorizer, load_dataset


def train(data_path, model_path="models/spam_slp.joblib", epochs=10, lr=0.1,
          test_size=0.2, seed=42):
    df = load_dataset(data_path)
    Xtr_t, Xte_t, ytr, yte = train_test_split(
        df["text"], df["label"], test_size=test_size, stratify=df["label"], random_state=seed)
    vec = build_vectorizer()
    Xtr = vec.fit_transform(Xtr_t)
    Xte = vec.transform(Xte_t)
    model = SingleLayerPerceptron(lr=lr, epochs=epochs, random_state=seed).fit(Xtr, ytr)
    pred = model.predict(Xte)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary")
    metrics = {"accuracy": accuracy_score(yte, pred), "precision": p, "recall": r, "f1": f1,
               "confusion_matrix": confusion_matrix(yte, pred).tolist(),
               "n_train": len(ytr), "n_test": len(yte)}
    joblib.dump({"vectorizer": vec, "model": model}, model_path)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="models/spam_slp.joblib")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.1)
    a = ap.parse_args()
    print(json.dumps(train(a.data, a.model, a.epochs, a.lr), indent=2))
