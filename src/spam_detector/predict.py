"""Load a trained model, classify emails, and explain the decision."""
import joblib
import numpy as np

from .preprocessing import clean_text


class SpamClassifier:
    def __init__(self, model_path="models/spam_slp.joblib"):
        bundle = joblib.load(model_path)
        self.vectorizer = bundle["vectorizer"]
        self.model = bundle["model"]

    def score_many(self, texts):
        """Spam scores (0 to 1) for a list of raw email texts."""
        X = self.vectorizer.transform([clean_text(t) for t in texts])
        return self.model.predict_proba(X)

    def classify(self, text: str, threshold: float = 0.5) -> dict:
        p = float(self.score_many([text])[0])
        return {"label": "spam" if p > threshold else "not spam", "spam_score": round(p, 4)}

    def explain(self, text: str, top_k: int = 8) -> dict:
        """Words that pushed the score toward spam or toward not spam.

        The perceptron score is: sum(tfidf(word) * weight(word)) + bias, so each
        word's contribution is exactly tfidf * weight.
        """
        X = self.vectorizer.transform([clean_text(text)]).tocoo()
        names = self.vectorizer.get_feature_names_out()
        contrib = X.data * self.model.w[X.col]
        pairs = [(names[c], float(v)) for c, v in zip(X.col, contrib)]
        spam = sorted([p for p in pairs if p[1] > 0], key=lambda p: -p[1])[:top_k]
        ham = sorted([p for p in pairs if p[1] < 0], key=lambda p: p[1])[:top_k]
        return {"spam_words": spam, "ham_words": ham, "bias": float(self.model.b)}
