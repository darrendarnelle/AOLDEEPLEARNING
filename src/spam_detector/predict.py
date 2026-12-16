"""Load a trained model and classify email text."""
import joblib
from .preprocessing import clean_text


class SpamClassifier:
    def __init__(self, model_path="models/spam_slp.joblib"):
        bundle = joblib.load(model_path)
        self.vectorizer = bundle["vectorizer"]
        self.model = bundle["model"]

    def classify(self, text: str) -> dict:
        X = self.vectorizer.transform([clean_text(text)])
        p = float(self.model.predict_proba(X)[0])
        return {"label": "spam" if p > 0.5 else "not spam", "spam_score": round(p, 4)}
