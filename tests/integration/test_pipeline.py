from spam_detector.train import train
from spam_detector.predict import SpamClassifier


def test_train_then_predict(tmp_path):
    path = str(tmp_path / "model.joblib")
    metrics = train("data/sample_emails.csv", path, epochs=20, test_size=0.25)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    result = SpamClassifier(path).classify("free prize click now to win cash")
    assert result["label"] in {"spam", "not spam"}
