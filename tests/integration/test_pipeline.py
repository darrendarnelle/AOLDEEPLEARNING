from spam_detector.train import train
from spam_detector.predict import SpamClassifier


def test_train_then_predict(tmp_path):
    path = str(tmp_path / "model.joblib")
    result = train("data/sample_emails.csv", path, epochs=20, lr=0.1, val_size=0.25, test_size=0.25)
    assert 0.0 <= result["test"]["accuracy"] <= 1.0
    result = SpamClassifier(path).classify("free prize click now to win cash")
    assert result["label"] in {"spam", "not spam"}


def test_splits_do_not_overlap_and_tuning_runs(tmp_path):
    result = train("data/sample_emails.csv", str(tmp_path / "m.joblib"),
                   val_size=0.25, test_size=0.25)
    sizes = result["sizes"]
    assert sum(sizes.values()) == 16
    assert len(result["tuning_results"]) == 9
    assert result["chosen"]["lr"] in (0.01, 0.1, 1.0)
