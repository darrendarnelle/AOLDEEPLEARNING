from spam_detector.predict import SpamClassifier
from spam_detector.train import train


def test_explain_contributions_add_up_to_score(tmp_path):
    path = str(tmp_path / "m.joblib")
    train("data/sample_emails.csv", path, epochs=20, lr=0.1, val_size=0.25, test_size=0.25)
    clf = SpamClassifier(path)
    text = "free prize click now to win cash"
    exp = clf.explain(text, top_k=50)
    total = sum(v for _, v in exp["spam_words"] + exp["ham_words"]) + exp["bias"]
    score = clf.model.decision_function(clf.vectorizer.transform([text]))[0]
    assert abs(total - score) < 1e-9
