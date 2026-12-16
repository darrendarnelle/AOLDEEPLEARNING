import os
import pytest
from spam_detector.predict import SpamClassifier

MODEL = "models/spam_slp.joblib"


@pytest.mark.skipif(not os.path.exists(MODEL), reason="train the model first")
def test_obvious_spam_and_ham():
    clf = SpamClassifier(MODEL)
    assert clf.classify("FREE viagra cheap pills buy now click here win cash prize")["label"] == "spam"
    assert clf.classify("Hi John, attached is the meeting agenda for tomorrow")["label"] == "not spam"
