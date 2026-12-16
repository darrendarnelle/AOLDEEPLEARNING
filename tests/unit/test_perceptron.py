import numpy as np
from spam_detector.perceptron import SingleLayerPerceptron


def test_learns_linearly_separable_data():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(2, 0.5, (50, 2)), rng.normal(-2, 0.5, (50, 2))])
    y = np.array([1] * 50 + [0] * 50)
    model = SingleLayerPerceptron(lr=0.5, epochs=50).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.95


def test_predict_proba_in_range():
    X = np.array([[1.0, 1.0], [-1.0, -1.0]])
    model = SingleLayerPerceptron(epochs=5).fit(X, np.array([1, 0]))
    p = model.predict_proba(X)
    assert ((p >= 0) & (p <= 1)).all()
