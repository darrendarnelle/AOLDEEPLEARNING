"""Single layer perceptron written from scratch with NumPy.

One neuron: score = X @ w + b, prediction = 1 if score > 0 else 0.
Training uses the perceptron learning rule on shuffled mini-batches:
    w <- w + lr * X_batch.T @ (y_batch - y_hat)
    b <- b + lr * sum(y_batch - y_hat)
"""
import numpy as np


class SingleLayerPerceptron:
    def __init__(self, lr: float = 0.1, epochs: int = 10, batch_size: int = 128,
                 random_state: int = 42):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.w = None
        self.b = 0.0
        self.history = []  # misclassification rate per epoch

    def decision_function(self, X) -> np.ndarray:
        return np.asarray(X @ self.w).ravel() + self.b

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) > 0).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        """Sigmoid of the score. A confidence estimate, not a calibrated probability."""
        return 1.0 / (1.0 + np.exp(-np.clip(self.decision_function(X), -30, 30)))

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        self.history = []
        n = X.shape[0]
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = order[s:s + self.batch_size]
                err = y[idx] - self.predict(X[idx])
                self.w = self.w + self.lr * np.asarray(X[idx].T @ err).ravel()
                self.b += self.lr * err.sum()
            self.history.append(float(np.mean(self.predict(X) != y)))
        return self
