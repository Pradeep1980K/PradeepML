
import numpy as np
from pradeepml.base import BaseEstimator


class LogisticRegression(BaseEstimator):

    def __init__(self, learning_rate=0.01, n_iterations=1000,
                 threshold=0.5):

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if n_iterations <= 0:
            raise ValueError("Iterations must be positive.")

        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.threshold = threshold

        self.weights = None
        self.bias = None
        self.loss_history = []

    def _sigmoid(self, z):
        # Numerically stable sigmoid
        z = np.asarray(z, dtype=float)
        result = np.empty_like(z)

        positive = z >= 0
        result[positive] = 1 / (1 + np.exp(-z[positive]))

        exp_z = np.exp(z[~positive])
        result[~positive] = exp_z / (1 + exp_z)

        return result

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")

        if y.ndim != 1 or len(X) != len(y):
            raise ValueError("Invalid target dimensions.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data must contain finite values.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Only binary labels 0 and 1 are supported.")

        if len(np.unique(y)) < 2:
            raise ValueError("Training data must contain both classes.")

        m, n = X.shape

        # Initialize parameters
        self.weights = np.zeros(n)
        self.bias = 0.0
        self.loss_history = []

        # Gradient descent
        for _ in range(self.n_iterations):

            z = X @ self.weights + self.bias

            probabilities = self._sigmoid(z)

            # Calculate gradients
            dw = (X.T @ (probabilities - y)) / m
            db = np.mean(probabilities - y)

            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Calculate binary cross-entropy loss
            p = np.clip(
                self._sigmoid(X @ self.weights + self.bias),
                1e-15,
                1 - 1e-15
            )

            loss = -np.mean(
                y * np.log(p) + (1 - y) * np.log(1 - p)
            )

            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):

        if self.weights is None:
            raise ValueError("Model must be trained first.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[1] != len(self.weights):
            raise ValueError("Invalid input feature dimensions.")

        return self._sigmoid(X @ self.weights + self.bias)

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return (probabilities >= self.threshold).astype(int)
