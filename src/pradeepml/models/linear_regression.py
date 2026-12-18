
import numpy as np
from pradeepml.base import BaseEstimator


class LinearRegression(BaseEstimator):

    def __init__(self):
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if y.ndim != 1:
            raise ValueError("Target y must be one-dimensional.")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples.")

        if X.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        # Add a column of ones for the bias
        X_with_bias = np.c_[np.ones(X.shape[0]), X]

        # Calculate optimal parameters
        parameters = np.linalg.pinv(X_with_bias) @ y

        self.bias = parameters[0]
        self.weights = parameters[1:]

        return self

    def predict(self, X):
        if self.weights is None:
            raise ValueError("Model must be trained before prediction.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != len(self.weights):
            raise ValueError("Number of features does not match training data.")

        return X @ self.weights + self.bias
