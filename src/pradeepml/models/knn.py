
import numpy as np
from collections import Counter
from pradeepml.base import BaseEstimator


class KNeighborsClassifier(BaseEstimator):

    def __init__(self, n_neighbors=3):

        if not isinstance(n_neighbors, (int, np.integer)):
            raise TypeError("n_neighbors must be an integer.")

        if n_neighbors <= 0:
            raise ValueError("n_neighbors must be positive.")

        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None
        self.classes_ = None

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")

        if y.ndim != 1 or len(X) != len(y):
            raise ValueError("Invalid target dimensions.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        if len(X) < self.n_neighbors:
            raise ValueError("Not enough training samples for K.")

        if len(y) == 0:
            raise ValueError("Target data cannot be empty.")

        self.X_train = X
        self.y_train = y
        self.classes_ = np.unique(y)

        return self

    def predict(self, X):

        if self.X_train is None:
            raise ValueError("Model must be trained first.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Invalid input feature dimensions.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        predictions = []

        for sample in X:

            # Calculate Euclidean distances
            distances = np.sqrt(
                np.sum((self.X_train - sample) ** 2, axis=1)
            )

            # Find K nearest neighbors
            nearest_indices = np.argsort(distances)[:self.n_neighbors]

            # Get their labels
            nearest_labels = self.y_train[nearest_indices]

            # Majority voting
            counts = Counter(nearest_labels)

            prediction = min(
                counts,
                key=lambda label: (-counts[label], label)
            )

            predictions.append(prediction)

        return np.asarray(predictions)
