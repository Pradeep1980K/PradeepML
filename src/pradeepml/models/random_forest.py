
import numpy as np
from collections import Counter
from pradeepml.base import BaseEstimator
from pradeepml.models.decision_tree import DecisionTreeClassifier


class RandomForestClassifier(BaseEstimator):

    def __init__(
        self,
        n_estimators=10,
        max_depth=5,
        min_samples_split=2,
        random_state=None
    ):

        if n_estimators < 1:
            raise ValueError("n_estimators must be positive.")

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state

        self.trees = []
        self.classes_ = None
        self.n_features_in_ = None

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

        if any(value is None for value in y):
            raise ValueError("Target labels cannot be missing.")

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        self.trees = []

        rng = np.random.default_rng(self.random_state)

        n_samples = len(X)

        # Build multiple decision trees
        for _ in range(self.n_estimators):

            # Bootstrap sampling with replacement
            indices = rng.choice(
                n_samples,
                size=n_samples,
                replace=True
            )

            X_sample = X[indices]
            y_sample = y[indices]

            # Create and train a decision tree
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )

            tree.fit(X_sample, y_sample)

            self.trees.append(tree)

        return self

    def predict_proba(self, X):

        if not self.trees:
            raise ValueError("Model must be trained first.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Invalid input feature dimensions.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        # Collect predictions from every tree
        predictions = np.array([
            tree.predict(X)
            for tree in self.trees
        ])

        # Calculate voting proportions
        probabilities = np.column_stack([
            np.mean(predictions == label, axis=0)
            for label in self.classes_
        ])

        return probabilities

    def predict(self, X):

        probabilities = self.predict_proba(X)

        # Select class with maximum votes
        indices = np.argmax(probabilities, axis=1)

        return self.classes_[indices]
