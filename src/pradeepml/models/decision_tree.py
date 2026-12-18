
import numpy as np
from collections import Counter
from pradeepml.base import BaseEstimator


class DecisionTreeClassifier(BaseEstimator):

    def __init__(
        self,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1
        
    ):
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be positive or None.")

        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")

        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be positive.")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree_feature_count = None

        self.tree = None
        self.classes_ = None

    def _gini(self, y):
        counts = np.unique(y, return_counts=True)[1]
        probabilities = counts / len(y)

        return 1 - np.sum(probabilities ** 2)

    def _best_split(self, X, y):

        best_gain = 0
        best_split = None

        parent_gini = self._gini(y)
        n_samples, n_features = X.shape

        for feature in range(n_features):

            values = np.unique(X[:, feature])

            thresholds = (
                (values[:-1] + values[1:]) / 2
            )

            for threshold in thresholds:

                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                left_count = np.sum(left_mask)
                right_count = np.sum(right_mask)

                if (
                    left_count < self.min_samples_leaf
                    or right_count < self.min_samples_leaf
                ):
                    continue

                left_y = y[left_mask]
                right_y = y[right_mask]

                weighted_gini = (
                    (left_count / n_samples) * self._gini(left_y)
                    + (right_count / n_samples) * self._gini(right_y)
                )

                gain = parent_gini - weighted_gini

                if gain > best_gain:
                    best_gain = gain

                    best_split = {
                        "feature": feature,
                        "threshold": threshold,
                        "left_mask": left_mask
                    }

        return best_split

    def _build_tree(self, X, y, depth):

        counts = Counter(y)
        prediction = min(
            counts,
            key=lambda label: (-counts[label], label)
        )

        node = {
            "prediction": prediction,
            "feature": None,
            "threshold": None,
            "left": None,
            "right": None
        }

        if len(counts) == 1:
            return node

        if len(y) < self.min_samples_split:
            return node

        if (
            self.max_depth is not None
            and depth >= self.max_depth
        ):
            return node

        split = self._best_split(X, y)

        if split is None:
            return node

        left_mask = split["left_mask"]
        right_mask = ~left_mask

        node["feature"] = split["feature"]
        node["threshold"] = split["threshold"]

        node["left"] = self._build_tree(
            X[left_mask], y[left_mask], depth + 1
        )

        node["right"] = self._build_tree(
            X[right_mask], y[right_mask], depth + 1
        )

        return node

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

        self.tree = self._build_tree(X, y, 0)
        self.tree_feature_count = X.shape[1]

        return self

    def _predict_one(self, sample, node):

        if node["feature"] is None:
            return node["prediction"]

        feature = node["feature"]
        threshold = node["threshold"]

        if sample[feature] <= threshold:
            return self._predict_one(sample, node["left"])

        return self._predict_one(sample, node["right"])

    def predict(self, X):

        if self.tree is None:
            raise ValueError("Model must be trained first.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[1] != self.tree_feature_count:
            raise ValueError("Invalid input feature dimensions.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        return np.asarray([
            self._predict_one(sample, self.tree)
            for sample in X
        ])
