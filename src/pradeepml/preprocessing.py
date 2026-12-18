
import numpy as np


class StandardScaler:

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")

        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        # Avoid division by zero for constant features
        self.std = np.where(self.std == 0, 1, self.std)

        return self

    def transform(self, X):
        if self.mean is None:
            raise ValueError("Scaler must be fitted first.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.mean):
            raise ValueError("Input feature dimensions do not match.")

        return (X - self.mean) / self.std

    def fit_transform(self, X):
        return self.fit(X).transform(X)
    
class MinMaxScaler:

    def __init__(self):
        self.min = None
        self.max = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")

        self.min = np.min(X, axis=0)
        self.max = np.max(X, axis=0)

        return self

    def transform(self, X):
        if self.min is None:
            raise ValueError("Scaler must be fitted first.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.min):
            raise ValueError("Input feature dimensions do not match.")

        denominator = self.max - self.min

        denominator = np.where(denominator == 0, 1, denominator)

        return (X - self.min) / denominator

    def fit_transform(self, X):
        return self.fit(X).transform(X)

class SimpleImputer:

    def __init__(self, strategy="mean"):
        if strategy not in ["mean", "median", "most_frequent"]:
            raise ValueError("Invalid imputation strategy.")

        self.strategy = strategy
        self.statistics = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")

        self.statistics = []

        for column in X.T:
            valid_values = column[~np.isnan(column)]

            if len(valid_values) == 0:
                raise ValueError("A column contains only missing values.")

            if self.strategy == "mean":
                value = np.mean(valid_values)

            elif self.strategy == "median":
                value = np.median(valid_values)

            else:
                values, counts = np.unique(
                    valid_values, return_counts=True
                )
                value = values[np.argmax(counts)]

            self.statistics.append(value)

        self.statistics = np.array(self.statistics)

        return self

    def transform(self, X):
        if self.statistics is None:
            raise ValueError("Imputer must be fitted first.")

        X = np.asarray(X, dtype=float).copy()

        if X.ndim != 2 or X.shape[1] != len(self.statistics):
            raise ValueError("Input feature dimensions do not match.")

        rows, columns = np.where(np.isnan(X))

        X[rows, columns] = self.statistics[columns]

        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)

import numpy as np


class LabelEncoder:

    def __init__(self):
        self.classes = None

    def fit(self, y):
        y = np.asarray(y)

        if y.ndim != 1 or len(y) == 0:
            raise ValueError("y must be a non-empty 1D array.")

        if any(value is None for value in y):
            raise ValueError("Missing labels are not supported.")

        self.classes = np.unique(y)

        return self

    def transform(self, y):
        if self.classes is None:
            raise ValueError("Encoder must be fitted first.")

        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("y must be one-dimensional.")

        mapping = {
            label: index
            for index, label in enumerate(self.classes)
        }

        try:
            return np.array([mapping[value] for value in y])
        except (KeyError, TypeError):
            raise ValueError("Unknown label encountered.")

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, encoded):
        if self.classes is None:
            raise ValueError("Encoder must be fitted first.")

        encoded = np.asarray(encoded)

        if encoded.ndim != 1:
            raise ValueError("Encoded labels must be one-dimensional.")

        if not np.issubdtype(encoded.dtype, np.integer):
            raise ValueError("Encoded labels must be integers.")

        if np.any(encoded < 0) or np.any(encoded >= len(self.classes)):
            raise ValueError("Invalid encoded label.")

        return self.classes[encoded]

    

