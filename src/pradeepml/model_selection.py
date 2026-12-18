
import numpy as np


def train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=True,
    random_state=None
):
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim == 0 or y.ndim != 1:
        raise ValueError("X and y must have valid dimensions.")

    if len(X) != len(y):
        raise ValueError("X and y must have equal sample counts.")

    if len(X) < 2:
        raise ValueError("At least two samples are required.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    n_samples = len(X)

    n_test = int(np.ceil(n_samples * test_size))

    if n_test >= n_samples:
        raise ValueError("Training set cannot be empty.")

    indices = np.arange(n_samples)

    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test
