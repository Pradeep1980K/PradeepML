
import numpy as np


def mean_absolute_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean(np.abs(y_true - y_pred))


def mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_total == 0:
        raise ValueError("R2 score is undefined for constant target values.")

    return 1 - (ss_res / ss_total)




def _validate_classification_data(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Inputs must have equal, non-zero lengths.")

    return y_true, y_pred


def accuracy_score(y_true, y_pred):
    y_true, y_pred = _validate_classification_data(
        y_true, y_pred
    )

    return np.mean(y_true == y_pred)


def precision_score(y_true, y_pred, pos_label=1):
    y_true, y_pred = _validate_classification_data(
        y_true, y_pred
    )

    true_positive = np.sum(
        (y_true == pos_label) & (y_pred == pos_label)
    )

    false_positive = np.sum(
        (y_true != pos_label) & (y_pred == pos_label)
    )

    denominator = true_positive + false_positive

    if denominator == 0:
        return 0.0

    return true_positive / denominator


def recall_score(y_true, y_pred, pos_label=1):
    y_true, y_pred = _validate_classification_data(
        y_true, y_pred
    )

    true_positive = np.sum(
        (y_true == pos_label) & (y_pred == pos_label)
    )

    false_negative = np.sum(
        (y_true == pos_label) & (y_pred != pos_label)
    )

    denominator = true_positive + false_negative

    if denominator == 0:
        return 0.0

    return true_positive / denominator


def f1_score(y_true, y_pred, pos_label=1):
    precision = precision_score(
        y_true, y_pred, pos_label
    )

    recall = recall_score(
        y_true, y_pred, pos_label
    )

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def confusion_matrix(y_true, y_pred, labels=None):
    y_true, y_pred = _validate_classification_data(
        y_true, y_pred
    )

    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    else:
        labels = np.asarray(labels)

        if labels.ndim != 1 or len(np.unique(labels)) != len(labels):
            raise ValueError("Labels must be unique.")

    label_to_index = {
        label: index
        for index, label in enumerate(labels)
    }

    if any(value not in label_to_index for value in y_true):
        raise ValueError("Unknown label in y_true.")

    if any(value not in label_to_index for value in y_pred):
        raise ValueError("Unknown label in y_pred.")

    matrix = np.zeros(
        (len(labels), len(labels)),
        dtype=int
    )

    for actual, predicted in zip(y_true, y_pred):
        matrix[
            label_to_index[actual],
            label_to_index[predicted]
        ] += 1

    return matrix

