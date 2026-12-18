
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

import pytest

from pradeepml.evaluation import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def test_accuracy():
    actual = [0, 1, 1, 0]
    predicted = [0, 1, 0, 0]

    assert accuracy_score(actual, predicted) == 0.75


def test_precision():
    actual = [0, 1, 1, 0]
    predicted = [0, 1, 0, 0]

    assert precision_score(actual, predicted) == 1.0


def test_recall():
    actual = [0, 1, 1, 0]
    predicted = [0, 1, 0, 0]

    assert recall_score(actual, predicted) == 0.5


def test_f1_score():
    actual = [0, 1, 1, 0]
    predicted = [0, 1, 0, 0]

    assert f1_score(actual, predicted) == pytest.approx(2 / 3)


def test_confusion_matrix():
    actual = [0, 1, 1, 0]
    predicted = [0, 1, 0, 0]

    result = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    expected = [
        [2, 0],
        [1, 1]
    ]

    assert result.tolist() == expected


def test_invalid_input():
    with pytest.raises(ValueError):
        accuracy_score([0, 1], [0])
