
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

import pytest

from pradeepml.dataset import load_csv


def test_load_csv(tmp_path):

    file = tmp_path / "students.csv"

    file.write_text(
        "study_hours,attendance,result\n"
        "2,60,Fail\n"
        "5,80,Pass\n"
        "7,90,Pass\n",
        encoding="utf-8"
    )

    X, y = load_csv(
        str(file),
        target_column="result"
    )

    assert X.shape == (3, 2)
    assert y.shape == (3,)

    assert X[0].tolist() == [2.0, 60.0]
    assert y.tolist() == ["Fail", "Pass", "Pass"]


def test_missing_file():

    with pytest.raises(FileNotFoundError):
        load_csv(
            "non_existing_file.csv",
            target_column="result"
        )


def test_invalid_target_column(tmp_path):

    file = tmp_path / "students.csv"

    file.write_text(
        "hours,result\n"
        "2,Fail\n"
        "5,Pass\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_csv(
            str(file),
            target_column="wrong_column"
        )
