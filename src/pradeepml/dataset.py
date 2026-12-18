
import csv
import numpy as np


def load_csv(
    filepath,
    target_column,
    delimiter=",",
    has_header=True
):
    # Read CSV file
    with open(filepath, "r", newline="", encoding="utf-8-sig") as file:

        reader = csv.reader(file, delimiter=delimiter)
        rows = list(reader)

    if not rows:
        raise ValueError("CSV file is empty.")

    # Process header
    if has_header:
        headers = [value.strip() for value in rows[0]]
        rows = rows[1:]

        if not headers or any(not name for name in headers):
            raise ValueError("CSV headers cannot be empty.")

        if len(set(headers)) != len(headers):
            raise ValueError("Duplicate column names found.")

        if isinstance(target_column, str):
            if target_column not in headers:
                raise ValueError("Target column not found.")

            target_index = headers.index(target_column)

        else:
            target_index = target_column

    else:
        headers = None
        target_index = target_column

    if not isinstance(target_index, int):
        raise TypeError("Target column must be a name or integer.")

    if not rows:
        raise ValueError("CSV contains no data rows.")

    # Validate target column index
    if not 0 <= target_index < len(rows[0]):
        raise ValueError("Invalid target column index.")

    expected_columns = len(rows[0])

    if any(len(row) != expected_columns for row in rows):
        raise ValueError("Inconsistent number of columns.")

    # Extract features and target
    X = []
    y = []

    for row in rows:

        row = [value.strip() for value in row]

        if any(value == "" for value in row):
            raise ValueError("Missing values found in CSV.")

        features = [
            value
            for index, value in enumerate(row)
            if index != target_index
        ]

        target = row[target_index]

        try:
            features = [float(value) for value in features]
        except ValueError:
            raise ValueError(
                "All input features must be numerical."
            )

        X.append(features)
        y.append(target)

    X = np.asarray(X, dtype=float)

    # Convert target to numeric if possible
    try:
        y = np.asarray(y, dtype=float)
    except ValueError:
        y = np.asarray(y)

    if not np.all(np.isfinite(X)):
        raise ValueError("Features must contain finite values.")

    return X, y
