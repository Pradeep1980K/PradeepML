
import sys
sys.path.insert(0, "src")

from pradeepml.evaluation import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Actual results
y_true = [
    "Pass",
    "Fail",
    "Pass",
    "Fail",
    "Pass"
]

# Model predictions
y_pred = [
    "Pass",
    "Fail",
    "Fail",
    "Fail",
    "Pass"
]

print("Accuracy:",
      accuracy_score(y_true, y_pred))

print("Precision:",
      precision_score(y_true, y_pred, pos_label="Pass"))

print("Recall:",
      recall_score(y_true, y_pred, pos_label="Pass"))

print("F1 Score:",
      f1_score(y_true, y_pred, pos_label="Pass"))

print("Confusion Matrix:")
print(confusion_matrix(
    y_true,
    y_pred,
    labels=["Fail", "Pass"]
))
