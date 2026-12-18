
import sys
sys.path.insert(0, "src")

from pradeepml.models import DecisionTreeClassifier

# Training dataset
X_train = [
    [1],
    [2],
    [3],
    [4],
    [5],
    [6],
    [7],
    [8]
]

y_train = [
    "Fail",
    "Fail",
    "Fail",
    "Fail",
    "Pass",
    "Pass",
    "Pass",
    "Pass"
]

# Create model
model = DecisionTreeClassifier(max_depth=3)

# Train
model.fit(X_train, y_train)

# Test
X_test = [
    [2],
    [4],
    [6],
    [8]
]

predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Tree depth limit:", model.max_depth)
print("Features learned:", model.tree_feature_count)
