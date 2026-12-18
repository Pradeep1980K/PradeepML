
import sys
sys.path.insert(0, "src")

from pradeepml.models import RandomForestClassifier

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

# Create Random Forest
model = RandomForestClassifier(
    n_estimators=15,
    max_depth=3,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Test dataset
X_test = [
    [1],
    [2],
    [7],
    [8]
]

# Predict probabilities and classes
probabilities = model.predict_proba(X_test)
predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Probabilities:")
print(probabilities)

print("Number of trees:", len(model.trees))
print("Number of features:", model.n_features_in_)
