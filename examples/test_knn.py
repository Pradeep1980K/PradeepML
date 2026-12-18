
import sys
sys.path.insert(0, "src")

from pradeepml.models import KNeighborsClassifier

# Training dataset
X_train = [
    [1],
    [2],
    [3],
    [6],
    [7],
    [8]
]

y_train = [
    "Fail",
    "Fail",
    "Fail",
    "Pass",
    "Pass",
    "Pass"
]

# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X_train, y_train)

# Test new students
X_test = [
    [2],
    [5],
    [7]
]

# Generate predictions
predictions = model.predict(X_test)

print("Predictions:", predictions)

print("Training samples:", len(model.X_train))
print("Number of neighbors:", model.n_neighbors)
