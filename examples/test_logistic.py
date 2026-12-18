
import sys
sys.path.insert(0, "src")

from pradeepml.models import LogisticRegression

# Training dataset
# Study hours versus pass/fail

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

y_train = [0, 0, 0, 0, 1, 1, 1, 1]

# Create model
model = LogisticRegression(
    learning_rate=0.1,
    n_iterations=5000
)

# Train model
model.fit(X_train, y_train)

# Test new students
X_test = [
    [2],
    [4],
    [6],
    [8]
]

# Predict probabilities
probabilities = model.predict_proba(X_test)

# Predict classes
predictions = model.predict(X_test)

print("Predicted probabilities:", probabilities)
print("Predicted classes:", predictions)

print("Learned weights:", model.weights)
print("Learned bias:", model.bias)

print("Initial loss:", model.loss_history[0])
print("Final loss:", model.loss_history[-1])
