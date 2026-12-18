
import sys

sys.path.insert(0, "src")
from pradeepml.evaluation import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score
)

from pradeepml.models import LinearRegression

# Training dataset
X_train = [1, 2, 3, 4, 5]
y_train = [20, 40, 60, 80, 100]

# Create our model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict new values
predictions = model.predict([6, 7, 8])

print("Learned weights:", model.weights)
print("Learned bias:", model.bias)
print("Predictions:", predictions)
# Actual values for evaluation
y_actual = [120, 140, 160]

print("MAE:", mean_absolute_error(y_actual, predictions))
print("MSE:", mean_squared_error(y_actual, predictions))
print("RMSE:", root_mean_squared_error(y_actual, predictions))
print("R2 Score:", r2_score(y_actual, predictions))
