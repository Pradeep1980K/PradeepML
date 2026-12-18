
import sys
sys.path.insert(0, "src")

from pradeepml.pipeline import Pipeline
from pradeepml.preprocessing import StandardScaler
from pradeepml.models import LinearRegression

# Training dataset
X_train = [
    [1],
    [2],
    [3],
    [4],
    [5]
]

y_train = [20, 40, 60, 80, 100]

# Create pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# Train complete pipeline
pipeline.fit(X_train, y_train)

# Predict new values
predictions = pipeline.predict([
    [6],
    [7],
    [8]
])

print("Pipeline training completed!")
print("Predictions:", predictions)
