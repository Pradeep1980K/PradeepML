
import sys
sys.path.insert(0, "src")

from pradeepml.dataset import load_csv

# Load dataset
X, y = load_csv(
    "examples/student_data.csv",
    target_column="result"
)

print("Input Features (X):")
print(X)

print("\nTarget Values (y):")
print(y)

print("\nDataset Shape:")
print("X:", X.shape)
print("y:", y.shape)

print("\nNumber of Samples:", len(X))
print("Number of Features:", X.shape[1])
