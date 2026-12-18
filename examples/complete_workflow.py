
import sys
sys.path.insert(0, "src")

# Import framework components
from pradeepml.dataset import load_csv
from pradeepml.model_selection import train_test_split
from pradeepml.preprocessing import StandardScaler, LabelEncoder
from pradeepml.models import LogisticRegression
from pradeepml.pipeline import Pipeline
from pradeepml.evaluation import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# STEP 1: Load dataset
X, y = load_csv(
    "examples/student_data.csv",
    target_column="result"
)

print("Dataset loaded successfully!")
print("Dataset shape:", X.shape)

# STEP 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# STEP 3: Encode target labels
encoder = LabelEncoder()

y_train = encoder.fit_transform(y_train)
y_test = encoder.transform(y_test)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# STEP 4: Create ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        learning_rate=0.1,
        n_iterations=3000
    ))
])

# STEP 5: Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# STEP 6: Make predictions
predictions = model.predict(X_test)

print("\nActual values:", y_test)
print("Predictions:", predictions)

# STEP 7: Evaluate model
print("\nMODEL EVALUATION")

print("Accuracy:",
      accuracy_score(y_test, predictions))

print("Precision:",
      precision_score(y_test, predictions))

print("Recall:",
      recall_score(y_test, predictions))

print("F1 Score:",
      f1_score(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
))
