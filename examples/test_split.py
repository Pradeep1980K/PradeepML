
import sys
sys.path.insert(0, "src")

from pradeepml.model_selection import train_test_split

X = [[1], [2], [3], [4], [5],
     [6], [7], [8], [9], [10]]

y = [10, 20, 30, 40, 50,
     60, 70, 80, 90, 100]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("X Training:", X_train)
print("X Testing:", X_test)

print("Y Training:", y_train)
print("Y Testing:", y_test)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
