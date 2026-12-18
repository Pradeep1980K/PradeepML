
import sys
sys.path.insert(0, "src")

from pradeepml.preprocessing import MinMaxScaler

X = [
    [20, 2000],
    [30, 3000],
    [40, 4000],
    [50, 5000]
]

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

print("Original Data:")
print(X)

print("\nScaled Data:")
print(X_scaled)

print("\nMinimum Values:")
print(X_scaled.min(axis=0))

print("\nMaximum Values:")
print(X_scaled.max(axis=0))
