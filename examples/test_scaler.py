
import sys
sys.path.insert(0, "src")

from pradeepml.preprocessing import StandardScaler

# Sample dataset
X = [
    [20, 2000],
    [30, 3000],
    [40, 4000],
    [50, 5000]
]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Original Data:")
print(X)

print("\nMean:")
print(scaler.mean)

print("\nStandard Deviation:")
print(scaler.std)

print("\nScaled Data:")
print(X_scaled)

print("\nNew Mean:")
print(X_scaled.mean(axis=0))

print("\nNew Standard Deviation:")
print(X_scaled.std(axis=0))
