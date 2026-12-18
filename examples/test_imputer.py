
import sys
sys.path.insert(0, "src")

import numpy as np
from pradeepml.preprocessing import SimpleImputer

# Dataset with missing values
X = [
    [20, 2000],
    [30, np.nan],
    [np.nan, 4000],
    [50, 5000]
]

# Create imputer
imputer = SimpleImputer(strategy="mean")

# Fit and transform
X_imputed = imputer.fit_transform(X)

print("Original Data:")
print(X)

print("\nCalculated Statistics:")
print(imputer.statistics)

print("\nImputed Data:")
print(X_imputed)

print("\nMissing Values Remaining:")
print(np.isnan(X_imputed).sum())
