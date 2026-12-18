
import sys
sys.path.insert(0, "src")

from pradeepml.preprocessing import LabelEncoder

# Original categorical data
gender = ["Male", "Female", "Male", "Female"]

encoder = LabelEncoder()

encoded = encoder.fit_transform(gender)

print("Original labels:", gender)
print("Available classes:", encoder.classes)
print("Encoded labels:", encoded)

decoded = encoder.inverse_transform(encoded)

print("Decoded labels:", decoded)
