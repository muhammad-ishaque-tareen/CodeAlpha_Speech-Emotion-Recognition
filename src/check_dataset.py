import numpy as np
from collections import Counter

from sklearn.preprocessing import LabelEncoder


# ==========================================
# Load labels
# ==========================================

y = np.load("y.npy")

print("Total samples:", len(y))

print("\nOriginal class distribution:")
print(Counter(y))


# ==========================================
# Encode labels
# ==========================================

encoder = LabelEncoder()

encoded_y = encoder.fit_transform(y)

print("\nClasses:")
print(encoder.classes_)


# ==========================================
# Encoded distribution
# ==========================================

print("\nEncoded class distribution:")

counts = Counter(encoded_y)

for index, class_name in enumerate(encoder.classes_):
    print(
        index,
        class_name,
        "→",
        counts[index]
    )