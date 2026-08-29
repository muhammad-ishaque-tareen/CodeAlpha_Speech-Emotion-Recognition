import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# Load extracted features and labels
X = np.load("X.npy")
y = np.load("y.npy")


print("Original X shape:", X.shape)
print("Original y shape:", y.shape)


# Encode emotion labels
label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)


print("\nEmotion classes:")
print(label_encoder.classes_)

print("\nEncoded labels:")
print(y_encoded[:20])


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)


print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

# Add channel dimension for CNN
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print("\nAfter adding channel dimension:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)