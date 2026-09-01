import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.models import load_model


# ==========================================
# 1. Load data
# ==========================================

X = np.load("X.npy")
y = np.load("y.npy")

print("Original X:", X.shape)
print("Original y:", y.shape)


# ==========================================
# 2. Encode labels
# ==========================================

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)

print("\nEmotion classes:")
print(label_encoder.classes_)


# ==========================================
# 3. Recreate the SAME train/test split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. Add channel dimension
# ==========================================

X_test = X_test[..., np.newaxis]


print("\nTest data:", X_test.shape)
print("Test labels:", y_test.shape)

# ==========================================
# 5. Load best trained model
# ==========================================

model = load_model("models/best_cnn.keras")
print("\nBest CNN model loaded successfully.")

# ==========================================
# 6. Evaluate model
# ==========================================

test_loss, test_accuracy=model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n==========================================")
print("TEST RESULTS")
print("==========================================")

print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 4))
print("Test Accuracy (%):", round(test_accuracy * 100, 2))


# ==========================================
# 7. Generate predictions
# ==========================================
y_probability=model.predict(
    X_test
)
y_pred=np.argmax(
    y_probability,
    axis=1
)

# ==========================================
# 8. Accuracy using sklearn
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nAccuracy using sklearn:",
      round(accuracy * 100, 2), "%")



# ==========================================
# 9. Classification Report
# ==========================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )
)


# ==========================================
# 10. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print(cm)