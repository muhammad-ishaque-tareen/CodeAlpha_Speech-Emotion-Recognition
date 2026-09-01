import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    GlobalAveragePooling2D,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ==========================================
# Create required folders
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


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


print("\nClasses:")
print(label_encoder.classes_)


# ==========================================
# 3. Train/Test split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# Calculate class weights
# ==========================================

class_weights_array=compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights=dict(
    zip(
        np.unique(y_train),
        class_weights_array
    )
)
print("\nClass weights:")
for class_index, weight in class_weights.items():
    print(
        label_encoder.classes_[class_index],
        "→",
        round(weight, 4)
    )

# ==========================================
# 4. Add channel dimension
# ==========================================

X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]


print("\nX_train:", X_train.shape)
print("X_test:", X_test.shape)


# ==========================================
# 5. Build improved CNN
# ==========================================

model = Sequential([

    Input(shape=(40, 300, 1)),

    # Block 1
    Conv2D(
        32,
        kernel_size=(3, 3),
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Dropout(0.2),


    # Block 2
    Conv2D(
        64,
        kernel_size=(3, 3),
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Dropout(0.2),


    # Block 3
    Conv2D(
        128,
        kernel_size=(3, 3),
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Dropout(0.3),


    # Reduce parameters
    GlobalAveragePooling2D(),


    # Fully connected layer
    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.4),


    # Output layer
    Dense(
        8,
        activation="softmax"
    )
])

# ==========================================
# 6. Display model
# ==========================================

model.summary()


# ==========================================
# 7. Compile model
# ==========================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 8. Callbacks
# ==========================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath="models/best_cnn.keras",
    monitor="val_loss",
    save_best_only=True
)


# ==========================================
# 9. Train model
# ==========================================

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=[
        early_stopping,
        checkpoint
    ]
)


# ==========================================
# 10. Plot accuracy
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()

plt.savefig("results/accuracy_curve.png")

plt.close()


# ==========================================
# 11. Plot loss
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()

plt.savefig("results/loss_curve.png")

plt.close()


# ==========================================
# 12. Training information
# ==========================================

best_val_accuracy = max(history.history["val_accuracy"])
best_val_loss = min(history.history["val_loss"])

print("\n==========================================")
print("Training completed")
print("==========================================")

print("Best validation accuracy:",
      round(best_val_accuracy, 4))

print("Best validation loss:",
      round(best_val_loss, 4))

print("Best model saved to:")
print("models/best_cnn.keras")