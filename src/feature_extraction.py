import pandas as pd
import librosa
import numpy as np


# Load dataset
df = pd.read_csv("dataset.csv")


# Settings
N_MFCC = 40
MAX_MFCC_LENGTH = 300


# Store features and labels
X = []
y = []


# Extract MFCC from every audio file
for index, row in df.iterrows():

    file_path = row["file_path"]
    emotion = row["emotion"]

    # Load audio
    audio, sample_rate = librosa.load(
        file_path,
        sr=None
    )

    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC
    )

    # Make all MFCC matrices the same size
    if mfcc.shape[1] < MAX_MFCC_LENGTH:

        padding = MAX_MFCC_LENGTH - mfcc.shape[1]

        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, padding)),
            mode="constant"
        )

    else:

        mfcc = mfcc[:, :MAX_MFCC_LENGTH]

    # Store
    X.append(mfcc)
    y.append(emotion)


# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)


# Display information
print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nEmotion labels:")
print(np.unique(y))

np.save("X.npy", X)
np.save("y.npy", y)

print("\nFeatures saved successfully!")