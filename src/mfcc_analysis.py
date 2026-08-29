import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt


# Load dataset
df = pd.read_csv("dataset.csv")


# Select one audio file
file_path = df.iloc[0]["file_path"]
emotion = df.iloc[0]["emotion"]


print("File:", file_path)
print("Emotion:", emotion)


# Load audio
audio, sample_rate = librosa.load(file_path, sr=None)


# Extract MFCC features
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sample_rate,
    n_mfcc=40
)


print("MFCC shape:", mfcc.shape)


# Display MFCC
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mfcc,
    x_axis="time",
    sr=sample_rate
)

plt.colorbar()
plt.title(f"MFCC - {emotion}")
plt.xlabel("Time")
plt.ylabel("MFCC Coefficients")

plt.tight_layout()
plt.show()