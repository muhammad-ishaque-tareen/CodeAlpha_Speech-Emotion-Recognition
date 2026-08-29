import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
df = pd.read_csv("dataset.csv")

# print(df.head())

file_path = df.iloc[0]["file_path"]

emotion = df.iloc[0]["emotion"]

# print("File:", file_path)
# print("Emotion:", emotion)

audio, sample_rate = librosa.load(file_path, sr=None)


print("Audio shape:", audio.shape)
print("Sample rate:", sample_rate)
print("Number of samples:", len(audio))

duration = len(audio) / sample_rate

print("Duration:", duration, "seconds")

plt.figure(figsize=(12, 4))

librosa.display.waveshow(audio, sr=sample_rate)

plt.title(f"Waveform - {emotion}")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.show()