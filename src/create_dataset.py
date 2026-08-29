import os
import pandas as pd


# Path to RAVDESS dataset
DATASET_PATH = "dataset/Audio_Speech_Actors_01-24"


# Emotion mapping
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


data = []


# Go through every actor folder
for actor in os.listdir(DATASET_PATH):

    actor_path = os.path.join(DATASET_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    # Go through every audio file
    for filename in os.listdir(actor_path):

        if filename.endswith(".wav"):

            # Extract emotion code from filename
            emotion_code = filename.split("-")[2]

            # Convert code into emotion
            emotion = emotion_map[emotion_code]

            # Complete path
            file_path = os.path.join(actor_path, filename)

            # Store information
            data.append({
                "file_path": file_path,
                "emotion": emotion
            })


# Convert list into DataFrame
df = pd.DataFrame(data)


# Display information
print(df.head())

print("\nTotal files:", len(df))

print("\nEmotion distribution:")
print(df["emotion"].value_counts())



df.to_csv("dataset.csv", index=False)

print("\nDataset CSV created successfully!")