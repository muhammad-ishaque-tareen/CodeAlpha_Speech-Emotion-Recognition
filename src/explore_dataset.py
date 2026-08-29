import os

DATASET_PATH = "dataset/Audio_Speech_Actors_01-24"

for actor in os.listdir(DATASET_PATH):
    actor_path = os.path.join(DATASET_PATH, actor)

    if os.path.isdir(actor_path):
        files = os.listdir(actor_path)

        print(actor, "->", len(files), "audio files")



total_files = 0

for actor in os.listdir(DATASET_PATH):

    actor_path = os.path.join(DATASET_PATH, actor)

    if os.path.isdir(actor_path):

        files = os.listdir(actor_path)

        print(actor, "->", len(files), "audio files")

        total_files += len(files)

print("\nTotal audio files:", total_files)