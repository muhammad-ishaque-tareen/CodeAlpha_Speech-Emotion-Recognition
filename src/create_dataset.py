"""
Dataset Metadata Creation Script
=================================
Parses the RAVDESS dataset audio files and extracts complete metadata:
- file_path
- emotion
- actor_id (1-24)
- actor (Actor_01 to Actor_24)
- gender (male / female)
- intensity (normal / strong)
- statement (talking / sitting)
- repetition (1st / 2nd)
Saves metadata to dataset.csv
"""

import os
import sys
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import BASE_DIR, DATASET_PATH, DATASET_CSV, EMOTION_CODE_MAP


def create_dataset_csv():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset path does not exist: {DATASET_PATH}")

    data = []
    actor_dirs = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])

    for actor_dir in actor_dirs:
        actor_path = os.path.join(DATASET_PATH, actor_dir)
        for filename in sorted(os.listdir(actor_path)):
            if filename.endswith(".wav"):
                parts = filename.replace(".wav", "").split("-")
                if len(parts) != 7:
                    continue

                modality = parts[0]
                vocal_channel = parts[1]
                emotion_code = parts[2]
                intensity_code = parts[3]
                statement_code = parts[4]
                repetition_code = parts[5]
                actor_code = parts[6]

                actor_id = int(actor_code)
                emotion = EMOTION_CODE_MAP.get(emotion_code, "unknown")
                gender = "female" if actor_id % 2 == 0 else "male"
                intensity = "strong" if intensity_code == "02" else "normal"
                statement = "talking" if statement_code == "01" else "sitting"
                repetition = int(repetition_code)

                # Clean relative path
                rel_path = os.path.relpath(os.path.join(actor_path, filename), BASE_DIR).replace("\\", "/")

                data.append({
                    "file_path": rel_path,
                    "emotion": emotion,
                    "actor_id": actor_id,
                    "actor": f"Actor_{actor_id:02d}",
                    "gender": gender,
                    "intensity": intensity,
                    "statement": statement,
                    "repetition": repetition
                })

    df = pd.DataFrame(data)
    df.to_csv(DATASET_CSV, index=False)

    print("=" * 60)
    print("DATASET CSV CREATED SUCCESSFULLY")
    print("=" * 60)
    print(f"Total samples: {len(df)}")
    print(f"Columns:       {list(df.columns)}")
    print(f"Saved to:      {DATASET_CSV}")
    print("\nFirst 5 rows:")
    print(df[["file_path", "emotion", "actor", "gender", "intensity"]].head())
    print("\nEmotion distribution:")
    print(df["emotion"].value_counts())
    print("=" * 60)

    return df


if __name__ == "__main__":
    create_dataset_csv()