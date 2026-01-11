import os
import pandas as pd

DATA_DIR = "data/raw/garbage_classification"

LABEL_MAPPING = {
    "plastic": "plastique",
    "paper": "papier",
    "cardboard": "papier",
    "glass": "verre",
    "metal": "autre",
    "trash": "autre"
}

rows = []

for folder, label in LABEL_MAPPING.items():
    folder_path = os.path.join(DATA_DIR, folder)
    for file in os.listdir(folder_path):
        rows.append({
            "text": f"{label} household waste item",
            "label": label
        })

df = pd.DataFrame(rows)
df.to_csv("data/processed/waste_text_v1.csv", index=False)

print("Dataset texte créé avec succès")
