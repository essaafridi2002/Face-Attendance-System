import os
import pickle
import numpy as np
from deepface import DeepFace

BASE_PATH = r"D:\Desktop\face\preprocessed"
OUTPUT_PATH = r"D:\Desktop\face\workers_embeddings.pkl"

all_workers_embeddings = {}

for worker_name in os.listdir(BASE_PATH):
    worker_path = os.path.join(BASE_PATH, worker_name, "faces")

    if not os.path.isdir(worker_path):
        continue
    embeddings = []

    for img_name in os.listdir(worker_path):
        img_path = os.path.join(worker_path, img_name)

        try:
            result = DeepFace.represent(
                img_path=img_path,
                model_name="ArcFace",
                detector_backend="skip",
                enforce_detection=False
            )

            embeddings.append(result[0]["embedding"])

        except Exception as e:
            print(f"❌ Error in {img_path}: {e}")
    if len(embeddings) > 0:
        mean_embedding = np.mean(embeddings, axis=0)
        all_workers_embeddings[worker_name] = mean_embedding
        print(f"✅ Embedding saved for {worker_name}")
with open(OUTPUT_PATH, "wb") as f:
    pickle.dump(all_workers_embeddings, f)

print("\n🎉 All workers embeddings saved successfully!")
