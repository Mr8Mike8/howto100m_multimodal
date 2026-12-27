"""
Извлечение визуальных признаков (CLIP ViT-B/32) для каждого клипа.
Усреднение по 8 кадрам.
Результат: features/image_embeddings.npy, features/image_indices.npy
"""

import os
import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

FRAMES_DIR = "data/frames"
OUT_DIR = "features"
os.makedirs(OUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Устройство: {device}")

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
model = model.to(device)
model.eval()

valid_indices = sorted([
    int(f[5:-4]) for f in os.listdir(FRAMES_DIR)
    if f.startswith("clip_") and f.endswith(".npy")
])
print(f"Клипов с кадрами: {len(valid_indices)}")

embeddings = []
batch_size = 64

with torch.no_grad():
    for idx in tqdm(valid_indices, desc="CLIP"):
        frames = np.load(os.path.join(FRAMES_DIR, f"clip_{idx}.npy"))
        # frames: (8, 224, 224, 3), uint8
        imgs = [preprocess(Image.fromarray(f)) for f in frames]
        batch = torch.stack(imgs).to(device)  # (8, 3, 224, 224)
        feats = model.encode_image(batch)     # (8, 512)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        mean_feat = feats.mean(dim=0).cpu().numpy()
        embeddings.append(mean_feat)

embeddings = np.array(embeddings)
print(f"Форма визуальных признаков: {embeddings.shape}")

np.save(os.path.join(OUT_DIR, "image_embeddings.npy"), embeddings)
np.save(os.path.join(OUT_DIR, "image_indices.npy"), np.array(valid_indices))
print("Сохранено.")