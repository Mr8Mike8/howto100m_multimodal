"""
Извлечение визуальных признаков (CLIP ViT-B/32) на GPU.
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

assert torch.cuda.is_available(), "CUDA недоступна! Проверь установку PyTorch с CUDA."
device = "cuda"
print(f"Устройство: {torch.cuda.get_device_name(0)}")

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
with torch.no_grad():
    for idx in tqdm(valid_indices, desc="CLIP"):
        frames = np.load(os.path.join(FRAMES_DIR, f"clip_{idx}.npy"))
        imgs = [preprocess(Image.fromarray(f)) for f in frames]
        batch = torch.stack(imgs).to(device)
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        mean_feat = feats.mean(dim=0).cpu().numpy()
        embeddings.append(mean_feat)

embeddings = np.array(embeddings, dtype=np.float32)
print(f"Форма визуальных признаков: {embeddings.shape}")

np.save(os.path.join(OUT_DIR, "image_embeddings.npy"), embeddings)
np.save(os.path.join(OUT_DIR, "image_indices.npy"), np.array(valid_indices, dtype=np.int64))
print("Сохранено.")