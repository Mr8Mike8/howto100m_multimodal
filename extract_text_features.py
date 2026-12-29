"""
Извлечение текстовых признаков (ModernBERT-embed-base, 768-dim) на GPU.
Результат: features/text_embeddings.npy, features/text_indices.npy
"""

import os
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

IN_PATH = "data/subset_clips_clean.csv"
FRAMES_DIR = "data/frames"
OUT_DIR = "features"
os.makedirs(OUT_DIR, exist_ok=True)

assert torch.cuda.is_available(), "CUDA недоступна! Проверь установку PyTorch с CUDA."
device = "cuda"
print(f"Устройство: {torch.cuda.get_device_name(0)}")

MODEL_NAME = "nomic-ai/modernbert-embed-base"
print(f"Загружаем модель: {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME, device=device, trust_remote_code=True)

df = pd.read_csv(IN_PATH)

# Только те клипы, для которых уже есть кадры (совпадает с image_indices.npy)
valid_indices = [
    idx for idx in range(len(df))
    if os.path.exists(os.path.join(FRAMES_DIR, f"clip_{idx}.npy"))
]
print(f"Валидных клипов: {len(valid_indices)}")

texts = df.loc[valid_indices, "text"].fillna("").astype(str).tolist()

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

embeddings = embeddings.astype(np.float32)
print(f"Форма текстовых признаков: {embeddings.shape}")

np.save(os.path.join(OUT_DIR, "text_embeddings.npy"), embeddings)
np.save(os.path.join(OUT_DIR, "text_indices.npy"), np.array(valid_indices, dtype=np.int64))
print("Сохранено.")