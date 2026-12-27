"""
Извлечение текстовых признаков (BERT [CLS]) для каждого клипа.
Результат: features/text_embeddings.npy, features/text_indices.npy
"""

import os
import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
from tqdm import tqdm

IN_PATH = "data/subset_clips_clean.csv"
FRAMES_DIR = "data/frames"
OUT_DIR = "features"
os.makedirs(OUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Устройство: {device}")

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased").to(device)
model.eval()

df = pd.read_csv(IN_PATH)

# Оставляем только те клипы, для которых есть кадры (чтобы индексы совпадали)
valid_indices = [
    idx for idx in range(len(df))
    if os.path.exists(os.path.join(FRAMES_DIR, f"clip_{idx}.npy"))
]
print(f"Валидных клипов: {len(valid_indices)}")

texts = df.loc[valid_indices, "text"].astype(str).tolist()

embeddings = []
batch_size = 32

with torch.no_grad():
    for i in tqdm(range(0, len(texts), batch_size), desc="BERT"):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(
            batch, truncation=True, padding=True, max_length=128,
            return_tensors="pt"
        ).to(device)
        outputs = model(**inputs)
        cls = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(cls)

embeddings = np.vstack(embeddings)
print(f"Форма текстовых признаков: {embeddings.shape}")

np.save(os.path.join(OUT_DIR, "text_embeddings.npy"), embeddings)
np.save(os.path.join(OUT_DIR, "text_indices.npy"), np.array(valid_indices))
print("Сохранено.")