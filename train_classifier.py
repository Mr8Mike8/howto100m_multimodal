"""
Обучение MLP-классификатора на трёх конфигурациях:
  - text-only  (768)
  - image-only (512)
  - both       (1280, конкатенация)
Сохраняет метрики и confusion matrix для отчёта.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- Пути ----------
SUBSET_PATH = "data/subset_clips_clean.csv"
FEAT_DIR = "features"
ASSETS_DIR = "report_assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

# ---------- Загрузка ----------
df = pd.read_csv(SUBSET_PATH)
text_emb = np.load(os.path.join(FEAT_DIR, "text_embeddings.npy"))
image_emb = np.load(os.path.join(FEAT_DIR, "image_embeddings.npy"))
text_idx = np.load(os.path.join(FEAT_DIR, "text_indices.npy"))
image_idx = np.load(os.path.join(FEAT_DIR, "image_indices.npy"))

# Индексы должны совпадать
assert np.array_equal(text_idx, image_idx), "Индексы текста и изображений не совпадают!"
indices = text_idx
labels_raw = df.loc[indices, "category"].values

le = LabelEncoder()
y = le.fit_transform(labels_raw)
print(f"Классы: {list(le.classes_)}")
print(f"Размер выборки: {len(y)}")

# ---------- Модель ----------
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.net(x)

# ---------- Функция обучения ----------
def train_and_eval(X, y, name, epochs=25, batch_size=32, lr=1e-4, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    assert torch.cuda.is_available(), "CUDA недоступна!"
    device = "cuda"
    model = MLPClassifier(X.shape[1], len(le.classes_)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    history = {"loss": [], "accuracy": []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            train_pred = model(
                torch.tensor(X_train, dtype=torch.float32).to(device)
            ).argmax(dim=1).cpu().numpy()
        train_acc = accuracy_score(y_train, train_pred)
        history["loss"].append(total_loss / len(X_train))
        history["accuracy"].append(train_acc)

    model.eval()
    with torch.no_grad():
        preds = model(
            torch.tensor(X_test, dtype=torch.float32).to(device)
        ).argmax(dim=1).cpu().numpy()

    metrics = {
        "name": name,
        "accuracy": accuracy_score(y_test, preds),
        "precision_macro": precision_score(y_test, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, preds, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, preds, average="macro", zero_division=0),
    }

    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, target_names=le.classes_, zero_division=0)
    return metrics, cm, report, history, y_test, preds

# ---------- Запуск трёх конфигураций ----------
configs = {
    "text_only": text_emb,
    "image_only": image_emb,
    "both": np.concatenate([text_emb, image_emb], axis=1),
}

all_results = []
for name, X in configs.items():
    print(f"\n=== Обучение: {name} ===")
    metrics, cm, report, history, y_test, preds = train_and_eval(X, y, name)
    all_results.append(metrics)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 (macro): {metrics['f1_macro']:.4f}")
    print(report)

    # Сохраняем графики
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Confusion Matrix — {name}")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, f"confusion_matrix_{name}.png"))
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(history["loss"], label="train loss")
    plt.plot(history["accuracy"], label="train accuracy")
    plt.title(f"Training history — {name}")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, f"training_curve_{name}.png"))
    plt.close()

# Сохраняем метрики в JSON
with open(os.path.join(ASSETS_DIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)

print("\nВсе результаты сохранены в report_assets/")