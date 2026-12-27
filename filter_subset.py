"""
Фильтрация подмножества клипов HowTo100M по категориям на основе ключевых слов.
Результат: data/subset_clips.csv
"""

import os
import pandas as pd

IN_PATH = "data/captions_sample.parquet"
OUT_PATH = "data/subset_clips.csv"

# Ключевые слова для трёх категорий
category_keywords = {
    "cooking": ["cook", "fry", "boil", "bake", "ingredient", "recipe", "pan", "oven", "roast", "carrot"],
    "craft": ["cut", "glue", "fold", "sew", "knit", "paper", "fabric", "scissors", "draw", "paint"],
    "care": ["wash", "brush", "clean", "dry", "hair", "skin", "nail", "shampoo", "cream", "lotion"],
}

def assign_category(text):
    text_lower = str(text).lower()
    for cat, kws in category_keywords.items():
        if any(kw in text_lower for kw in kws):
            return cat
    return None

def main():
    print(f"Читаем {IN_PATH}...")
    df = pd.read_parquet(IN_PATH)
    print(f"Всего строк: {len(df)}")

    print("Назначаем категории по ключевым словам...")
    df["category"] = df["text"].apply(assign_category)

    # Убираем строки без категории
    df_filtered = df.dropna(subset=["category"]).copy()
    print(f"После фильтрации: {len(df_filtered)} строк")

    # Группируем по video_id, чтобы не брать слишком много клипов из одного видео
    # Берём не более 5 клипов на одно видео (для разнообразия)
    df_filtered = df_filtered.groupby(["video_id", "category"]).head(5)

    # Отбираем по 200 клипов на категорию
    subset = df_filtered.groupby("category").head(200).reset_index(drop=True)

    print("\nРаспределение по категориям:")
    print(subset["category"].value_counts())

    print(f"\nУникальных видео: {subset['video_id'].nunique()}")

    os.makedirs("data", exist_ok=True)
    subset.to_csv(OUT_PATH, index=False)
    print(f"Сохранено в {OUT_PATH}")

if __name__ == "__main__":
    main()