"""
Скачивание текстового индекса субтитров HowTo100M с HuggingFace.
Результат: data/captions_sample.parquet
"""

import os
import pandas as pd

os.makedirs("data", exist_ok=True)

URL = (
    "https://huggingface.co/datasets/"
    "bpiyush/howto100m_captions_with_verb_nouns/resolve/main/"
    "data/train-00000-of-00006.parquet"
)

print("Скачиваем parquet-файл с субтитрами...")
df = pd.read_parquet(URL)

print(f"Скачано строк: {len(df)}")
print(f"Колонки: {df.columns.tolist()}")
print(df.head())

out_path = "data/captions_sample.parquet"
df.to_parquet(out_path, index=False)
print(f"Сохранено в {out_path}")