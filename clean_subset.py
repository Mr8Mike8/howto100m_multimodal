"""
Удаляет из subset_clips.csv записи, для которых видео не были скачаны.
Результат: data/subset_clips_clean.csv
"""

import os
import pandas as pd

IN_PATH = "data/subset_clips.csv"
OUT_PATH = "data/subset_clips_clean.csv"
VIDEO_DIR = "data/videos"

df = pd.read_csv(IN_PATH)

existing = {
    f[:-4] for f in os.listdir(VIDEO_DIR)
    if f.endswith(".mp4") and os.path.getsize(os.path.join(VIDEO_DIR, f)) > 0
}

df_clean = df[df["video_id"].isin(existing)].reset_index(drop=True)

print(f"Было клипов: {len(df)}")
print(f"Стало клипов: {len(df_clean)}")
print("\nРаспределение по категориям:")
print(df_clean["category"].value_counts())
print(f"\nУникальных видео: {df_clean['video_id'].nunique()}")

df_clean.to_csv(OUT_PATH, index=False)
print(f"Сохранено в {OUT_PATH}")
